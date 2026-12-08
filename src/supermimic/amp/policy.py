"""Direct proprioceptive velocity actor and BPTT/PPO updates."""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply
from tensordict import TensorDict
from torch import nn

from supermimic.amp.config import AmpConfig
from supermimic.amp.discriminator import Discriminator, style_reward
from supermimic.amp.features import AmpFeatures
from supermimic.amp.rollout_graph import RolloutGraph
from supermimic.learners.learner_utils import _optimize_step
from supermimic.learners.policy_learner import gae_returns
from supermimic.models import Dynamics, _CudaGraphNormalization, build_mlp


class VelocityActor(nn.Module):
  def __init__(self, sensor_dim: int, num_actions: int, cfg: AmpConfig):
    super().__init__()
    self.normalizer = _CudaGraphNormalization(sensor_dim, eps=0.1)
    self.mlp = build_mlp(
      sensor_dim * cfg.history_length + 3, cfg.actor_hidden_dims, num_actions
    )
    nn.init.uniform_(self.mlp[-1].weight, -0.01, 0.01)
    nn.init.zeros_(self.mlp[-1].bias)
    self.action_bound = cfg.action_bound
    self.register_buffer(
      "command_scale",
      torch.tensor(
        [
          max(abs(x) for x in limits) or 1.0
          for limits in (cfg.lin_x, cfg.lin_y, cfg.yaw)
        ]
      ),
    )
    self.log_std = nn.Parameter(
      torch.full((num_actions,), math.log(cfg.exploration_std / cfg.action_bound)),
      requires_grad=not cfg.uses_bptt,
    )

  def mean(self, history: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    inputs = torch.cat(
      (self.normalizer(history).flatten(1), command / self.command_scale), -1
    )
    return self.mlp(inputs)

  def action(self, latent: torch.Tensor) -> torch.Tensor:
    return self.action_bound * latent.tanh()

  def forward(self, history: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    return self.action(self.mean(history, command))

  def distribution(self, history: torch.Tensor, command: torch.Tensor):
    return torch.distributions.Normal(
      self.mean(history, command), self.log_std.clamp(-5.0, 0.5).exp()
    )


def history_step(history: torch.Tensor, sensor: torch.Tensor) -> torch.Tensor:
  return torch.cat((history[:, 1:], sensor[:, None]), dim=1)


def value_input(rep, command, context, previous, recovery=None):
  parts = (rep, command, context, previous)
  if recovery is not None:
    parts += (recovery,)
  return torch.cat(parts, -1)


def advance_recovery(fallen, cohort, elapsed, budget):
  """Count consecutive fallen steps and report those inside the recovery window."""
  elapsed = torch.where(fallen & cohort, elapsed + 1, 0).clamp_max(budget)
  return elapsed, (elapsed > 0) & (elapsed < budget)


class LocomotionReward:
  def __init__(
    self,
    cfg: AmpConfig,
    dt,
    min_height,
    soft_limits,
    features,
    sole_offsets,
    collision_geometry=None,
  ):
    self.cfg = cfg.reward
    self.dt = dt
    self.min_height = min_height
    self.nominal_height = min_height / cfg.reward.min_height_fraction
    self.limits = soft_limits
    self.features = features
    self.sole_offsets = sole_offsets
    self.collision_geometry = collision_geometry
    self.recovery_budget = cfg.recovery_budget
    self.tilt_limit = -math.cos(cfg.reward.max_tilt)

  def fallen(self, rep):
    return (rep[..., 0] < self.min_height) | (rep[..., 3] > self.tilt_limit)

  def recovery_value(self, cohort, elapsed):
    if self.recovery_budget:
      return torch.stack((cohort, elapsed / self.recovery_budget), dim=-1)
    return None

  def failure(self, rep):
    height_error = (self.min_height - rep[:, 0]) / self.min_height
    tilt_error = (rep[:, 3] - self.tilt_limit) / (1 + self.tilt_limit)
    return torch.sigmoid(
      torch.maximum(height_error, tilt_error) / self.cfg.termination_softness
    )

  def contact_strength(self, aux, rep, bodies=None):
    if self.collision_geometry is None:
      height = self.features.feet(aux, rep, self.sole_offsets, bodies)[0][..., 2]
    else:
      if bodies is None:
        bodies = self.features.world_bodies(aux, rep)
      height = self.features.sole_clearance(bodies, self.collision_geometry)
    return torch.sigmoid((self.cfg.sole_height_margin - height) / 0.005)

  def task(
    self,
    aux,
    rep,
    command,
    action,
    previous,
    measured_torque=None,
    *,
    recovering=None,
    contact=None,
  ):
    cfg = self.cfg
    bodies = self.features.world_bodies(aux, rep)
    twist = self.features.heading_twist(aux, rep, bodies)
    lin_error = (twist[..., :2] - command[..., :2]).square().sum(-1) + twist[
      ..., 2
    ].square()
    ang_error = (twist[..., 5] - command[..., 2]).square() + twist[
      ..., 3:5
    ].square().sum(-1)
    lin = (-lin_error / cfg.lin_sigma**2).exp()
    yaw = (-ang_error / cfg.yaw_sigma**2).exp()
    height = (-(rep[..., 0] - self.nominal_height).square() / cfg.height_sigma**2).exp()
    torso = self.features.torso_frame(aux, rep, bodies)[0]
    up = torch.zeros_like(torso[..., :3])
    up[..., 2] = 1.0
    upright = quat_apply(torso, up)[..., 2].clamp(0.0, 1.0).square()
    if recovering is not None:
      lin = lin.masked_fill(recovering, 0.0)
      yaw = yaw.masked_fill(recovering, 0.0)
      height = torch.where(recovering, cfg.recovery_height_scale * height, height)
    rate = (action - previous).square().mean(-1)
    q = rep[..., 10 : 10 + len(self.limits)]
    limits = (q - self.limits[:, 1]).relu() + (self.limits[:, 0] - q).relu()
    reward = (
      cfg.tracking_lin_vel * lin
      + cfg.tracking_ang_vel * yaw
      + cfg.height * height
      + cfg.alive
      + cfg.stability * upright
      - cfg.action_rate * rate
      - cfg.joint_limit * limits.square().sum(-1)
    )
    if cfg.feet_slip:
      _, v = self.features.feet(aux, rep, self.sole_offsets, bodies)
      support = self.contact_strength(aux, rep, bodies) if contact is None else contact
      moving = (command[..., :2].norm(dim=-1) + command[..., 2].abs()) > 0.1
      slip = (support * v[..., :2].square().sum(-1)).sum(-1)
      reward = reward - cfg.feet_slip * slip * moving
    if cfg.torque:
      reward = reward - cfg.torque * measured_torque.square().sum(-1)
    return reward


class Imagination:
  def __init__(
    self,
    dynamics: Dynamics,
    representation,
    features: AmpFeatures,
    discriminator: Discriminator | None,
    task: LocomotionReward,
    noise: float,
  ):
    self.dynamics = dynamics
    self.rep = representation
    self.features = features
    self.discriminator = discriminator
    self.task = task
    self.noise = noise

  def rollout(self, actor, start, horizon, amp_weight):
    """Unroll the same Dynamics used by the original GenCoord learner."""
    rep = self.rep.represent(start["state"])
    aux = self.rep.extract_aux_state(start["state"])
    command, context = start["command"], start["sim_ctx"]
    previous, history = start["prev_action"], start["history"]
    delay = context[:, -1:].bool()
    cohort, elapsed = start.get("recovery_mask"), start.get("recovery_elapsed")
    budget = self.task.recovery_budget
    initial_rep = rep
    frames = []
    for _ in range(horizon):
      critic = value_input(
        rep, command, context, previous, self.task.recovery_value(cohort, elapsed)
      )
      action = actor(history, command)
      applied = torch.where(delay, previous, action)
      aux, rep = self.dynamics(rep, applied, aux, context)
      done = self.task.failure(rep)
      fields = {"critic": critic, "rep": rep, "aux": aux, "action": action}
      if budget:
        elapsed, grace = advance_recovery(
          self.task.fallen(rep), cohort, elapsed, budget
        )
        done = done.masked_fill(grace, 0.0).masked_fill(elapsed == budget, 1.0)
        fields["recovering"] = elapsed > 0
      fields["done"] = done
      frames.append(TensorDict(fields, batch_size=rep.shape[:1]))
      sensor = self.rep.compute_actor_sensor(
        rep,
        context,
        aux_state=aux,
        joint_state=self.rep.joint_state(rep),
        last_action=action,
      )
      if self.noise:
        sensor = sensor + (self.rep.add_proprio_noise(sensor) - sensor) * self.noise
      # Simulated joint encoders carry a startup offset, isolated from physical state.
      # The runner provides its unnormalized values separately from Dynamics context.
      bias = start["encoder_bias"]
      sensor = torch.cat(
        (
          sensor[:, :6],
          sensor[:, 6 : 6 + bias.shape[-1]] + bias,
          sensor[:, 6 + bias.shape[-1] :],
        ),
        -1,
      )
      history = history_step(history, sensor)
      previous = action
    last = value_input(
      rep, command, context, previous, self.task.recovery_value(cohort, elapsed)
    )
    # Rewards do not feed back into the dynamics unroll. Evaluate all steps together.
    rollout = torch.stack(frames)
    done = rollout["done"]
    recovering = rollout.get("recovering")
    command = command.expand(horizon, -1, -1)
    style = torch.zeros_like(done)
    if self.discriminator is not None:
      features = self.features(
        torch.cat((initial_rep.unsqueeze(0), rollout["rep"]), dim=0)
      )
      style_command = (
        command
        if recovering is None
        else command.masked_fill(recovering[..., None], 0.0)
      )
      pairs = self.features.pair(features[:-1], features[1:], style_command, recovering)
      style = style_reward(self.discriminator(pairs))
    actions = rollout["action"]
    previous_actions = torch.cat((start["prev_action"].unsqueeze(0), actions[:-1]))
    reward = self.task.task(
      rollout["aux"],
      rollout["rep"],
      command,
      actions,
      previous_actions,
      recovering=recovering,
    )
    # Immediate fall transitions keep tracking/style scores but earn no alive bonus.
    reward = self.rep.dt * (
      reward
      - (self.task.cfg.alive + self.task.cfg.fall_penalty) * done
      + amp_weight * style
    )
    return TensorDict(
      {"critic": rollout["critic"], "reward": reward, "done": done, "style": style},
      batch_size=rollout.batch_size,
    ), last


def survival_weights(dones):
  alive_after = (1 - dones).cumprod(dim=0)
  alive_before = torch.cat((torch.ones_like(alive_after[:1]), alive_after[:-1]), dim=0)
  return alive_before, alive_after[-1]


class BpttAgent:
  def __init__(self, cfg, actor, critic, imagination: Imagination):
    self.cfg, self.actor, self.critic = cfg, actor, critic
    self.imagination = imagination
    self.reference_actor: VelocityActor | None = None
    self.actor_optimizer = torch.optim.Adam(
      actor.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95)
    )
    self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.learning_rate)
    self._graph_horizon = cfg.imagination_horizon
    self._rollout_keys = (
      "state",
      "command",
      "sim_ctx",
      "prev_action",
      "history",
      "encoder_bias",
    )
    if cfg.recovery_budget:
      self._rollout_keys += ("recovery_mask", "recovery_elapsed")
    self._rollout_graph = None
    if cfg.cuda_graphs and not cfg.compile_fk:
      models = (imagination.dynamics,)
      if imagination.discriminator is not None:
        models += (imagination.discriminator,)
      self._rollout_graph = RolloutGraph(self._rollout_at_full_horizon, actor, *models)

  def _rollout_at_full_horizon(self, weight, *inputs):
    start = TensorDict(
      dict(zip(self._rollout_keys, inputs, strict=True)), batch_size=inputs[0].shape[:1]
    )
    frames, last = self.imagination.rollout(
      self.actor, start, self._graph_horizon, weight
    )
    return frames["critic"], frames["reward"], frames["done"], frames["style"], last

  def _rollout(self, start, horizon, amp_weight):
    if (
      self._rollout_graph is None
      or horizon != self._graph_horizon
      or not start["state"].is_cuda
    ):
      return self.imagination.rollout(self.actor, start, horizon, amp_weight)
    weight = start["state"].new_full((), amp_weight)
    critic, reward, done, style, last = self._rollout_graph(
      weight, *(start[key] for key in self._rollout_keys)
    )
    return TensorDict(
      {"critic": critic, "reward": reward, "done": done, "style": style},
      batch_size=(horizon, len(start)),
    ), last

  def actor_step(self, start, horizon, amp_weight):
    wm = self.imagination.dynamics
    wm.zero_grad(set_to_none=True)
    wm.eval().requires_grad_(False)
    discriminator = self.imagination.discriminator
    if discriminator is not None:
      discriminator.zero_grad(set_to_none=True)
      discriminator.eval().requires_grad_(False)
    self.critic.eval().requires_grad_(False)
    anchor_loss = None
    try:
      frames, last = self._rollout(start, horizon, amp_weight)
      before, alive = survival_weights(frames["done"])
      discount = self.cfg.gamma ** torch.arange(horizon, device=last.device)
      bootstrap = (
        self.critic(last).squeeze(-1).clamp(max=self._value_ceiling(amp_weight))
      )
      returns = (discount[:, None] * before * frames["reward"]).sum(0)
      returns = returns + self.cfg.gamma**horizon * alive * bootstrap
      objective = -returns.mean()
      if self.reference_actor is not None:
        with torch.no_grad():
          reference = self.reference_actor(start["history"], start["command"])
        current = self.actor(start["history"], start["command"])
        anchor_loss = (current - reference).square().mean()
        objective = objective + self.cfg.actor_anchor_weight * anchor_loss
      norm = _optimize_step(
        [self.actor_optimizer],
        objective,
        list(self.actor.parameters()),
        max_norm=1.0,
        clip_value=0.1,
        check_finite=True,
      )
    finally:
      self.critic.train().requires_grad_(True)
    stats = {
      "actor_gradient_norm": norm,
      "imagined_amp_reward": (frames["style"] * before).sum().detach()
      / before.sum().detach().clamp_min(1),
      "imagined_return": returns.mean().detach(),
      "imagined_terminal_probability": frames["done"].mean().detach(),
    }
    if anchor_loss is not None:
      stats["actor_anchor_mse"] = anchor_loss.detach()
    frames, last = frames.detach(), last.detach()
    if (
      self._rollout_graph is not None
      and last.is_cuda
      and horizon == self._graph_horizon
    ):
      # The next replay overwrites the graph's outputs.
      frames, last = frames.clone(), last.clone()
    return frames, last, stats

  def _value_ceiling(self, amp_weight):
    reward = self.cfg.reward
    height_scale = (
      max(1.0, reward.recovery_height_scale) if self.cfg.recovery_budget else 1.0
    )
    max_reward = (
      reward.tracking_lin_vel
      + reward.tracking_ang_vel
      + reward.height * height_scale
      + reward.alive
      + reward.stability
      + amp_weight
    )
    return self.imagination.rep.dt * max_reward / (1 - self.cfg.gamma)

  def update(self, start, horizon, amp_weight):
    frames, last, stats = self.actor_step(start, horizon, amp_weight)
    with torch.no_grad():
      values = self.critic(frames["critic"])
      final_value = self.critic(last)
      targets = (
        gae_returns(
          values,
          final_value,
          frames["reward"].unsqueeze(-1),
          frames["done"].unsqueeze(-1),
          self.cfg.gamma,
          self.cfg.lam,
        )
        .clamp(max=self._value_ceiling(amp_weight))
        .reshape(-1)
      )
      survival, _ = survival_weights(frames["done"])
      weights = survival.reshape(-1)
    inputs = frames["critic"].flatten(0, 1)
    losses = []
    for _ in range(5):
      for idx in torch.randperm(len(inputs), device=last.device).tensor_split(
        min(4, len(inputs))
      ):
        squared = (self.critic(inputs[idx]).squeeze(-1) - targets[idx]).square()
        loss = (squared * weights[idx]).sum() / weights[idx].sum().clamp_min(1.0)
        _optimize_step(
          [self.critic_optimizer],
          loss,
          list(self.critic.parameters()),
          max_norm=1.0,
          check_finite=True,
        )
        losses.append(loss.detach())
    return {**stats, "critic_loss": torch.stack(losses).mean()}


def ppo_advantages(reward, value, successor, done, terminal, gamma, lam):
  """Time limits bootstrap the real terminal observation; both kinds stop GAE."""
  deltas = reward + gamma * (~terminal) * successor - value
  advantages = torch.empty_like(value)
  tail = 0.0
  for t in reversed(range(len(value))):
    tail = deltas[t] + gamma * lam * (~done[t]) * tail
    advantages[t] = tail
  return advantages


class PpoAgent:
  def __init__(self, cfg, actor, critic):
    self.cfg, self.actor, self.critic = cfg, actor, critic
    self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.learning_rate)
    self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.learning_rate)

  def update(self, frames, amp_weight):
    cfg = self.cfg
    frames = torch.stack(frames)
    with torch.no_grad():
      reward = frames["task_reward"] + amp_weight * frames["style"]
      advantage = ppo_advantages(
        reward,
        frames["value"],
        frames["next_value"],
        frames["done"],
        frames["terminal"],
        cfg.gamma,
        cfg.lam,
      )
      targets = (advantage + frames["value"]).flatten()
      advantage = advantage.flatten()
      advantage = (advantage - advantage.mean()) / advantage.std(
        unbiased=False
      ).clamp_min(1e-5)
    data = frames.flatten(0, 1)
    actor_norms, critic_losses = [], []
    for _ in range(cfg.ppo_epochs):
      for idx in torch.randperm(len(data), device=data.device).split(cfg.ppo_minibatch):
        batch = data[idx]
        dist = self.actor.distribution(batch["history"], batch["command"])
        logp = dist.log_prob(batch["latent"]).sum(-1)
        ratio = (logp - batch["logp"]).exp()
        clipped = ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
        loss = -torch.minimum(ratio * advantage[idx], clipped * advantage[idx]).mean()
        loss = loss - cfg.ppo_entropy * dist.entropy().sum(-1).mean()
        actor_norms.append(
          _optimize_step(
            [self.actor_optimizer],
            loss,
            list(self.actor.parameters()),
            max_norm=1.0,
            check_finite=True,
          )
        )
        value_loss = (
          (self.critic(batch["critic"]).squeeze(-1) - targets[idx]).square().mean()
        )
        _optimize_step(
          [self.critic_optimizer],
          value_loss,
          list(self.critic.parameters()),
          max_norm=1.0,
          check_finite=True,
        )
        critic_losses.append(value_loss.detach())
    return {
      "actor_gradient_norm": torch.stack(actor_norms).mean(),
      "critic_loss": torch.stack(critic_losses).mean(),
    }
