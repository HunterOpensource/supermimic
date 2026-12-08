"""Alternating simulator, supervised model, discriminator and policy updates."""

import json
import math
import random
import time
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from supermimic.amp.config import AmpConfig
from supermimic.amp.dataset import (
  ExpertBuffer,
  default_expert_sources,
  read_legacy_clip,
)
from supermimic.amp.discriminator import AmpReplay, Discriminator, style_reward
from supermimic.amp.policy import (
  BpttAgent,
  Imagination,
  LocomotionReward,
  PpoAgent,
  VelocityActor,
  history_step,
  value_input,
)
from supermimic.amp.rollout_graph import AmpWorldModelLearner
from supermimic.amp.simulation import LocomotionSim
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer


def seed_everything(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


def prepare_expert(cfg, sim):
  if not cfg.expert_sources:
    cfg.expert_sources = default_expert_sources(cfg.robot)
  return ExpertBuffer.build(
    cfg.expert_sources,
    cfg.expert_include,
    sim.features,
    sim.rep,
    sim.joint_limits,
    cfg.expert_max_frames,
    cfg.expert_joint_limit_margin,
    robot=cfg.robot,
    legacy_loader=partial(read_legacy_clip, sim=sim),
  )


def make_actor(cfg, sim):
  return VelocityActor(
    sim.rep.proprio_obs_dim(sim.num_actions), sim.num_actions, cfg
  ).to(sim.device)


class Trainer:
  def __init__(self, cfg: AmpConfig, sim: LocomotionSim, expert: ExpertBuffer | None):
    self.cfg, self.sim, self.expert = cfg, sim, expert
    self.device = sim.device
    self.iteration = self.env_steps = 0
    self.phase_start_iteration = 0
    self.wall_seconds = self.gpu_seconds = 0.0
    if cfg.rsi:
      if expert is None or expert.rsi_states is None:
        raise ValueError("RSI requires valid locomotion expert states")
      if cfg.recovery_budget and expert.rsi_recovery_states is None:
        raise ValueError("Recovery training requires a valid fall/get-up clip")
      sim.enable_rsi(
        expert.rsi_states,
        expert.rsi_recovery_states,
        cfg.rsi_recovery_fraction,
        cfg.rsi_delay_steps,
      )
    self.actor = make_actor(cfg, sim)
    if cfg.freeze_actor_normalizer:
      self.actor.normalizer.until = 0
    critic_dim = sim.rep.rep_state_dim + 3 + sim.context.shape[-1] + sim.num_actions
    if cfg.recovery_budget:
      critic_dim += 2
    self.critic = build_mlp(critic_dim, cfg.critic_hidden_dims, 1).to(self.device)
    self.task = LocomotionReward(
      cfg,
      sim.rep.dt,
      sim.min_height,
      sim.soft_limits,
      sim.features,
      sim.sole_offsets,
      sim.collision_geometry,
    )
    self.discriminator = self.discriminator_optimizer = self.amp_replay = None
    # Fixed cohorts keep exploration noise out of the entire recent history
    # of the policy trajectories shown to the discriminator.
    self.deterministic_envs = 0
    self.deterministic_env_ids = None
    if cfg.uses_bptt:
      self.deterministic_envs = math.ceil(
        cfg.num_envs * cfg.discriminator.deterministic_env_fraction
      )
      self.deterministic_env_ids = torch.arange(
        self.deterministic_envs, device=self.device
      )
    if cfg.uses_amp:
      if expert is None or not len(expert.locomotion_indices):
        raise ValueError("AMP locomotion requires valid locomotion expert transitions")
      width = sim.features.transition_dim
      with torch.random.fork_rng(devices=[]):
        self.discriminator = Discriminator(width, cfg.discriminator).to(self.device)
      self.discriminator_optimizer = torch.optim.Adam(
        self.discriminator.parameters(), lr=cfg.discriminator.learning_rate
      )
      policy_envs = self.deterministic_envs or cfg.num_envs
      self.amp_replay = AmpReplay(policy_envs * cfg.buffer_size, width, self.device)
    self.replay = self.world_model = None
    if cfg.uses_bptt:
      schema = {
        "state": FieldSpec(sim.rep.full_state_dim),
        "actor_obs": FieldSpec(sim.rep.proprio_obs_dim(sim.num_actions)),
        "prev_action": FieldSpec(sim.num_actions),
        "action": FieldSpec(sim.num_actions),
        "sim_ctx": FieldSpec(sim.context.shape[-1]),
        "encoder_bias": FieldSpec(sim.rep.num_joints),
        "command": FieldSpec(3),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
        "external_push": FieldSpec(dtype=torch.bool),
      }
      if cfg.recovery_budget:
        schema["recovery_mask"] = FieldSpec(dtype=torch.bool)
        schema["recovery_elapsed"] = FieldSpec(dtype=torch.long)
      self.replay = ReplayBuffer(schema, cfg.buffer_size, cfg.num_envs, self.device)
      dynamics = sim.dynamics()
      self.world_model = AmpWorldModelLearner(
        dynamics, sim.rep, cfg.wm, device=self.device, cuda_graphs=cfg.cuda_graphs
      )
      imagination = Imagination(
        dynamics, sim.rep, sim.features, self.discriminator, self.task, sim.noise
      )
      self.agent = BpttAgent(cfg, self.actor, self.critic, imagination)
    else:
      self.agent = PpoAgent(cfg, self.actor, self.critic)
    self.history = sim.sensor()[:, None].repeat(1, cfg.history_length, 1)
    self.episode_length = torch.zeros(cfg.num_envs, device=self.device)
    self.finished_episodes = self.completed_steps = self.falls = 0.0

  @torch.no_grad()
  def collect(self):
    sim, cfg = self.sim, self.cfg
    steps = cfg.steps_per_update
    frames, transitions, errors, pushes = [], [], [], []
    amp_states, amp_successors, commands, recovery_steps = [], [], [], []
    for _ in range(steps):
      state = sim.observations["full_state"].clone()
      command, previous = sim.command.clone(), sim.last_action
      history = self.history
      cohort, elapsed, recovering = None, None, None
      if cfg.recovery_budget:
        cohort, elapsed = sim.recovery_mask, sim.recovery_elapsed.clone()
      if cfg.uses_bptt:
        action = self.actor(history, command)
        exploratory = action[self.deterministic_envs :]
        exploratory.add_(torch.randn_like(exploratory) * cfg.exploration_std)
        exploratory.clamp_(-cfg.action_bound, cfg.action_bound)
      else:
        dist = self.actor.distribution(history, command)
        latent = dist.sample()
        logp = dist.log_prob(latent).sum(-1)
        action = self.actor.action(latent)
      applied, terminal, timeout = sim.step(action)
      pushes.append(sim.env.amp_push.sum())
      done = terminal | timeout
      next_state = sim.observations["full_state"]
      if not torch.isfinite(next_state).all():
        raise FloatingPointError("Simulator returned a non-finite physical state")
      errors.append((sim.task_twist()[:, [0, 1, 5]] - command).square())
      if cfg.recovery_budget:
        recovering = sim.recovery_elapsed > 0
      if self.discriminator is not None:
        amp_states.append(state)
        # The successor must be the physical state before any episode reset.
        amp_successors.append(next_state.clone())
        commands.append(command)
        if recovering is not None:
          recovery_steps.append(recovering)
      if self.replay is not None:
        fields = {
          "state": state,
          "actor_obs": history[:, -1],
          "prev_action": previous,
          "action": applied,
          "sim_ctx": sim.context,
          "encoder_bias": sim.robot.data.encoder_bias,
          "command": command,
          "terminated": terminal,
          "truncated": timeout,
          "external_push": sim.env.amp_push,
        }
        if cfg.recovery_budget:
          fields.update(recovery_mask=cohort, recovery_elapsed=elapsed)
      else:
        rep = sim.rep.represent(state)
        successor = sim.rep.represent(next_state)
        value_obs = value_input(
          rep, command, sim.context, previous, self.task.recovery_value(cohort, elapsed)
        )
        reward = (
          self.task.task(
            sim.rep.extract_aux_state(next_state),
            successor,
            command,
            action,
            previous,
            measured_torque=sim.robot.data.qfrc_actuator,
            recovering=recovering,
            contact=sim.contact,
          )
          - (cfg.reward.alive + cfg.reward.fall_penalty) * terminal
        )
        # For a timeout use the physical terminal observation with the held command.
        next_command = torch.where(done[:, None], command, sim.command)
        next_recovery = (
          self.task.recovery_value(cohort, sim.recovery_elapsed)
          if cfg.recovery_budget
          else None
        )
        next_value = self.critic(
          value_input(successor, next_command, sim.context, action, next_recovery)
        )
        fields = {
          "history": history,
          "command": command,
          "latent": latent,
          "logp": logp,
          "critic": value_obs,
          "value": self.critic(value_obs).squeeze(-1),
          "next_value": next_value.squeeze(-1),
          "task_reward": reward * sim.rep.dt,
          "done": done,
          "terminal": terminal,
          "style": torch.zeros_like(reward),
        }
      frame = TensorDict(fields, batch_size=(cfg.num_envs,))
      frames.append(frame)
      if self.replay is not None:
        self.replay.insert(frame)
      self.episode_length += 1
      self.finished_episodes = self.finished_episodes + done.sum()
      self.completed_steps = self.completed_steps + (self.episode_length * done).sum()
      self.falls = self.falls + terminal.sum()
      self.episode_length.masked_fill_(done, 0)
      # Preserve the exact noisy frame for every continuing environment.
      post = sim.sensor()
      if sim.reset_done(done):
        post = torch.where(done[:, None], sim.sensor(), post)
      self.history = torch.where(
        done[:, None, None], post[:, None], history_step(history, post)
      )
    if self.discriminator is not None:
      states = torch.stack((torch.stack(amp_states), torch.stack(amp_successors)))
      current, successor = sim.features(sim.rep.represent(states)).unbind(0)
      command = torch.stack(commands)
      recovering = torch.stack(recovery_steps) if recovery_steps else None
      if recovering is not None:
        command = command.masked_fill(recovering[..., None], 0.0)
      pairs = sim.features.pair(current, successor, command, recovering)
      count = self.deterministic_envs or cfg.num_envs
      self.amp_replay.insert(
        pairs[:, :count].flatten(0, 1),
        recovering[:, :count].flatten() if recovering is not None else None,
      )
      transitions = list(pairs.unbind(0))
    self.env_steps += steps * cfg.num_envs
    errors = torch.stack(errors)
    count = torch.as_tensor(self.finished_episodes, device=self.device).clamp_min(1)
    stats = {
      "velocity_tracking_error": errors[..., :2].sum(-1).mean().sqrt(),
      "yaw_tracking_rmse": errors[..., 2].mean().sqrt(),
      "episode_length": self.completed_steps / count,
      "fall_rate": self.falls / count,
      "finished_episodes": self.finished_episodes,
      "push_transitions": torch.stack(pushes).sum(),
    }
    return frames, transitions, stats

  def _update_world_model(self, frames):
    if self.replay.num_transitions < self.cfg.wm.horizon:
      return False, {}
    try:
      data = [
        self.replay.sample(
          self.cfg.wm.horizon, self.cfg.wm.batch_size, extra_boundary="external_push"
        )
        for _ in range(self.cfg.wm.num_batches)
      ]
    except RuntimeError as exc:
      if not str(exc).startswith("no valid sequences"):
        raise
      return False, {"wm_no_valid_window": 1.0}
    self.world_model.update_normalization(
      torch.stack([frame["state"] for frame in frames]),
      torch.stack([frame["action"] for frame in frames]),
    )
    stats = self.world_model.update(data)
    return True, stats

  @torch.no_grad()
  def model_diagnostics(self):
    wm, sim = self.world_model, self.sim
    td = self.replay.sample(
      self.cfg.wm.horizon,
      min(self.cfg.wm.batch_size, 512),
      extra_boundary="external_push",
    )
    targets = sim.rep.represent(td["state"])
    aux = sim.rep.extract_aux_state(td["state"][:, 0])
    wm.dynamics.eval()
    pred, pred_aux = wm._rollout(targets[:, 0], td["action"], aux, td["sim_ctx"][:, 0])
    # Report interpretable joint-position RMSE, with root errors in Loss/root_*.
    q = slice(10, 10 + sim.rep.num_joints)
    stats = {
      "world_model_prediction_error": (pred[:, 0, q] - targets[:, 1, q])
      .square()
      .mean()
      .sqrt(),
      "multi_step_prediction_error": (pred[:, -1, q] - targets[:, -1, q])
      .square()
      .mean()
      .sqrt(),
      "world_model_root_height_error": (pred_aux[:, -1, 2] - td["state"][:, -1, 2])
      .abs()
      .mean(),
    }
    if self.discriminator is not None:
      current = sim.features(targets[:, 0])
      command = td["command"][:, 0]
      recovering = None
      if self.cfg.recovery_budget:
        recovering = td["recovery_elapsed"][:, 1] > 0
        command = command.masked_fill(recovering[:, None], 0.0)
      real = sim.features.pair(
        current, sim.features(targets[:, 1]), command, recovering
      )
      imagined = sim.features.pair(
        current, sim.features(pred[:, 0]), command, recovering
      )
      stats["paired_one_step_amp_gap"] = (
        style_reward(self.discriminator(imagined))
        - style_reward(self.discriminator(real))
      ).mean()
    return stats

  def train_iteration(self):
    cfg = self.cfg
    self.actor.train()
    frames, transitions, stats = self.collect()
    wm_ready = True
    if cfg.uses_bptt:
      wm_ready, wm_stats = self._update_world_model(frames)
      stats.update(wm_stats)
      if cfg.replay_ratio is not None and not wm_ready:
        # Short collects and fresh replay after resume can delay the first valid batch.
        self.phase_start_iteration += 1
    warmup = cfg.wm_warmup if cfg.uses_bptt else 0
    phase_iteration = self.iteration - self.phase_start_iteration
    amp_active = cfg.uses_amp and phase_iteration >= warmup and wm_ready
    if amp_active:
      d_stats = []
      for _ in range(cfg.discriminator.updates):
        size = cfg.discriminator.batch_size
        policy, recovering = self.amp_replay.sample(size, with_recovery=True)
        command = policy[:, -3:] if self.sim.features.conditioned else None
        expert = self.expert.sample(size, recovering, command)
        d_stats.append(
          self.discriminator.update(
            expert,
            policy,
            self.discriminator_optimizer,
          )
        )
      stats.update(
        {
          name: torch.stack([batch[name] for batch in d_stats]).mean()
          for name in d_stats[0]
        }
      )
      with torch.no_grad():
        scores = style_reward(self.discriminator(torch.cat(transitions))).view(
          len(frames), cfg.num_envs
        )
        policy_envs = self.deterministic_envs or cfg.num_envs
        stats["real_amp_reward"] = scores[:, :policy_envs].mean()
        if policy_envs < cfg.num_envs:
          stats["exploratory_amp_reward"] = scores[:, policy_envs:].mean()
        if not cfg.uses_bptt:
          for frame, score in zip(frames, scores, strict=True):
            frame.set("style", score * self.sim.rep.dt)
    next_iteration = self.iteration + 1
    log_model = (
      next_iteration == cfg.iterations
      or next_iteration % cfg.log_interval == 0
      or (cfg.eval_interval > 0 and next_iteration % cfg.eval_interval == 0)
    )
    if cfg.uses_bptt and wm_ready and log_model:
      stats.update(self.model_diagnostics())
    joint_start = warmup + (cfg.amp_warmup if cfg.uses_amp or cfg.uses_bptt else 0)
    ramp = min(
      1.0,
      (max(0, phase_iteration - joint_start) + 1) / max(1, cfg.curriculum_iterations),
    )
    first_horizon = min(cfg.bptt_horizon_start, cfg.imagination_horizon)
    horizon = round(first_horizon + ramp * (cfg.imagination_horizon - first_horizon))
    weight = cfg.reward.amp_style * ramp if cfg.uses_amp else 0.0
    if cfg.uses_bptt:
      with torch.no_grad():
        self.actor.normalizer.update(
          torch.cat([frame["actor_obs"] for frame in frames])
        )
      if wm_ready and phase_iteration >= joint_start:
        history, _ = self.replay.sample_causal(
          cfg.history_length, cfg.bptt_batch_size, env_ids=self.deterministic_env_ids
        )
        start = history[:, -1].set("history", history["actor_obs"])
        stats.update(self.agent.update(start, horizon, weight))
        if cfg.uses_amp:
          stats["amp_reward_gap"] = (
            stats["imagined_amp_reward"] - stats["real_amp_reward"]
          )
    else:
      # PPO still learns the task during discriminator warm-up. Keep the rollout's
      # normalization fixed until its importance-ratio updates have finished.
      stats.update(
        self.agent.update(frames, weight if phase_iteration >= joint_start else 0.0)
      )
      with torch.no_grad():
        self.actor.normalizer.update(
          torch.cat([frame["history"][:, -1] for frame in frames])
        )
    stats["amp_weight"] = weight if phase_iteration >= joint_start else 0.0
    stats["imagination_horizon"] = horizon if cfg.uses_bptt else 0
    stats["rollout_steps"] = len(frames)
    self.iteration += 1
    return stats

  def save(self, path: Path):
    cfg, sim = self.cfg, self.sim
    checkpoint = {
      "version": 2,
      "config": asdict(cfg),
      "iteration": self.iteration,
      "phase_start_iteration": self.phase_start_iteration,
      "env_steps": self.env_steps,
      "wall_seconds": self.wall_seconds,
      "gpu_seconds": self.gpu_seconds,
      "joint_names": list(sim.robot.joint_names),
      "action_names": list(sim.env.action_manager.get_term("joint_pos").target_names),
      "dt": sim.rep.dt,
      "actor": self.actor.state_dict(),
      "critic": self.critic.state_dict(),
      "actor_optimizer": self.agent.actor_optimizer.state_dict(),
      "critic_optimizer": self.agent.critic_optimizer.state_dict(),
      "torch_rng": torch.get_rng_state(),
      "cuda_rng": torch.cuda.get_rng_state(self.device)
      if self.device.startswith("cuda")
      else None,
    }
    if self.world_model is not None:
      checkpoint["dynamics"] = self.world_model.dynamics.state_dict()
      checkpoint["wm_optimizers"] = [
        opt.state_dict() for opt in self.world_model.optimizers
      ]
    if self.discriminator is not None:
      checkpoint["discriminator"] = self.discriminator.state_dict()
      checkpoint["discriminator_optimizer"] = self.discriminator_optimizer.state_dict()
    if isinstance(self.agent, BpttAgent) and self.agent.reference_actor is not None:
      checkpoint["actor_anchor"] = self.agent.reference_actor.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)

  def load(self, path: Path, *, reset_amp: bool = False):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["version"] not in (1, 2):
      raise ValueError(f"Unsupported checkpoint version {ckpt['version']}")
    for key in (
      "method",
      "robot",
      "history_length",
      "action_bound",
      "lin_x",
      "lin_y",
      "yaw",
    ):
      if ckpt["config"][key] != getattr(self.cfg, key):
        raise ValueError(f"Checkpoint {key} must match the requested run")
    if ckpt["joint_names"] != list(self.sim.robot.joint_names):
      raise ValueError("Checkpoint joint order differs from the simulation")
    if reset_amp and self.discriminator is None:
      raise ValueError("Resetting AMP requires an AMP training method")
    saved_cfg = ckpt["config"]
    recovery_keys = ("rsi", "rsi_recovery_fraction", "rsi_delay_steps")
    restart = (
      reset_amp
      or ckpt["version"] == 1
      or any(saved_cfg.get(key) != getattr(self.cfg, key) for key in recovery_keys)
      or (
        self.discriminator is not None
        and saved_cfg["discriminator"].get("velocity_conditioned")
        != self.cfg.discriminator.velocity_conditioned
      )
    )
    if restart and not reset_amp:
      print(
        "[AMP] Restored actor and dynamics. Restarting value and AMP warm-up.",
        flush=True,
      )
    self.actor.load_state_dict(ckpt["actor"])
    if isinstance(self.agent, BpttAgent) and self.cfg.actor_anchor_weight:
      anchor = ckpt["actor"] if restart else ckpt.get("actor_anchor", ckpt["actor"])
      reference = deepcopy(self.actor)
      reference.load_state_dict(anchor)
      self.agent.reference_actor = reference.eval().requires_grad_(False)
    if restart:
      # Bootstrap starts at zero while the new critic fits rewards from the reset D.
      torch.nn.init.zeros_(self.critic[-1].weight)
      torch.nn.init.zeros_(self.critic[-1].bias)
    else:
      self.critic.load_state_dict(ckpt["critic"])
      self.agent.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
      self.agent.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
    if self.world_model is not None:
      self.world_model.dynamics.load_state_dict(ckpt["dynamics"])
      for optimizer, state in zip(
        self.world_model.optimizers, ckpt["wm_optimizers"], strict=True
      ):
        optimizer.load_state_dict(state)
    if self.discriminator is not None and not restart:
      self.discriminator.load_state_dict(ckpt["discriminator"])
      self.discriminator_optimizer.load_state_dict(ckpt["discriminator_optimizer"])
    self.iteration, self.env_steps = ckpt["iteration"], ckpt["env_steps"]
    self.phase_start_iteration = (
      self.iteration if restart else ckpt.get("phase_start_iteration", 0)
    )
    self.wall_seconds = ckpt["wall_seconds"]
    self.gpu_seconds = ckpt.get("gpu_seconds", 0.0)
    torch.set_rng_state(ckpt["torch_rng"])
    if ckpt["cuda_rng"] is not None and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(ckpt["cuda_rng"], self.device)

  def run(
    self,
    log_dir: Path,
    wandb_project: str | None,
    evaluation=None,
    *,
    duration_seconds: float | None = None,
    tensorboard: bool = False,
  ):
    if duration_seconds is None and self.iteration >= self.cfg.iterations:
      raise ValueError("iterations must exceed the checkpoint iteration")
    if self.cfg.actor_anchor_weight and isinstance(self.agent, BpttAgent):
      if self.agent.reference_actor is None:
        raise ValueError("The actor anchor needs a source checkpoint (--resume)")
    if duration_seconds is not None and (
      not np.isfinite(duration_seconds) or duration_seconds <= self.wall_seconds
    ):
      raise ValueError("Training duration must exceed elapsed checkpoint time")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))
    if self.expert is not None:
      (log_dir / "expert.json").write_text(json.dumps(self.expert.report, indent=2))
    run = writer = None
    try:
      if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(log_dir / "tensorboard"))
      if wandb_project:
        import wandb

        run = wandb.init(
          project=wandb_project, config=asdict(self.cfg), dir=str(log_dir)
        )
      since = time.monotonic()
      resumed_seconds = self.wall_seconds
      resumed_gpu_seconds = self.gpu_seconds
      deadline = (
        since + duration_seconds - resumed_seconds
        if duration_seconds is not None
        else None
      )
      if deadline is not None:
        print(f"[AMP] Wall-clock budget: {duration_seconds / 3600:g} hours", flush=True)
      with (log_dir / "metrics.jsonl").open("a") as log:
        while True:
          stats = self.train_iteration()
          last = (
            self.iteration >= self.cfg.iterations
            if deadline is None
            else time.monotonic() >= deadline
          )
          evaluate_now = evaluation is not None and (
            last or self.iteration % self.cfg.eval_interval == 0
          )
          if evaluate_now:
            stats.update(
              {
                f"eval/{key}": value
                for key, value in evaluation(self.actor).items()
                if isinstance(value, (float, int))
              }
            )
          now = time.monotonic()
          last = last or (deadline is not None and now >= deadline)
          elapsed = now - since
          self.wall_seconds = resumed_seconds + elapsed
          if self.device.startswith("cuda"):
            self.gpu_seconds = resumed_gpu_seconds + elapsed
          if self.iteration % self.cfg.log_interval == 0 or last or evaluate_now:
            scalars = {key: float(value) for key, value in stats.items()}
            if not all(np.isfinite(value) for value in scalars.values()):
              raise FloatingPointError(f"Non-finite training metrics: {scalars}")
            scalars.update(
              iteration=self.iteration,
              env_steps=self.env_steps,
              wall_seconds=self.wall_seconds,
            )
            if self.device.startswith("cuda"):
              scalars["gpu_hours"] = self.gpu_seconds / 3600.0
              scalars["cuda_allocated_mib"] = (
                torch.cuda.memory_allocated(self.device) / 2**20
              )
              scalars["cuda_peak_mib"] = (
                torch.cuda.max_memory_allocated(self.device) / 2**20
              )
            line = json.dumps(scalars, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if run is not None:
              run.log(scalars, step=self.iteration)
            if writer is not None:
              for key, value in scalars.items():
                if key != "iteration":
                  writer.add_scalar(key, value, self.iteration)
          if self.iteration % self.cfg.save_interval == 0 or last:
            self.save(log_dir / "checkpoint.pt")
            if writer is not None:
              writer.flush()
          if last:
            if deadline is not None:
              print(
                f"[AMP] Wall-clock budget reached at iteration {self.iteration}",
                flush=True,
              )
            break
    finally:
      if writer is not None:
        writer.close()
      if run is not None:
        run.finish()
