"""Real-physics locomotion metrics and actor-only export."""

import json
import math
from pathlib import Path

import torch
from torch import nn

from supermimic.amp.discriminator import style_reward
from supermimic.amp.policy import history_step


def _joint_indices(sim, names: tuple[str, ...]):
  return [sim.robot.joint_names.index(name) for name in names]


@torch.no_grad()
def evaluate_world_model(
  sim, actor, dynamics, discriminator, task, horizon: int
) -> dict:
  """Compare held-out simulator rollouts with the same applied action sequence."""
  sim.observations, _ = sim.env.reset(seed=sim.cfg.seed)
  sim.last_action.zero_()
  full = sim.observations["full_state"]
  real = predicted = sim.rep.represent(full)
  aux = sim.rep.extract_aux_state(full)
  history = sim.sensor()[:, None].repeat(1, sim.cfg.history_length, 1)
  valid = torch.ones(sim.cfg.num_envs, dtype=torch.bool, device=sim.device)
  joints = slice(10, 10 + sim.rep.num_joints)
  metrics = {"model_eval_horizon": horizon, "model_eval_horizon_pairs": 0}
  dynamics.eval()
  for step in range(horizon):
    command = sim.command.clone()
    old_real, old_predicted = real, predicted
    applied, terminal, timeout = sim.step(actor(history, command))
    full = sim.observations["full_state"]
    real = sim.rep.represent(full)
    aux, predicted = dynamics(predicted, applied, aux, sim.context)
    if step in (0, horizon - 1):
      pred_twist = sim.features.heading_twist(aux, predicted)
      real_twist = sim.task_twist()
      real_contact = sim.contact
      contact = task.contact_strength(aux, predicted)
      phase = "one_step" if step == 0 else "horizon"
      sample = {
        "joint_rmse": (predicted[valid, joints] - real[valid, joints])
        .square()
        .mean()
        .sqrt(),
        "velocity_rmse": (pred_twist[valid, :3] - real_twist[valid, :3])
        .square()
        .mean()
        .sqrt(),
        "yaw_rate_rmse": (pred_twist[valid, 5] - real_twist[valid, 5])
        .square()
        .mean()
        .sqrt(),
        "contact_error": ((contact[valid] >= 0.5) != real_contact[valid])
        .float()
        .mean(),
        "terminal_mae": (task.failure(predicted[valid]) - terminal[valid].float())
        .abs()
        .mean(),
      }
      if discriminator is not None:
        actual = sim.features.transition(old_real[valid], real[valid], command[valid])
        imagined = sim.features.transition(
          old_predicted[valid], predicted[valid], command[valid]
        )
        sample["amp_reward_mae"] = (
          (style_reward(discriminator(imagined)) - style_reward(discriminator(actual)))
          .abs()
          .mean()
        )
      metrics.update(
        {f"model_{phase}_{key}": float(value) for key, value in sample.items()}
      )
      if step == horizon - 1:
        metrics["model_eval_horizon_pairs"] = int(valid.sum())
    ended = terminal | timeout
    valid &= ~ended
    sim.reset_done(ended)
    if not valid.any():
      break
    sensor = sim.sensor()
    history = torch.where(
      ended[:, None, None], sensor[:, None], history_step(history, sensor)
    )
  return metrics


@torch.no_grad()
def evaluate(sim, actor, steps: int, push_speed: float = 0.0, expert=None) -> dict:
  """Round-robin stand, forward, backward, lateral, turn, and speed changes."""
  actor.eval()
  cfg, device, dt = sim.cfg, sim.device, sim.rep.dt
  sim.observations, _ = sim.env.reset(seed=cfg.seed)
  sim.last_action.zero_()
  history = sim.sensor()[:, None].repeat(1, cfg.history_length, 1)
  command_table = torch.tensor(
    [
      [0, 0, 0],
      [0.65, 0, 0],
      [-0.45, 0, 0],
      [0, 0.35, 0],
      [0, -0.35, 0],
      [0, 0, 0.8],
      [0, 0, -0.8],
      [1.05, 0, 0],
    ],
    device=device,
  )
  limits = torch.tensor((cfg.lin_x, cfg.lin_y, cfg.yaw), device=device)
  command_table = torch.clamp(command_table, min=limits[:, 0], max=limits[:, 1])
  knees = _joint_indices(sim, ("left_knee_joint", "right_knee_joint"))
  shoulders = _joint_indices(
    sim, ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint")
  )
  feet = sim.foot_sites
  robot = sim.robot.data
  mass = sim.env.sim.model.body_mass[:, sim.robot.indexing.body_ids].sum(-1)
  env_ids = torch.arange(cfg.num_envs, device=device)
  errors, vertical_speeds, dones, timeouts, joint_samples, pose_samples = (
    [],
    [],
    [],
    [],
    [],
    [],
  )
  energy = path = mass_path = slip = swing_steps = touchdown_distance = (
    touchdown_pairs
  ) = 0.0
  highpass_yaw_sq = highpass_yaw_count = 0.0
  episode_lengths, touchdowns = (
    torch.zeros_like(env_ids),
    torch.zeros_like(env_ids, dtype=torch.bool),
  )
  last_touch = robot.root_link_pos_w[:, :2].clone()
  previous_contact = sim.contact.clone()
  previous_yaw = robot.heading_w.clone()
  slow_yaw_rate = torch.zeros_like(previous_yaw)
  cyclic_yaw = torch.zeros_like(previous_yaw)
  completed_length = finished = 0.0
  trial = recovered = torch.zeros_like(touchdowns)
  survive = torch.ones_like(touchdowns)
  recovery_steps = max(1, round(1.0 / dt))
  push_step = steps // 2
  for t in range(steps):
    # At least one second per command on short runs. A zero slot includes stopping.
    ids = (env_ids + t // max(round(1 / dt), steps // 4)) % len(command_table)
    cmd = command_table[ids]
    if push_speed and t == push_step and steps > push_step + recovery_steps:
      trial = episode_lengths >= round(0.25 / dt)
      vel_w = robot.root_link_vel_w.clone()
      direction = (env_ids.remainder(2) * 2 - 1).float()
      vel_w[:, 1] += push_speed * direction * trial
      sim.robot.write_root_link_velocity_to_sim(vel_w)
      sim.env.sim.forward()
      sim.env.sim.sense()
      sim.observations = sim.env.observation_manager.compute(update_history=False)
      history = torch.cat((history[:, :-1], sim.sensor()[:, None]), dim=1)
    pos = robot.root_link_pos_w[:, :2].clone()
    _, terminal, timeout = sim.step(actor(history, cmd))
    ended = terminal | timeout
    rep = sim.rep.represent(sim.observations["full_state"])
    twist = sim.task_twist()
    error = (twist[:, [0, 1, 5]] - cmd).square()
    errors.append(error)
    vertical_speeds.append(twist[:, 2])
    dones.append(terminal)
    timeouts.append(timeout)
    positions = robot.joint_pos
    joint_samples.append(positions[:, knees + shoulders])
    if expert is not None:
      pose_samples.append(sim.features(rep))
    distance = (robot.root_link_pos_w[:, :2] - pos).norm(dim=-1)
    path = path + distance.sum()
    mass_path = mass_path + (mass * distance).sum()
    energy = energy + (robot.qfrc_actuator * robot.joint_vel).abs().sum() * dt
    contact = sim.contact
    speed = robot.site_lin_vel_w[:, feet, :2].norm(dim=-1)
    slip = slip + (speed * contact).sum() * dt
    moving = cmd.norm(dim=-1) > 0.1
    landed = contact & ~previous_contact & moving[:, None]
    swing_steps = swing_steps + landed.sum()
    event = landed.any(-1)
    touchdown_distance = (
      touchdown_distance
      + (
        (robot.root_link_pos_w[:, :2] - last_touch).norm(dim=-1) * event * touchdowns
      ).sum()
    )
    touchdown_pairs = touchdown_pairs + (event & touchdowns).sum()
    last_touch = torch.where(event[:, None], robot.root_link_pos_w[:, :2], last_touch)
    touchdowns = (touchdowns | event) & ~ended & moving
    yaw = robot.heading_w
    yaw_delta = (yaw - previous_yaw + math.pi) % (2 * math.pi) - math.pi
    # Leaky integration of stride-scale yaw after removing slow turning.
    slow_yaw_rate = slow_yaw_rate + (yaw_delta / dt - slow_yaw_rate) * (dt / 0.5)
    cyclic_yaw = cyclic_yaw * (1 - dt / 0.5) + yaw_delta - dt * slow_yaw_rate
    highpass_yaw_sq = highpass_yaw_sq + (cyclic_yaw.square() * moving).sum()
    highpass_yaw_count = highpass_yaw_count + moving.sum()
    episode_lengths += 1
    completed_length = completed_length + (episode_lengths * ended).sum()
    finished = finished + ended.sum()
    if push_step <= t <= push_step + recovery_steps:
      survive = survive & ~ended
    if t == push_step + recovery_steps:
      recovered = (
        trial & survive & (error[:, :2].sum(-1) < 0.35**2) & (error[:, 2] < 0.5**2)
      )
    episode_lengths.masked_fill_(ended, 0)
    sim.reset_done(ended)
    previous_contact = torch.where(ended[:, None], False, contact)
    previous_yaw = robot.heading_w.clone()
    slow_yaw_rate.masked_fill_(ended, 0)
    cyclic_yaw.masked_fill_(ended, 0)
    sensor = sim.sensor()
    history = torch.where(
      ended[:, None, None], sensor[:, None], history_step(history, sensor)
    )
  tracking = torch.stack(errors)
  joints = torch.cat(joint_samples)
  trials, falls, complete = (
    int(trial.sum()),
    int(torch.stack(dones).sum()),
    int(finished),
  )
  seconds = steps * cfg.num_envs * dt
  stats = {
    "robot": cfg.robot,
    "steps": steps * cfg.num_envs,
    "physics_seconds": seconds,
    "velocity_tracking_rmse": float(tracking[..., :2].sum(-1).mean().sqrt()),
    "yaw_tracking_rmse": float(tracking[..., 2].mean().sqrt()),
    "vertical_speed_rms": float(torch.stack(vertical_speeds).square().mean().sqrt()),
    "mechanical_energy_j": float(energy),
    "distance_m": float(path),
    "cost_of_transport": float(energy / (9.81 * mass_path)) if mass_path > 0 else None,
    "foot_sliding_distance_m_per_env": float(slip) / cfg.num_envs,
    "knee_mean_rad": joints[:, :2].mean(0).tolist(),
    "knee_std_rad": joints[:, :2].std(0, unbiased=False).tolist(),
    "knee_histogram": torch.histc(joints[:, :2].reshape(-1), bins=40, min=-0.5, max=3.5)
    .int()
    .tolist(),
    "knee_histogram_range_rad": [-0.5, 3.5],
    "step_length_m": float(touchdown_distance / touchdown_pairs)
    if touchdown_pairs > 0
    else None,
    "step_frequency_hz": float(swing_steps / (highpass_yaw_count * dt))
    if highpass_yaw_count > 0
    else None,
    "arm_swing_amplitude_rad": (
      joints[:, 2:].quantile(0.95, dim=0) - joints[:, 2:].quantile(0.05, dim=0)
    )
    .mean()
    .item(),
    "pelvis_yaw_amplitude_rad": float((2 * highpass_yaw_sq / highpass_yaw_count).sqrt())
    if highpass_yaw_count > 0
    else None,
    "completed_episodes": complete,
    "falls": falls,
    "timeouts": int(torch.stack(timeouts).sum()),
    "fall_rate": falls / complete if complete else None,
    "episode_length_steps": float(completed_length) / complete if complete else None,
    "push_trials": trials,
    "push_recovery_rate": int(recovered.sum()) / trials if trials else None,
  }
  if expert is not None:
    measured = torch.cat(pose_samples)
    reference = expert.data[:, : sim.features.state_dim]
    # Diagonal Gaussian moment distance, standardized in held-out reference units.
    scale = reference.std(0, unbiased=False).clamp_min(0.05)
    mean = (measured.mean(0) - reference.mean(0)) / scale
    std = (measured.std(0, unbiased=False) - reference.std(0, unbiased=False)) / scale
    stats["motion_distribution_distance"] = float(
      (mean.square() + std.square()).mean().sqrt()
    )
  return stats


class DeploymentActor(nn.Module):
  def __init__(self, actor, action_scale, action_offset):
    super().__init__()
    self.actor = actor
    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

  def forward(self, history, command):
    raw = self.actor(history, command)
    return raw * self.action_scale + self.action_offset, raw


def export_actor(
  sim, actor, path: Path, onnx: bool = False, *, legacy_command=False
) -> None:
  """Export target positions and the raw action to be fed back next step."""
  path.parent.mkdir(parents=True, exist_ok=True)
  model = DeploymentActor(actor.eval(), sim.action_scale, sim.action_offset).to(
    sim.device
  )
  sensor = sim.sensor()[0:1, None].repeat(1, sim.cfg.history_length, 1)
  cmd = sim.command[0:1]
  args = sensor, cmd
  if onnx:
    torch.onnx.export(
      model,
      args,
      str(path),
      dynamo=False,
      opset_version=17,
      input_names=["history", "command"],
      output_names=["joint_position_target", "raw_action"],
      dynamic_axes={
        key: {0: "batch"}
        for key in ("history", "command", "joint_position_target", "raw_action")
      },
    )
  else:
    with torch.no_grad():
      traced = torch.jit.trace(model, args)
      traced.save(str(path))
      restored = torch.jit.load(str(path), map_location=sim.device)
      for actual, expected in zip(restored(*args), model(*args), strict=True):
        torch.testing.assert_close(actual, expected)
  metadata = {
    "robot": sim.cfg.robot,
    "control_dt": sim.rep.dt,
    "history_length": sim.cfg.history_length,
    "observations": [
      "projected_gravity",
      "base_ang_vel",
      "joint_pos_minus_default",
      "joint_vel",
      "previous_raw_action",
    ],
    "command": (
      ["body_vx_m_s", "body_vy_m_s", "body_yaw_rate_rad_s"]
      if legacy_command
      else ["torso_heading_vx_m_s", "torso_heading_vy_m_s", "world_yaw_rate_rad_s"]
    ),
    "joint_names": list(sim.robot.joint_names),
    "action_joint_names": list(
      sim.env.action_manager.get_term("joint_pos").target_names
    ),
    "default_joint_position": sim.robot.data.default_joint_pos[0].tolist(),
    "action_scale": sim.action_scale.flatten().tolist(),
    "action_offset": sim.action_offset.flatten().tolist(),
    "raw_action_bound": sim.cfg.action_bound,
  }
  path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
