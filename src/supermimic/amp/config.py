"""Configuration for the four locomotion baselines."""

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from supermimic.learners.wm_learner import WorldModelLearnerCfg

ROBOTS = ("g1", "hunter130_25dof", "hunter130_29dof", "hunter130s")
METHODS = ("bptt_amp", "bptt_task", "ppo_amp", "ppo_task")


@dataclass
class DiscriminatorCfg:
  hidden_dims: tuple[int, ...] = (512, 256)
  activation: str = "elu"
  learning_rate: float = 1e-4
  gradient_penalty_coef: float = 10.0
  batch_size: int = 1024
  updates: int = 2
  deterministic_env_fraction: float = 0.5
  policy_target: float = -1.0
  velocity_conditioned: bool = True
  std_floor: float = 0.05
  normalize_clip: float = 8.0


@dataclass
class RewardCfg:
  tracking_lin_vel: float = 1.0
  tracking_ang_vel: float = 0.5
  amp_style: float = 1.0
  alive: float = 0.2
  stability: float = 0.2
  action_rate: float = 0.01
  joint_limit: float = 1.0
  torque: float = 0.0
  feet_slip: float = 0.25
  lin_sigma: float = 1.0
  yaw_sigma: float = 1.0
  height: float = 1.0
  height_sigma: float = 0.3
  recovery_height_scale: float = 3.5
  fall_penalty: float = 10.0
  min_height_fraction: float = 0.55
  max_tilt: float = 0.9
  termination_softness: float = 0.07
  sole_height_margin: float = 0.003


@dataclass
class DomainRandomizationCfg:
  enabled: bool = False
  friction: tuple[float, float] = (0.35, 1.1)
  com_offset: float = 0.02
  encoder_bias: float = 0.012
  torso_mass: tuple[float, float] = (0.90, 1.15)
  motor_strength: tuple[float, float] = (0.85, 1.15)
  pd_gain: tuple[float, float] = (0.90, 1.10)
  joint_friction: tuple[float, float] = (0.0, 0.15)
  observation_noise: float = 1.0
  delay_probability: float = 0.25
  push_speed: float = 0.35
  push_interval: tuple[float, float] = (3.0, 7.0)


@dataclass
class AmpConfig:
  robot: str = "g1"
  method: str = "bptt_amp"
  seed: int = 42
  num_envs: int = 512
  iterations: int = 10000
  rollout_steps: int = 24
  replay_ratio: float | None = 16
  buffer_size: int = 256
  history_length: int = 4
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  dynamics_hidden_dims: tuple[int, ...] = (512, 512, 512)
  learning_rate: float = 2e-4
  actor_anchor_weight: float = 0.0
  freeze_actor_normalizer: bool = False
  action_bound: float = 3.0
  exploration_std: float = 0.30
  gamma: float = 0.99
  lam: float = 0.95
  bptt_batch_size: int = 512
  bptt_horizon_start: int = 3
  bptt_horizon_end: int = 12
  wm_warmup: int = 25
  amp_warmup: int = 10
  curriculum_iterations: int = 250
  ppo_epochs: int = 5
  ppo_minibatch: int = 2048
  ppo_clip: float = 0.2
  ppo_entropy: float = 0.001
  lin_x: tuple[float, float] = (-0.8, 1.4)
  lin_y: tuple[float, float] = (-0.5, 0.5)
  yaw: tuple[float, float] = (-1.25, 1.25)
  command_seconds: tuple[float, float] = (2.0, 5.0)
  standing_fraction: float = 0.15
  forward_fraction: float = 0.25
  episode_seconds: float = 12.0
  expert_sources: tuple[str, ...] = ()
  expert_include: str = ".*"
  expert_max_frames: int = 30000
  expert_joint_limit_margin: float = 0.12
  rsi: bool = False
  rsi_recovery_fraction: float = 0.0
  rsi_delay_steps: int = 0
  log_interval: int = 10
  save_interval: int = 100
  eval_interval: int = 100
  eval_steps: int = 250
  compile_fk: bool = False
  cuda_graphs: bool = True
  kinematic_refresh: bool = False
  wm: WorldModelLearnerCfg = field(
    default_factory=lambda: WorldModelLearnerCfg(
      num_batches=4, batch_size=512, horizon=13
    )
  )
  discriminator: DiscriminatorCfg = field(default_factory=DiscriminatorCfg)
  reward: RewardCfg = field(default_factory=RewardCfg)
  dr: DomainRandomizationCfg = field(default_factory=DomainRandomizationCfg)

  @property
  def uses_amp(self) -> bool:
    return self.method.endswith("_amp")

  @property
  def uses_bptt(self) -> bool:
    return self.method.startswith("bptt")

  @property
  def recovery_budget(self) -> int:
    return self.rsi_delay_steps if self.rsi and self.rsi_recovery_fraction > 0 else 0

  @property
  def imagination_horizon(self) -> int:
    return min(self.bptt_horizon_end, self.wm.horizon - 1)

  @property
  def steps_per_update(self) -> int:
    if not self.uses_bptt or self.replay_ratio is None:
      return self.rollout_steps
    # SuperMimic budgets sampled world-model frames per fresh simulator frame.
    sampled_frames = self.wm.num_batches * self.wm.batch_size * self.wm.horizon
    return max(1, math.ceil(sampled_frames / (self.num_envs * self.replay_ratio)))

  def validate(self) -> None:
    if self.robot not in ROBOTS or self.method not in METHODS:
      raise ValueError(f"Expected robot in {ROBOTS} and method in {METHODS}")
    positive = (
      self.num_envs,
      self.iterations,
      self.rollout_steps,
      self.buffer_size,
      self.history_length,
      self.wm.batch_size,
      self.wm.num_batches,
      self.discriminator.batch_size,
      self.discriminator.updates,
      self.bptt_batch_size,
      self.ppo_epochs,
      self.ppo_minibatch,
      self.log_interval,
      self.save_interval,
      self.eval_steps,
      self.expert_max_frames,
    )
    if min(positive) < 1 or self.eval_interval < 0:
      raise ValueError("Invalid batch, buffer, iteration or interval size")
    if self.replay_ratio is not None and not 0 < self.replay_ratio < math.inf:
      raise ValueError("Replay ratio must be finite and positive")
    if (
      not 2 <= self.wm.horizon <= self.buffer_size
      or self.history_length > self.buffer_size
    ):
      raise ValueError("WM horizon and history must fit in the replay buffer")
    if not 1 <= self.bptt_horizon_start <= self.bptt_horizon_end:
      raise ValueError("Invalid BPTT horizon range")
    if not 0 < self.gamma < 1 or not 0 <= self.lam <= 1:
      raise ValueError("Expected 0 < gamma < 1 and 0 <= lam <= 1")
    if min(self.wm_warmup, self.amp_warmup, self.curriculum_iterations) < 0:
      raise ValueError("Warm-up and curriculum durations must be nonnegative")
    if (
      not 0 < self.reward.min_height_fraction < 1 or not 0 < self.reward.max_tilt < 1.57
    ):
      raise ValueError("Invalid fall thresholds")
    if (
      min(
        self.reward.lin_sigma,
        self.reward.yaw_sigma,
        self.reward.height_sigma,
        self.reward.termination_softness,
        self.discriminator.std_floor,
        self.discriminator.normalize_clip,
        self.exploration_std,
        self.action_bound,
        self.episode_seconds,
        self.command_seconds[0],
      )
      <= 0
    ):
      raise ValueError(
        "Reward scales, normalization scales and durations must be positive"
      )
    if self.uses_bptt and self.reward.torque != 0.0:
      raise ValueError("BPTT has no actuator-force target; reward.torque must be zero")
    if not 0 <= self.actor_anchor_weight < float("inf"):
      raise ValueError("Actor anchor weight must be finite and nonnegative")
    if self.actor_anchor_weight and not self.uses_bptt:
      raise ValueError("A positive actor anchor weight requires BPTT")
    if not 0 < self.discriminator.deterministic_env_fraction <= 1:
      raise ValueError("AMP deterministic environment fraction must be in (0, 1]")
    if not 0 <= self.rsi_recovery_fraction <= 1:
      raise ValueError("RSI recovery fraction must be in [0, 1]")
    if self.rsi_delay_steps < 0:
      raise ValueError("RSI delay steps must be nonnegative")
    if not -1 <= self.discriminator.policy_target < 0:
      raise ValueError("AMP discriminator policy target must be in [-1, 0)")
    if (
      self.standing_fraction + self.forward_fraction > 1
      or min(self.standing_fraction, self.forward_fraction) < 0
    ):
      raise ValueError("Invalid command sample fractions")
    if (
      self.dr.torso_mass[0] <= 0
      or self.dr.observation_noise < 0
      or self.dr.push_speed < 0
    ):
      raise ValueError("Invalid mass, observation noise or push speed")
    ranges = (
      self.lin_x,
      self.lin_y,
      self.yaw,
      self.command_seconds,
      self.dr.friction,
      self.dr.torso_mass,
      self.dr.motor_strength,
      self.dr.pd_gain,
      self.dr.joint_friction,
      self.dr.push_interval,
    )
    if any(len(bounds) != 2 or bounds[0] > bounds[1] for bounds in ranges):
      raise ValueError("Expected an ordered pair for every range")
    if not 0 <= self.dr.delay_probability <= 1:
      raise ValueError("Invalid action delay probability")


def update_config(config, values: dict, prefix: str = "") -> None:
  if not isinstance(values, dict):
    raise ValueError(f"{prefix or 'config'} must be a mapping")
  known = {item.name for item in fields(config)}
  for key, value in values.items():
    if key not in known:
      raise ValueError(f"Unknown configuration key {prefix}{key}")
    current = getattr(config, key)
    if hasattr(current, "__dataclass_fields__"):
      update_config(current, value, f"{prefix}{key}.")
    else:
      setattr(config, key, tuple(value) if isinstance(current, tuple) else value)


def load_config(path: Path) -> AmpConfig:
  config = AmpConfig()
  update_config(config, yaml.safe_load(path.read_text()))
  return config
