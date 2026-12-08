"""Four flat-ground mjlab robots with matched real and imagined interfaces."""

import math

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.asset_zoo import robots
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.termination_manager import TerminationManager
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.amp.config import AmpConfig
from supermimic.amp.features import AmpFeatures, heading_twist
from supermimic.amp.policy import advance_recovery
from supermimic.models import Dynamics
from supermimic.representations import create_representation
from supermimic.sim_context import SimContext
from supermimic.tasks.env_cfgs import _sensor_actor_group, gencoord_env_cfg
from supermimic.utils.helpers import extract_action_scale_offset

ROBOT_ASSETS = {
  "g1": ("get_g1_robot_cfg", "G1_ACTION_SCALE"),
  "hunter130_25dof": ("get_hunter130_25dof_robot_cfg", "HUNTER130_25DOF_ACTION_SCALE"),
  "hunter130_29dof": ("get_hunter130_29dof_robot_cfg", "HUNTER130_29DOF_ACTION_SCALE"),
  "hunter130s": ("get_hunter130s_robot_cfg", "HUNTER130S_ACTION_SCALE"),
}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
CONTACT = "amp_feet"


def _capture_kinematic_refresh(physics) -> None:
  """Refresh post-step poses and velocities for BPTT collection."""
  model, data = physics.wp_model, physics.wp_data
  if not physics.use_cuda_graph or (
    model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP)
  ):
    return
  with wp.ScopedDevice(physics.wp_device), wp.ScopedCapture() as capture:
    mjwarp.kinematics(model, data)
    mjwarp.com_pos(model, data)
    mjwarp.com_vel(model, data)
  physics.forward_graph = capture.graph


def _foot_collision_geometry(model, foot_ids, device):
  points, radii = [], []
  for body_id in foot_ids:
    vertices, radius = [], []
    for geom_id in np.flatnonzero(model.geom_bodyid == body_id):
      name = model.geom(int(geom_id)).name.rsplit("/", 1)[-1]
      if "_foot" not in name or not name.endswith("_collision"):
        continue
      kind = model.geom_type[geom_id]
      size = model.geom_size[geom_id]
      if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        local = np.array([[0.0, 0.0, -size[1]], [0.0, 0.0, size[1]]])
        radius.extend([size[0]] * 2)
      elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh]
        local = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        radius.extend([0.0] * len(local))
      else:
        raise ValueError(f"Unsupported AMP foot collision geometry {name}")
      rotation = np.empty(9)
      mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
      vertices.append(local @ rotation.reshape(3, 3).T + model.geom_pos[geom_id])
    if not vertices:
      raise ValueError(
        f"No AMP collision geometry for body {model.body(int(body_id)).name}"
      )
    points.append(np.concatenate(vertices))
    radii.append(np.asarray(radius))
  size = max(map(len, radii))
  points = np.stack(
    [np.pad(p, ((0, size - len(p)), (0, 0)), mode="edge") for p in points]
  )
  radii = np.stack([np.pad(r, (0, size - len(r)), mode="edge") for r in radii])
  return tuple(
    torch.as_tensor(x, dtype=torch.float32, device=device) for x in (points, radii)
  )


@requires_model_fields("geom_friction")
def _surface_friction(env: ManagerBasedRlEnv, env_ids, asset_cfg, **params) -> None:
  dr.geom_friction(env, env_ids, asset_cfg=asset_cfg, **params)
  robot = env.scene[asset_cfg.name]
  foot_geom = robot.indexing.geom_ids[asset_cfg.geom_ids][0]
  ground_geom = env.sim.mj_model.geom("terrain").id
  rows = slice(None) if env_ids is None else env_ids
  model_friction = env.sim.model.geom_friction
  model_friction[rows, ground_geom, 0] = model_friction[rows, foot_geom, 0]


def _push(env: ManagerBasedRlEnv, env_ids: torch.Tensor, speed: float) -> None:
  env.amp_push[env_ids] = True
  mdp.push_by_setting_velocity(
    env, env_ids, {"x": (-speed, speed), "y": (-speed, speed)}
  )


class DelayedTerminationManager(TerminationManager):
  """Delays the reset signal for a subset of envs (amp's recovery mechanism).

  When a delay env terminates, the reset is suppressed while its counter is
  below ``max_delay_steps`` so the policy can practice getting up; the counter
  clears as soon as the env recovers on its own.
  """

  def __init__(
    self,
    base: TerminationManager,
    delay_env_mask: torch.Tensor,
    max_delay_steps: int,
  ) -> None:
    # Steal all internal state from the base manager (avoid re-init).
    self.__dict__.update(base.__dict__)
    self._delay_env_mask = delay_env_mask
    self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
    self._max_delay_steps = max_delay_steps

  def compute(self) -> torch.Tensor:
    super().compute()
    fallen = (self.get_term("height") | self.get_term("tilt")) & ~self.get_term("nan")
    elapsed, grace = advance_recovery(
      fallen, self._delay_env_mask, self._delay_counters, self._max_delay_steps
    )
    self._delay_counters.copy_(elapsed)
    self._terminated_buf.masked_fill_(grace, False)
    return self.dones

  def reset(self, env_ids=None) -> dict[str, float]:
    self._delay_counters[slice(None) if env_ids is None else env_ids] = 0
    return super().reset(env_ids)


def _reset_from_expert(env: ManagerBasedRlEnv, env_ids: torch.Tensor, **params) -> None:
  """Place resetting environments at random expert states (RSI).

  Environments in the recovery subgroup draw from the fall/get-up pool so the
  policy practices recovering from those states (amp's MotionResetManager).
  """
  states = getattr(env, "amp_rsi_states", None)
  if states is None or not len(env_ids):
    return
  robot = env.scene["robot"]
  recovery = getattr(env, "amp_rsi_recovery_states", None)
  mask = getattr(env, "amp_rsi_delay_mask", None)
  is_recovery = (
    mask[env_ids]
    if recovery is not None and mask is not None
    else torch.zeros(len(env_ids), dtype=torch.bool, device=env_ids.device)
  )
  sample = torch.empty(len(env_ids), states.shape[-1], device=states.device)
  normal = ~is_recovery
  if normal.any():
    pool = states
    idx = torch.randint(len(pool), (int(normal.sum()),), device=states.device)
    sample[normal] = pool[idx]
  if is_recovery.any():
    pool = recovery if recovery is not None else states
    idx = torch.randint(len(pool), (int(is_recovery.sum()),), device=states.device)
    sample[is_recovery] = pool[idx]
  num_joints = (sample.shape[-1] - 13) // 2
  pos = sample[:, 0:3].clone()
  pos[:, :2] += env.scene.env_origins[env_ids][:, :2]
  quat = sample[:, 3:7]
  qj = sample[:, 7 : 7 + num_joints]
  lin = sample[:, 7 + num_joints : 10 + num_joints]
  ang = sample[:, 10 + num_joints : 13 + num_joints]
  vj = sample[:, 13 + num_joints : 13 + 2 * num_joints]
  robot.write_root_link_pose_to_sim(torch.cat((pos, quat), -1), env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(torch.cat((lin, ang), -1), env_ids=env_ids)
  robot.write_joint_state_to_sim(qj, vj, env_ids=env_ids)


def env_config(cfg: AmpConfig, *, evaluation: bool = False, viewer: bool = False):
  env = unitree_g1_flat_env_cfg()
  asset_name, scale_name = ROBOT_ASSETS[cfg.robot]
  env.scene.entities["robot"] = getattr(robots, asset_name)()
  env.actions["joint_pos"].scale = getattr(robots, scale_name).copy()
  env.observations = {"actor": _sensor_actor_group()}
  # Reuse the GenCoord storage order of SuperMimic's tracking task.
  env.observations["full_state"] = gencoord_env_cfg().observations["full_state"]
  env.scene.sensors = (
    ContactSensorCfg(
      name=CONTACT,
      primary=ContactMatch("subtree", pattern=FEET, entity="robot"),
      secondary=ContactMatch("body", pattern="terrain"),
      fields=("found",),
      reduce="netforce",
      num_slots=1,
    ),
  )
  env.rewards = {}
  env.curriculum = {}
  env.metrics = {}
  env.auto_reset = viewer
  env.episode_length_s = cfg.episode_seconds
  env.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "height": TerminationTermCfg(
      func=_low_height, params={"fraction": cfg.reward.min_height_fraction}
    ),
    "tilt": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": cfg.reward.max_tilt}
    ),
    "nan": TerminationTermCfg(func=mdp.nan_detection),
  }
  command = env.commands["twist"]
  command.heading_command = False
  command.ranges.heading = None
  command.rel_world_envs = 0.0
  command.rel_standing_envs = 0.0 if viewer else cfg.standing_fraction
  command.rel_forward_envs = 0.0 if viewer else cfg.forward_fraction
  command.ranges.lin_vel_x = cfg.lin_x
  command.ranges.lin_vel_y = cfg.lin_y
  command.ranges.ang_vel_z = cfg.yaw
  command.resampling_time_range = cfg.command_seconds
  command.debug_vis = viewer
  event = env.events
  event.pop("push_robot", None)
  event["foot_friction"].func = _surface_friction
  foot_cfg = event["foot_friction"].params
  foot_cfg["asset_cfg"].geom_names = (
    r"^(left|right)_foot_collision$"
    if "25dof" in cfg.robot or "29dof" in cfg.robot
    else r"^(left|right)_foot[1-7]_collision$"
  )
  domain = cfg.dr
  robust = domain.enabled and not evaluation
  foot_cfg["ranges"] = domain.friction if robust else (0.8, 0.8)
  foot_cfg["axes"] = [0]
  com = domain.com_offset if robust else 0.0
  event["base_com"].params["ranges"] = {axis: (-com, com) for axis in range(3)}
  bias = domain.encoder_bias if robust else 0.0
  event["encoder_bias"].params["bias_range"] = (-bias, bias)
  if robust:
    event.update(
      {
        "torso_mass": EventTermCfg(
          func=dr.pseudo_inertia,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
            "alpha_range": tuple(math.log(x) / 2 for x in domain.torso_mass),
          },
        ),
        "motor_strength": EventTermCfg(
          func=dr.effort_limits,
          mode="startup",
          params={"effort_limit_range": domain.motor_strength},
        ),
        "pd_gains": EventTermCfg(
          func=dr.pd_gains,
          mode="startup",
          params={"kp_range": domain.pd_gain, "kd_range": domain.pd_gain},
        ),
        "joint_friction": EventTermCfg(
          func=dr.joint_friction,
          mode="startup",
          params={"ranges": domain.joint_friction},
        ),
      }
    )
    # The inertial event writes body_ipos, so apply the COM offset afterward.
    event["base_com"] = event.pop("base_com")
    if domain.push_speed > 0:
      event["amp_push"] = EventTermCfg(
        func=_push,
        mode="interval",
        interval_range_s=domain.push_interval,
        params={"speed": domain.push_speed},
      )
  # No-op until LocomotionSim.enable_rsi attaches expert states.
  event["reset_from_expert"] = EventTermCfg(func=_reset_from_expert, mode="reset")
  env.seed = cfg.seed
  return env


def _low_height(env: ManagerBasedRlEnv, fraction: float) -> torch.Tensor:
  robot = env.scene["robot"]
  height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return height < robot.cfg.init_state.pos[2] * fraction


class LocomotionSim:
  def __init__(
    self, cfg: AmpConfig, device: str, *, evaluation: bool = False, viewer: bool = False
  ):
    self.cfg = cfg
    env_cfg = env_config(cfg, evaluation=evaluation, viewer=viewer)
    env_cfg.scene.num_envs = cfg.num_envs
    self.env = ManagerBasedRlEnv(env_cfg, device=device)
    if cfg.kinematic_refresh and cfg.uses_bptt and not (evaluation or viewer):
      _capture_kinematic_refresh(self.env.sim)
    self.env.amp_push = torch.zeros(cfg.num_envs, device=device, dtype=torch.bool)
    self.robot = self.env.scene["robot"]
    self.num_actions = self.env.action_manager.total_action_dim
    self.device = device
    self.observations, _ = self.env.reset()
    self.last_action = torch.zeros(cfg.num_envs, self.num_actions, device=device)
    self.noise = cfg.dr.observation_noise if not evaluation else 0.0
    self.delay = (
      torch.rand(cfg.num_envs, device=device) < cfg.dr.delay_probability
      if cfg.dr.enabled and not evaluation
      else torch.zeros(cfg.num_envs, device=device, dtype=torch.bool)
    )
    self.rep = create_representation(
      "gencoord",
      self.observations["full_state"].shape[-1],
      self.num_actions,
      self.env.step_dt,
      env_cfg.decimation,
      self.robot.data.default_joint_pos[0],
      actor_obs_mode="proprio",
    ).to(device)
    self.context_model = SimContext.from_env(self.env)
    self.context = self._read_context(cfg.dr.enabled and not evaluation)
    self.joint_limits = self.robot.data.joint_pos_limits[0]
    self.soft_limits = self.robot.data.soft_joint_pos_limits[0]
    self.min_height = self.robot.cfg.init_state.pos[2] * cfg.reward.min_height_fraction
    self.foot_sites = self.robot.find_sites(
      ("left_foot", "right_foot"), preserve_order=True
    )[0]
    self.sole_offsets = torch.as_tensor(
      self.env.sim.mj_model.site_pos[
        self.robot.indexing.site_ids[self.foot_sites].cpu().numpy()
      ],
      device=device,
      dtype=torch.float32,
    )
    hand = "roll" if cfg.robot == "hunter130_25dof" else "yaw"
    names = (
      *FEET,
      "left_knee_link",
      "right_knee_link",
      "torso_link",
      f"left_wrist_{hand}_link",
      f"right_wrist_{hand}_link",
    )
    rows, found = self.robot.find_bodies(names, preserve_order=True)
    if tuple(found) != names:
      raise ValueError(f"{cfg.robot}: invalid AMP body order: {found}")
    self.feature_body_rows = rows
    self.torso_row = rows[names.index("torso_link")]
    fk = ForwardKinematics(
      self.env.sim.mj_model,
      self.robot.indexing.body_ids,
      self.robot.indexing.joint_q_adr,
      torch.tensor(rows),
      device=device,
    )
    self.features = AmpFeatures(
      fk,
      len(rows),
      cfg.discriminator.velocity_conditioned,
      names.index("torso_link"),
      recovery_conditioned=bool(cfg.recovery_budget),
    )
    self.collision_geometry = _foot_collision_geometry(
      self.env.sim.mj_model,
      self.robot.indexing.body_ids[rows[:2]].cpu().numpy(),
      device,
    )
    # Optional compilation fuses replicated FK along all body paths.
    if cfg.compile_fk and device.startswith("cuda"):
      self.features.compile(dynamic=True)
      self.features.feet = torch.compile(self.features.feet, dynamic=True)
    self.action_scale, self.action_offset = extract_action_scale_offset(self.env)

  def _read_context(self, robust: bool) -> torch.Tensor:
    model, index = self.env.sim.model, self.robot.indexing
    torso = int(index.body_ids[self.robot.body_names.index("torso_link")])
    # Fixed coordinates across nominal/DR runs allow a nominal checkpoint to
    # continue training under DR without rescaling its existing input columns.
    lo, hi = self.cfg.dr.friction
    for name, mean, scale in (
      ("foot_friction", (lo + hi) / 2, (hi - lo) / 2),
      (
        "base_com",
        self.env.sim.get_default_field("body_ipos")[torso],
        self.cfg.dr.com_offset,
      ),
      ("encoder_bias", 0.0, self.cfg.dr.encoder_bias),
    ):
      columns = self.context_model.find(name)
      self.context_model.mean[columns] = mean
      self.context_model.scale[columns] = scale if scale > 1e-3 else 1.0
    context = self.context_model.read(self.env)
    ctrl, dofs = index.ctrl_ids, index.joint_v_adr
    if robust:
      mass = (
        model.body_mass[:, torso : torso + 1]
        / self.env.sim.get_default_field("body_mass")[torso]
      )
      effort = model.actuator_forcerange[:, ctrl, 1]
      nominal_effort = self.env.sim.get_default_field("actuator_forcerange")[ctrl, 1]
      kp = model.actuator_gainprm[:, ctrl, 0]
      nominal_kp = self.env.sim.get_default_field("actuator_gainprm")[ctrl, 0]
      kd = model.actuator_biasprm[:, ctrl, 2]
      nominal_kd = self.env.sim.get_default_field("actuator_biasprm")[ctrl, 2]

      def ratio(value, nominal):
        return (value - nominal) / nominal.abs().clamp_min(1e-4)

      context = torch.cat(
        (
          context,
          (mass - 1) * 5,
          ratio(effort, nominal_effort) * 5,
          ratio(kp, nominal_kp) * 5,
          ratio(kd, nominal_kd) * 5,
          model.dof_frictionloss[:, dofs] * 5,
        ),
        -1,
      )
    else:
      context = torch.cat(
        (context, context.new_zeros(len(context), 1 + 3 * len(ctrl) + len(dofs))), -1
      )
    return torch.cat((context, self.delay[:, None].float()), -1).clone()

  def dynamics(self) -> Dynamics:
    return Dynamics(
      self.rep,
      self.num_actions,
      self.context.shape[-1],
      self.action_scale,
      self.action_offset,
      self.cfg.dynamics_hidden_dims,
    ).to(self.device)

  def sensor(self, obs=None, action=None) -> torch.Tensor:
    obs = self.observations if obs is None else obs
    action = self.last_action if action is None else action
    proprio = torch.cat((obs["actor"][:, : -self.num_actions], action), -1)
    return (
      proprio + (self.rep.add_proprio_noise(proprio) - proprio) * self.noise
      if self.noise
      else proprio
    )

  @property
  def command(self) -> torch.Tensor:
    return self.env.command_manager.get_term("twist").command

  @property
  def contact(self) -> torch.Tensor:
    return self.env.scene[CONTACT].data.found > 0

  def task_twist(self) -> torch.Tensor:
    data, i = self.robot.data, self.torso_row
    return heading_twist(
      data.body_link_quat_w[:, i],
      data.body_link_lin_vel_w[:, i],
      data.body_link_ang_vel_w[:, i],
    )

  @property
  def recovery_mask(self) -> torch.Tensor:
    return self.env.amp_rsi_delay_mask

  @property
  def recovery_elapsed(self) -> torch.Tensor:
    return self.env.termination_manager._delay_counters

  def step(self, action: torch.Tensor):
    self.env.amp_push.zero_()
    applied = torch.where(self.delay[:, None], self.last_action, action)
    obs, _, terminal, timeout, _ = self.env.step(applied)
    self.observations = obs
    self.last_action = action
    # mjlab reuses the manager masks. PPO and evaluation keep a time series.
    return applied, terminal.clone(), timeout.clone()

  def reset_done(self, done: torch.Tensor) -> bool:
    ids = done.nonzero().flatten()
    if not len(ids):
      return False
    self.observations, _ = self.env.reset(env_ids=ids)
    self.last_action = torch.where(done[:, None], 0.0, self.last_action)
    return True

  def enable_rsi(
    self,
    states: torch.Tensor,
    recovery_states: torch.Tensor | None = None,
    recovery_fraction: float = 0.0,
    delay_steps: int = 0,
  ) -> None:
    """Initialize resetting environments from expert full states.

    A random subgroup of environments resets from the fall/get-up pool and gets
    its termination delayed (see DelayedTerminationManager) to practice recovery.
    """
    self.env.amp_rsi_states = states.to(self.device)
    mask = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
    if recovery_states is not None and recovery_fraction > 0 and delay_steps > 0:
      self.env.amp_rsi_recovery_states = recovery_states.to(self.device)
      count = int(self.env.num_envs * recovery_fraction)
      ids = torch.randperm(self.env.num_envs, device=self.device)[:count]
      mask[ids] = True
    self.env.amp_rsi_delay_mask = mask
    if delay_steps > 0 and recovery_fraction > 0:
      self.env.termination_manager = DelayedTerminationManager(
        self.env.termination_manager, mask, delay_steps
      )
    self.observations, _ = self.env.reset()
    self.last_action.zero_()
