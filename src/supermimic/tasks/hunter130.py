"""Hunter130 overrides for the standard flat tracking environment."""

from mjlab.asset_zoo import robots
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg


def has_hunter130_assets() -> bool:
  return hasattr(robots, "get_hunter130_robot_cfg") and hasattr(
    robots, "HUNTER130_ACTION_SCALE"
  )


def has_hunter130_25dof_assets() -> bool:
  return hasattr(robots, "get_hunter130_25dof_robot_cfg") and hasattr(
    robots, "HUNTER130_25DOF_ACTION_SCALE"
  )


def hunter130_tracking_env_cfg(
  play: bool = False, *, fixed_wrists: bool = False
) -> ManagerBasedRlEnvCfg:
  has_assets = has_hunter130_25dof_assets if fixed_wrists else has_hunter130_assets
  if not has_assets():
    raise RuntimeError("Hunter130 requires mjlab with Hunter130 in its asset zoo.")

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  robot_assets = vars(robots)
  if fixed_wrists:
    robot_cfg = robot_assets["get_hunter130_25dof_robot_cfg"]
    action_scale = robot_assets["HUNTER130_25DOF_ACTION_SCALE"]
  else:
    robot_cfg = robot_assets["get_hunter130_robot_cfg"]
    action_scale = robot_assets["HUNTER130_ACTION_SCALE"]
  cfg.scene.entities["robot"] = robot_cfg()

  if fixed_wrists:
    motion = cfg.commands["motion"]
    assert isinstance(motion, MotionCommandCfg)
    motion.body_names = tuple(
      name.replace("_wrist_yaw_link", "_wrist_roll_link") for name in motion.body_names
    )
    ee_params = cfg.terminations["ee_body_pos"].params
    ee_params["body_names"] = tuple(
      name.replace("_wrist_yaw_link", "_wrist_roll_link")
      for name in ee_params["body_names"]
    )

  joint_action = cfg.actions["joint_pos"]
  assert isinstance(joint_action, JointPositionActionCfg)
  joint_action.scale = action_scale.copy()

  # The original Hunter130 body has single-mesh feet.
  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot_collision$"
  return cfg
