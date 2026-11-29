"""Hunter130 overrides for the standard flat tracking environment."""

from mjlab.asset_zoo import robots
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg


def has_hunter130_assets() -> bool:
  return hasattr(robots, "get_hunter130_robot_cfg") and hasattr(
    robots, "HUNTER130_ACTION_SCALE"
  )


def hunter130_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  if not has_hunter130_assets():
    raise RuntimeError("Hunter130 requires mjlab with Hunter130 in its asset zoo.")

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  robot_assets = vars(robots)
  cfg.scene.entities["robot"] = robot_assets["get_hunter130_robot_cfg"]()

  joint_action = cfg.actions["joint_pos"]
  assert isinstance(joint_action, JointPositionActionCfg)
  joint_action.scale = robot_assets["HUNTER130_ACTION_SCALE"].copy()

  # The original Hunter130 body has single-mesh feet.
  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot_collision$"
  return cfg
