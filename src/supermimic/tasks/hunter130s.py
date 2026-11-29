"""Hunter130S overrides for the standard flat tracking environment."""

from mjlab.asset_zoo import robots
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg


def has_hunter130s_assets() -> bool:
  return hasattr(robots, "get_hunter130s_robot_cfg") and hasattr(
    robots, "HUNTER130S_ACTION_SCALE"
  )


def hunter130s_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  if not has_hunter130s_assets():
    raise RuntimeError("Hunter130S requires mjlab with Hunter130S in its asset zoo.")

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  robot_assets = vars(robots)
  cfg.scene.entities["robot"] = robot_assets["get_hunter130s_robot_cfg"]()

  joint_action = cfg.actions["joint_pos"]
  assert isinstance(joint_action, JointPositionActionCfg)
  joint_action.scale = robot_assets["HUNTER130S_ACTION_SCALE"].copy()
  return cfg
