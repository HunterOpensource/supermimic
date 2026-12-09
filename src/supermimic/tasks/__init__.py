"""Register SuperMimic tasks."""

from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

from .env_cfgs import RobotName, gencoord_env_cfg, maxcoord_env_cfg
from .hunter130 import has_hunter130_25dof_assets, has_hunter130_assets
from .hunter130s import has_hunter130s_assets

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

_registered = set(list_tasks())
_robot_suffixes: dict[RobotName, str] = {"unitree_g1": "G1"}
if has_hunter130s_assets():
  _robot_suffixes["hunter130s"] = "Hunter130S"
if has_hunter130_assets():
  _robot_suffixes["hunter130_29dof"] = "Hunter130-29DoF"
  _robot_suffixes["hunter130"] = "Hunter130"
if has_hunter130_25dof_assets():
  _robot_suffixes["hunter130_25dof"] = "Hunter130-25DoF"
for _robot, _suffix in _robot_suffixes.items():
  for _representation, _env_cfg in (
    ("GenCoord", gencoord_env_cfg),
    ("MaxCoord", maxcoord_env_cfg),
  ):
    _task_id = f"SuperMimic-{_representation}-{_suffix}"
    if _task_id not in _registered:
      register_mjlab_task(
        task_id=_task_id,
        env_cfg=_env_cfg(robot=_robot),
        play_env_cfg=_env_cfg(play=True, robot=_robot),
        rl_cfg=load_rl_cfg(BASE_TASK_ID),
      )
