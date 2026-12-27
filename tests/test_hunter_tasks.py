"""Check Hunter tracking events against the robot assets used by training."""

from mjlab.entity import Entity

from supermimic.tasks.env_cfgs import gencoord_env_cfg


def test_foot_friction_matches_both_hunter_feet():
  cfg = gencoord_env_cfg(robot="hunter130")
  feet = cfg.events["foot_friction"].params["asset_cfg"]
  entity = Entity(cfg.scene.entities[feet.name])
  _, names = entity.find_geoms(feet.geom_names)
  assert set(names) == {"left_foot_collision", "right_foot_collision"}
