"""Evaluate or export a velocity actor without a world model or discriminator."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import torch

from supermimic.amp.config import AmpConfig, update_config
from supermimic.amp.evaluation import evaluate, export_actor
from supermimic.amp.policy import history_step
from supermimic.amp.simulation import LocomotionSim
from supermimic.amp.trainer import make_actor, prepare_expert, seed_everything
from supermimic.scripts.train_utils import setup_device


def aggregate(paths):
  groups = defaultdict(list)
  for path in paths:
    stats = json.loads(path.read_text())
    groups[(stats["robot"], stats["method"])].append(stats)
  result = {}
  for (robot, method), runs in groups.items():
    if len({run["training_seed"] for run in runs}) != len(runs):
      raise ValueError(f"Duplicate training seeds for {robot}/{method}")
    metrics = {}
    for key in sorted(set().union(*(run.keys() for run in runs))):
      if key in ("seed", "training_seed"):
        continue
      values = [run[key] for run in runs if isinstance(run.get(key), (int, float))]
      if values:
        metrics[key] = {
          "mean": mean(values),
          "std": stdev(values) if len(values) > 1 else None,
          "n": len(values),
        }
    result[f"{robot}/{method}"] = metrics
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  entry = parser.add_mutually_exclusive_group(required=True)
  entry.add_argument("--checkpoint", type=Path)
  entry.add_argument(
    "--aggregate", type=Path, nargs="+", help="Group eval JSON by robot/method"
  )
  parser.add_argument("--device")
  parser.add_argument(
    "--seed", type=int, default=1000, help="Evaluation seed shared across methods"
  )
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--steps", type=int, default=1000)
  parser.add_argument("--push-speed", type=float, default=0)
  parser.add_argument(
    "--reference", action="append", help="Held-out retargeted expert sources"
  )
  parser.add_argument("--viewer", choices=("native", "viser"))
  parser.add_argument(
    "--export",
    type=Path,
    help="Output .pt (TorchScript) or .onnx instead of evaluation",
  )
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if args.aggregate:
    stats = aggregate(args.aggregate)
  else:
    stats = run_policy(args)
  if stats is not None:
    result = json.dumps(stats, indent=2, allow_nan=False)
    print(result)
    if args.output:
      args.output.parent.mkdir(parents=True, exist_ok=True)
      args.output.write_text(result + "\n")


def run_policy(args):
  ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
  cfg = AmpConfig()
  update_config(cfg, ckpt["config"])
  cfg.num_envs = 1 if args.viewer or args.export else args.num_envs
  cfg.seed = args.seed
  cfg.compile_fk = False
  if min(cfg.num_envs, args.steps) < 1 or args.push_speed < 0:
    raise ValueError("Expected positive world/step counts and nonnegative push speed")
  device = setup_device(args.device)
  seed_everything(cfg.seed)
  sim = LocomotionSim(cfg, device, evaluation=True, viewer=bool(args.viewer))
  try:
    if (
      list(sim.robot.joint_names) != ckpt["joint_names"]
      or list(sim.env.action_manager.get_term("joint_pos").target_names)
      != ckpt["action_names"]
      or sim.rep.dt != ckpt["dt"]
    ):
      raise ValueError("Checkpoint and environment joint orders or control dt differ")
    actor = make_actor(cfg, sim).eval()
    actor.load_state_dict(ckpt["actor"])
    if args.export:
      if args.export.suffix not in (".pt", ".onnx"):
        raise ValueError("Use .pt or .onnx for the actor export")
      export_actor(
        sim,
        actor,
        args.export,
        onnx=args.export.suffix == ".onnx",
        legacy_command=ckpt.get("version", 1) == 1,
      )
      return None
    if args.viewer:
      view(sim, actor, args.viewer, args.steps)
      return None
    reference = None
    if args.reference:
      cfg.expert_sources = tuple(args.reference)
      cfg.expert_include = ".*"
      reference = prepare_expert(cfg, sim)
    metrics = evaluate(sim, actor, args.steps, args.push_speed, reference)
    metrics.update(
      method=cfg.method,
      seed=cfg.seed,
      training_seed=ckpt["config"]["seed"],
      training_env_steps=ckpt["env_steps"],
      training_wall_seconds=ckpt["wall_seconds"],
      training_gpu_hours=ckpt.get("gpu_seconds", 0.0) / 3600.0,
    )
    return metrics
  finally:
    sim.env.close()


def view(sim, actor, backend, steps):
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

  env = RslRlVecEnvWrapper(sim.env)
  history = None

  @torch.inference_mode()
  def policy(obs):
    nonlocal history
    sensor = obs["actor"]
    if history is None:
      history = sensor[:, None].repeat(1, sim.cfg.history_length, 1)
    else:
      reset = sim.env.episode_length_buf == 0
      history = torch.where(
        reset[:, None, None], sensor[:, None], history_step(history, sensor)
      )
    return actor(history, sim.command)

  viewer = NativeMujocoViewer if backend == "native" else ViserPlayViewer
  viewer(env, policy, frame_rate=1.0 / sim.rep.dt).run(num_steps=steps)


if __name__ == "__main__":
  main()
