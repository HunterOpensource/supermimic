"""Train SuperMimic-AMP and its velocity-task baselines on local assets."""

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from supermimic.amp.config import METHODS, ROBOTS, load_config
from supermimic.amp.evaluation import evaluate, evaluate_world_model
from supermimic.amp.simulation import LocomotionSim
from supermimic.amp.trainer import Trainer, prepare_expert, seed_everything
from supermimic.scripts.train_utils import setup_device


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--config", type=Path, default=Path("configs/amp_locomotion.yaml")
  )
  parser.add_argument("--robot", choices=ROBOTS)
  parser.add_argument("--method", choices=METHODS)
  parser.add_argument("--device")
  parser.add_argument("--seed", type=int)
  parser.add_argument("--num-envs", type=int)
  parser.add_argument(
    "--replay-ratio",
    type=float,
    help="Sampled world-model frames per real BPTT frame (default 16)",
  )
  parser.add_argument(
    "--iterations", type=int, help="Total iterations including resumed iterations"
  )
  parser.add_argument(
    "--duration-hours",
    type=float,
    help="Use this cumulative wall-clock training budget instead of the iteration limit",
  )
  parser.add_argument("--log-dir", type=Path)
  parser.add_argument("--resume", type=Path)
  parser.add_argument(
    "--reset-amp",
    action="store_true",
    help="With --resume, warm-start actor and dynamics and restart AMP and critic training",
  )
  parser.add_argument(
    "--expert-source",
    action="append",
    help="Retargeted NPZ, glob or robot motion directory",
  )
  parser.add_argument(
    "--prepare-only", action="store_true", help="Validate motions and write expert.json"
  )
  parser.add_argument(
    "--robust", action="store_true", help="Enable domain randomization"
  )
  parser.add_argument(
    "--conditioned",
    action=argparse.BooleanOptionalAction,
    help="Condition the discriminator on the commanded velocity",
  )
  parser.add_argument("--compile-fk", action=argparse.BooleanOptionalAction)
  parser.add_argument(
    "--kinematic-refresh",
    action=argparse.BooleanOptionalAction,
    help="Refresh only poses and velocities after each BPTT collection step on CUDA",
  )
  parser.add_argument(
    "--freeze-actor-normalizer",
    action=argparse.BooleanOptionalAction,
    help="Keep the actor's observation statistics during fine-tuning",
  )
  parser.add_argument("--wandb-project")
  parser.add_argument(
    "--tensorboard", action="store_true", help="Write TensorBoard events"
  )
  parser.add_argument(
    "--smoke",
    action="store_true",
    help="Small networks and short warm-ups for verification",
  )
  args = parser.parse_args()
  if args.reset_amp and args.resume is None:
    parser.error("--reset-amp requires --resume")

  cfg = load_config(args.config)
  if args.smoke:
    cfg.num_envs, cfg.iterations, cfg.rollout_steps, cfg.buffer_size = 16, 8, 8, 48
    cfg.wm_warmup, cfg.amp_warmup, cfg.curriculum_iterations = 1, 1, 3
    cfg.bptt_batch_size, cfg.bptt_horizon_start, cfg.bptt_horizon_end = 16, 2, 4
    cfg.wm.num_batches, cfg.wm.batch_size, cfg.wm.horizon = 1, 16, 5
    cfg.actor_hidden_dims = cfg.critic_hidden_dims = (64, 32)
    cfg.dynamics_hidden_dims = (64, 64)
    cfg.discriminator.hidden_dims = (64, 32)
    cfg.discriminator.batch_size, cfg.discriminator.updates = 32, 2
    cfg.expert_max_frames = 256
    cfg.log_interval, cfg.eval_interval, cfg.eval_steps = 1, 0, 30
    cfg.compile_fk = False
    cfg.dr.push_interval = (0.4, 0.8)
    cfg.ppo_epochs = 2
  for name in (
    "robot",
    "method",
    "seed",
    "num_envs",
    "iterations",
    "compile_fk",
    "replay_ratio",
    "kinematic_refresh",
    "freeze_actor_normalizer",
  ):
    value = getattr(args, name)
    if value is not None:
      setattr(cfg, name, value)
  if args.replay_ratio is not None and not cfg.uses_bptt:
    parser.error("--replay-ratio requires a BPTT method")
  cfg.dr.enabled |= args.robust
  if args.conditioned is not None:
    cfg.discriminator.velocity_conditioned = args.conditioned
  cfg.expert_sources = tuple(
    source.replace("{robot}", cfg.robot)
    for source in (args.expert_source or cfg.expert_sources)
  )
  cfg.validate()
  device = setup_device(args.device)
  seed_everything(cfg.seed)
  stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
  log_dir = args.log_dir or Path(
    "logs", "supermimic_amp", cfg.robot, f"{cfg.method}-{cfg.seed}-{stamp}"
  )
  if args.prepare_only:
    # Motion validation needs the model's names/limits and FK, but only one world.
    cfg.num_envs = 1
    cfg.dr.enabled = False
  sim = LocomotionSim(cfg, device)
  evaluation_sim = None
  try:
    expert = (
      prepare_expert(cfg, sim) if cfg.uses_amp or cfg.rsi or args.prepare_only else None
    )
    if expert is not None:
      print(
        f"[AMP] {len(expert.data)} expert transitions from {', '.join(cfg.expert_sources)}",
        flush=True,
      )
    if args.prepare_only:
      log_dir.mkdir(parents=True, exist_ok=True)
      (log_dir / "expert.json").write_text(json.dumps(expert.report, indent=2))
      return
    trainer = Trainer(cfg, sim, expert)
    if args.resume:
      trainer.load(args.resume, reset_amp=args.reset_amp)

    def assess(actor):
      nonlocal evaluation_sim
      torch_device = torch.device(device)
      devices = [torch_device] if torch_device.type == "cuda" else []
      with torch.random.fork_rng(devices=devices):
        if evaluation_sim is None:
          eval_cfg = replace(
            cfg, num_envs=min(16, cfg.num_envs), seed=cfg.seed + 1000, compile_fk=False
          )
          evaluation_sim = LocomotionSim(eval_cfg, device, evaluation=True)
        stats = evaluate(evaluation_sim, actor, cfg.eval_steps)
        if trainer.world_model is not None:
          stats.update(
            evaluate_world_model(
              evaluation_sim,
              actor,
              trainer.world_model.dynamics,
              trainer.discriminator,
              trainer.task,
              cfg.imagination_horizon,
            )
          )
        return stats

    trainer.run(
      log_dir,
      args.wandb_project,
      assess if cfg.eval_interval else None,
      duration_seconds=args.duration_hours * 3600
      if args.duration_hours is not None
      else None,
      tensorboard=args.tensorboard,
    )
  finally:
    if evaluation_sim is not None:
      evaluation_sim.env.close()
    sim.env.close()


if __name__ == "__main__":
  main()
