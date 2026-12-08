"""Record fixed-command (vx, vy, wz) locomotion videos with tracking metrics.

Loads an AMP velocity-actor checkpoint, holds a body-frame twist command fixed
for every environment step, renders the primary environment offscreen, and
writes one mp4 per command plus a metrics JSON summarizing tracking accuracy,
achieved velocity and falls across all parallel environments.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
from pathlib import Path

import mediapy as media
import torch

from supermimic.amp.config import AmpConfig, update_config
from supermimic.amp.policy import history_step
from supermimic.amp.simulation import LocomotionSim
from supermimic.amp.trainer import make_actor, seed_everything
from supermimic.scripts.train_utils import setup_device

DEFAULT_COMMANDS = (
  # Forward/backward speed sweep.
  (-0.6, 0.0, 0.0),
  (-0.3, 0.0, 0.0),
  (0.0, 0.0, 0.0),
  (0.3, 0.0, 0.0),
  (0.6, 0.0, 0.0),
  (1.0, 0.0, 0.0),
  (1.4, 0.0, 0.0),
  # Lateral speed sweep.
  (0.0, -0.4, 0.0),
  (0.0, -0.2, 0.0),
  (0.0, 0.2, 0.0),
  (0.0, 0.4, 0.0),
  # Turn-in-place yaw-rate sweep.
  (0.0, 0.0, -1.0),
  (0.0, 0.0, -0.5),
  (0.0, 0.0, 0.5),
  (0.0, 0.0, 1.0),
  # Combined commands.
  (0.5, 0.0, 0.5),
  (0.5, 0.0, -0.5),
  (1.0, 0.0, 1.0),
  (0.5, 0.3, 0.0),
)


def parse_command(text: str) -> tuple[float, float, float]:
  values = tuple(float(x) for x in text.split(","))
  if len(values) != 3:
    raise argparse.ArgumentTypeError("expected vx,vy,wz")
  return values


def command_name(cmd: tuple[float, float, float]) -> str:
  return f"vx{cmd[0]:+.2f}_vy{cmd[1]:+.2f}_wz{cmd[2]:+.2f}"


class DeployedAmpPolicy:
  """Run a hunter_deploy amp.onnx in place of the checkpoint actor.

  The deployed graph takes one flattened ``[history_length, 96]`` observation
  whose frames are ``gyro(3), gravity(3), command(3), joint_pos_rel, joint_vel,
  previous action`` and returns raw actions. Its stand pose and action scales
  match this environment's, so the output applies directly as an env action and
  the standard history feedback stays deployment-faithful.
  """

  def __init__(self, path: Path, num_joints: int, device: str):
    import onnxruntime as ort

    self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    self.input_name = self.session.get_inputs()[0].name
    self.output_name = self.session.get_outputs()[0].name
    self.frame_size = 9 + 3 * num_joints
    self.device = device

  def eval(self):
    return self

  @torch.no_grad()
  def __call__(self, history: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    batch, length, _ = history.shape
    frames = torch.cat(
      (
        history[..., 3:6],
        history[..., 0:3],
        command[:, None].expand(-1, length, -1),
        history[..., 6:],
      ),
      -1,
    )
    obs = frames.reshape(batch, -1).to(torch.float32).cpu().numpy()
    (action,) = self.session.run([self.output_name], {self.input_name: obs})
    return torch.tensor(action, device=self.device)


def attach_renderer(sim: LocomotionSim, args) -> None:
  """Enable env.render() with an offscreen camera tracking the robot root."""
  from mjlab.viewer import OffscreenRenderer, ViewerConfig

  viewer_cfg = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    width=args.width,
    height=args.height,
    distance=args.distance,
    elevation=args.elevation,
    azimuth=args.azimuth,
    max_extra_envs=args.extra_envs,
  )
  renderer = OffscreenRenderer(
    model=sim.env.sim.mj_model,
    cfg=viewer_cfg,
    scene=sim.env.scene,
    sim_model=sim.env.sim.model,
    expanded_fields=sim.env.sim.expanded_fields,
  )
  renderer.initialize()
  sim.env._offline_renderer = renderer
  sim.env.render_mode = "rgb_array"


@torch.no_grad()
def run_command(sim, actor, cmd, steps: int, writer) -> dict:
  """Roll out one fixed command; optionally stream frames into a video writer."""
  actor.eval()
  cfg, device = sim.cfg, sim.device
  cmd_t = torch.tensor(cmd, device=device).repeat(cfg.num_envs, 1)
  sim.observations, _ = sim.env.reset(seed=cfg.seed)
  sim.last_action.zero_()
  history = sim.sensor()[:, None].repeat(1, cfg.history_length, 1)
  env_ids = torch.arange(cfg.num_envs, device=device)
  errors, achieved = [], []
  falls = timeouts = completed = completed_steps = 0
  episode_lengths = torch.zeros_like(env_ids)
  if writer is not None:
    writer.add_image(sim.env.render())
  for _ in range(steps):
    sim.command[:] = cmd_t
    _, terminal, timeout = sim.step(actor(history, cmd_t))
    ended = terminal | timeout
    motion = sim.task_twist()[:, [0, 1, 5]]
    errors.append((motion - cmd_t).square())
    achieved.append(motion)
    falls += int(terminal.sum())
    timeouts += int(timeout.sum())
    completed += int(ended.sum())
    episode_lengths += 1
    completed_steps += int((episode_lengths * ended).sum())
    episode_lengths.masked_fill_(ended, 0)
    if writer is not None:
      writer.add_image(sim.env.render())
    sim.reset_done(ended)
    sensor = sim.sensor()
    history = torch.where(
      ended[:, None, None], sensor[:, None], history_step(history, sensor)
    )
  tracking = torch.stack(errors)
  motion = torch.stack(achieved)
  return {
    "command": list(cmd),
    "steps": steps,
    "physics_seconds": steps * cfg.num_envs * sim.rep.dt,
    "velocity_tracking_rmse": float(tracking[..., :2].sum(-1).mean().sqrt()),
    "yaw_tracking_rmse": float(tracking[..., 2].mean().sqrt()),
    "mean_achieved_velocity": motion[..., :2].mean((0, 1)).tolist(),
    "mean_achieved_yaw_rate": float(motion[..., 2].mean()),
    "falls": falls,
    "timeouts": timeouts,
    "completed_episodes": completed,
    "fall_rate": falls / completed if completed else None,
    "episode_length_steps": completed_steps / completed if completed else None,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument(
    "--deploy-onnx",
    type=Path,
    help="Drive the rollout with a hunter_deploy amp.onnx instead of the actor",
  )
  parser.add_argument("--output-dir", type=Path, default=Path("video"))
  parser.add_argument(
    "--command",
    type=parse_command,
    action="append",
    metavar="VX,VY,WZ",
    help="Body-frame command to test; repeatable. Defaults to a full sweep",
  )
  parser.add_argument(
    "--steps", type=int, default=650, help="Control steps per command"
  )
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--seed", type=int, default=1000)
  parser.add_argument("--device")
  parser.add_argument("--no-video", action="store_true", help="Metrics only")
  parser.add_argument("--width", type=int, default=640)
  parser.add_argument("--height", type=int, default=480)
  parser.add_argument("--distance", type=float, default=3.2)
  parser.add_argument("--elevation", type=float, default=-20.0)
  parser.add_argument("--azimuth", type=float, default=60.0)
  parser.add_argument(
    "--extra-envs",
    type=int,
    default=0,
    help="Neighboring environments rendered for context (0 = single robot)",
  )
  args = parser.parse_args()
  commands = args.command or list(DEFAULT_COMMANDS)

  ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
  cfg = AmpConfig()
  update_config(cfg, ckpt["config"])
  cfg.num_envs = args.num_envs
  cfg.seed = args.seed
  cfg.compile_fk = False
  # Fixed commands are written into the command buffer every step; keep the
  # manager from zeroing or rewriting entries for standing/forward envs.
  cfg.standing_fraction = 0.0
  cfg.forward_fraction = 0.0
  limits = torch.tensor((cfg.lin_x, cfg.lin_y, cfg.yaw))
  for cmd in commands:
    values = torch.tensor(cmd)
    if bool(((values < limits[:, 0]) | (values > limits[:, 1])).any()):
      raise ValueError(f"Command {cmd} outside training ranges {limits.tolist()}")
  if min(cfg.num_envs, args.steps) < 1:
    raise ValueError("Expected positive env and step counts")

  device = setup_device(args.device)
  seed_everything(cfg.seed)
  sim = LocomotionSim(cfg, device, evaluation=True)
  try:
    if (
      list(sim.robot.joint_names) != ckpt["joint_names"]
      or list(sim.env.action_manager.get_term("joint_pos").target_names)
      != ckpt["action_names"]
      or sim.rep.dt != ckpt["dt"]
    ):
      raise ValueError("Checkpoint and environment joint orders or control dt differ")
    if args.deploy_onnx:
      policy = DeployedAmpPolicy(args.deploy_onnx, len(sim.robot.joint_names), device)
    else:
      actor = make_actor(cfg, sim).eval()
      actor.load_state_dict(ckpt["actor"])
      policy = actor
    record_video = not args.no_video
    if record_video:
      import shutil

      if shutil.which("ffmpeg") is None:
        import imageio_ffmpeg

        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
      attach_renderer(sim, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for cmd in commands:
      path = None
      if record_video:
        path = args.output_dir / f"{cfg.robot}_{cfg.method}_{command_name(cmd)}.mp4"
        with media.VideoWriter(
          path, (args.height, args.width), fps=1.0 / sim.rep.dt
        ) as writer:
          stats = run_command(sim, policy, cmd, args.steps, writer)
      else:
        stats = run_command(sim, policy, cmd, args.steps, None)
      stats["video"] = str(path) if path is not None else None
      results.append(stats)
      rmse = stats["velocity_tracking_rmse"]
      yaw = stats["yaw_tracking_rmse"]
      print(
        f"{command_name(cmd)}  lin_rmse={rmse:.3f} m/s  yaw_rmse={yaw:.3f} rad/s"
        f"  falls={stats['falls']}/{stats['completed_episodes']}"
        + (f"  -> {path.name}" if path is not None else "")
      )
    report = {
      "checkpoint": str(args.checkpoint),
      "deploy_onnx": str(args.deploy_onnx) if args.deploy_onnx else None,
      "robot": cfg.robot,
      "method": cfg.method,
      "training_seed": ckpt["config"]["seed"],
      "training_env_steps": ckpt["env_steps"],
      "training_wall_seconds": ckpt["wall_seconds"],
      "eval_seed": cfg.seed,
      "num_envs": cfg.num_envs,
      "steps_per_command": args.steps,
      "commands": results,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {metrics_path}")
  finally:
    sim.env.close()


if __name__ == "__main__":
  main()
