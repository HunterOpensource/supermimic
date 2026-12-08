"""Read named, retargeted mjlab motions and build adjacent control-rate pairs."""

import glob
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from mjlab.asset_zoo import robots
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS, load_clip
from scipy.spatial.transform import Rotation, Slerp

from supermimic.amp.features import AmpFeatures
from supermimic.representations import StateRepresentation
from supermimic.utils.gencoord_helpers import decompose_state

ROOT_FIELDS = {
  "root_pos_w": "body_pos_w",
  "root_quat_w": "body_quat_w",
  "root_lin_vel_w": "body_lin_vel_w",
  "root_ang_vel_w": "body_ang_vel_w",
}


def default_expert_sources(robot: str) -> tuple[str, ...]:
  workspace = Path(__file__).resolve().parents[4]
  legacy_name = "hunter130s_29dof" if robot == "hunter130s" else robot
  local = workspace / "data" / "hunter_amp" / legacy_name / "amp"
  legacy = workspace / "motion_data_npz" / "hunter_amp" / legacy_name / "amp"
  retargeted = workspace / "amp" / "src" / "assets" / "motions" / robot / "amp"
  # The current 25/29-DoF assets require the re-exported Hunter motions.
  candidates = (
    (retargeted, local, legacy)
    if robot in {"hunter130_25dof", "hunter130_29dof"}
    else (local, legacy, retargeted)
  )
  for path in candidates:
    if any(path.rglob("*.npz")):
      return (str(path),)
  raise FileNotFoundError(
    f"No expert motions for {robot} in {candidates}; use --expert-source"
  )


def read_legacy_clip(path, data, sim, alternate_bodies=()):
  """Read a full-body export and check its named layout against the robot's FK."""
  fk = sim.features.fk
  body_names = list(sim.robot.body_names)
  body_positions = data["body_pos_w"]
  if body_positions.ndim != 3 or body_positions.shape[2] != 3:
    raise ValueError(f"{path}: invalid body_pos_w shape {body_positions.shape}")
  count = body_positions.shape[1]
  if "body_names" in data:
    body_names = data["body_names"].tolist()
  elif count != len(body_names) and sim.cfg.robot == "hunter130_25dof":
    if not alternate_bodies:
      spec = robots.get_hunter130_29dof_robot_cfg().spec_fn()
      alternate_bodies = tuple(
        body.name for body in spec.bodies if body.name != "world"
      )
    body_names = alternate_bodies
  if len(body_names) != count or len(set(body_names)) != count:
    raise ValueError(f"{path}: invalid body names for {sim.cfg.robot}")
  source_indices = {name: row for row, name in enumerate(body_names)}
  try:
    root = source_indices[sim.robot.body_names[0]]
    rows = [source_indices[sim.robot.body_names[i]] for i in sim.feature_body_rows]
  except KeyError as exc:
    raise ValueError(
      f"{path}: missing body {exc.args[0]!r} for {sim.cfg.robot}"
    ) from exc
  source = {key: data[key] for key in ("fps", "joint_pos", "joint_vel")}
  source["joint_names"] = (
    data["joint_names"] if "joint_names" in data else np.asarray(fk.joint_names)
  )
  for key, old_key in ROOT_FIELDS.items():
    bodies = body_positions if old_key == "body_pos_w" else data[old_key]
    if bodies.ndim != 3 or bodies.shape[1] != count:
      raise ValueError(f"{path}: {old_key} body count differs from {sim.cfg.robot}")
    source[key] = bodies[:, root]
  full = resample_state(source, fk.joint_names, float(source["fps"].item()))
  if len(full) < 2:
    raise ValueError(f"{path}: expected at least two frames")
  sample = np.linspace(0, len(full) - 1, min(128, len(full)), dtype=np.int64)
  positions, _, _, _ = fk(
    *decompose_state(torch.as_tensor(full[sample], device=sim.device))
  )
  expected = torch.as_tensor(body_positions[sample][:, rows], device=sim.device)
  error = (positions - expected).norm(dim=-1).max().item()
  if not np.isfinite(error) or error > 0.003:
    raise ValueError(f"{path}: FK mismatch {error:.5f} m for {sim.cfg.robot}")
  source["robot"] = np.asarray(sim.cfg.robot)
  return source, error


def iter_clips(
  sources: tuple[str, ...],
  include: str,
  robot: str | None = None,
  legacy_loader: Callable | None = None,
) -> Iterator[tuple[str, dict]]:
  """Yield selected NPZ or packed clips. Large packed sources stay memory mapped."""
  selected = re.compile(include)
  seen: set[Path] = set()
  for pattern in sources:
    matches = sorted(glob.glob(str(Path(pattern).expanduser()), recursive=True))
    if not matches:
      raise FileNotFoundError(f"No motion sources matching {pattern!r}")
    paths = []
    for path in map(Path, matches):
      if path.is_dir() and not (path / "motion_ends.npy").is_file():
        paths.extend(sorted(path.rglob("*.npz")))
      else:
        paths.append(path)
    for path in paths:
      if path.resolve() in seen:
        continue
      seen.add(path.resolve())
      if path.is_dir():
        ends = np.load(path / "motion_ends.npy", allow_pickle=False)
        names = json.loads((path / "motion_names.json").read_text())
        joint_names = json.loads((path / "joint_names.json").read_text())
        fps = np.load(path / "fps.npy", allow_pickle=False)
        arrays = {
          key: np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
          for key in MOTION_FIELDS
        }
        if (
          not len(ends)
          or np.any(np.diff(ends, prepend=0) <= 0)
          or any(len(values) != ends[-1] for values in arrays.values())
        ):
          raise ValueError(f"Invalid packed motion boundaries in {path}")
        for name, start, end in zip(names, np.r_[0, ends[:-1]], ends, strict=True):
          if selected.search(name):
            yield (
              name,
              {
                **{key: values[start:end] for key, values in arrays.items()},
                "joint_names": joint_names,
                "fps": fps,
              },
            )
      elif path.suffix == ".npz" and selected.search(path.stem):
        with np.load(path, allow_pickle=False) as metadata:
          if robot and "robot" in metadata and metadata["robot"].item() != robot:
            raise ValueError(
              f"{path}: file is tagged {metadata['robot'].item()}, expected {robot}"
            )
          fields = set(metadata.files)
          if (
            legacy_loader is not None
            and not set(ROOT_FIELDS) <= fields
            and set(ROOT_FIELDS.values()) <= fields
          ):
            clip, _ = legacy_loader(path, metadata)
            yield path.stem, clip
            continue
        yield path.stem, load_clip(str(path))


def resample_state(data: dict, joint_names: list[str], hz: float) -> np.ndarray:
  """Reorder named joints, validate shape, and align the frame period to 1/hz."""
  names = np.asarray(data["joint_names"]).tolist()
  if len(names) != len(set(names)) or set(names) != set(joint_names):
    raise ValueError(f"Expert joint names do not match robot: {names}")
  indices = [names.index(name) for name in joint_names]
  fps = float(np.asarray(data["fps"]).item())
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError(f"Invalid source FPS {fps}")
  n = len(data["joint_pos"])
  widths = (3, 4, 3, 3, len(names), len(names))
  blocks = {}
  for field, width in zip(MOTION_FIELDS, widths, strict=True):
    x = np.asarray(data[field], dtype=np.float32)
    if x.shape != (n, width) or not np.isfinite(x).all():
      raise ValueError(f"Invalid {field}, expected finite {(n, width)}")
    blocks[field] = x[:, indices] if field in {"joint_pos", "joint_vel"} else x
  quaternion = blocks["root_quat_w"]
  norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
  if np.any(norm < 1e-6):
    raise ValueError("Motion contains zero root quaternion")
  blocks["root_quat_w"] = quaternion / norm
  if n > 1 and not np.isclose(fps, hz, rtol=0, atol=1e-5):
    duration = (n - 1) / fps
    source = np.arange(n) / fps
    target = np.arange(int(np.floor(duration * hz + 1e-9)) + 1) / hz
    target = np.minimum(target, duration)
    for field, x in blocks.items():
      if field == "root_quat_w":
        rotations = Rotation.from_quat(x, scalar_first=True)
        blocks[field] = Slerp(source, rotations)(target).as_quat(scalar_first=True)
      else:
        blocks[field] = np.stack([np.interp(target, source, col) for col in x.T], -1)
  order = (
    "root_pos_w",
    "root_quat_w",
    "joint_pos",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_vel",
  )
  return np.concatenate([blocks[key] for key in order], axis=-1, dtype=np.float32)


class ExpertBuffer:
  def __init__(
    self,
    data: torch.Tensor,
    report: list[dict],
    rsi_states: torch.Tensor | None = None,
    rsi_recovery_states: torch.Tensor | None = None,
    recovery_mask: torch.Tensor | None = None,
  ):
    self.data = data
    self.report = report
    self.rsi_states = rsi_states
    self.rsi_recovery_states = rsi_recovery_states
    if recovery_mask is None:
      recovery_mask = torch.zeros(len(data), dtype=torch.bool, device=data.device)
    self.locomotion_indices = (~recovery_mask).nonzero().flatten()
    self.recovery_indices = recovery_mask.nonzero().flatten()

  @torch.no_grad()
  def sample(
    self,
    size: int,
    recovering: torch.Tensor | None = None,
    command: torch.Tensor | None = None,
  ) -> torch.Tensor:
    # Match the recovery mix of the policy batch. For conditional AMP choose
    # nearby motion speeds, then give both classes exactly the same command.
    shape = (size, 32 if command is not None else 1)
    locomotion = self.locomotion_indices
    recovery = self.recovery_indices
    pool = locomotion if len(locomotion) else recovery
    rows = pool[torch.randint(len(pool), shape, device=self.data.device)]
    if recovering is not None and len(locomotion) and len(recovery):
      recovery_rows = recovery[
        torch.randint(len(recovery), shape, device=self.data.device)
      ]
      rows = torch.where(recovering[:, None], recovery_rows, rows)
    if command is None:
      return self.data[rows[:, 0]]
    speeds = self.data[:, -3:][rows]
    nearest = (speeds - command[:, None]).square().sum(-1).argmin(-1, keepdim=True)
    if recovering is not None:
      nearest = nearest.masked_fill(recovering[:, None], 0)
    matched = self.data[rows.gather(1, nearest).squeeze(1)]
    matched[:, -3:] = command
    return matched

  @classmethod
  @torch.no_grad()
  def build(
    cls,
    sources: tuple[str, ...],
    include: str,
    features: AmpFeatures,
    rep: StateRepresentation,
    joint_limits: torch.Tensor,
    max_frames: int,
    limit_margin: float,
    robot: str | None = None,
    legacy_loader: Callable | None = None,
  ) -> "ExpertBuffer":
    pairs, report, rsi_chunks, recovery_chunks, recovery_masks = [], [], [], [], []
    for name, clip in iter_clips(sources, include, robot, legacy_loader):
      is_recovery = re.search(r"(?i)fall|recovery|get_?up", name) is not None
      try:
        states = resample_state(clip, features.fk.joint_names, 1.0 / rep.dt)
      except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
      # Cap the number of pairs per clip across its full time span. A sampled
      # successor is always one control step away, even with sparse sampling.
      n = min(max_frames, len(states) - 1)
      if n <= 0:
        continue
      idx = np.linspace(0, len(states) - 2, n, dtype=np.int64)
      accepted = []
      for chunk in np.array_split(idx, (n + 4095) // 4096):
        state = torch.as_tensor(
          np.stack((states[chunk], states[chunk + 1]), axis=1),
          device=joint_limits.device,
        )
        q = state[..., 7 : 7 + rep.num_joints]
        valid = (
          (q >= joint_limits[:, 0] - limit_margin)
          & (q <= joint_limits[:, 1] + limit_margin)
        ).all(dim=(-1, -2))
        state = state[valid]
        if not len(state):
          continue
        rep_state = rep.represent(state)
        f = features(rep_state)
        command = None
        if features.conditioned:
          aux = rep.extract_aux_state(state)
          command = features.heading_twist(aux, rep_state)[..., [0, 1, 5]].mean(1)
        mode = torch.full(
          (len(state),), is_recovery, dtype=torch.bool, device=state.device
        )
        accepted.append(features.pair(f[:, 0], f[:, 1], command, mode))
        (recovery_chunks if is_recovery else rsi_chunks).append(state[:, 0])
      rows = (
        torch.cat(accepted)
        if accepted
        else joint_limits.new_empty((0, features.transition_dim))
      )
      speeds = rows[:, -3:] if features.conditioned else rows[:, [4, 5, 9]]
      vx, vy, wz = speeds.unbind(-1)
      linear = torch.stack((vx, vy), -1).norm(dim=-1)
      counts = {
        "standing": (linear < 0.12) & (wz.abs() < 0.25),
        "slow": (linear >= 0.12) & (linear < 0.5),
        "normal": (linear >= 0.5) & (linear < 1.05),
        "fast": linear >= 1.05,
        "backward": vx < -0.15,
        "lateral": vy.abs() > 0.2,
        "turning": wz.abs() > 0.35,
      }
      report.append(
        {
          "name": name,
          "pairs": len(rows),
          "rejected_joint_limits": n - len(rows),
          "coverage_pairs": dict(
            zip(counts, torch.stack(list(counts.values())).sum(1).tolist(), strict=True)
          ),
        }
      )
      if len(rows):
        pairs.append(rows)
        recovery_masks.append(
          torch.full((len(rows),), is_recovery, dtype=torch.bool, device=rows.device)
        )
    if not pairs:
      raise ValueError(
        "No valid expert transitions; check sources, filter and joint limits"
      )
    return cls(
      torch.cat(pairs),
      report,
      torch.cat(rsi_chunks) if rsi_chunks else None,
      torch.cat(recovery_chunks) if recovery_chunks else None,
      torch.cat(recovery_masks),
    )
