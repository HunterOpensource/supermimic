"""Convert local sibling amp/csv_to_npz.py exports into named SuperMimic clips."""

import argparse
import glob
from pathlib import Path

import numpy as np
import torch

from supermimic.amp.config import ROBOTS, AmpConfig
from supermimic.amp.dataset import read_legacy_clip
from supermimic.amp.simulation import LocomotionSim
from supermimic.scripts.train_utils import setup_device


@torch.no_grad()
def convert_legacy(path: Path, sim: LocomotionSim, output: Path, alternate_bodies=()):
  """Validate the sibling exporter layout against this exact robot's FK."""
  with np.load(path, allow_pickle=False) as data:
    source, error = read_legacy_clip(path, data, sim, alternate_bodies)
  target = output / path.name
  if target.exists():
    raise FileExistsError(target)
  np.savez_compressed(target, **source)
  return len(source["joint_pos"]), error


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", choices=ROBOTS, default="g1")
  parser.add_argument(
    "--source", action="append", required=True, help="Legacy NPZ file or quoted glob"
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device")
  args = parser.parse_args()
  paths: set[Path] = set()
  for source in args.source:
    matches = glob.glob(str(Path(source).expanduser()), recursive=True)
    if not matches:
      parser.error(f"No files matching {source}")
    paths.update(Path(name).resolve() for name in matches)
  args.output.mkdir(parents=True, exist_ok=True)
  names = [path.name for path in paths]
  if len(set(names)) != len(names) or any(
    (args.output / name).exists() for name in names
  ):
    parser.error("Output clip basenames must be unique and absent from the destination")
  sim = LocomotionSim(
    AmpConfig(robot=args.robot, num_envs=1), setup_device(args.device), evaluation=True
  )
  try:
    for path in sorted(paths):
      frames, error = convert_legacy(path, sim, args.output)
      print(f"{path.name}: {frames} frames, FK max error {error:.6f} m")
  finally:
    sim.env.close()


if __name__ == "__main__":
  main()
