# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HunterOpensource/supermimic.git
git clone git@github.com:HunterOpensource/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation
- `SuperMimic-GenCoord-Hunter130-25DoF` — generalized coordinates representation
- `SuperMimic-MaxCoord-Hunter130-25DoF` — maximal coordinates representation
- `SuperMimic-GenCoord-Hunter130-29DoF` — generalized coordinates representation
- `SuperMimic-MaxCoord-Hunter130-29DoF` — maximal coordinates representation
- `SuperMimic-GenCoord-Hunter130S` — generalized coordinates representation
- `SuperMimic-MaxCoord-Hunter130S` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run-name <description>
```

Set `--runner.goal-frame-stride <n>` to sample the ten reference frames at
`t, t+n, ..., t+9n`. The default is `5`. Pass `--runner.goal-frame-stride 1`
for consecutive frames. When continuing from local weights, pass the intended
stride on the training command.

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).

## SuperMimic-AMP

SuperMimic-AMP adds velocity-conditioned locomotion for Unitree G1,
Hunter130 25DoF, Hunter130 29DoF, and Hunter130S. The actor takes proprioception
history and a torso-heading velocity command. Training supports SuperMimic BPTT
and matched PPO baselines, each with optional AMP.

```bash
uv run --no-sync python -m supermimic.scripts.train_amp --smoke --robot g1
```

See [SuperMimic-AMP training and verification](docs/supermimic_amp.md) and the
[local source analysis](docs/supermimic_amp_architecture.md).
