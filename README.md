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

Available task IDs

- `SuperMimic-GenCoord-Hunter130` — generalized coordinates representation
- `SuperMimic-MaxCoord-Hunter130` — maximal coordinates representation
- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

### Train a world model and policy

Hunter130 requires a reference motion. From the `supermimic` directory, set
`MOTION` to a training NPZ for the 25-joint model.
Motion files are supplied separately.

```bash
MOTION=/path/to/hunter130/taichi_1.npz
CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-Hunter130 --motion-file "$MOTION" \
  --runner.run-name hunter130-taichi
```

The [motion loader](https://github.com/HunterOpensource/mjlab_research/blob/main/src/mjlab/tasks/tracking/mdp/commands.py)
checks joint names and order. Training NPZ files contain `fps`, `joint_names`,
`joint_pos`, `joint_vel`, `root_pos_w`, `root_quat_w`, `root_lin_vel_w` and
`root_ang_vel_w`. The playback NPZ files in `hunter_sim` lack the velocity fields.

For multiple clips with the same frame rate, pass a quoted glob such as
`--motion-file '/path/to/hunter130/*.npz'`. To use a W&B artifact instead,
replace `--motion-file "$MOTION"` with `--registry-name <artifact>`.
G1 tasks have a default registry motion.

Set `--runner.goal-frame-stride <n>` to sample the ten reference frames at
`t, t+n, ..., t+9n`. The default is `5`. Pass `--runner.goal-frame-stride 1`
for consecutive frames. When continuing from local weights, pass the intended
stride on the training command.

### Policy compatibility

The motion goal now includes the reference anchor position for each of the
ten frames. For Hunter130, this adds 30 inputs. With `--runner.actor-obs proprio`
and a history length of one, the motion ONNX input `obs` grows from 641 to 671
values. The `rep_state` actor also receives the previous action.

Train a new actor when upgrading from the previous layout. Before deploying a
new export, make sure the runtime supplies `motion_anchor_pos_ref` between
`command` and `motion_anchor_ori_b` in the order listed in the ONNX metadata.

### Play back a trained model

For a run trained on a local clip, use the same task ID and motion file.
Replace `ENTITY/PROJECT/RUN_ID` with your W&B run path.

```bash
uv run src/supermimic/scripts/play.py \
  SuperMimic-GenCoord-Hunter130 --motion-file "$MOTION" \
  --wandb-path ENTITY/PROJECT/RUN_ID
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
