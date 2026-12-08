"""Regression tests for the shared feature path and both actor objectives."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from tensordict import TensorDict

from supermimic.amp.config import AmpConfig, DiscriminatorCfg, RewardCfg
from supermimic.amp.dataset import ExpertBuffer, read_legacy_clip, resample_state
from supermimic.amp.discriminator import AmpReplay, Discriminator, style_reward
from supermimic.amp.features import AmpFeatures, heading_twist
from supermimic.amp.policy import (
  BpttAgent,
  Imagination,
  LocomotionReward,
  VelocityActor,
  ppo_advantages,
  survival_weights,
)
from supermimic.amp.rollout_graph import RolloutGraph
from supermimic.amp.simulation import DelayedTerminationManager, LocomotionSim
from supermimic.amp.trainer import Trainer
from supermimic.learners.learner_utils import _optimize_step
from supermimic.models import Dynamics, _CudaGraphNormalization, build_mlp
from supermimic.representations import create_representation

MJCF = """
<mujoco>
  <worldbody>
    <body name="root">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
      <body name="leg" pos="0.1 0 -0.2">
        <joint name="hip" axis="0 1 0"/>
        <geom type="sphere" size="0.05"/>
        <body name="foot" pos="0 0 -0.25">
          <joint name="knee" axis="0 1 0"/>
          <geom type="sphere" size="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def small_robot():
  model = mujoco.MjModel.from_xml_string(MJCF)
  fk = ForwardKinematics(
    model, torch.arange(1, 4), torch.arange(7, 9), torch.tensor([1, 2])
  )
  rep = create_representation("gencoord", 17, 2, 0.02, 4, torch.zeros(2), "proprio")
  return model, fk, rep


def state_batch(n=4):
  x = torch.zeros(n, 17)
  x[:, 2:4] = torch.tensor([0.9, 1.0])
  x[:, 7:9] = torch.tensor([0.3, -0.2])
  x[:, 9:12] = torch.tensor([0.5, -0.1, 0.03])
  x[:, 12:15] = torch.tensor([0.2, -0.4, 0.6])
  x[:, 15:] = torch.tensor([0.1, -0.2])
  return x


def test_feature_fk_matches_mujoco_and_is_yaw_translation_invariant(small_robot):
  model, fk, rep = small_robot
  features = AmpFeatures(fk, 2, conditioned=True)
  state = state_batch()
  rot = torch.tensor([math.cos(0.65), math.sin(0.65), 0.0, 0.0]).expand(4, 4)
  state[:, 3:7] = rot
  yaw = torch.tensor([math.cos(1.1), 0.0, 0.0, math.sin(1.1)]).expand(4, 4)
  shifted = state.clone()
  shifted[:, :3] = quat_apply(yaw, state[:, :3]) + torch.tensor([20.0, -15.0, 0.0])
  shifted[:, 3:7] = -quat_mul(yaw, state[:, 3:7])
  shifted[:, 9:12] = quat_apply(yaw, state[:, 9:12])
  shifted[:, 12:15] = quat_apply(yaw, state[:, 12:15])
  first, rotated = rep.represent(state), rep.represent(shifted)
  torch.testing.assert_close(features(first), features(rotated), atol=1e-6, rtol=1e-6)
  command = torch.tensor([0.4, 0.0, 0.2]).expand(4, 3)
  transition = features.transition(first, rotated, command)
  assert transition.shape == (4, 43)
  torch.testing.assert_close(transition[:, -3:], command)
  data = mujoco.MjData(model)
  data.qpos[7:] = state[0, 7:9]
  mujoco.mj_forward(model, data)
  observed = features(first[0, None])[:, -6:].reshape(2, 3)
  expected = torch.from_numpy(data.xpos[2:4] - data.xpos[1]).float()
  torch.testing.assert_close(observed, expected)
  first.requires_grad_()
  (grad,) = torch.autograd.grad(features(first)[:, -3:].sum(), first)
  assert grad[:, 10].abs().min() > 0.01


def test_heading_twist_has_finite_gradients_with_torso_vertical():
  quat = torch.tensor([[2**-0.5, 0.0, 2**-0.5, 0.0]], requires_grad=True)
  linear = torch.tensor([[0.0, 0.0, 1.0]])
  result = heading_twist(quat, linear, torch.zeros_like(linear))
  torch.testing.assert_close(result[:, :3], linear)
  assert torch.autograd.grad(result.sum(), quat)[0].isfinite().all()


def test_resample_named_joints_and_expert_buffer_never_crosses_clips(
  small_robot, tmp_path
):
  _, fk, rep = small_robot
  features = AmpFeatures(fk, 2)
  state = state_batch(3).numpy()
  state[:, 7] += np.arange(3) * 0.08
  for i in range(2):
    state[:, 0] += 10
    state[:, 2] += 0.1
    clip = {
      "fps": np.array([25]),
      "joint_names": np.array(["knee", "hip"]),
      "root_pos_w": state[:, :3],
      "root_quat_w": state[:, 3:7],
      "joint_pos": state[:, 7:9][:, ::-1],
      "root_lin_vel_w": state[:, 9:12],
      "root_ang_vel_w": state[:, 12:15],
      "joint_vel": state[:, 15:17][:, ::-1],
    }
    np.savez(tmp_path / f"walk{i}.npz", **clip)
  converted = resample_state(clip, fk.joint_names, hz=50)
  assert converted.shape == (5, 17)
  np.testing.assert_allclose(converted[:, 7], 0.3 + 0.04 * np.arange(5))
  with pytest.raises(ValueError, match="joint names"):
    resample_state(clip, ["unknown", "hip"], hz=50)
  out_of_bounds = {**clip, "joint_pos": np.full_like(clip["joint_pos"], 2.0)}
  np.savez(tmp_path / "walk-invalid.npz", **out_of_bounds)
  buffer = ExpertBuffer.build(
    (str(tmp_path / "*.npz"),),
    "walk",
    features,
    rep,
    torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]),
    20,
    0.0,
  )
  assert buffer.data.shape == (8, features.transition_dim)
  assert buffer.report[0]["rejected_joint_limits"] == 4
  torch.testing.assert_close(buffer.data[:, 0], buffer.data[:, features.state_dim])
  torch.testing.assert_close(
    buffer.data[-4:],
    features.transition(
      rep.represent(torch.from_numpy(converted[:-1])),
      rep.represent(torch.from_numpy(converted[1:])),
    ),
  )


def test_legacy_clip_uses_stored_joint_and_body_order(small_robot, tmp_path):
  model, fk, rep = small_robot
  state = state_batch(2)
  body_rows = [2, 0, 1]
  positions, orientations = [], []
  for frame in state:
    data = mujoco.MjData(model)
    data.qpos[:] = frame[:9]
    mujoco.mj_forward(model, data)
    positions.append(data.xpos[1:][body_rows])
    orientations.append(data.xquat[1:][body_rows])
  path = tmp_path / "walk.npz"
  np.savez(
    path,
    fps=50,
    joint_names=["knee", "hip"],
    joint_pos=state[:, [8, 7]].numpy(),
    joint_vel=state[:, [16, 15]].numpy(),
    body_names=["foot", "root", "leg"],
    body_pos_w=positions,
    body_quat_w=orientations,
    body_lin_vel_w=np.broadcast_to(state[:, None, 9:12].numpy(), (2, 3, 3)),
    body_ang_vel_w=np.broadcast_to(state[:, None, 12:15].numpy(), (2, 3, 3)),
  )
  sim = SimpleNamespace(
    features=AmpFeatures(fk, 2),
    robot=SimpleNamespace(body_names=["root", "leg", "foot"]),
    feature_body_rows=[1, 2],
    cfg=SimpleNamespace(robot="g1"),
    device="cpu",
  )
  with np.load(path) as data:
    converted, error = read_legacy_clip(path, data, sim)
  assert error < 1e-6
  torch.testing.assert_close(
    torch.from_numpy(resample_state(converted, fk.joint_names, 50)), state
  )


def test_expert_sampling_matches_recovery_mode_and_command():
  data = torch.tensor(
    [[1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]
  )
  expert = ExpertBuffer(data, [], recovery_mask=torch.tensor([False, False, True]))
  command = torch.tensor([[0.45, 0.0, 0.0], [0.5, 0.0, 0.0]])
  sample = expert.sample(2, torch.tensor([False, True]), command)
  torch.testing.assert_close(sample[:, 0], torch.tensor([2.0, 3.0]))
  torch.testing.assert_close(sample[:, 1:], command)


def test_amp_replay_wraps_and_discriminator_learns_with_penalty():
  torch.manual_seed(5)
  replay = AmpReplay(10, 2, "cpu")
  with pytest.raises(RuntimeError, match="Empty"):
    replay.sample(1)
  replay.insert(torch.arange(14).float().reshape(7, 2))
  replay.insert(torch.arange(14, 32).float().reshape(9, 2))
  torch.testing.assert_close(
    replay.data.sort(dim=0).values, torch.arange(12, 32).float().reshape(10, 2)
  )
  values = torch.arange(40, 72).float().reshape(16, 2)
  recovery = torch.arange(16) % 3 == 0
  replay.insert(values, recovery)
  oldest_first = (replay.cursor + torch.arange(10)) % 10
  assert replay.cursor == 2
  torch.testing.assert_close(replay.data[oldest_first], values[-10:])
  torch.testing.assert_close(replay.recovering[oldest_first], recovery[-10:])

  cfg = DiscriminatorCfg(
    hidden_dims=(16,), learning_rate=0.03, gradient_penalty_coef=1.0
  )
  d = Discriminator(2, cfg)
  opt = torch.optim.Adam(d.parameters(), lr=cfg.learning_rate)
  expert = torch.randn(32, 2) * 0.05 + 1
  policy = torch.randn(32, 2) * 0.05 - 1
  for _ in range(30):
    stats = d.update(expert, policy, opt)
  assert stats["discriminator_gradient_penalty"].isfinite()
  assert stats["discriminator_accuracy"] == 1
  assert style_reward(d(expert)).mean() > style_reward(d(policy)).mean() + 0.5


def test_amp_only_bptt_changes_actor_and_preserves_frozen_models(small_robot):
  torch.manual_seed(17)
  _, fk, rep = small_robot
  cfg = AmpConfig(
    history_length=2,
    actor_hidden_dims=(16,),
    dynamics_hidden_dims=(16,),
    reward=RewardCfg(
      tracking_lin_vel=0.0,
      tracking_ang_vel=0.0,
      alive=0.0,
      stability=0.0,
      action_rate=0.0,
      joint_limit=0.0,
      feet_slip=0.0,
    ),
  )
  features = AmpFeatures(fk, 2)
  d = Discriminator(features.transition_dim, DiscriminatorCfg(hidden_dims=(16,)))
  dynamics = Dynamics(
    rep, 2, 1, torch.ones(2), torch.zeros(2), cfg.dynamics_hidden_dims
  )
  actor = VelocityActor(12, 2, cfg)
  critic = build_mlp(rep.rep_state_dim + 3 + 1 + 2, (), 1)
  for parameter in critic.parameters():
    torch.nn.init.zeros_(parameter)
  task = LocomotionReward(
    cfg, rep.dt, 0.4, torch.tensor([[-1.0, 1.0]] * 2), features, torch.zeros(2, 3)
  )
  agent = BpttAgent(
    cfg, actor, critic, Imagination(dynamics, rep, features, d, task, noise=0.0)
  )
  start = TensorDict(
    {
      "state": state_batch(),
      "command": torch.tensor([[0.6, 0.0, 0.0]]).repeat(4, 1),
      "sim_ctx": torch.zeros(4, 1),
      "prev_action": torch.zeros(4, 2),
      "history": torch.randn(4, 2, 12),
      "encoder_bias": torch.zeros(4, 2),
    },
    batch_size=[4],
  )
  originals = [
    {k: v.clone() for k, v in module.state_dict().items()}
    for module in (actor, dynamics, d, critic)
  ]
  frames, _, stats = agent.actor_step(start, horizon=3, amp_weight=1.0)
  assert stats["actor_gradient_norm"].isfinite() and stats["actor_gradient_norm"] > 1e-7
  assert frames["reward"].min() > 0
  assert any(not torch.equal(v, originals[0][k]) for k, v in actor.state_dict().items())
  for module, original in zip((dynamics, d, critic), originals[1:], strict=True):
    assert all(torch.equal(v, original[k]) for k, v in module.state_dict().items())
    assert all(parameter.grad is None for parameter in module.parameters())


def test_bootstrap_masks_and_abort_on_bad_gradients():
  before, after = survival_weights(torch.tensor([[0.5, 1.0], [0.2, 0.0]]))
  torch.testing.assert_close(before, torch.tensor([[1.0, 1.0], [0.5, 0.0]]))
  torch.testing.assert_close(after, torch.tensor([0.4, 0.0]))
  value, next_value = torch.zeros(2, 2), torch.ones(2, 2)
  done = torch.tensor([[True, True], [False, False]])
  terminal = torch.tensor([[False, True], [False, False]])
  advantages = ppo_advantages(value, value, next_value, done, terminal, 0.9, 0.95)
  torch.testing.assert_close(advantages, torch.tensor([[0.9, 0.0], [0.9, 0.9]]))
  p = torch.nn.Parameter(torch.zeros(()))
  optimizer = torch.optim.Adam([p])
  with pytest.raises(RuntimeError, match="non-finite"):
    _optimize_step([optimizer], p.sqrt(), [p], max_norm=1.0, check_finite=True)
  assert p == 0
  assert not optimizer.state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_rollout_graph_reads_updated_weights_and_normalizer():
  norm = _CudaGraphNormalization(3)
  layer = torch.nn.Linear(3, 2)
  model = torch.nn.Sequential(norm, layer).cuda()
  rollout = RolloutGraph(model.forward, model)
  for _ in range(2):
    samples = torch.randn(16, 3, device="cuda")
    norm.update(samples)
    expected = model(samples)
    expected_grad = torch.autograd.grad(expected.square().mean(), model.parameters())
    expected = expected.detach()
    actual = rollout(samples)
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.square().mean(), model.parameters())
    torch.testing.assert_close(actual_grad, expected_grad)
    with torch.no_grad():
      layer.weight.add_(0.1)
  assert rollout.graph is not None


def test_recovery_delay_gates_imagination_and_clears_on_timeout(small_robot):
  _, fk, rep = small_robot
  cfg = AmpConfig(rsi=True, rsi_recovery_fraction=0.5, rsi_delay_steps=3)
  task = LocomotionReward(
    cfg,
    rep.dt,
    0.4,
    torch.tensor([[-1.0, 1.0]] * 2),
    AmpFeatures(fk, 2),
    torch.zeros(2, 3),
  )
  state = state_batch(2)
  state[:, 3:7] = torch.tensor([2**-0.5, 2**-0.5, 0, 0])
  cohort = torch.tensor([True, False])
  start = TensorDict(
    state=state,
    command=torch.zeros(2, 3),
    sim_ctx=torch.zeros(2, 1),
    prev_action=torch.zeros(2, 2),
    history=torch.zeros(2, 2, 12),
    encoder_bias=torch.zeros(2, 2),
    recovery_mask=cohort,
    recovery_elapsed=torch.zeros(2, dtype=torch.long),
    batch_size=[2],
  )
  imagination = Imagination(
    lambda r, a, x, c: (x, r), rep, task.features, None, task, 0.0
  )
  frames, _ = imagination.rollout(lambda h, c: torch.zeros(2, 2), start, 3, 0.0)
  torch.testing.assert_close(
    frames["done"], torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
  )
  env = SimpleNamespace(num_envs=2, device="cpu", timeout=torch.tensor([False, False]))
  manager = DelayedTerminationManager(
    TerminationManager(
      {
        "height": TerminationTermCfg(func=lambda _: torch.zeros(2, dtype=torch.bool)),
        "tilt": TerminationTermCfg(func=lambda _: torch.ones(2, dtype=torch.bool)),
        "nan": TerminationTermCfg(func=lambda _: torch.zeros(2, dtype=torch.bool)),
        "timeout": TerminationTermCfg(func=lambda env: env.timeout, time_out=True),
      },
      env,
    ),
    cohort,
    cfg.recovery_budget,
  )
  for dones in frames["done"]:
    torch.testing.assert_close(manager.compute(), dones.bool())
  manager.reset(torch.tensor([0]))
  env.timeout[0] = True
  manager.compute()
  assert manager.time_outs[0] and not manager.terminated[0]
  manager.reset(torch.tensor([0]))
  assert manager._delay_counters[0] == 0


def test_collect_keeps_terminal_masks_after_mjlab_reuses_them():
  terminal = torch.tensor([True, False])
  timeout = torch.tensor([False, True])
  env = SimpleNamespace(
    amp_push=torch.zeros(2, dtype=torch.bool),
    step=lambda _: ({}, None, terminal, timeout, {}),
  )
  sim = SimpleNamespace(
    env=env, delay=torch.tensor([False, True]), last_action=torch.zeros(2, 1)
  )
  applied, ended, truncated = LocomotionSim.step(sim, torch.ones(2, 1))
  terminal.zero_()
  timeout.zero_()
  torch.testing.assert_close(applied, torch.tensor([[1.0], [0.0]]))
  torch.testing.assert_close(ended, torch.tensor([True, False]))
  torch.testing.assert_close(truncated, torch.tensor([False, True]))


@pytest.fixture
def make_amp_trainer(small_robot):
  _, fk, rep = small_robot

  class SmallSim:
    device = "cpu"
    num_actions = 2
    min_height = 0.4
    noise = 0.0
    collision_geometry = None

    def __init__(self):
      self.rep = rep
      self.context = torch.zeros(4, 1)
      self.features = AmpFeatures(fk, 2)
      self.soft_limits = torch.tensor([[-1.0, 1.0]] * 2)
      self.sole_offsets = torch.zeros(2, 3)
      self.robot = SimpleNamespace(
        joint_names=fk.joint_names, data=SimpleNamespace(encoder_bias=torch.zeros(4, 2))
      )
      self.env = SimpleNamespace(
        amp_push=torch.zeros(4, dtype=torch.bool),
        action_manager=SimpleNamespace(
          get_term=lambda _: SimpleNamespace(target_names=fk.joint_names)
        ),
      )
      self.observations = {"full_state": state_batch()}
      self.command = torch.zeros(4, 3)
      self.last_action = torch.zeros(4, 2)

    def dynamics(self):
      return Dynamics(rep, 2, 1, torch.ones(2), torch.zeros(2), (8,))

    def sensor(self):
      return torch.zeros(4, rep.proprio_obs_dim(2))

    def task_twist(self):
      full = self.observations["full_state"]
      return self.features.heading_twist(
        rep.extract_aux_state(full), rep.represent(full)
      )

    def step(self, action):
      state = self.observations["full_state"].clone()
      state[:, 7:9] = action
      self.observations = {"full_state": state}
      self.last_action = action
      done = torch.zeros(4, dtype=torch.bool)
      return action, done, done

    def reset_done(self, done):
      assert not done.any()
      return False

  def make(anchor_weight=0.0):
    cfg = AmpConfig(
      num_envs=4,
      rollout_steps=3,
      replay_ratio=None,
      actor_anchor_weight=anchor_weight,
      actor_hidden_dims=(8,),
      critic_hidden_dims=(8,),
      discriminator=DiscriminatorCfg(hidden_dims=(8,)),
    )
    sim = SmallSim()
    expert = ExpertBuffer(torch.zeros(6, sim.features.transition_dim), [])
    return Trainer(cfg, sim, expert)

  return make


def test_bptt_amp_keeps_exploration_out_of_discriminator_replay(make_amp_trainer):
  torch.manual_seed(4)
  trainer = make_amp_trainer()
  action = trainer.actor(trainer.history, trainer.sim.command).detach()
  frames, transitions, _ = trainer.collect()
  assert trainer.deterministic_env_ids.tolist() == [0, 1]
  for frame in frames:
    torch.testing.assert_close(frame["action"][:2], action[:2])
    assert not torch.equal(frame["action"][2:], action[2:])
  assert trainer.amp_replay.size == 6
  torch.testing.assert_close(
    trainer.amp_replay.data[:6], torch.cat([pair[:2] for pair in transitions])
  )
  torch.testing.assert_close(
    trainer.replay._storage["action"][:, 0], frames[0]["action"]
  )


def test_supermimic_replay_ratio_uses_world_model_frame_budget():
  cfg = AmpConfig(num_envs=4096)
  cfg.wm.batch_size = 4096
  assert cfg.replay_ratio == 16
  cfg.validate()
  assert cfg.steps_per_update == 4
  cfg.num_envs = 8192
  assert cfg.steps_per_update == 2
  cfg.method = "ppo_amp"
  cfg.validate()
  assert cfg.steps_per_update == 24
  cfg.method = "bptt_amp"
  cfg.replay_ratio = None
  cfg.validate()
  assert cfg.steps_per_update == 24
  cfg.replay_ratio = 0
  with pytest.raises(ValueError, match="Replay ratio must be finite and positive"):
    cfg.validate()


def test_replay_ratio_warmup_waits_for_world_model_windows(make_amp_trainer):
  trainer = make_amp_trainer()
  cfg = trainer.cfg
  cfg.wm.num_batches = 1
  cfg.wm.batch_size = cfg.num_envs
  cfg.replay_ratio = cfg.wm.horizon
  for _ in range(cfg.wm.horizon - 1):
    stats = trainer.train_iteration()
    assert stats["rollout_steps"] == 1
    assert trainer.phase_start_iteration == trainer.iteration
  assert "Loss/state" in trainer.train_iteration()
  assert trainer.iteration - trainer.phase_start_iteration == 1
  assert trainer.env_steps == cfg.num_envs * trainer.iteration


def test_batched_amp_features_keep_physical_successor_at_reset(make_amp_trainer):
  trainer = make_amp_trainer()
  sim = trainer.sim
  step = sim.step
  expected = []

  def step_with_terminal(action):
    current = sim.rep.represent(sim.observations["full_state"])
    applied, terminal, timeout = step(action)
    terminal[0] = True
    successor = sim.rep.represent(sim.observations["full_state"])
    expected.append(sim.features.transition(current, successor))
    return applied, terminal, timeout.clone().zero_()

  def reset_done(done):
    sim.observations["full_state"][done, 7:9] = 1.5
    return True

  sim.step = step_with_terminal
  sim.reset_done = reset_done
  _, transitions, _ = trainer.collect()
  torch.testing.assert_close(torch.stack(transitions), torch.stack(expected))


def test_reset_amp_preserves_actor_dynamics_and_restarts_curriculum(
  make_amp_trainer, tmp_path
):
  source = make_amp_trainer()
  source.iteration = 120
  source.phase_start_iteration = 80
  torch.nn.init.constant_(source.discriminator.mlp[-1].bias, 0.9)
  torch.nn.init.constant_(source.critic[-1].bias, 1.0)
  ckpt = tmp_path / "checkpoint.pt"
  source.save(ckpt)
  target = make_amp_trainer(anchor_weight=4.0)
  target.load(ckpt, reset_amp=True)
  assert target.iteration == target.phase_start_iteration == 120
  assert (
    target.discriminator.mlp[-1].bias.item() == target.critic[-1].bias.item() == 0.0
  )
  for old, new in (
    (source.actor, target.actor),
    (source.world_model.dynamics, target.world_model.dynamics),
  ):
    for key, state in old.state_dict().items():
      torch.testing.assert_close(new.state_dict()[key], state)
  reference = target.agent.reference_actor
  assert reference is not None and all(
    not p.requires_grad for p in reference.parameters()
  )
  torch.nn.init.constant_(target.actor.mlp[-1].bias, 0.7)
  target.iteration += 3
  target.save(ckpt)
  resumed = make_amp_trainer(anchor_weight=4.0)
  resumed.load(ckpt)
  assert resumed.iteration == 123 and resumed.phase_start_iteration == 120
  torch.testing.assert_close(resumed.actor.mlp[-1].bias, target.actor.mlp[-1].bias)
  torch.testing.assert_close(
    resumed.agent.reference_actor.mlp[-1].bias, source.actor.mlp[-1].bias
  )
