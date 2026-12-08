"""CUDA graphs for differentiable rollouts with checked optimizer steps."""

from collections.abc import Callable

import torch
from torch import nn

from supermimic.learners.learner_utils import graph_state
from supermimic.learners.wm_learner import WorldModelLearner


class _RolloutModule(nn.Module):
  def __init__(self, fn: Callable, trainable: nn.Module):
    super().__init__()
    self.fn = fn
    self.trainable = trainable

  def forward(self, *args):
    return self.fn(*args)


class RolloutGraph:
  """Capture a fixed-shape rollout's forward and backward, outside the optimizer.

  The caller runs backward before the next forward. Subsequent replays reuse the
  output storage. Module parameters and buffers used by the graph are updated
  in place during training.
  """

  def __init__(self, fn: Callable, trainable: nn.Module, *frozen: nn.Module):
    self.fn = fn
    self.trainable = trainable
    self.modules = (trainable, *frozen)
    self.graph = None
    self.signature = None

  def __call__(self, *args: torch.Tensor):
    device = args[0].device
    if device.type != "cuda" or not torch.is_grad_enabled():
      return self.fn(*args)
    signature = (
      tuple((x.shape, x.dtype, x.device, x.requires_grad) for x in args),
      tuple(t.data_ptr() for t in graph_state(self.modules, ())),
    )
    if self.graph is None:
      static_args = tuple(
        x.detach().clone().requires_grad_(x.requires_grad) for x in args
      )
      with (
        torch.cuda.device(device),
        torch.random.fork_rng(devices=[device]),
        torch.autocast("cuda", enabled=False, cache_enabled=False),
      ):
        self.graph = torch.cuda.make_graphed_callables(
          _RolloutModule(self.fn, self.trainable), static_args
        )
      self.signature = signature
    if signature != self.signature:
      return self.fn(*args)
    return self.graph(*args)


class AmpWorldModelLearner(WorldModelLearner):
  def __init__(self, dynamics, representation, cfg, device, *, cuda_graphs: bool):
    super().__init__(dynamics, representation, cfg, device, eager_checked=True)
    if cuda_graphs:
      self._compiled_rollout = RolloutGraph(self._rollout, dynamics)
