"""Least-squares AMP and a real-simulation transition buffer."""

import math

import torch
from torch import nn

from supermimic.amp.config import DiscriminatorCfg
from supermimic.learners.learner_utils import _optimize_step
from supermimic.models import _CudaGraphNormalization


def style_reward(score: torch.Tensor) -> torch.Tensor:
  # Keep the style reward bounded while retaining gradients below the policy label.
  return 0.5 + torch.atan(2 * score) / math.pi


class Discriminator(nn.Module):
  def __init__(self, width: int, cfg: DiscriminatorCfg):
    super().__init__()
    self.cfg = cfg
    self.normalizer = _CudaGraphNormalization(width)
    activation = {"elu": nn.ELU, "relu": nn.ReLU, "gelu": nn.GELU}[cfg.activation]
    layers = []
    for hidden in cfg.hidden_dims:
      layers.extend((nn.Linear(width, hidden), activation()))
      width = hidden
    layers.append(nn.Linear(width, 1))
    self.mlp = nn.Sequential(*layers)
    nn.init.uniform_(self.mlp[-1].weight, -0.01, 0.01)
    nn.init.zeros_(self.mlp[-1].bias)

  def normalize(self, transitions: torch.Tensor) -> torch.Tensor:
    scale = self.normalizer.std.clamp_min(self.cfg.std_floor)
    x = (transitions - self.normalizer.mean) / scale
    return x.clamp(-self.cfg.normalize_clip, self.cfg.normalize_clip)

  def forward(self, transitions: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.normalize(transitions)).squeeze(-1)

  def update(self, expert, policy, optimizer) -> dict[str, torch.Tensor]:
    self.train().requires_grad_(True)
    with torch.no_grad():
      self.normalizer.update(torch.cat((expert, policy)))
    # Penalize the score's input gradient at real expert transitions in normalized units.
    ex = self.normalize(expert).detach().requires_grad_(True)
    po = self.normalize(policy).detach()
    ex_score, po_score = self.mlp(ex).squeeze(-1), self.mlp(po).squeeze(-1)
    (grad,) = torch.autograd.grad(ex_score.sum(), ex, create_graph=True)
    penalty = grad.square().sum(-1).mean()
    loss = 0.5 * (
      (ex_score - 1).square().mean()
      + (po_score - self.cfg.policy_target).square().mean()
    )
    loss = loss + self.cfg.gradient_penalty_coef * penalty
    norm = _optimize_step(
      [optimizer], loss, list(self.parameters()), max_norm=10.0, check_finite=True
    )
    style_gradient = 2 / (math.pi * (1 + 4 * po_score.detach().square()))
    return {
      "discriminator_loss": loss.detach(),
      "discriminator_expert_score": ex_score.detach().mean(),
      "discriminator_policy_score": po_score.detach().mean(),
      "discriminator_accuracy": 0.5
      * ((ex_score > 0).float().mean() + (po_score < 0).float().mean()),
      "discriminator_gradient_norm": norm,
      "discriminator_gradient_penalty": penalty.detach(),
      "amp_reward_saturation": (style_gradient < 0.01).float().mean(),
      "amp_style_score_gradient": style_gradient.mean(),
    }


class AmpReplay:
  """GPU transition ring. Only simulator samples are inserted by the runner."""

  def __init__(self, capacity: int, width: int, device: str):
    if min(capacity, width) <= 0:
      raise ValueError("AMP replay capacity and width must be positive")
    self.data = torch.empty(capacity, width, device=device)
    self.recovering = torch.zeros(capacity, dtype=torch.bool, device=device)
    self.cursor = self.size = 0

  @torch.no_grad()
  def insert(
    self, transitions: torch.Tensor, recovering: torch.Tensor | None = None
  ) -> None:
    if transitions.ndim != 2 or transitions.shape[1] != self.data.shape[1]:
      raise ValueError("Invalid AMP transition shape")
    if recovering is not None and recovering.shape != transitions.shape[:1]:
      raise ValueError("Recovery labels must match the AMP transitions")
    capacity = len(self.data)
    values = transitions[-capacity:]
    start = self.cursor + len(transitions) - len(values)
    slots = (torch.arange(len(values), device=self.data.device) + start) % capacity
    self.data[slots] = values
    self.recovering[slots] = False if recovering is None else recovering[-capacity:]
    self.cursor = (self.cursor + len(transitions)) % capacity
    self.size = min(capacity, self.size + len(values))

  def sample(self, count: int, *, with_recovery: bool = False):
    if self.size == 0:
      raise RuntimeError("Empty AMP replay")
    rows = torch.randint(self.size, (count,), device=self.data.device)
    transitions = self.data[rows]
    return (transitions, self.recovering[rows]) if with_recovery else transitions
