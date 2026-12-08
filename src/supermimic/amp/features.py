"""A shared feature map for real, expert and differentiable imagined states."""

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from torch import nn

from supermimic.utils.gencoord_helpers import decompose_rep_state


def heading_twist(quat, linear, angular):
  """Heading-frame linear velocity, local roll/pitch rates and world yaw rate."""
  forward = quat.new_tensor([1.0, 0.0, 0.0]).expand_as(linear)
  heading = quat_apply(quat, forward)[..., :2]
  norm_sq = heading.square().sum(-1, keepdim=True)
  # Heading is undefined with the torso pointing straight up or down.
  heading = torch.where(
    norm_sq > 1e-6, heading / norm_sq.clamp_min(1e-6).sqrt(), forward[..., :2]
  )
  cos, sin = heading.unbind(-1)
  x, y, z = linear.unbind(-1)
  linear = torch.stack((cos * x + sin * y, -sin * x + cos * y, z), dim=-1)
  tilt_rates = quat_apply_inverse(quat, angular)[..., :2]
  return torch.cat((linear, tilt_rates, angular[..., 2:3]), dim=-1)


class AmpFeatures(nn.Module):
  def __init__(
    self,
    fk: ForwardKinematics,
    num_bodies: int,
    conditioned: bool = False,
    torso_index: int | None = None,
    recovery_conditioned: bool = False,
  ):
    super().__init__()
    self.fk = fk
    self.state_dim = 10 + 2 * len(fk.joint_names) + 3 * num_bodies
    self.transition_dim = 2 * self.state_dim + 3 * conditioned + recovery_conditioned
    self.conditioned = conditioned
    self.torso_index = torso_index
    self.recovery_conditioned = recovery_conditioned

  def forward(self, rep: torch.Tensor) -> torch.Tensor:
    _, _, v, w, q, dq = decompose_rep_state(rep)
    zeros = torch.zeros_like(v)
    identity = torch.cat((torch.ones_like(zeros[..., :1]), zeros), dim=-1)
    # Identity root gives local rigid-body points directly. Root tilt lives in g_b.
    pos, _, _, _ = self.fk(zeros, identity, q, zeros, zeros, dq)
    return torch.cat((rep, pos.flatten(-2)), dim=-1)

  def transition(self, rep, next_rep, command=None, recovering=None) -> torch.Tensor:
    return self.pair(self(rep), self(next_rep), command, recovering)

  def pair(self, current, successor, command=None, recovering=None) -> torch.Tensor:
    parts = (current, successor)
    if self.recovery_conditioned:
      mode = (
        torch.zeros_like(current[..., :1])
        if recovering is None
        else recovering[..., None]
      )
      parts += (mode,)
    if self.conditioned:
      if command is None:
        raise ValueError("Conditional AMP requires a velocity command")
      parts += (command,)
    return torch.cat(parts, dim=-1)

  def world_bodies(self, aux, rep):
    _, _, v, w, q, dq = decompose_rep_state(rep)
    pos, root_q = aux[..., :3], aux[..., 3:7]
    return self.fk(pos, root_q, q, quat_apply(root_q, v), quat_apply(root_q, w), dq)

  def torso_frame(self, aux, rep, bodies=None):
    if self.torso_index is None:
      _, _, v, w, _, _ = decompose_rep_state(rep)
      quat = aux[..., 3:7]
      return quat, quat_apply(quat, v), quat_apply(quat, w)
    _, quats, velocities, angular = (
      self.world_bodies(aux, rep) if bodies is None else bodies
    )
    i = self.torso_index
    return quats[..., i, :], velocities[..., i, :], angular[..., i, :]

  def heading_twist(self, aux, rep, bodies=None):
    return heading_twist(*self.torso_frame(aux, rep, bodies))

  def feet(
    self, aux: torch.Tensor, rep: torch.Tensor, sole_offsets: torch.Tensor, bodies=None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Sole marker positions and velocities, with offsets from MJCF sites."""
    body_pos, body_q, body_vel, body_w = (
      self.world_bodies(aux, rep) if bodies is None else bodies
    )
    offset = quat_apply(
      body_q[..., :2, :], sole_offsets.expand_as(body_pos[..., :2, :])
    )
    return (
      body_pos[..., :2, :] + offset,
      body_vel[..., :2, :] + torch.linalg.cross(body_w[..., :2, :], offset),
    )

  def sole_clearance(self, bodies, collision_geometry):
    """Lowest point of each foot collision hull above the flat ground."""
    points, radii = collision_geometry
    positions, rotations = bodies[:2]
    rotations = rotations[..., :2, :]
    world_up = rotations.new_tensor([0.0, 0.0, 1.0]).expand_as(rotations[..., :3])
    up_in_foot = quat_apply_inverse(rotations, world_up)
    local_z = torch.einsum("...fc,fpc->...fp", up_in_foot, points) - radii
    return positions[..., :2, 2] + local_z.amin(-1)
