"""Privileged Go2 foot forces from the Isaac Sim 4.2 contact tensors."""

import torch


def sum_contact_patches(forces, counts, starts):
    """Sum the packed world-axis forces for each sensor/filter pair."""
    counts = counts.long()
    capacity = forces.shape[0]
    # Empty ranges may carry arbitrary offsets. Clamp against the PhysX buffer
    # capacity in case the reporter truncated a range.
    starts = torch.where(counts > 0, starts.long(), 0).clamp(0, capacity)
    ends = (starts + counts).clamp(max=capacity)
    # Mask unfilled parts of the buffer before taking cumulative sums.
    boundaries = torch.zeros(capacity + 1, dtype=torch.long, device=forces.device)
    ones = torch.ones_like(starts).flatten()
    boundaries.scatter_add_(0, starts.flatten(), ones)
    boundaries.scatter_add_(0, ends.flatten(), -ones)
    filled = boundaries.cumsum(0)[:-1] > 0
    forces = forces.masked_fill(~filled[:, None], 0)
    prefix = torch.cat((forces.new_zeros(1, 3), forces.cumsum(0, dtype=torch.float64)), dim=0)
    return (prefix[ends] - prefix[starts]).to(forces.dtype)
