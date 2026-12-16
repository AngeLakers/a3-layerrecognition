"""Masked pointwise supervision. No label-derived quantity enters inference."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .models.prafe_v196 import CORE, NO_RAW, OPTIONAL


@dataclass(frozen=True)
class Terms:
    mask: Tensor
    factor: Tensor
    bce: Tensor
    per_slot: Tensor

    def loss(self):
        keep = self.mask.any(-1)
        return self.per_slot.sum(-1)[keep].mean() if keep.any() else None


def fit_masses(y, reliable, interface):
    """Sum original and half-weighted I3 masses over *presentations*, per class."""
    if (interface.shape != y.shape or reliable.shape != y.shape or y.ndim != 2 or y.shape[1] != 3
            or reliable.dtype != bool or interface.dtype != bool):
        raise ValueError("Expected aligned three-slot fitting metadata")
    mask = reliable & interface
    if not np.isin(y[mask], (0, 1)).all():
        raise ValueError("Invalid reliable label")
    take = interface.all(1) & mask[:, 2]
    scale = 1 / mask.sum(1).clip(min=1)
    hard = mask[:, :2].all(1) & (y[:, :2] == 1).all(1)
    half = scale * np.where(hard, 0.5, 1.)
    return np.array([[w[take & (y[:, 2] == label)].sum() for label in (0, 1)]
                     for w in (scale, half)], dtype=np.float64)


def class_multipliers(masses):
    """Return [negative, positive] factors or block C-B alone if a class is absent."""
    m = np.asarray(masses, dtype=np.float64)
    if m.shape != (2, 2) or not np.isfinite(m).all() or (m < 0).any():
        raise ValueError("Invalid I3 weight masses")
    if (m == 0).any():
        return None
    share = m / m.sum(1, keepdims=True)
    return (share[0] / share[1]).tolist()


def supervision(logits, batch, available, arm, factors=None) -> Terms:
    if arm not in (*CORE, *OPTIONAL, NO_RAW):
        raise ValueError("Unknown arm")
    real = batch.interface_mask
    if (available.dtype != torch.bool or available.shape != real.shape or logits.shape != real.shape
            or (available & ~real).any() or (arm != "L" and not torch.equal(available, real))):
        raise ValueError("Only L may drop incomplete targets")
    if batch.y is None or batch.label_mask is None:
        raise ValueError("Supervision requires explicit truth and reliability")
    mask = batch.label_mask & real & available
    y = batch.y.masked_fill(~mask, 0)
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Invalid supervised state")
    if (arm == "C-B") != (factors is not None):
        raise ValueError("Only C-B requires both fit-side class factors")
    w = mask.to(logits.dtype)
    if arm in OPTIONAL and y.size(1) >= 3:
        hard = mask[:, :3].all(-1) & (y[:, :2] == 1).all(-1) & (real.sum(-1) == 3)
        w[:, 2] *= 1 - .5 * hard.to(w.dtype)
        if arm == "C-B":
            ratio = logits.new_tensor(factors)
            if ratio.shape != (2,) or not torch.isfinite(ratio).all() or (ratio <= 0).any():
                raise ValueError("C-B needs two finite positive fit-side factors")
            w[:, 2] *= ratio[y[:, 2]]
    safe = logits.masked_fill(~mask, 0)
    bce = F.binary_cross_entropy_with_logits(safe, y.to(logits.dtype), reduction="none")
    bce = bce.masked_fill(~mask, 0)
    # A half-weighted slot is still one reliable slot, even for a 110 or 111 point.
    factor = w / mask.sum(-1, keepdim=True).clamp_min(1)
    return Terms(mask, factor, bce, factor * bce)
