"""R1 fixed reference slots and heads over reusable, frozen B32 evidence."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .prafe import WINDOW_SIZE, rf_window, validate_anchors
from .prafe_v195 import (
    KERNEL_SIZE, LOCAL_CHANNELS, LOCAL_DIM, SEGMENTS, ObservationOutput,
    _backbone_window, _kernel_support, _three_segment_max, _zero_output,
)

CORE_ARMS = ("Q", "QT", "QR", "JOINT", "SYMMETRIC", "ADDITIVE")
ARMS = (*CORE_ARMS, "E2", "E1", "E3")
OFFSETS = (0, -1, 1, -3, 3, -10, 10, -15, 15)
REFERENCE_DIM = (LOCAL_DIM + 1) * 2


class Evidence(NamedTuple):
    interface: Tensor
    base: Tensor
    query: Tensor
    rf: Tensor
    centers: Tensor
    target_ok: Tensor
    source: Tensor
    sampled: Tensor
    earlier: Tensor
    eligible: Tensor
    lag: Tensor
    local_features: Tensor | None = None
    local_centers: Tensor | None = None


def reference_slots(interface, positions, live, target_ok, nominal):
    """Reference fields have shape [B,K,2], in fixed near/far order."""
    order = torch.arange(interface.shape[1], device=interface.device)
    indices = order[:, None] - torch.tensor([1, 2], device=interface.device)
    index = indices.clamp_min(0)
    exists = (indices >= 0) & interface[..., None] & interface[:, index]
    actual = live[:, index].any(-1) & exists
    last = positions.masked_fill(~live, torch.iinfo(positions.dtype).min).amax(-1)
    earlier = actual & (last[:, index] < positions[..., 0, None])
    eligible = earlier & target_ok[:, index]
    source = index.expand_as(exists).masked_fill(~exists, -1)
    lag = (nominal[..., None] - nominal[:, index]).masked_fill(~exists, 0).float()
    return source, actual, earlier, eligible, lag


@torch.no_grad()
def prepare_evidence(base, batch, anchors, *, local_offset=0, include_e3=False):
    """Never send offset anchors to the frozen Query."""
    if type(local_offset) is not int or local_offset not in OFFSETS:
        raise ValueError("Unregistered diagnostic local offset")
    if base.training or any(p.requires_grad for p in base.parameters()):
        raise ValueError("Freeze B32 parameters and evaluation mode before making evidence")
    interface = batch.interface_mask
    nominal = validate_anchors(batch, anchors)
    enc = base.encoder.encode(batch)
    query = enc.local_readout.token.masked_fill(~interface[..., None], 0)
    score = base.head(query).masked_fill(~interface, 0)
    if not torch.isfinite(query).all() or not torch.isfinite(score).all():
        raise ValueError("Non-finite B32 feature or score")
    _, positions, _, rf, live, _ = rf_window(batch, nominal + local_offset)
    rf = rf.masked_fill(~live, 0)
    centers = _kernel_support(live)
    target_ok = torch.stack([centers[..., start:end].any(-1) for start, end in SEGMENTS], -1).all(-1)
    ref = reference_slots(interface, positions, live, target_ok, nominal)
    e3 = _backbone_window(enc.backbone, positions, centers) if include_e3 else (None, None)
    return Evidence(interface, score, query, rf, centers, target_ok, *ref, *e3)


def _head(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), _zero_output(nn.Linear(hidden, 1)))


def reference_vectors(local, source, eligible):
    rows = torch.arange(local.shape[0], device=local.device)[:, None, None]
    values = local[rows, source.clamp_min(0)].masked_fill(~eligible[..., None], 0)
    return torch.cat((values, eligible[..., None].to(local.dtype)), dim=-1)


class RelationHead(nn.Module):
    """No ownership of B32. Read cached evidence or the identical online tensors."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown R1 residual arm")
        self.arm = arm
        if arm in (*CORE_ARMS[1:], "E2"):
            self.conv = nn.Conv1d(1, LOCAL_CHANNELS, KERNEL_SIZE, padding=KERNEL_SIZE // 2)
        if arm == "E3":
            self.project = nn.Linear(128, 4)
        q = 128
        sizes = {"Q": (q, 38), "QT": (q + LOCAL_DIM, 25), "QR": (q + REFERENCE_DIM, 19),
                 "JOINT": (q + LOCAL_DIM + REFERENCE_DIM, 16),
                 "SYMMETRIC": (q + LOCAL_DIM + REFERENCE_DIM, 16)}
        if arm in sizes:
            self.score = _head(*sizes[arm])
        elif arm == "ADDITIVE":
            self.target = _head(q + LOCAL_DIM, 11)
            self.context = _head(q + REFERENCE_DIM, 11)
        else:
            self.score = _zero_output(nn.Linear({"E1": WINDOW_SIZE, "E2": LOCAL_DIM, "E3": 12}[arm], 1))

    def joint_score(self, query, local, slots):
        prefix = torch.cat((query, local), dim=-1)
        result = self.score(torch.cat((prefix, slots.flatten(-2)), dim=-1))
        if self.arm == "SYMMETRIC":
            exchanged = self.score(torch.cat((prefix, slots.flip(-2).flatten(-2)), dim=-1))
            result = (result + exchanged) * .5
        return result

    def forward(self, evidence):
        e = evidence
        available = e.target_ok
        if self.arm == "Q":
            value = self.score(e.query)
            available = e.interface
        elif self.arm == "E1":
            value = self.score(e.rf)
        elif self.arm == "E3":
            if e.local_features is None or e.local_centers is None:
                raise ValueError("E3 requires online native backbone centers")
            local, available = _three_segment_max(self.project(e.local_features).relu(), e.local_centers)
            value = self.score(local)
        else:
            features = self.conv(e.rf.reshape(-1, 1, WINDOW_SIZE)).relu().transpose(1, 2)
            features = features.reshape(*e.rf.shape, LOCAL_CHANNELS)
            local, available = _three_segment_max(features, e.centers)
            if self.arm == "E2":
                value = self.score(local)
            elif self.arm == "QT":
                value = self.score(torch.cat((e.query, local), dim=-1))
            else:
                slots = reference_vectors(local, e.source, e.eligible)
                if self.arm == "QR":
                    value = self.score(torch.cat((e.query, slots.flatten(-2)), dim=-1))
                    available = e.interface
                elif self.arm == "ADDITIVE":
                    value = (self.target(torch.cat((e.query, local), dim=-1))
                             + self.context(torch.cat((e.query, slots.flatten(-2)), dim=-1)))
                else:
                    value = self.joint_score(e.query, local, slots)
        available = available & e.interface
        residual = value.squeeze(-1).masked_fill(~available, 0)
        return ObservationOutput(e.base, residual, e.base + residual, available, e.target_ok)
