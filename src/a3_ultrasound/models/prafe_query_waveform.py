"""Opt-in query-conditioned signed RF readout. No experiment runner or data access.

The end-to-end classifier needs only a batch and frozen sample positions. The
optional separate correction consumes *already fitted*, out-of-board forecasts.
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from a3_ultrasound.models.prafe import (
    GLOBAL_WIDTH, HALF_WIDTH, _gather_waveform, validate_anchors,
)
from a3_ultrasound.models.prafe_v194 import Learning
from a3_ultrasound.models.prafe_v195 import KERNEL_SIZE, LOCAL_CHANNELS
from a3_ultrasound.schema import InterfaceBatch


@dataclass(frozen=True)
class WaveformReadout:
    logits: Tensor
    global_logits: Tensor
    token: Tensor
    attention: Tensor
    window: Tensor
    live: Tensor
    centers: Tensor
    fractional_offset: Tensor


def aligned_windows(batch: InterfaceBatch, anchor: Tensor) -> tuple[Tensor, Tensor]:
    """Interpolate within the native +/-80 support, never across padded samples."""
    raw = batch.x_raw
    if raw.ndim == 3 and raw.shape[1] == 1:
        raw = raw.squeeze(1)
    if raw.ndim != 2 or raw.shape != batch.length_mask.shape:
        raise ValueError("Expected one signed RF trace per record")
    offset = torch.arange(1 - HALF_WIDTH, HALF_WIDTH, device=raw.device)
    x = anchor[..., None] + offset
    lo, hi = x.floor(), x.ceil()
    a, left = _gather_waveform(raw, batch.length_mask, lo)
    b, right = _gather_waveform(raw, batch.length_mask, hi)
    valid = left & right & batch.interface_mask[..., None]
    y = torch.lerp(a, b, (x - lo).to(raw.dtype)).masked_fill(~valid, 0)
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite observation in an active RF window")
    return y, valid


class QueryWaveformReader(nn.Module):
    """One shared 128-D decision token. No energy, IQ or pooled-statistic input."""

    def __init__(self, options, *, query_guided: bool = True):
        super().__init__()
        if options["token_dim"] != GLOBAL_WIDTH or options["local_base_hidden_dim"] != 32:
            raise ValueError("Use the registered 128-D InceptionTime / 32-D decision head")
        self.global_model = Learning(options)
        self.local = nn.Conv1d(1, LOCAL_CHANNELS, KERNEL_SIZE, bias=False)
        self.value = nn.Linear(LOCAL_CHANNELS, GLOBAL_WIDTH, bias=False)
        self.query_guided = query_guided
        if query_guided:
            self.score = nn.Linear(GLOBAL_WIDTH, LOCAL_CHANNELS, bias=False)
        else:
            # Control: 2040 vs 2048 scoring weights. Identical local values and head.
            self.score = nn.Sequential(
                nn.Linear(LOCAL_CHANNELS, 120, bias=False), nn.GELU(),
                nn.Linear(120, 1, bias=False),
            )

    def encode_window(self, y: Tensor) -> Tensor:
        # Keep signed input on the common measurement scale. No per-window scaling.
        z = F.gelu(self.local(y.reshape(-1, 1, y.size(-1))))
        return z.transpose(1, 2).reshape(*y.shape[:-1], -1, LOCAL_CHANNELS)

    def pool(self, q: Tensor, z: Tensor, centers: Tensor) -> tuple[Tensor, Tensor]:
        if self.query_guided:
            score = (self.score(q).unsqueeze(-2) * z).sum(-1) / math.sqrt(LOCAL_CHANNELS)
        else:
            score = self.score(z).squeeze(-1)
        valid = centers.any(-1, keepdim=True)
        score = score.masked_fill(~centers, -torch.inf).masked_fill(~valid, 0)
        weight = score.softmax(-1).masked_fill(~centers, 0)
        update = self.value((z * weight[..., None]).sum(-2))
        return torch.where(valid, q + update, q), weight

    def read(self, batch: InterfaceBatch, anchors: Tensor) -> WaveformReadout:
        active = batch.interface_mask
        anchor = validate_anchors(batch, anchors)
        q = self.global_model.encoder.encode(batch).local_readout.token
        q = q.masked_fill(~active[..., None], 0)
        y, live = aligned_windows(batch, anchor)
        centers = live.unfold(-1, KERNEL_SIZE, 1).all(-1)
        token, attention = self.pool(q, self.encode_window(y), centers)
        logits = self.global_model.head(token).masked_fill(~active, 0)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite waveform decision")
        return WaveformReadout(
            logits, self.global_model.head(q).masked_fill(~active, 0),
            token, attention, y, live, centers, anchor - anchor.round(),
        )

    def forward(self, batch: InterfaceBatch, anchors: Tensor) -> Tensor:
        return self.read(batch, anchors).logits


@dataclass(frozen=True)
class ReferencePair:
    """External R0 and R3 predictions, [record, target, 159], in the same RF units.

    Source identities and row alignment must be verified before constructing a
    pair. This low-level score operation cannot infer provenance from tensors.
    """
    mean: Tensor
    conditional: Tensor
    upstream_valid: Tensor


@dataclass(frozen=True)
class CorrectionOutput:
    logits: Tensor
    base_logits: Tensor
    contrast: Tensor
    valid: Tensor


class FrozenReferenceContrast(nn.Module):
    """Stage two, separate from end-to-end classification. Only beta is trained."""

    def __init__(self, reader: QueryWaveformReader, *, raw_distance: bool = False):
        super().__init__()
        if reader.training or any(p.requires_grad for p in reader.parameters()):
            raise ValueError("Supply a separately frozen, eval-mode reader")
        self.reader = reader
        self.raw_distance = raw_distance
        self.beta = nn.Parameter(reader.value.weight.new_zeros(()))

    def train(self, mode=True):
        super().train(mode)
        self.reader.eval()
        return self

    @torch.no_grad()
    def _contrast(self, batch: InterfaceBatch, anchors: Tensor, pair: ReferencePair):
        base = self.reader.read(batch, anchors)
        y = base.window
        if (pair.upstream_valid.shape != y.shape[:-1] or pair.upstream_valid.dtype != torch.bool
                or pair.upstream_valid.device != y.device):
            raise ValueError("Invalid reference mask")
        # A reference needs *every* earlier window, disjoint from the target
        # including both interpolation neighbours. A weak target stays eligible.
        complete = base.live.all(-1) & batch.interface_mask
        available = complete & y.ne(0).any(-1)
        reach = HALF_WIDTH - 1
        previous_end = (anchors.double() + reach).ceil().cummax(dim=1).values
        first = (anchors.double() - reach).floor()
        eligible = pair.upstream_valid & complete
        eligible[:, 0] = False
        eligible[:, 1:] &= available[:, :-1].cumprod(1).bool() & (previous_end[:, :-1] < first[:, 1:])
        for wave in (pair.mean, pair.conditional):
            if wave.shape != y.shape or wave.dtype != y.dtype or wave.device != y.device:
                raise ValueError("Incompatible reference grid, dtype or device")
            if not torch.isfinite(wave[eligible]).all():
                raise ValueError("Nonfinite valid reference")
        delta = torch.zeros_like(base.logits)
        if eligible.any():
            def embed(wave):
                w = wave[eligible]
                return w if self.raw_distance else self.reader.encode_window(w).flatten(1)

            target = embed(y)
            d0 = (target - embed(pair.mean)).square().mean(-1)
            d3 = (target - embed(pair.conditional)).square().mean(-1)
            delta[eligible] = d0 - d3
        return base.logits, delta, eligible

    def forward(self, batch: InterfaceBatch, anchors: Tensor, pair: ReferencePair) -> CorrectionOutput:
        base, delta, valid = self._contrast(batch, anchors, pair)
        logits = torch.where(valid, base + self.beta * delta, base)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite corrected logit")
        return CorrectionOutput(logits, base, delta, valid)
