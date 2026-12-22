"""v1.9.6 single-condition readout. Only the explicit reference is directional."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .prafe import EnergySettings, GLOBAL_WIDTH, HALF_WIDTH, PrafeModel, validate_anchors
from .prafe_query_waveform import QueryWaveformReader, aligned_windows
from .prafe_v194 import Learning, frontend
from .prafe_v195 import LOCAL_CHANNELS, NUM_SEGMENTS
from ..schema import InterfaceBatch

N = 2 * HALF_WIDTH - 1
D = 2 * LOCAL_CHANNELS * NUM_SEGMENTS
CORE = ("L", "B32", "B1", "W-Q", "Q", "S", "C")
OPTIONAL = ("C-W", "C-B")
NO_RAW = "C-NR"  # separate from the historical matrix and the weak-supervision arms
NEW_HEADS = ("L", "Q", "S", "C", *OPTIONAL, NO_RAW)


@dataclass(frozen=True)
class Readout:
    logits: Tensor
    available: Tensor
    complete: Tensor
    source: Tensor
    window: Tensor
    live: Tensor
    context: Tensor
    score: Tensor
    attention: Tensor
    mean: Tensor
    pooled: Tensor
    gain: Tensor
    raw_term: Tensor
    value_term: Tensor


def signed_segments(response: Tensor) -> Tensor:
    """[B,K,129,16] -> [B,K,3,43,32] in temporal, then +/- order."""
    pair = torch.cat((F.relu(response), F.relu(-response)), dim=-1)
    return pair.unflatten(-2, (NUM_SEGMENTS, 43))


def upstream_mask(complete: Tensor) -> Tensor:
    # Axes [record, target k, source j]. A missing target never receives a gain.
    index = torch.arange(complete.size(1), device=complete.device)
    earlier = index[:, None] > index[None, :]
    return earlier & complete.unsqueeze(1) & complete.unsqueeze(2)


def condition_summary(mean: Tensor, source: Tensor, *, self_condition: bool) -> Tensor:
    """Only the content path into W is detached. S and C use identical eligibility."""
    summary = mean.detach()
    count = source.sum(-1, keepdim=True)
    if self_condition:
        return summary.masked_fill(count == 0, 0)
    return (summary[:, None] * source[..., None]).sum(-2) / count.clamp_min(1)


def modulate(pooled: Tensor, gain: Tensor) -> Tensor:
    # Identical multipliers for all three segments, both signs.
    return (pooled.unflatten(-1, (NUM_SEGMENTS, 2, LOCAL_CHANNELS))
            * gain[..., None, None, :]).flatten(-3)


class ConditionalReader(nn.Module):
    """Create from a newly initialized W-Q. L registers no encoder or score layer."""

    def __init__(self, options, arm: str):
        super().__init__()
        if arm not in NEW_HEADS:
            raise ValueError("Unknown conditional readout")
        if (options["backbone_norm"], options["relative_time_scale"],
                options["relative_time_attention"], options["canonical_per_trace"]) != (
                    "group8", "fixed80", True, False):
            raise ValueError("Expected the registered group8, position2, fixed80 Query")
        self.arm = arm
        original = QueryWaveformReader(options)
        self.encoder = None if arm == "L" else original.global_model.encoder
        self.head = original.global_model.head
        self.local = original.local
        self.score = None if arm == "L" else original.score
        self.value = nn.Linear(N + D, GLOBAL_WIDTH, bias=False)
        if arm == NO_RAW:
            # Draw exactly C's initialization, then keep only the pooled columns.
            # No bypass parameters or optimizer state survive in this reader.
            self.value.weight = nn.Parameter(self.value.weight[:, N:].detach().contiguous())
            self.value.in_features = D
        self.gate = None
        if arm not in ("Q", "L"):
            self.gate = nn.Linear(D, LOCAL_CHANNELS, bias=False)
            nn.init.zeros_(self.gate.weight)

    _anchors = staticmethod(validate_anchors)

    def gains(self, mean: Tensor, source: Tensor) -> Tensor:
        if self.gate is None:
            return mean.new_ones((*mean.shape[:2], LOCAL_CHANNELS))
        c = condition_summary(mean, source, self_condition=self.arm == "S")
        return 1 + 0.5 * self.gate(c).tanh()

    def read(self, batch: InterfaceBatch, anchors: Tensor) -> Readout:
        active = batch.interface_mask
        anchor = self._anchors(batch, anchors)
        if not torch.equal(active, torch.arange(active.size(1), device=active.device)
                           < active.sum(1, keepdim=True)):
            raise ValueError("Expected consecutive real interfaces")
        if ((anchor[:, 1:] <= anchor[:, :-1]) & active[:, 1:]).any():
            raise ValueError("Interface anchors must be ordered")
        raw = batch.x_raw.squeeze(1) if batch.x_raw.ndim == 3 else batch.x_raw
        if raw.shape != batch.length_mask.shape or not torch.isfinite(
                raw.masked_fill(~batch.length_mask, 0)).all():
            raise ValueError("Expected a finite single-channel observation")
        window, live = aligned_windows(batch, anchor)
        complete = live.all(-1) & active
        x = window.masked_fill(~complete[..., None], 0)
        flat = x.reshape(-1, 1, N)
        base = conv = self.local(flat)
        source = upstream_mask(complete)
        reference = None
        if getattr(self, "adaptive", None) is not None:
            conv, reference = self.adaptive(flat, conv, source)
        u = conv.transpose(1, 2).reshape(*active.shape, -1, LOCAL_CHANNELS)
        z = signed_segments(u)
        mean = z.mean(-2).flatten(-2)
        if self.encoder is None:
            context = x.new_zeros((*active.shape, GLOBAL_WIDTH))
            score = x.new_zeros((*active.shape, u.size(-2)))
            available = complete
        else:
            context = self.encoder.encode(batch).local_readout.token.masked_fill(~active[..., None], 0)
            # Match W-Q kernel layout and reduction order down to float32 rounding.
            keys = F.gelu(conv).transpose(1, 2).reshape_as(u)
            score = (self.score(context).unsqueeze(-2) * keys).sum(-1) / math.sqrt(LOCAL_CHANNELS)
            available = active
        by_segment = score.unflatten(-1, (NUM_SEGMENTS, 43))
        attention = (0.5 / 43 + 0.5 * by_segment.softmax(-1)).masked_fill(~complete[..., None, None], 0)
        local_values = getattr(self, "local_values", None)
        if local_values == "G-Key" and reference is not None:
            base_values = signed_segments(base.transpose(1, 2).reshape_as(u))
            pooled = (attention[..., None] * base_values).sum(-2).flatten(-2)
        else:
            pooled = mean if self.encoder is None else (attention[..., None] * z).sum(-2).flatten(-2)
            if local_values == "G-P" and reference is not None:
                # Replace the uniform half with base values, retaining both gradients.
                pooled = pooled + (0.5 * (reference - mean)).masked_fill(~complete[..., None], 0)
        gain = self.gains(mean if reference is None else reference, source)
        value_term = F.linear(modulate(pooled, gain), self.value.weight[:, -D:])
        if self.arm == NO_RAW:
            raw_term = torch.zeros_like(value_term)  # diagnostic slot only
            fused = context + value_term
        else:
            raw_term = F.linear(x, self.value.weight[:, :N])
            fused = context + raw_term + value_term
        logits = self.head(fused).masked_fill(~available, 0)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite readout")
        return Readout(logits, available, complete, source, window, live, context, score,
                       attention, mean, pooled, gain, raw_term, value_term)

    def forward(self, batch: InterfaceBatch, anchors: Tensor) -> Tensor:
        return self.read(batch, anchors).logits

    @torch.no_grad()
    def interventions(self, out: Readout) -> dict[str, Tensor]:
        """Keep the identical input, query and weights for each frozen comparison."""
        if self.training or self.encoder is None:
            raise ValueError("Use an eval-mode full reader")
        g, r, v = out.context, out.raw_term, out.value_term
        w = self.value.weight[:, -D:]
        variants = dict(no_raw=g + v, no_value=g + r, no_local=g,
                        unit_gain=g + r + F.linear(out.pooled, w),
                        uniform=g + r + F.linear(modulate(out.mean, out.gain), w),
                        no_global_residual=r + v)
        result = {key: self.head(h).masked_fill(~out.available, 0) for key, h in variants.items()}
        if not all(torch.isfinite(t).all() for t in result.values()):
            raise ValueError("Nonfinite frozen comparison")
        return result


def build_reader(options, arm: str, energy: EnergySettings | None = None):
    """Call setup(seed) before each build. All common modules start identically."""
    if arm == "B32":
        return Learning(options)
    if arm == "B1":
        if energy is None:
            raise ValueError("B1 needs energy settings from this panel's fit boards")
        return PrafeModel(frontend(options), arm="energy-target-only", energy_settings=energy)
    if arm == "W-Q":
        return QueryWaveformReader(options)
    return ConditionalReader(options, arm)


def decision(model, batch, anchors):
    """Return scores and usable slots. Only L may abstain on real interfaces."""
    if isinstance(model, ConditionalReader):
        out = model.read(batch, anchors)
        return out.logits, out.available
    if isinstance(model, Learning):
        logits = model(batch)
    elif isinstance(model, PrafeModel):
        logits = model(batch, anchors).logits
    elif isinstance(model, QueryWaveformReader):
        logits = model(batch, anchors)
    else:
        raise TypeError("Unknown v1.9.6 reader")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite baseline logit")
    return logits, batch.interface_mask
