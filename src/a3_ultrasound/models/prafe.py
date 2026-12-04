"""Single-RF V1.9 PRAFE readout over the existing full-waveform frontend."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from a3_ultrasound.models.integrated import A3PCCModel
from a3_ultrasound.models.losses import pcc_training_loss
from a3_ultrasound.models.pcc import LocalBaseScorer
from a3_ultrasound.schema import InterfaceBatch


HALF_WIDTH = 80
WINDOW_SIZE = 2 * HALF_WIDTH + 1
LOCAL_CHANNELS = 16
GLOBAL_WIDTH = 128
ENERGY_ARMS = ("energy-target-only", "energy-stats", "te-a")
ARMS = ("global", "local", "joint", "metadata", "t1", *ENERGY_ARMS)
ENERGY_SLOTS = 2
ENERGY_WIDTH = 3 * ENERGY_SLOTS * 5


@dataclass(frozen=True)
class OverlapGeometry:
    """Audited per-slot coordinates in original RF samples, each shaped [B,K,m].

    shift maps a target RF position to its paired reference position.
    Bounds are closed. Each relation is fixed in its source slot.
    """

    shift: Tensor
    target_start: Tensor
    target_end: Tensor
    reference_start: Tensor
    reference_end: Tensor
    eligible: Tensor


@dataclass(frozen=True)
class OverlapSettings:
    width: int
    minimum_pairs: int
    noise_scale: float

    def __post_init__(self):
        if (type(self.width) is not int or self.width < 1 or self.width > WINDOW_SIZE
                or self.width % 2 == 0):
            raise ValueError("O1 requires a positive odd width within the local window.")
        if type(self.minimum_pairs) is not int or not 1 <= self.minimum_pairs <= self.width:
            raise ValueError("O1 minimum_pairs must fit the local neighborhood.")
        if not math.isfinite(self.noise_scale) or self.noise_scale <= 0:
            raise ValueError("O1 requires a positive, finite source noise scale.")


@dataclass(frozen=True)
class EnergySettings:
    width: int
    minimum_pairs: int
    noise_scale: float

    def __post_init__(self):
        if type(self.width) is not int or self.width not in range(1, WINDOW_SIZE + 1, 2):
            raise ValueError("T-Energy requires an odd width within the target window.")
        if type(self.minimum_pairs) is not int or not 1 <= self.minimum_pairs <= self.width:
            raise ValueError("T-Energy support must fit the target neighborhood.")
        if (type(self.noise_scale) not in (int, float)
                or not math.sqrt(torch.finfo(torch.float32).tiny) <= self.noise_scale
                <= math.sqrt(torch.finfo(torch.float32).max)):
            raise ValueError("T-Energy requires a positive noise scale whose square fits in float32.")


@dataclass(frozen=True)
class PrafeOutput:
    logits: Tensor
    global_token: Tensor
    local_token: Tensor
    gains: Tensor
    support: Tensor
    energy_support: Tensor | None = None


def _segments(relative: Tensor) -> Tensor:
    """Return membership for the chronological thirds, with ties on the right."""
    boundaries = relative.new_tensor([-HALF_WIDTH / 3, HALF_WIDTH / 3])
    bins = (relative[..., None] >= boundaries).sum(-1)
    return bins[..., None, :] == torch.arange(3, device=relative.device)[:, None]


def _pool(values: Tensor, valid: Tensor, membership: Tensor) -> tuple[Tensor, Tensor]:
    """Masked mean, maximum and minimum with explicit segment support."""
    keep = membership[..., None] & valid.unsqueeze(-3)
    values = values.unsqueeze(-3)
    available = keep.any(-2)
    mean = torch.where(keep, values, 0).sum(-2) / keep.sum(-2).clamp_min(1)
    maximum = values.masked_fill(~keep, -torch.inf).amax(-2)
    minimum = values.masked_fill(~keep, torch.inf).amin(-2)
    return torch.stack((mean, maximum.masked_fill(~available, 0),
                        minimum.masked_fill(~available, 0)), dim=-1), available


def _gather_waveform(x: Tensor, mask: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    batch_index = torch.arange(x.shape[0], device=x.device).view((-1,) + (1,) * (positions.ndim - 1))
    indices = positions.long().clamp(0, x.shape[-1] - 1)
    valid = (positions >= 0) & (positions < x.shape[-1]) & mask[batch_index, indices]
    return x[batch_index, indices].masked_fill(~valid, 0), valid


def _overlap(x: Tensor, rf_mask: Tensor, positions: Tensor, target: Tensor,
             target_valid: Tensor, geometry: OverlapGeometry,
             options: OverlapSettings) -> tuple[Tensor, Tensor]:
    eligible = geometry.eligible[..., None]
    source = positions[..., None, :] + geometry.shift[..., None].double()
    source = torch.where(eligible, source, 0)
    lower, upper = source.floor(), source.ceil()
    left, left_valid = _gather_waveform(x, rf_mask, lower)
    right, right_valid = _gather_waveform(x, rf_mask, upper)
    target_positions = positions[..., None, :]
    live = (eligible & target_valid[..., None, :] & left_valid & right_valid
            & (target_positions >= geometry.target_start[..., None])
            & (target_positions <= geometry.target_end[..., None])
            & (lower >= geometry.reference_start[..., None])
            & (upper <= geometry.reference_end[..., None]))
    # Identical mappings with identical sampled support share one slot.
    # Partial overlap leaves both local support neighborhoods intact.
    if live.shape[-2] == 2:
        same_mapping = torch.isclose(geometry.shift[..., 0].double(), geometry.shift[..., 1].double(),
                                     rtol=0, atol=1e-7)
        same_support = (live[..., 0, :] == live[..., 1, :]).all(-1)
        duplicate = same_mapping & same_support
        live = torch.stack((live[..., 0, :], live[..., 1, :] & ~duplicate[..., None]), dim=-2)
    fraction = (source - lower).to(dtype=x.dtype)
    reference = torch.lerp(left, right, fraction).masked_fill(~live, 0).float()
    observed = target[..., None, :].expand_as(reference).masked_fill(~live, 0).float()

    def local_sum(value: Tensor) -> Tensor:
        flat = value.reshape(-1, 1, WINDOW_SIZE)
        return (F.avg_pool1d(flat, options.width, stride=1, padding=options.width // 2)
                .reshape_as(value) * options.width)

    count = local_sum(live.float()).round()
    count_safe = count.clamp_min(1)
    noise = options.noise_scale ** 2
    scale_a = (local_sum(observed.square()) / count_safe + noise).sqrt()
    scale_b = (local_sum(reference.square()) / count_safe + noise).sqrt()
    score = local_sum(observed * reference) / count_safe / scale_a / scale_b
    available = live & (count >= options.minimum_pairs)
    return score.masked_fill(~available, 0).transpose(-2, -1), available.transpose(-2, -1)


def validate_anchors(batch: InterfaceBatch, anchor_samples: Tensor) -> Tensor:
    interface = batch.interface_mask
    if torch.any((interface.sum(-1) < 2) | (interface.sum(-1) > 3)):
        raise ValueError("PRAFE engineering uses two or three real interfaces.")
    if anchor_samples.shape != interface.shape or not torch.isfinite(anchor_samples[interface]).all():
        raise ValueError("Provide a finite native sample anchor for every valid interface.")
    anchor = anchor_samples.double().masked_fill(~interface, 0)
    nominal = batch.interface_meta[..., 1] * batch.length_mask.sum(-1)[:, None]
    if not torch.allclose(anchor[interface], nominal[interface].double(), rtol=0, atol=1e-3):
        raise ValueError("Structural Query and native anchors disagree.")
    return anchor


def rf_window(batch: InterfaceBatch, anchor: Tensor):
    """Read the signed RF on the target window's native sample grid."""
    raw = batch.x_raw if batch.x_raw.ndim == 2 else batch.x_raw.squeeze(1)
    if raw.ndim != 2:
        raise ValueError("PRAFE requires single-channel signed RF.")
    positions = (anchor - HALF_WIDTH).ceil().long()[..., None] + torch.arange(WINDOW_SIZE, device=raw.device)
    relative = positions - anchor[..., None]
    inside = batch.interface_mask[..., None] & (relative >= -HALF_WIDTH) & (relative <= HALF_WIDTH)
    values, valid = _gather_waveform(raw, batch.length_mask, positions)
    return raw, positions, inside, values, valid & inside, _segments(relative)


def energy_statistics(values: Tensor, valid: Tensor, bins: Tensor, options: EnergySettings):
    """Return ordinary log-energy statistics, with slot j assigned to interface j."""
    power = values.float().masked_fill(~valid, 0).square()
    refs = valid.sum(-1)
    noise = options.noise_scale ** 2
    log_q2 = (power.sum(-1) / refs.clamp_min(1) + noise).log()

    def neighborhood_sum(x: Tensor) -> Tensor:
        return (F.avg_pool1d(x.flatten(0, 1).unsqueeze(1), options.width, stride=1,
                             padding=options.width // 2).reshape_as(x) * options.width)

    count = neighborhood_sum(valid.float()).round()
    log_p = (neighborhood_sum(power) / count.clamp_min(1) + noise).log()
    positions = valid & (count >= options.minimum_pairs)
    target_stats, target_has = _pool(log_p[..., None], positions[..., None], bins)

    j = torch.arange(ENERGY_SLOTS, device=values.device)
    k = torch.arange(values.shape[1], device=values.device)
    upstream = (k[:, None] > j) & (refs[:, None, :ENERGY_SLOTS] >= options.minimum_pairs)
    support = target_has & upstream[:, :, None, :]
    stats = target_stats.expand(*support.shape, 3).masked_fill(~support[..., None], 0)
    reference = log_q2[:, None, None, :ENERGY_SLOTS].expand_as(support).masked_fill(~support, 0)
    return stats, reference, support


def energy_features(stats: Tensor, reference: Tensor, support: Tensor, *, relative: bool) -> Tensor:
    """Concatenate the same measurements in absolute or relative coordinates."""
    if relative:
        stats = stats - reference[..., None]
    return torch.cat((stats, reference[..., None], support[..., None].to(stats.dtype)), dim=-1)


class PrafeModel(nn.Module):
    """Opt-in PRAFE CPU/engineering model. The factory owns the frontend."""

    def __init__(self, frontend: A3PCCModel, *, arm: str = "t1", overlap_slots: int = 0,
                 overlap_settings: OverlapSettings | None = None, energy_settings: EnergySettings | None = None):
        super().__init__()
        if arm not in ARMS or type(overlap_slots) is not int or overlap_slots not in (0, 1, 2):
            raise ValueError("Unregistered PRAFE arm or O slot count.")
        if bool(overlap_slots) != (overlap_settings is not None) or (arm == "global" and overlap_slots):
            raise ValueError("O slots require explicit options and a local readout.")
        if (arm in ENERGY_ARMS) != (energy_settings is not None):
            raise ValueError("Energy arms require explicit RF energy settings.")
        if frontend.readout_scope != "full_waveform" or frontend.backbone_adapter.output_dim != GLOBAL_WIDTH:
            raise ValueError("PRAFE requires the 128-channel full-waveform frontend.")
        self.frontend = frontend
        self.arm = arm
        self.overlap_slots = overlap_slots
        self.overlap_settings = overlap_settings
        self.energy_settings = energy_settings
        self.local_width = (159 + 12 * overlap_slots + (ENERGY_WIDTH if energy_settings else 0)
                            if arm != "global" else 0)
        self.head = LocalBaseScorer(GLOBAL_WIDTH + self.local_width, hidden_dim=32)
        if arm != "global":
            self.projection = nn.Linear(GLOBAL_WIDTH, LOCAL_CHANNELS, bias=False)
        if arm in ("t1", "joint", "metadata"):
            self.gate = nn.Linear(LOCAL_CHANNELS + 2, LOCAL_CHANNELS)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def _gain(self, local: Tensor, valid: Tensor, anchor: Tensor, interface: Tensor) -> Tensor:
        if self.arm not in ("t1", "joint", "metadata"):
            return local.new_ones((*interface.shape, LOCAL_CHANNELS))
        summary = local.masked_fill(~valid[..., None], 0).sum(-2)
        summary = summary / valid.sum(-1, keepdim=True).clamp_min(1)
        layer = torch.arange(interface.shape[1], device=local.device)
        gap = layer[:, None] - layer[None, :]
        allowed = (gap > 0) & interface[..., None] & valid.any(-1)[:, None, :]
        pair_time = ((anchor[..., None] - anchor[:, None, :]) / HALF_WIDTH).to(local.dtype)
        gap = gap.expand(*pair_time.shape).to(local.dtype)
        reference = summary[:, None, :, :].expand(*pair_time.shape, LOCAL_CHANNELS)
        if self.arm == "metadata":
            reference = torch.zeros_like(reference)
        inputs = torch.cat((reference, gap[..., None], pair_time[..., None]), dim=-1)
        inputs = inputs.masked_fill(~allowed[..., None], 0)
        if self.arm == "joint":
            count = allowed.sum(-1, keepdim=True)
            average = inputs.sum(-2) / count.clamp_min(1)
            log_gain = (math.log(2) / 2) * count * self.gate(average).tanh()
        else:
            log_factors = (math.log(2) / 2) * self.gate(inputs).tanh()
            log_gain = log_factors.masked_fill(~allowed[..., None], 0).sum(-2)
        return log_gain.exp()

    def forward(self, batch: InterfaceBatch, anchor_samples: Tensor,
                overlap: OverlapGeometry | None = None, *, mask_only: bool = False) -> PrafeOutput:
        interface = batch.interface_mask
        anchor = validate_anchors(batch, anchor_samples)
        encoded = self.frontend.encode(batch)
        token = encoded.local_readout.token
        if self.arm == "global":
            empty = token[..., :0]
            logits = self.head(token).masked_fill(~interface, 0)
            return PrafeOutput(logits, token, empty, empty, empty.bool())

        raw, positions, inside, values, raw_valid, bins = rf_window(batch, anchor)
        features, centers, feature_mask = (encoded.backbone.features, encoded.backbone.feature_centers,
                                          encoded.backbone.feature_mask)
        expected = torch.arange(features.shape[1], device=raw.device).expand_as(feature_mask)
        centers = centers.expand_as(expected)
        if features.shape[1] > raw.shape[-1] or torch.any((centers != expected) & feature_mask):
            raise ValueError("PRAFE v1.9 requires sample-aligned stride-one features.")

        idx = positions.clamp(0, features.shape[1] - 1)
        batch_idx = torch.arange(raw.shape[0], device=raw.device)[:, None, None]
        feature_valid = inside & (positions >= 0) & (positions < features.shape[1]) & feature_mask[batch_idx, idx]
        local = self.projection(features[batch_idx, idx])
        raw_stats, raw_flags = _pool(values[..., None], raw_valid[..., None], bins)
        t_stats, t_flags = _pool(local, feature_valid[..., None], bins)
        gain = self._gain(local, feature_valid, anchor, interface)
        t_stats = t_stats * gain[..., None, :, None]

        m = self.overlap_slots
        if overlap is None:
            if m:
                raise ValueError("Provide explicit O geometry and mark absent slots in eligibility.")
            o_stats = local.new_zeros((*interface.shape, 3, m, 3))
            o_flags = torch.zeros((*interface.shape, 3, m), dtype=torch.bool, device=raw.device)
        else:
            if not m or any(v.shape != (*interface.shape, m) for v in vars(overlap).values()):
                raise ValueError("O geometry must match the fixed slot layout.")
            if overlap.eligible.dtype != torch.bool:
                raise ValueError("O eligibility must be boolean.")
            for coords in (overlap.shift, overlap.target_start, overlap.target_end,
                           overlap.reference_start, overlap.reference_end):
                if not torch.isfinite(coords[overlap.eligible]).all():
                    raise ValueError("Eligible O geometry must use finite coordinates.")
            score, valid = _overlap(raw, batch.length_mask, positions, values, raw_valid,
                                    overlap, self.overlap_settings)
            o_stats, o_flags = _pool(score, valid, bins)
        if mask_only:
            o_stats = torch.zeros_like(o_stats)
        flags = torch.cat((raw_flags, t_flags[..., :1], o_flags), dim=-1)
        stats = torch.cat((raw_stats.flatten(-2), t_stats.flatten(-2), o_stats.flatten(-2)), dim=-1)
        local_token = torch.cat((stats, flags.to(stats.dtype)), dim=-1).flatten(-2)
        energy_support = None
        if self.energy_settings is not None:
            energy, reference, energy_support = energy_statistics(values, raw_valid, bins, self.energy_settings)
            if self.arm == "energy-target-only":
                reference = torch.zeros_like(reference)
            features = energy_features(energy, reference, energy_support, relative=self.arm == "te-a")
            local_token = torch.cat((local_token, features.flatten(-3)), dim=-1)
        logits = self.head(torch.cat((token, local_token), dim=-1)).masked_fill(~interface, 0)
        return PrafeOutput(logits, token, local_token, gain, flags, energy_support)


def supervision_mask(batch: InterfaceBatch) -> Tensor:
    if batch.label_mask is None:
        return batch.interface_mask
    return batch.interface_mask & batch.label_mask


def prafe_loss(output: PrafeOutput, batch: InterfaceBatch) -> Tensor | None:
    """Return the existing equal-record BCE, or skip an empty supervision batch."""
    if batch.y is None:
        return None
    mask = supervision_mask(batch)
    if not mask.any():
        return None
    return pcc_training_loss(output.logits, output.logits, batch.y, batch.interface_mask,
                             label_mask=mask, lambda_local=0).total
