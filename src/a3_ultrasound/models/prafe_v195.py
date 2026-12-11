"""Frozen B32 and v1.9.5 interface-level residual readouts."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from a3_ultrasound.models.backbone import BackboneOutput
from a3_ultrasound.models.prafe import WINDOW_SIZE, rf_window, supervision_mask, validate_anchors
from a3_ultrasound.models.prafe_v194 import Learning, branch_loss
from a3_ultrasound.schema import InterfaceBatch


KERNEL_SIZE = 31
LOCAL_CHANNELS = 16
NUM_SEGMENTS = 3
# Match the floor/ceil bins of adaptive_max_pool1d. With 161 points,
# neighboring bins deliberately share the boundary indices 53 and 107.
SEGMENTS = tuple(
    (i * WINDOW_SIZE // NUM_SEGMENTS, ((i + 1) * WINDOW_SIZE + NUM_SEGMENTS - 1) // NUM_SEGMENTS)
    for i in range(NUM_SEGMENTS)
)
LOCAL_DIM = LOCAL_CHANNELS * len(SEGMENTS)
ARMS = ("E0", "E1", "E2", "E3", "E4", "E5")


@dataclass(frozen=True)
class ReferenceSupport:
    """Masks indexed by [batch, target, reference]."""

    candidate: Tensor
    before_target: Tensor
    eligible: Tensor


@dataclass(frozen=True)
class ObservationOutput:
    base_logit: Tensor
    residual_logit: Tensor
    logit: Tensor
    residual_available: Tensor
    target_available: Tensor | None = None
    references: ReferenceSupport | None = None


def _kernel_support(live: Tensor) -> Tensor:
    radius = KERNEL_SIZE // 2
    return F.pad(live, (radius, radius), value=False).unfold(-1, KERNEL_SIZE, 1).all(-1)


def _three_segment_max(features: Tensor, support: Tensor) -> tuple[Tensor, Tensor]:
    """Pool [B,K,161,C] using fixed positions and real centers only."""
    pooled = []
    available = []
    for start, end in SEGMENTS:
        valid = support[..., start:end]
        has_support = valid.any(-1)
        values = features[..., start:end, :].masked_fill(~valid[..., None], -torch.inf)
        pooled.append(values.amax(-2).masked_fill(~has_support[..., None], 0))
        available.append(has_support)
    complete = torch.stack(available, dim=-1).all(-1)
    vector = torch.cat(pooled, dim=-1).masked_fill(~complete[..., None], 0)
    return vector, complete


def _backbone_window(
    backbone: BackboneOutput, positions: Tensor, support: Tensor
) -> tuple[Tensor, Tensor]:
    """Read features at exact native centers, allowing offsets and missing centers."""
    features = backbone.features
    batch_size, time_steps, _ = features.shape
    centers = backbone.feature_centers
    if centers.ndim == 1:
        centers = centers.expand(batch_size, -1)
    # Padded or masked centers can be zero anywhere. Exclude them before the lookup.
    center_dtype = torch.promote_types(centers.dtype, positions.dtype)
    if not center_dtype.is_floating_point:
        center_dtype = torch.float64
    known = centers.to(center_dtype).masked_fill(~backbone.feature_mask, torch.inf)
    sorted_centers, feature_indices = known.sort(dim=-1, stable=True)
    query = positions.flatten(1).to(center_dtype).contiguous()
    ranks = torch.searchsorted(sorted_centers, query).clamp_max(time_steps - 1)
    matched = sorted_centers.gather(1, ranks).reshape_as(positions)
    indices = feature_indices.gather(1, ranks).reshape_as(positions)
    rows = torch.arange(batch_size, device=positions.device)[:, None, None]
    valid = support & backbone.feature_mask[rows, indices] & (matched == positions)
    return features[rows, indices].masked_fill(~valid[..., None], 0), valid


def _aggregate_references(
    local: Tensor, positions: Tensor, live: Tensor, usable: Tensor, interface: Tensor
) -> tuple[Tensor, ReferenceSupport]:
    order = torch.arange(interface.shape[-1], device=interface.device)
    candidate = (order[:, None] > order[None, :]) & interface[..., :, None] & interface[..., None, :]
    # The nominal target start is the first native position, even for a clipped target.
    last_live = positions.masked_fill(~live, torch.iinfo(positions.dtype).min).amax(-1)
    before_target = candidate & live.any(-1)[:, None, :] & (
        last_live[:, None, :] < positions[..., 0][:, :, None]
    )
    eligible = before_target & usable[:, None, :]
    count = eligible.sum(-1, keepdim=True)
    summed = torch.where(eligible[..., None], local[:, None, :, :], 0).sum(-2)
    return summed / count.clamp_min(1), ReferenceSupport(candidate, before_target, eligible)


def _zero_output(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ObservationFusion(nn.Module):
    """Use a loaded Learning instance as the frozen B32 for this arm."""

    def __init__(self, base: Learning, arm: str = "E0") -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown v1.9.5 arm: {arm}")
        self.arm = arm
        self.base = base.requires_grad_(False).eval()
        if arm == "E1":
            self.residual_head = _zero_output(nn.Linear(WINDOW_SIZE, 1))
        elif arm in {"E2", "E4", "E5"}:
            self.rf_conv = nn.Conv1d(1, LOCAL_CHANNELS, KERNEL_SIZE, padding=KERNEL_SIZE // 2)
            if arm == "E2":
                self.residual_head = _zero_output(nn.Linear(LOCAL_DIM, 1))
            else:
                self.residual_head = nn.Sequential(
                    nn.Linear(LOCAL_DIM + 128 + LOCAL_DIM + 1, 16),
                    nn.ReLU(),
                    _zero_output(nn.Linear(16, 1)),
                )
        elif arm == "E3":
            channels = self.base.encoder.backbone_adapter.output_dim
            self.feature_projection = nn.Linear(channels, 4)
            self.residual_head = _zero_output(nn.Linear(4 * len(SEGMENTS), 1))

    def train(self, mode: bool = True) -> "ObservationFusion":
        super().train(mode)
        self.base.eval()
        return self

    def _encode_rf(self, rf: Tensor, support: Tensor) -> tuple[Tensor, Tensor]:
        features = self.rf_conv(rf.reshape(-1, 1, WINDOW_SIZE)).relu()
        features = features.transpose(1, 2).reshape(*rf.shape, LOCAL_CHANNELS)
        return _three_segment_max(features, support)

    def forward(self, batch: InterfaceBatch, anchors: Tensor) -> ObservationOutput:
        interface = batch.interface_mask
        anchors = validate_anchors(batch, anchors)
        with torch.no_grad():
            encoded = self.base.encoder.encode(batch)
            token = encoded.local_readout.token.masked_fill(~interface[..., None], 0)
            if not torch.isfinite(token).all():
                raise ValueError("Nonfinite active context")
            base_logit = self.base.head(token).masked_fill(~interface, 0)
        if self.arm == "E0":
            return ObservationOutput(
                base_logit, torch.zeros_like(base_logit), base_logit, torch.zeros_like(interface)
            )
        _, positions, _, rf, live, _ = rf_window(batch, anchors)
        rf = rf.masked_fill(~live, 0)
        support = _kernel_support(live)
        references = None
        if self.arm == "E1":
            features = rf
            usable = torch.stack(
                [support[..., start:end].any(-1) for start, end in SEGMENTS], dim=-1
            ).all(-1)
        elif self.arm in {"E2", "E4", "E5"}:
            features, usable = self._encode_rf(rf, support)
            if self.arm != "E2":
                mean, references = _aggregate_references(features, positions, live, usable, interface)
                has_reference = references.eligible.any(-1, keepdim=True)
                target = features if self.arm == "E5" else torch.zeros_like(features)
                features = torch.cat((target, token, mean, has_reference.to(token.dtype)), dim=-1)
        else:
            local, local_support = _backbone_window(encoded.backbone, positions, support)
            features, usable = _three_segment_max(self.feature_projection(local).relu(), local_support)
        available = interface if self.arm == "E4" else interface & usable
        residual = self.residual_head(features).squeeze(-1).masked_fill(~available, 0)
        return ObservationOutput(
            base_logit, residual, base_logit + residual, available, usable, references
        )


def observation_loss(output: ObservationOutput, batch: InterfaceBatch) -> Tensor | None:
    """Optimize the deployed score, including fallback slots in the record denominator."""
    if batch.y is None or not (supervision_mask(batch) & output.residual_available).any():
        return None
    return branch_loss(output.logit, batch, batch.interface_mask)
