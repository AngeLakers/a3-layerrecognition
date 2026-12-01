"""Load explicit O1 geometry and audit its support on signed RF."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from a3_ultrasound.models.prafe import (
    HALF_WIDTH, OverlapGeometry, OverlapSettings, _overlap, rf_window, validate_anchors,
)


@dataclass(frozen=True)
class O1Slot:
    path_id: str
    reference_id: str
    arrival: float
    reference_center: float
    target_start: float
    target_end: float
    reference_start: float
    reference_end: float
    support_source: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in
               (self.path_id, self.reference_id, self.support_source)):
            raise ValueError("O1 slots require path, RF reference and support provenance.")
        coordinates = (self.arrival, self.reference_center, self.target_start,
                       self.target_end, self.reference_start, self.reference_end)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
               for value in coordinates):
            raise ValueError("O1 coordinates must be finite, nonnegative native sample positions.")
        if (not self.target_start <= self.arrival <= self.target_end
                or not self.reference_start <= self.reference_center <= self.reference_end):
            raise ValueError("O1 bounds must contain their arrival and reference center.")

    @property
    def shift(self):
        return self.reference_center - self.arrival


class O1Manifest:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        self.sha256 = sha256(raw).hexdigest()
        if data["version"] != "a3-prafe-o1-geometry-v1" or data["purpose"] not in ("diagnostic", "reviewed"):
            raise ValueError("Unregistered O1 manifest version or purpose.")
        self.fold = data["fold"]
        self.timebase_sha256 = data["source_timebase_sha256"]
        self.purpose = data["purpose"]
        self.slots = data["slots"]
        if type(self.slots) is not int or self.slots not in (1, 2):
            raise ValueError("O1 requires one or two fixed source slots.")
        if not isinstance(data["settings_source"], str) or not data["settings_source"].strip():
            raise ValueError("O1 settings require provenance.")
        self.settings = OverlapSettings(**data["settings"])
        self.boards = {}
        for board, row in data["boards"].items():
            targets = row["targets"]
            if len(targets) not in (2, 3) or any(len(target) != self.slots for target in targets):
                raise ValueError(f"O1 slot layout differs from the manifest for {board}.")
            reason = row["missing_reason"]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("O1 board entries require a reason for blank slots.")
            self.boards[board] = (tuple(
                tuple(None if slot is None else O1Slot(**slot) for slot in target)
                for target in targets
            ), reason)

    def bind(self, fold: str, *panels):
        """Check the active board identities and target coordinates before reading RF."""
        if self.fold != fold:
            raise ValueError("O1 manifest belongs to a different fold.")
        for panel in panels:
            if self.timebase_sha256 != panel.config["timebase_calibration_sha256"]:
                raise ValueError("O1 manifest differs from the loaded RF timebase.")
            for shard in panel.shards:
                board = shard["entity"]
                if board not in self.boards:
                    raise ValueError(f"O1 manifest has no entry for active board {board}.")
                targets, _ = self.boards[board]
                centers = panel.timebase_rows[board]["selected_tau"]
                if len(targets) != len(centers):
                    raise ValueError(f"O1 target count differs from frozen timebase for {board}.")
                for center, target in zip(centers, targets, strict=True):
                    for slot in target:
                        if slot is not None and (slot.target_end < center - HALF_WIDTH
                                                 or slot.target_start > center + HALF_WIDTH):
                            raise ValueError(f"O1 target support misses the frozen window for {board}.")

    def geometry(self, boards, batch):
        shape = (*batch.interface_mask.shape, self.slots)
        coordinates = np.zeros((*shape, 5), dtype=np.float64)
        eligible = np.zeros(shape, dtype=bool)
        for row, board in enumerate(boards):
            targets, _ = self.boards[board]
            for k, target in enumerate(targets):
                for m, slot in enumerate(target):
                    if slot is None:
                        continue
                    coordinates[row, k, m] = (slot.shift, slot.target_start, slot.target_end,
                                               slot.reference_start, slot.reference_end)
                    eligible[row, k, m] = True
        device = batch.x_raw.device
        active = torch.as_tensor(eligible, device=device) & batch.interface_mask[..., None]
        return OverlapGeometry(*torch.as_tensor(coordinates, device=device).unbind(-1), active)


def boards_for(dataset, indices):
    if isinstance(indices, torch.Tensor):
        indices = indices.cpu().numpy()
    return [dataset.shards[index]["entity"] for index in dataset.refs[indices, 0]]


@torch.inference_mode()
def audit_panel(manifest, dataset, anchors_for, batch_size, device):
    counts = defaultdict(lambda: np.zeros(6, dtype=np.int64))
    for batch, indices in dataset.batches(batch_size, device):
        boards = boards_for(dataset, indices)
        geometry = manifest.geometry(boards, batch)
        anchors = validate_anchors(batch, anchors_for(dataset, indices, batch))
        raw, positions, _, target, valid, _ = rf_window(batch, anchors)
        scores, support = _overlap(raw, batch.length_mask, positions, target, valid,
                                   geometry, manifest.settings)
        if not torch.isfinite(scores).all() or (scores.abs() > 1.000001).any():
            raise ValueError("O1 scores must be finite and within the normalized range.")
        stats = torch.stack((
            batch.interface_mask[..., None].expand_as(geometry.eligible),
            geometry.eligible, support.any(-2), support.sum(-2),
            ((scores > 0) & support).sum(-2), ((scores < 0) & support).sum(-2),
        ), dim=-1).cpu().numpy()
        for board in set(boards):
            selected = np.array([item == board for item in boards])
            for k, target in enumerate(manifest.boards[board][0]):
                for m in range(len(target)):
                    counts[board, k, m] += stats[selected, k, m].sum(axis=0)

    rows = []
    for (board, k, m), values in sorted(counts.items()):
        targets, reason = manifest.boards[board]
        slot = targets[k][m]
        total, eligible, supported, centers, positive, negative = map(int, values)
        rows.append(dict(board=board, target=k+1, slot=m+1, records=total,
                         candidate_records=eligible, supported_records=supported,
                         candidate_without_support=eligible-supported,
                         supported_centers=centers, positive_centers=positive, negative_centers=negative,
                         path_id=slot.path_id if slot else None,
                         unavailable_reason=reason if slot is None else
                         ("no_common_support_at_minimum_pairs" if supported == 0 else None)))
    return rows
