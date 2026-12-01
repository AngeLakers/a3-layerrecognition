"""Fold-bound T-Energy settings and source-only RF information diagnosis."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from a3_ultrasound.models.prafe import (
    EnergySettings, energy_features, energy_statistics, rf_window, validate_anchors,
)


class EnergyCalibration:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        if (data["version"] != "a3-prafe-energy-v1"
                or data["purpose"] not in ("diagnostic", "reviewed")
                or not isinstance(data["settings_source"], str) or not data["settings_source"].strip()):
            raise ValueError("Unregistered T-Energy calibration or missing settings provenance.")
        self.sha256 = sha256(raw).hexdigest()
        self.fold = data["fold"]
        self.purpose = data["purpose"]
        self.timebase_sha256 = data["source_timebase_sha256"]
        self.settings = EnergySettings(**data["settings"])

    def bind(self, fold, *panels):
        if fold != self.fold or any(
                self.timebase_sha256 != panel.config["timebase_calibration_sha256"] for panel in panels):
            raise ValueError("T-Energy calibration differs from the loaded fold or RF timebase.")


@torch.inference_mode()
def audit_energy(dataset, anchors_for, settings, *, per_board=64):
    """Check observed input variation and the exact matched representation on source RF."""
    boards = []
    by_board = {}
    for shard_id, shard in enumerate(dataset.shards):
        by_board.setdefault(shard["entity"], []).append(shard_id)
    for board, shard_ids in by_board.items():
        indices = np.flatnonzero(np.isin(dataset.refs[:, 0], shard_ids))[:per_board]
        if not len(indices):
            continue
        batch = dataset.make_batch(indices, "cpu")
        anchors = validate_anchors(batch, anchors_for(dataset, indices, batch))
        _, _, _, values, valid, bins = rf_window(batch, anchors)
        stats, reference, support = energy_statistics(values, valid, bins, settings)
        absolute = energy_features(stats, reference, support, relative=False)
        relative = energy_features(stats, reference, support, relative=True)
        recovered = relative[..., :3] + relative[..., 3:4]
        torch.testing.assert_close(recovered, absolute[..., :3], rtol=1e-6, atol=2e-6)
        slots = []
        for k in range(int(batch.interface_mask.sum(-1).max())):
            for j in range(min(k, support.shape[-1])):
                available = support[:, k, :, j]
                q = reference[:, k, :, j][available]
                d = relative[:, k, :, j, 0][available]
                slots.append(dict(target=k+1, reference=j+1,
                                  records_with_support=int(available.any(-1).sum()),
                                  segments_with_support=int(available.sum()),
                                  reference_log_power_range=None if not len(q) else [float(q.min()), float(q.max())],
                                  relative_mean_range=None if not len(d) else [float(d.min()), float(d.max())]))
        boards.append(dict(board=board, records=len(indices), slots=slots,
                           max_abs_reconstruction_error=float((recovered - stats).abs().max())))
    return boards
