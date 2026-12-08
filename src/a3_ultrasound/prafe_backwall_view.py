"""Versioned source-RF spans for the v1.9.3 DataAlign development inputs."""
from __future__ import annotations

from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from a3_ultrasound.prafe_front_alignment import FrontAlignment, LEFT


VERSION = "a3-v193-dataalign-backwall"
DEVELOPMENT_PROTOCOL = "A3-v1.9.3-backwall-view-development"
VARIANTS = ("Z", "A", "A+jitter")
BACKWALL_HALF_WIDTH = 60
POST_WINDOW = 100
JITTER_RADIUS = 4
INDEX_DTYPE = np.dtype([
    ("source_row", "<i8"), ("lag", "i1"),
    ("Z_start", "<i8"), ("Z_length", "<i4"),
    ("A_start", "<i8"), ("A_length", "<i4"),
])


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_spans(offsets, lengths, shift, target_stop):
    """Map the aligned, exclusive end and fixed left crop back to real RF."""
    start = LEFT + shift
    stop = np.minimum(lengths, target_stop + shift)
    if np.any(start < 0) or np.any(stop <= start):
        raise ValueError("The requested RF view exceeds source support.")
    return offsets + start, stop - start


class BackwallRFView:
    """Read registered spans into the existing single-channel PRAFE batch."""

    def __init__(self, manifest: Path, expected_sha: str, variant: str, alignment: FrontAlignment):
        if variant not in VARIANTS:
            raise ValueError("Unknown v1.9.3 RF view.")
        if file_sha(manifest) != expected_sha:
            raise ValueError("The registered v1.9.3 RF manifest differs.")
        self.manifest = json.loads(manifest.read_bytes())
        if self.manifest["version"] != VERSION or self.manifest["policy"] != {
            "left_samples": LEFT, "backwall_half_width": BACKWALL_HALF_WIDTH,
            "post_window_samples": POST_WINDOW, "jitter_radius": JITTER_RADIUS,
        }:
            raise ValueError("Unknown v1.9.3 RF span policy.")
        if self.manifest["front_alignment_sha256"] != alignment.sha256:
            raise ValueError("The RF view requires the same registered front offsets.")
        self.root = manifest.parent
        self.sha256 = expected_sha
        self.alignment = alignment
        self.variant = variant
        self.mode = "common-crop" if variant == "Z" else "aligned"
        self.indices = {}

    def bind(self, signature, *datasets):
        if self.manifest["catalog_signature"] != signature:
            raise ValueError("The RF view was prepared from another frozen catalog.")
        self.alignment.bind(signature, *datasets)
        for dataset in datasets:
            if (dataset.config["timebase_calibration_sha256"] != self.manifest["timebase_sha256"]
                    or dataset.config["normalization_divisor"] != self.manifest["divisor"]
                    or dataset.config["sampling_rate_hz"] != self.manifest["sampling_rate_hz"]
                    or dataset.window_jitter is not None or dataset.physical_config is not None
                    or dataset.m3 is not None):
                raise ValueError("The RF view requires the frozen single-channel inputs.")
            for shard in dataset.shards:
                self._bind_shard(shard, dataset.timebase_rows[shard["entity"]])

    def _bind_shard(self, shard, timebase):
        board = shard["entity"]
        entry = self.manifest["boards"][board]
        expected_stop = round(timebase["t_bottom"]["median"]) + BACKWALL_HALF_WIDTH + POST_WINDOW + 1
        if entry["target_stop"] != expected_stop:
            raise ValueError(f"Backwall timing differs for {board}.")
        if board in self.indices:
            return
        path = self.root / entry["index"]
        if file_sha(path) != entry["sha256"]:
            raise ValueError(f"RF view index was changed for {board}.")
        index = np.load(path, mmap_mode="r", allow_pickle=False)
        arrays = shard["arrays"]
        if (index.dtype != INDEX_DTYPE or index.shape != arrays["source_row"].shape
                or not np.array_equal(index["source_row"], arrays["source_row"])
                or not np.array_equal(index["lag"], self.alignment.shifts[board])):
            raise ValueError(f"RF view row identities differ for {board}.")
        for arm, shift in (("Z", 0), ("A", index["lag"].astype(np.int64))):
            start, length = source_spans(arrays["offsets"], arrays["lengths"], shift, expected_stop)
            if (not np.array_equal(start, index[f"{arm}_start"])
                    or not np.array_equal(length, index[f"{arm}_length"])):
                raise ValueError(f"RF view spans differ for {board} {arm}.")
        self.indices[board] = index

    def intervals(self, dataset, shard, rows):
        board = shard["entity"]
        spec = self.manifest["boards"][board]
        index = self.indices[board][rows]
        arm = "Z" if self.variant == "Z" else "A"
        if self.variant != "A+jitter" or not dataset.training:
            return index[f"{arm}_start"], index[f"{arm}_length"]
        epoch, ordinal, seed = dataset.jitter_epoch, shard["ordinal"], dataset._spawn_kwargs["seed"]
        shift = index["lag"].astype(np.int64)
        for i, source_row in enumerate(index["source_row"]):
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, ordinal, int(source_row), 0x193]))
            # Draw only shifts for which a real sample exists at the crop origin.
            lo = max(-JITTER_RADIUS, -LEFT - shift[i])
            shift[i] += rng.integers(lo, JITTER_RADIUS + 1)
        arrays = shard["arrays"]
        return source_spans(arrays["offsets"][rows], arrays["lengths"][rows], shift, spec["target_stop"])

    def apply(self, dataset, ids, batch, anchors):
        refs = dataset.refs[np.asarray(ids)]
        if batch.x_raw.ndim != 2 or len(refs) != len(batch.x_raw):
            raise ValueError("The RF view requires a single-channel base batch in the same row order.")
        target_length = max(self.manifest["boards"][dataset.shards[s]["entity"]]["target_stop"] - LEFT
                            for s in np.unique(refs[:, 0]))
        x = np.zeros((len(refs), target_length), dtype=np.float32)
        lengths = np.empty(len(refs), dtype=np.int64)
        divisor = np.float32(self.manifest["divisor"])
        for shard_id in np.unique(refs[:, 0]):
            use = np.flatnonzero(refs[:, 0] == shard_id)
            shard = dataset.shards[shard_id]
            starts, sizes = self.intervals(dataset, shard, refs[use, 1])
            positions = np.arange(int(sizes.max()))
            valid = positions < sizes[:, None]
            source = starts[:, None] + np.where(valid, positions, 0)
            values = shard["rf"][source] / divisor
            if not np.isfinite(values[valid]).all():
                raise ValueError(f'Invalid RF samples in {shard["entity"]}.')
            x[use, :len(positions)] = np.where(valid, values, 0)
            lengths[use] = sizes
        device = batch.x_raw.device
        scale = torch.from_numpy(lengths).to(device)[:, None]
        valid = torch.arange(target_length, device=device) < scale
        anchors = (anchors - LEFT).masked_fill(~batch.interface_mask, 0)
        meta = batch.interface_meta.clone()
        meta[..., 1] = anchors / scale
        meta[..., 3:5] = dataset.config["window_halfwidth_samples"] / scale[..., None]
        meta.masked_fill_(~batch.interface_mask[..., None], 0)
        return replace(batch, x_raw=torch.from_numpy(x).to(device), length_mask=valid,
                       interface_meta=meta), anchors

    def contract(self):
        return dict(version=VERSION, mode=self.mode, variant=self.variant,
                    manifest_sha256=self.sha256, front_table_sha256=self.alignment.sha256,
                    **self.manifest["policy"])
