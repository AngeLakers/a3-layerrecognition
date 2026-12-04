"""Prepare and apply front-surface-only rigid offsets for PRAFE development."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


VERSION = "prafe-front-surface-v2"
SOURCE_MANIFEST = "a3-source-front-alignment-v1"
LEFT, RIGHT, HALF = 40, 64, 20
TEMPLATE_ROWS = 256
LOW_SCORE, PEAK_MARGIN, PEAK_DISTANCE = 0.60, 0.05, 4
EDGE_RADIUS = 3
LOW, COMPETING, EDGE, FLAT, UNCONSTRAINED_DIFFERS = 1, 2, 4, 8, 16
LAGS = np.arange(-LEFT, RIGHT + 1, dtype=np.int16)
PREFERENCE = np.lexsort((LAGS, np.abs(LAGS)))


def estimate(samples, template):
    """Locate the main front transition, then refine its shift with signed NCC."""
    width = 2 * HALF + 1
    samples = np.asarray(samples, dtype=np.float64)
    # Center each search strip before the rolling variance calculation.
    values = samples - samples[:, :1]
    sliding = np.lib.stride_tricks.sliding_window_view(values, width, axis=1)
    ref = np.asarray(template, dtype=np.float64)
    ref = ref - ref.mean()
    norm = np.linalg.norm(ref)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("The board's front-surface template has no usable variation.")
    corr = np.einsum("nsi,i->ns", sliding, ref / norm)
    sums = np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))
    energy = np.pad(np.cumsum(values**2, axis=1), ((0, 0), (1, 0)))
    # Prefix-sum cancellation can give a positive variance to a constant window.
    changes = np.pad(np.cumsum(values[:, 1:] != values[:, :-1], axis=1), ((0, 0), (1, 0)))
    varied = changes[:, width - 1:] != changes[:, :1 - width]
    totals = sums[:, width:] - sums[:, :-width]
    energy = energy[:, width:] - energy[:, :-width] - totals**2 / width
    corr = np.divide(corr, np.sqrt(np.maximum(energy, 0)),
                     out=np.full_like(corr, -np.inf), where=(energy > 0) & varied)
    finite = np.isfinite(corr)
    corr[finite] = np.clip(corr[finite], -1, 1)
    unrestricted = PREFERENCE[np.argmax(corr[:, PREFERENCE], axis=1)]
    # The archived signed front reference crosses from positive to negative.
    # Avoid confusing a later full cycle with that transition in a flat-topped pulse.
    transition = int(np.argmin(ref[2:] - ref[:-2])) + 1
    slope = sliding[..., transition + 1] - sliding[..., transition - 1]
    slope = np.where(finite, slope, np.inf)
    coarse = PREFERENCE[np.argmin(slope[:, PREFERENCE], axis=1)]
    near = np.abs(LAGS - LAGS[coarse, None]) <= EDGE_RADIUS
    local = np.where(near, corr, -np.inf)
    best = PREFERENCE[np.argmax(local[:, PREFERENCE], axis=1)]
    row = np.arange(len(best))
    quality = corr[row, best]
    lag = LAGS[best]
    maxima = np.ones(corr.shape, dtype=bool)
    maxima[:, :-1] &= corr[:, :-1] >= corr[:, 1:]
    maxima[:, 1:] &= corr[:, 1:] >= corr[:, :-1]
    separate = np.abs(LAGS - lag[:, None]) >= PEAK_DISTANCE
    rival = np.max(np.where(maxima & separate, corr, -np.inf), axis=1)
    margin = np.full(len(best), np.inf)
    np.subtract(quality, rival, out=margin, where=np.isfinite(quality))
    original = np.lib.stride_tricks.sliding_window_view(samples, width, axis=1)
    pulse = original[row, best]
    peak = np.max(np.abs(pulse), axis=1)[:, None]
    high = np.minimum(np.abs(pulse[:, :-1]), np.abs(pulse[:, 1:])) >= 0.90 * peak
    level = high & (np.abs(np.diff(pulse, axis=1)) <= 0.005 * peak)
    plateau = (level[:, :-2] & level[:, 1:-1] & level[:, 2:]).any(axis=1)
    flags = ((quality < LOW_SCORE).astype(np.uint8) * LOW
             | (margin < PEAK_MARGIN).astype(np.uint8) * COMPETING
             | ((lag == -LEFT) | (lag == RIGHT)).astype(np.uint8) * EDGE
             | plateau.astype(np.uint8) * FLAT
             | (best != unrestricted).astype(np.uint8) * UNCONSTRAINED_DIFFERS)
    return lag.astype(np.int8), quality.astype(np.float32), flags


def shard_identity(shard):
    digest = sha256()
    for name in ("source_row", "offsets", "lengths"):
        values = np.ascontiguousarray(shard["arrays"][name])
        digest.update(f"{name}:{values.dtype.str}:{values.shape}".encode())
        digest.update(values)
    return dict(board=shard["entity"], records=len(shard["arrays"]["source_row"]),
                source_pool_sha256=shard["pool_sha256"], row_index_sha256=digest.hexdigest())


def front_samples(dataset, shard, rows, columns):
    arrays = shard["arrays"]
    points = arrays["offsets"][rows, None] + columns
    values = shard["rf"][points].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite front-surface RF for {shard['entity']}.")
    return values


def source_template_rows(shard):
    count = len(shard["arrays"]["source_row"])
    return np.linspace(0, count - 1, min(TEMPLATE_ROWS, count), dtype=np.int64)


def front_content_sentinel(dataset, shard, t0):
    """Check deterministic source RF windows when binding across machines."""
    columns = t0 + np.arange(-LEFT - HALF, RIGHT + HALF + 1)
    values = front_samples(dataset, shard, source_template_rows(shard), columns)
    return sha256(values.astype("<f8", copy=False)).hexdigest()


def input_support_policy(dataset):
    config = dataset.config
    tail = config["tail"]
    return dict(sampling_rate_hz=config["sampling_rate_hz"],
                window_halfwidth_samples=config["window_halfwidth_samples"],
                tail_policy=tail["policy"],
                nominal_backwall_guard_us=tail["nominal_backwall_guard_us"],
                fixed_prefix_samples_by_entity=tail.get("fixed_prefix_samples_by_entity", {}))


def prepare_board(dataset, shard):
    board = shard["entity"]
    timebase = dataset.timebase_rows[board]
    t0 = round(float(timebase["t_start"]["median"]))
    grid = t0 + np.arange(-LEFT - HALF, RIGHT + HALF + 1)
    lengths = shard["arrays"]["lengths"]
    anchors = np.asarray(timebase["selected_tau"])
    halfwidth = dataset.config["window_halfwidth_samples"]
    if grid[0] < 0 or grid[-1] >= lengths.min() or grid[-1] >= anchors[0] - halfwidth:
        raise ValueError(f"Front search for {board} reaches outside measured front-only support.")
    tail = dataset.config["tail"]
    if tail["policy"] != "nominal_fixed":
        raise ValueError("Front alignment v1 requires the frozen fixed-prefix policy.")
    stop = tail.get("fixed_prefix_samples_by_entity", {}).get(board)
    if stop is None:
        guard = tail["nominal_backwall_guard_us"] * 1e-6 * dataset.config["sampling_rate_hz"]
        stop = math.ceil(timebase["nominal_bottom"] + guard)
    if (anchors[0] - halfwidth < LEFT or anchors[-1] + halfwidth > min(stop, lengths.min()) - RIGHT - 1
            or grid[-1] >= min(stop, lengths.min())):
        raise ValueError(f"The common real support for {board} truncates a frozen window.")
    template_rows = source_template_rows(shard)
    center = np.arange(t0 - HALF, t0 + HALF + 1)
    template = np.median(front_samples(dataset, shard, template_rows, center), axis=0)
    lag = np.empty(len(lengths), dtype=np.int8)
    quality = np.empty(len(lengths), dtype=np.float32)
    flags = np.empty(len(lengths), dtype=np.uint8)
    read_seconds = compute_seconds = 0.0
    front_digest = sha256()
    for start in range(0, len(lengths), 2048):
        stop = min(start + 2048, len(lengths))
        begin = perf_counter()
        samples = front_samples(dataset, shard, slice(start, stop), grid)
        middle = perf_counter()
        front_digest.update(samples.astype("<f8", copy=False))
        lag[start:stop], quality[start:stop], flags[start:stop] = estimate(samples, template)
        read_seconds += middle - begin
        compute_seconds += perf_counter() - middle
    invalid = np.flatnonzero(~np.isfinite(quality))
    if len(invalid):
        source = shard["arrays"]["source_row"][invalid[:10]].tolist()
        raise ValueError(f"{board} has {len(invalid)} unidentifiable front windows, source rows {source}.")
    identity = dict(shard_identity(shard), t0=t0, front_search_end=int(grid[-1]),
                    first_gate_start=float(anchors[0] - halfwidth), read_seconds=read_seconds,
                    compute_seconds=compute_seconds, front_windows_sha256=front_digest.hexdigest(),
                    rf_sample_sha256=front_content_sentinel(dataset, shard, t0))
    return identity, dict(lag=lag, ncc=quality, flags=flags, template=template,
                          template_rows=template_rows,
                          template_source_rows=shard["arrays"]["source_row"][template_rows])


class FrontAlignment:
    """Read a sealed cache and index corrections by immutable shard row."""

    def __init__(self, path: Path, mode: str):
        if mode not in ("aligned", "common-crop"):
            raise ValueError("Select aligned or common-crop front-surface mode.")
        manifest = None
        if path.suffix.lower() == ".json":
            manifest = json.loads(path.read_bytes())
            table = manifest["offset_table"]
            if (manifest.get("schema") != SOURCE_MANIFEST or Path(table).name != table
                    or Path(table).suffix != ".npz"):
                raise ValueError("Invalid source front-surface alignment manifest.")
            path = path.with_name(table)
        raw = path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        if manifest is not None and self.sha256 != manifest["offset_table_sha256"]:
            raise ValueError("Source front-surface offset table hash mismatch.")
        self.mode = mode
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            self.metadata = json.loads(archive["metadata"].item())
            if self.metadata["version"] != VERSION:
                raise ValueError("Unknown front-surface cache version.")
            self.shifts = {}
            for index, meta in enumerate(self.metadata["boards"]):
                lag = archive[f"b{index}_lag"]
                if (lag.dtype != np.int8 or lag.shape != (meta["records"],)
                        or (lag < -LEFT).any() or (lag > RIGHT).any()
                        or meta["board"] in self.shifts):
                    raise ValueError("Invalid or duplicate row offsets in the front-surface cache.")
                self.shifts[meta["board"]] = lag

    def bind(self, signature, *datasets):
        by_board = {meta["board"]: meta for meta in self.metadata["boards"]}
        if self.metadata["catalog_signature"] != signature:
            from a3_ultrasound.stream_training import catalog_signature
            # Supervision and selection can change without changing RF row identity.
            if not datasets or not all(
                catalog_signature(dataset.catalog) == signature
                and catalog_signature(dataset.catalog, include_source_region=False,
                                      include_label_assignment=False) == self.metadata["catalog_signature"]
                for dataset in datasets
            ):
                raise ValueError("Front-surface catalog signature mismatch.")
        for dataset in datasets:
            if self.metadata["timebase_sha256"] != dataset.config["timebase_calibration_sha256"]:
                raise ValueError("Front-surface timebase hash mismatch.")
            if self.metadata["input_support_policy"] != input_support_policy(dataset):
                raise ValueError("Front-surface sampling or retained support policy mismatch.")
            for shard in dataset.shards:
                identity = shard_identity(shard)
                saved = by_board.get(shard["entity"], {})
                if any(saved.get(key) != value for key, value in identity.items()):
                    raise ValueError(f"Front-surface row identity mismatch for {shard['entity']}.")
                if saved["rf_sample_sha256"] != front_content_sentinel(dataset, shard, saved["t0"]):
                    raise ValueError(f"Front-surface RF sample content mismatch for {shard['entity']}.")

    def apply(self, dataset, ids, batch, anchors):
        refs = dataset.refs[np.asarray(ids)]
        shifts = np.zeros(len(refs), dtype=np.int64)
        if self.mode == "aligned":
            for shard_id in np.unique(refs[:, 0]):
                hits = refs[:, 0] == shard_id
                shifts[hits] = self.shifts[dataset.shards[shard_id]["entity"]][refs[hits, 1]]
        return realign_batch(batch, anchors, shifts)

    def contract(self):
        contract = dict(version=VERSION, cache_sha256=self.sha256, mode=self.mode,
                        common_crop_samples=[LEFT, RIGHT])
        policy = self.metadata.get("offset_policy")
        if policy is not None:
            contract["offset_policy"] = policy
        return contract


def realign_batch(batch, anchors, shifts):
    """Translate one entire RF trace and keep only common, real support."""
    old_lengths = batch.length_mask.sum(-1, keepdim=True)
    new_lengths = old_lengths - LEFT - RIGHT
    axis = torch.arange(batch.x_raw.shape[-1] - LEFT - RIGHT, device=batch.x_raw.device)
    offset = torch.as_tensor(shifts, dtype=torch.long, device=axis.device)[:, None]
    valid = axis < new_lengths
    # Padding in a mixed-length batch is masked out after the gather.
    gather_at = (axis + LEFT + offset).masked_fill(~valid, 0)
    x = batch.x_raw.gather(1, gather_at).masked_fill(~valid, 0)
    anchors = (anchors - LEFT).masked_fill(~batch.interface_mask, 0)
    meta = batch.interface_meta.clone()
    meta[..., 1] = anchors / new_lengths
    meta[..., 3:5] *= (old_lengths / new_lengths)[..., None]
    meta = meta.masked_fill(~batch.interface_mask[..., None], 0)
    return replace(batch, x_raw=x, length_mask=valid, interface_meta=meta), anchors


def prepare(inputs, output):
    from a3_ultrasound.prafe_run import fingerprint, load_panels
    from a3_ultrasound.v171_protocol import load_config

    boards, values, folds = {}, {}, {}
    signature = timebase = support = None
    for path in inputs:
        fold = load_config(path)["m1_fold"]
        if fold in folds:
            raise ValueError(f"Duplicate development fold {fold}.")
        folds[fold] = fingerprint(path)
        _, _, current, training, validation = load_panels(path, fold, 23)
        for dataset in (training, validation):
            current_timebase = dataset.config["timebase_calibration_sha256"]
            current_support = input_support_policy(dataset)
            if signature is not None and (current != signature or current_timebase != timebase
                                          or current_support != support):
                raise ValueError("Frozen input configs disagree on the catalog, timebase or support.")
            signature, timebase, support = current, current_timebase, current_support
            for shard in dataset.shards:
                board = shard["entity"]
                if board in boards:
                    if any(boards[board][key] != value for key, value in shard_identity(shard).items()):
                        raise ValueError(f"Source row identity changed between folds for {board}.")
                    continue
                index = len(boards)
                boards[board], arrays = prepare_board(dataset, shard)
                values.update({f"b{index}_{key}": value for key, value in arrays.items()})
                print(f"{board}: {len(arrays['lag']):,} source rows", flush=True)
    metadata = dict(version=VERSION, catalog_signature=signature, timebase_sha256=timebase,
                    input_support_policy=support, frozen_input_hashes=folds, boards=list(boards.values()))
    with output.open("xb") as stream:
        np.savez(stream, metadata=json.dumps(metadata, ensure_ascii=False), **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.frozen_inputs, args.out)


if __name__ == "__main__":
    main()
