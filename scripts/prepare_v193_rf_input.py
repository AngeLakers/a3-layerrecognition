"""Create v1.9.3 read-only span indices over the archived R1 LP20 RF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from a3_ultrasound.prafe_backwall_view import (
    BACKWALL_HALF_WIDTH, DEVELOPMENT_PROTOCOL, INDEX_DTYPE, JITTER_RADIUS, POST_WINDOW, VARIANTS,
    VERSION, file_sha, source_spans,
)
from a3_ultrasound.prafe_front_alignment import FrontAlignment, LEFT, shard_identity
from a3_ultrasound.stream_training import catalog_signature


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def make_index(entry, geometry, align, directory, tag):
    name = entry["entity"]
    folder = Path(entry["index_dir"])
    arrays = {k: np.load(folder / f"{k}.npy", mmap_mode="r", allow_pickle=False)
              for k in ("source_row", "offsets", "lengths")}
    saved = next(row for row in align.metadata["boards"] if row["board"] == name)
    identity = shard_identity(dict(entry, arrays=arrays))
    if any(saved[k] != v for k, v in identity.items()):
        raise ValueError(f"Source row identity differs for {name}.")
    lengths, offsets = arrays["lengths"], arrays["offsets"]
    lag = align.shifts[name].astype(np.int64)
    if len(lag) != len(lengths):
        raise ValueError(f"Offset row count differs for {name}.")
    source_path = Path(entry["rf_path"])
    rf = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if (rf.ndim != 1 or rf.dtype != np.float32 or np.any(lengths <= 0)
            or np.any(offsets < 0) or np.any(offsets + lengths > len(rf))):
        raise ValueError(f"Source RF support differs for {name}.")
    expected = geometry["source_RF_sha256"]
    rf_sha = file_sha(source_path)
    if expected != rf_sha:
        raise ValueError(f"Archived LP20 checksum differs for {name}.")
    center = round(geometry["t_bottom"]["median"])
    stop = center + BACKWALL_HALF_WIDTH + POST_WINDOW + 1
    index = np.empty(len(lengths), dtype=INDEX_DTYPE)
    index["source_row"] = arrays["source_row"]
    index["lag"] = lag
    counts = {}
    for arm, shift in (("Z", 0), ("A", lag)):
        start, length = source_spans(offsets, lengths, shift, stop)
        index[f"{arm}_start"], index[f"{arm}_length"] = start, length
        post = length - (center + BACKWALL_HALF_WIDTH + 1 - LEFT)
        if np.any(post < 0):
            raise ValueError(f"Full backwall reference-window support missing for {name} {arm}.")
        counts[arm] = dict(short_of_target=int(np.count_nonzero(post < POST_WINDOW)),
                           min_post_samples=int(post.min()))
    lower = np.maximum(lag - JITTER_RADIUS, -LEFT)
    upper = lag + JITTER_RADIUS
    _, lower_n = source_spans(offsets, lengths, lower, stop)
    _, upper_n = source_spans(offsets, lengths, upper, stop)
    minimum = min(lower_n.min(), upper_n.min())
    if max(geometry["selected_tau"]) + 80 - LEFT > minimum - 1:
        raise ValueError(f"Training jitter would clip a registered Query for {name}.")
    if center + BACKWALL_HALF_WIDTH - LEFT > minimum - 1:
        raise ValueError(f"Training jitter would clip the registered backwall window for {name}.")
    rel = f"spans/{tag}.npy"
    np.save(directory / rel, index, allow_pickle=False)
    info = dict(index=rel, sha256=file_sha(directory / rel), records=len(index),
                source_rf_path=str(source_path), source_rf_sha256=rf_sha,
                row_index_sha256=identity["row_index_sha256"],
                backwall_center=center, target_stop=stop, nominal_model_length=stop-LEFT,
                nonzero_lag=int(np.count_nonzero(lag)),
                jitter_left_boundary_rows=int(np.count_nonzero(lower != lag - JITTER_RADIUS)),
                jitter_min_post_samples=int(minimum - (center + BACKWALL_HALF_WIDTH + 1 - LEFT)),
                **counts)
    print(name, info["records"], info["A"], flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pointer = read(args.r1_input)
    catalog_path = Path(pointer["catalog"])
    if file_sha(catalog_path) != pointer["sha256"]:
        raise ValueError("R1 source catalog checksum differs.")
    catalog = read(catalog_path)
    signature = catalog_signature(catalog)
    base_folds = {fold: read(path) for fold, path in pointer["configs"].items()}
    first = base_folds["F1"]
    timebase_path = Path(first["timebase_calibration_path"])
    timebase_sha = file_sha(timebase_path)
    if any(doc["timebase_calibration_sha256"] != timebase_sha
           or doc["catalog_signature"] != signature or doc["outer_evaluation_permitted"]
           for doc in base_folds.values()):
        raise ValueError("The R1 folds do not agree on source identity and development scope.")
    geometry = {r["board"]: r for r in read(timebase_path)["rows"]}
    align = FrontAlignment(Path(pointer["front_alignment_manifest"]), "aligned")
    if align.sha256 != pointer["front_alignment_sha256"]:
        raise ValueError("R1 source offset checksum differs.")
    output = args.output.resolve()
    (output / "spans").mkdir(parents=True, exist_ok=False)
    boards = {}
    for entry in catalog["entities"]:
        board = entry["entity"]
        boards[board] = make_index(entry, geometry[board], align, output, f"board_{entry['ordinal']:02d}")
    conf = catalog["input_config"]
    manifest = dict(version=VERSION, policy=dict(left_samples=LEFT,
                    backwall_half_width=BACKWALL_HALF_WIDTH, post_window_samples=POST_WINDOW,
                    jitter_radius=JITTER_RADIUS), sampling_rate_hz=conf["sampling_rate_hz"],
                    divisor=conf["normalization_divisor"], catalog_signature=signature,
                    source_catalog_sha256=pointer["sha256"], timebase_sha256=timebase_sha,
                    front_alignment_sha256=align.sha256, source_r1_input_sha256=file_sha(args.r1_input),
                    boards=boards)
    manifest_path = output / "RF_VIEW_MANIFEST.json"
    write(manifest_path, manifest)
    manifest_sha = file_sha(manifest_path)
    paths, config_hashes = {}, {}
    for variant in VARIANTS:
        target = output / "configs" / variant.replace("+", "_")
        target.mkdir(parents=True)
        paths[variant], config_hashes[variant] = {}, {}
        for fold, base in base_folds.items():
            registered = dict(manifest=str(manifest_path), sha256=manifest_sha, variant=variant)
            path = target / f"{fold}.json"
            write(path, dict(base, protocol=DEVELOPMENT_PROTOCOL, required_backwall_rf_view=registered))
            config_hashes[variant][fold] = file_sha(path)
            paths[variant][fold] = str(path)
    write(output / "INPUT.json", dict(version=VERSION, rf_manifest=str(manifest_path),
          rf_manifest_sha256=manifest_sha, configs=paths, config_sha256=config_hashes,
          sources="verified existing LP20 RF referenced in place",
          stage="development_data_prepared"))
    print(output / "INPUT.json", flush=True)


if __name__ == "__main__":
    main()
