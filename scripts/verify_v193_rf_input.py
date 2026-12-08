"""Verify published v1.9.3 span indices through the frozen PRAFE entrypoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from a3_ultrasound.data.epoch_sampling import use_epoch
from a3_ultrasound.models.prafe import PrafeModel, rf_window, validate_anchors
from a3_ultrasound.prafe_backwall_view import JITTER_RADIUS, VARIANTS, file_sha
from a3_ultrasound.prafe_front_alignment import LEFT
from a3_ultrasound.prafe_run import (
    ModelConfig, bind_registered_front_alignment, build_model, load_panels, predict,
)


def read(path):
    return json.loads(Path(path).read_bytes())


def pick(dataset, reader):
    selected = []
    for shard_id, shard in enumerate(dataset.shards):
        ids = np.flatnonzero(dataset.refs[:, 0] == shard_id)
        rows = dataset.refs[ids, 1]
        index = reader.indices[shard["entity"]]
        records = index[rows]
        selected.extend(ids[np.unique([0, records["lag"].argmin(), records["lag"].argmax(),
                                      records["A_length"].argmin()])])
    return np.array(selected, dtype=np.int64)


def observe(dataset, ids, reader):
    base = dataset.make_batch(ids, device="cpu")
    x, anchors = predict(lambda new, anchor, geometry, mask_only: (new, anchor), base, dataset, ids, None, False, reader)
    assert torch.equal(x.interface_mask, base.interface_mask)
    assert torch.equal(x.label_mask, base.label_mask)
    assert torch.equal(x.y, base.y)
    assert not x.x_raw[~x.length_mask].any()
    assert not x.interface_meta[~x.interface_mask].any()
    _, pos, _, windows, samples, _ = rf_window(x, validate_anchors(x, anchors))
    shifts_seen = []
    for i, (s, r) in enumerate(dataset.refs[ids]):
        shard = dataset.shards[s]
        name = shard["entity"]
        row = reader.indices[name][r]
        raw_off = int(shard["arrays"]["offsets"][r])
        raw_len = int(shard["arrays"]["lengths"][r])
        start, length = reader.intervals(dataset, shard, [r])
        start, length = int(start[0]), int(length[0])
        shift = start - raw_off - LEFT
        lag = 0 if reader.variant == "Z" else int(row["lag"])
        if dataset.training and reader.variant == "A+jitter":
            assert abs(shift - lag) <= JITTER_RADIUS
        else:
            assert shift == lag
        shifts_seen.append(shift)
        stop = min(raw_len, reader.manifest["boards"][name]["target_stop"] + shift)
        assert length == stop - (LEFT + shift)
        np.testing.assert_array_equal(x.length_mask[i].numpy(), np.arange(x.x_raw.shape[1]) < length)
        expected = shard["rf"][raw_off+LEFT+shift:raw_off+stop] / np.float32(reader.manifest["divisor"])
        np.testing.assert_array_equal(x.x_raw[i,:length], expected)
        tau = np.asarray(dataset.timebase_rows[name]["selected_tau"])
        np.testing.assert_array_equal(anchors[i,:len(tau)].numpy(), tau-LEFT)
        for j, center in enumerate(tau):
            nominal = np.arange(np.ceil(center-80), np.floor(center+80)+1,dtype=np.int64)
            live = samples[i,j].numpy()
            np.testing.assert_array_equal(pos[i,j].numpy()[live]+LEFT, nominal)
            expected_samples = shard["rf"][raw_off+nominal+shift] / np.float32(reader.manifest["divisor"])
            np.testing.assert_array_equal(windows[i,j].numpy()[live], expected_samples)
    return x, anchors, np.array(shifts_seen)


def full_dev_counts(validation, reader, fold_idx, prior):
    records = short_A = short_Z = 0
    maximum_jitter_loss = 0
    for shard_id, shard in enumerate(validation.shards):
        board = shard["entity"]
        refs = validation.refs[validation.refs[:,0] == shard_id,1]
        geom = reader.indices[board][refs]
        board_spec = reader.manifest["boards"][board]
        use = (prior["fold"] == fold_idx)&(prior["board"] == board)
        order = np.argsort(prior["source_rows"][use])
        found = np.argsort(geom["source_row"])
        np.testing.assert_array_equal(geom["source_row"][found],prior["source_rows"][use][order])
        np.testing.assert_array_equal(geom["lag"][found],prior["lags"][use][order])
        np.testing.assert_array_equal(geom["A_length"][found],prior["predicted_lengths"][use][order])
        records += len(refs)
        short_A += np.count_nonzero(geom["A_length"] < board_spec["nominal_model_length"])
        short_Z += np.count_nonzero(geom["Z_length"] < board_spec["nominal_model_length"])
        source_len = shard["arrays"]["lengths"][refs]
        max_shift = geom["lag"].astype(np.int64)+JITTER_RADIUS
        jitter_stop = np.minimum(source_len, board_spec["target_stop"] + max_shift) - LEFT - max_shift
        maximum_jitter_loss = max(maximum_jitter_loss, int((geom["A_length"]-jitter_stop).max()))
    return dict(records=records, short_A=int(short_A), short_Z=int(short_Z),
                max_extra_jitter_tail_loss=maximum_jitter_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prior-geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(23)
    pointer = read(args.input)
    with np.load(args.prior_geometry,allow_pickle=False) as rows:
        prior = {key:rows[key] for key in ("fold","board","source_rows","lags","predicted_lengths")}
    receipts = {}
    counts = []
    model = None
    for fold in pointer["configs"]["A"]:
        cfg_paths = {arm:Path(pointer["configs"][arm][fold]) for arm in VARIANTS}
        for arm, path in cfg_paths.items():
            assert file_sha(path) == pointer["config_sha256"][arm][fold]
        config, _, signature, train, val = load_panels(cfg_paths["A"],fold,23,front_alignment=True)
        use_epoch(train,config["epoch_selection_root"],1,seed=23,catalog_signature=signature)
        readers = {arm:bind_registered_front_alignment(path) for arm,path in cfg_paths.items()}
        for reader in readers.values():
            reader.bind(signature, train, val)
        counts.append(dict(fold=fold, **full_dev_counts(val,readers["A"],fold,prior)))
        train_ids, val_ids = (pick(panel,readers["A"]) for panel in (train,val))
        validation_outputs = {}
        train_shifts = {}
        for arm, reader in readers.items():
            xb, ka, _ = observe(val,val_ids,reader)
            validation_outputs[arm] = (xb,ka)
            _, _, delta = observe(train,train_ids,reader)
            train_shifts[arm] = delta
        xa, aa = validation_outputs["A"]
        xj, aj = validation_outputs["A+jitter"]
        assert torch.equal(xa.x_raw,xj.x_raw) and torch.equal(xa.length_mask,xj.length_mask)
        assert torch.equal(xa.interface_meta,xj.interface_meta) and torch.equal(aa,aj)
        _, _, reversed_jitter = observe(train,train_ids[::-1].copy(),readers["A+jitter"])
        np.testing.assert_array_equal(train_shifts["A+jitter"],reversed_jitter[::-1])
        train.set_epoch(2)
        _, _, epoch_2_shifts = observe(train,train_ids,readers["A+jitter"])
        assert np.any(epoch_2_shifts != train_shifts["A+jitter"])
        if model is None:
            opts = dict(config["model"], backbone="inceptiontime")
            frontend = build_model(ModelConfig(**opts))
            frontend.pcc = torch.nn.Identity()
            model = PrafeModel(frontend, arm="local").eval()
        with torch.inference_mode():
            for arm, (xb, ka) in validation_outputs.items():
                scores = model(xb,ka).logits
                assert torch.isfinite(scores).all() and not scores[~xb.interface_mask].any()
        receipts[fold] = dict(train_rows=len(train_ids),validation_rows=len(val_ids),
                              epoch_1_vs_2_changed=int(np.count_nonzero(epoch_2_shifts != train_shifts["A+jitter"])),
                              validation_A_jitter_equals_A=True,
                              finite_inceptiontime_forward=True)
        print(fold,receipts[fold],flush=True)
    manifest = read(pointer["rf_manifest"])
    archive = [v for v in manifest["boards"].values()]
    doc = dict(input_sha256=file_sha(args.input), prior_geometry_sha256=file_sha(args.prior_geometry),
               status="engineering_readback_pass", base_labels_selection="frozen R1",
               archive_rows=sum(r["records"] for r in archive),
               archive_A_short=sum(r["A"]["short_of_target"] for r in archive),
               archive_Z_short=sum(r["Z"]["short_of_target"] for r in archive),
               dev_checks=counts, forward_checks=receipts, trained_model=False)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(doc,stream,ensure_ascii=False,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
