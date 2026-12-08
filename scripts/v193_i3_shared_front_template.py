"""Change only the matching template for the v1.9.3 I3 110/111 probes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd

from a3_ultrasound.prafe_front_alignment import HALF, LEFT, RIGHT, estimate
from v193_i3_waveform_readback import BOARDS, figures
from v193_rf_identifiability import (
    BUDGETS, FOLDS, MODELS, curve, features, fit, load_context, measure, predict, read,
    threshold_under, write_json,
)


VIEWS = ("target", "target_after", "full")


def archived_frame(z, split):
    prefix = "" if split == "dev" else split + "_"
    return pd.DataFrame({key: z[prefix + key] for key in ("board", "source_row", "label")})


def row_positions(geometry, name, ids):
    registered = geometry[name]["spans"]["source_row"]
    sorted_index = geometry[name]["row_order"]
    positions = np.searchsorted(registered, ids, sorter=sorted_index)
    rows = sorted_index[positions]
    np.testing.assert_array_equal(registered[rows], ids)
    return rows


def tag_positions(frame, geometry):
    row = np.empty(len(frame), dtype=np.int64)
    for board, selected in frame.groupby("board").indices.items():
        row[selected] = row_positions(geometry, board, frame.source_row.to_numpy()[selected])
    frame = frame.copy()
    frame["row_index"] = row
    return frame


def official_guard(path):
    spec = spec_from_file_location("a3_official_offset_guard", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shared_offsets(geometry, config, results, alignment, guard):
    path = Path(read(alignment)["offset_table"])
    assert path.name == str(path)
    cache = alignment.with_name(path.name)
    expected_sha = read(alignment)["offset_table_sha256"]
    assert sha(cache) == expected_sha == read(config["rf_manifest"])["front_alignment_sha256"]
    groups = []
    for fold in FOLDS:
        packet = results / f"{fold}_K3_I3_110_111.npz"
        with np.load(packet, allow_pickle=False) as z:
            frames = [archived_frame(z, split).assign(role=split) for split in ("fit", "cal", "dev")]
        groups.extend(frames)
    frame = pd.concat(groups, ignore_index=True).drop_duplicates(["role", "board", "source_row"])
    unique = frame.drop_duplicates(["board", "source_row"])
    catalog = read(read(config["configs"]["A"]["F1"])["catalog"])
    lengths = {r["entity"]: np.load(Path(r["index_dir"]) / "lengths.npy", mmap_mode="r")
               for r in catalog["entities"] if r["entity"] in BOARDS}
    contexts, diagnostics = {}, []
    with np.load(cache, allow_pickle=False) as source:
        meta = json.loads(source["metadata"].item())
        assert meta["offset_policy"] == json.loads(json.dumps(guard.POLICY))
        registered = {row["board"]: (row, f"b{i}_") for i, row in enumerate(meta["boards"])}
        board_templates = {name: source[registered[name][1] + "template"] for name in BOARDS}
        normalized = {name: wave / wave.max() for name, wave in board_templates.items()}
        reference = np.median(np.stack([normalized[name] for name in BOARDS]), axis=0)
        columns = np.arange(-LEFT - HALF, RIGHT + HALF + 1)
        for name, block in unique.groupby("board", sort=True):
            b = geometry[name]
            rows = row_positions(geometry, name, block.source_row.to_numpy())
            bmeta, tag = registered[name]
            t0 = bmeta["t0"]
            assert t0 + columns[-1] < bmeta["first_gate_start"]
            span = b["spans"][rows]
            original = span["Z_start"] - LEFT
            front = b["rf"][original[:, None] + t0 + columns]
            candidate, ncc_orig, _ = estimate(front, board_templates[name])
            baseline, _ = guard.qualification(
                guard.residuals(front, board_templates[name], columns, .60, 3), candidate)
            np.testing.assert_array_equal(candidate, source[tag + "candidate_lag"][rows])
            np.testing.assert_array_equal(baseline, span["lag"])
            np.testing.assert_array_equal(source[tag + "source_row"][rows], block.source_row)
            shared_candidate, ncc, flags = estimate(front, reference)
            guarded, decision = guard.qualification(
                guard.residuals(front, reference, columns, .60, 3), shared_candidate)
            assert np.isfinite(ncc).all()
            landmark = guard.residuals(front, reference, columns, .35, 5)
            minstop = LEFT + b["length"]
            short = minstop + guarded.astype(np.int64) > lengths[name][rows]
            # Both published views already have full nominal support on these exact rows.
            # Keep the archived A shift on any row where the template would consume unavailable RF.
            applied = np.where(short, baseline, guarded).astype(np.int8)
            np.testing.assert_array_less(minstop + applied.astype(np.int64) - 1, lengths[name][rows])
            spans = b["spans"].copy()
            spans["A_start"][rows] = span["Z_start"] + applied
            contexts[name] = dict(b, spans=spans)
            diagnostics.append(pd.DataFrame(dict(board=name, source_row=block.source_row.to_numpy(),
                label=block.label.to_numpy(), A_shift=baseline, shared_candidate=shared_candidate,
                shared_shift=applied, candidate_flags=flags, guard_code=decision, support_fallback=short,
                A_ncc=ncc_orig, shared_ncc=ncc, landmark_valid=landmark != guard.NO_LANDMARK,
                A_residual=landmark.astype(int)-baseline, shared_residual=landmark.astype(int)-applied)))
    diag = pd.concat(diagnostics, ignore_index=True)
    dev = frame[frame.role == "dev"][["board", "source_row"]].drop_duplicates()
    diag = diag.merge(dev.assign(development=True), on=["board", "source_row"], how="left", validate="one_to_one")
    diag["development"] = diag["development"].eq(True)
    diag["delta_shift"] = diag.shared_shift - diag.A_shift
    return contexts, diag, reference, normalized


def source_models(fold, original, shared, results, fit_table, dest):
    with np.load(results / f"{fold}_K3_I3_110_111.npz", allow_pickle=False) as z:
        frames = {key: tag_positions(archived_frame(z, key), original) for key in ("fit", "cal", "dev")}
        fit_frame, cal, dev = (frames[key] for key in ("fit", "cal", "dev"))
        assert set(fit_frame.board).isdisjoint(dev.board)
        assert set(cal.board).isdisjoint(dev.board)
        np.testing.assert_array_equal(dev.row_index, z["row_index"])
        unique = pd.concat([fit_frame, cal], ignore_index=True)
        bank = unique.drop_duplicates(["board", "source_row"]).reset_index(drop=True)
        bank["bank_index"] = bank.index
        join = unique.merge(bank[["board", "source_row", "bank_index"]],
                            on=["board", "source_row"], how="left", validate="many_to_one")
        fi = join.bank_index.to_numpy()[:len(fit_frame)]
        ci = join.bank_index.to_numpy()[len(fit_frame):]
        fit_y = fit_frame.label.to_numpy()
        cal_y = cal.label.to_numpy()
        cal_weights = z["cal_weight"]
        dev["weight"] = z["weight"]
        model_specs = fit_table[fit_table.fold == fold].set_index(["view", "model", "budget"])
        old = features(fit_frame, original, 2, "A", VIEWS)
        a_val = features(dev, original, 2, "A", VIEWS)
        c_train = features(bank, shared, 2, "A", VIEWS)
        c_val = features(dev, shared, 2, "A", VIEWS)
        metrics, archive, parity = [], {}, []
        for view in VIEWS:
            for name in MODELS:
                model = fit(name, old[view], fit_y)
                original_score = predict(model, a_val[view])
                expected = z[f"A__{view}__{name}"]
                np.testing.assert_allclose(original_score, expected, atol=1e-9, rtol=1e-9)
                parity.append(float(np.max(np.abs(original_score - expected))))
                replay = predict(model, c_val[view])
                fresh = predict(fit(name, c_train[view][fi], fit_y), c_val[view])
                oof = np.full(len(cal), np.nan)
                for board in sorted(set(fit_frame.board)):
                    learn = fit_frame.board.to_numpy() != board
                    use = cal.board.to_numpy() == board
                    fitted = fit(name, c_train[view][fi[learn]], fit_y[learn])
                    oof[use] = predict(fitted, c_train[view][ci[use]])
                assert np.isfinite(oof).all()
                roc = curve(cal_y, oof, cal_weights)
                fixed_thresholds = {budget: float(model_specs.loc[(view, name, budget), "threshold"]) for budget in BUDGETS}
                adapted_thresholds = {budget: threshold_under(roc, budget)[2] for budget in BUDGETS}
                archive[f"A__{view}__{name}"] = original_score
                archive[f"shared_fixed_A__{view}__{name}"] = replay
                archive[f"shared_refit__{view}__{name}"] = fresh
                archive[f"cal_shared_refit__{view}__{name}"] = oof
                for mode, score, thresholds in (("A", original_score, fixed_thresholds),
                                                 ("shared_fixed_A", replay, fixed_thresholds),
                                                 ("shared_refit", fresh, adapted_thresholds)):
                    for board, panel in dev.groupby("board"):
                        labels = dict(fold=fold, board=board, mode=mode, view=view, model=name)
                        weights = panel.weight.to_numpy(dtype=float)
                        metrics.extend(measure(labels, panel, score[panel.index], weights, 0, thresholds))
        np.savez_compressed(dest / f"{fold}_SCORES.npz", **archive,
                            board=dev.board.to_numpy(dtype=str), source_row=dev.source_row.to_numpy(),
                            label=dev.label.to_numpy(), weight=dev.weight.to_numpy(), cal_weight=cal_weights,
                            cal_label=cal_y, cal_board=cal.board.to_numpy(dtype=str),
                            cal_source_row=cal.source_row.to_numpy())
    return metrics, max(parity)


def plot_new_waveforms(path, shared, output):
    records, metrics = {}, []
    with np.load(path, allow_pickle=False) as source:
        for name in BOARDS:
            prefix = name + "_"
            raw = {key[len(prefix):]: source[key] for key in source.files if key.startswith(prefix)}
            b = shared[name]
            row = row_positions(shared, name, raw["source_row"])
            starts = b["spans"]["A_start"][row]
            target = b["rf"][starts[:, None] + np.arange(b["length"])] / b["divisor"]
            times = raw["time_us"]
            early = (times >= -.44) & (times <= -.13)
            for arm, waveform in (("A", raw["aligned_rf"]), ("shared", target)):
                peaks = [times[early][np.median(waveform[raw["label"] == cls][:, early], axis=0).argmax()]
                         for cls in (0, 1)]
                metrics.append(dict(board=name, arm=arm, peak_110_us=peaks[0], peak_111_us=peaks[1],
                                    delta_111_minus_110_ns=1000*(peaks[1]-peaks[0])))
            raw["aligned_rf"] = target
            records[name] = raw
    figures(records, output, arm="shared", alignment="shared-template DataAlign")
    pd.DataFrame(metrics).to_csv(output / "EARLY_PEAKS.csv", index=False, encoding="utf-8-sig")


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    experiments = args.root / "experiments"
    data = experiments / "v193_dataalign_rf_20261207"
    previous = data / "rf_identifiability_20261207"
    official = experiments / "v19_propagation_events_20261201/front_surface_alignment_20261203"
    guard = official_guard(official / "qualify_source_offsets.py")
    configs, boards = load_context(data / "dataset")
    geometry = {name: dict(boards[name], row_order=np.argsort(boards[name]["spans"]["source_row"])) for name in BOARDS}
    alignment = Path(read(configs["configs"]["A"]["F1"])["required_front_alignment"]["manifest"])
    shared, offsets, template, templates = shared_offsets(geometry, configs, previous / "results", alignment, guard)
    offsets.to_csv(args.output / "FRONT_OFFSETS.csv", index=False, encoding="utf-8-sig")
    np.savez(args.output / "TEMPLATES.npz", common=template, **templates)
    plot_new_waveforms(previous / "waveforms_110_111/ALIGNED_RF.npz", shared, args.output)
    fit_table = pd.read_csv(previous / "results/FIT_RECEIPTS.csv", float_precision="round_trip")
    fit_table = fit_table.query("K==3 and target==3 and pair=='110↔111' and arm=='A'")
    records, max_difference = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {fold: pool.submit(source_models, fold, geometry, shared, previous / "results", fit_table,
                                  args.output) for fold in FOLDS}
        for fold, job in jobs.items():
            rows, parity = job.result()
            records.extend(rows)
            max_difference.append(parity)
            print(f"{fold}: {len(rows)} score rows, archived A maximum difference {parity}", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(args.output / "BOARD_RESULTS.csv", index=False, encoding="utf-8-sig")
    metrics = ["auc", "recall_matched", "recall_train_locked", "fpr_train_locked"]
    by_board = df.groupby(["board", "mode", "view", "model", "budget"])[metrics].mean().reset_index()
    by_board.to_csv(args.output / "BOARD_BY_MODEL.csv", index=False, encoding="utf-8-sig")
    by_board.groupby(["board", "mode", "view", "budget"])[metrics].median().to_csv(
        args.output / "BOARD_MEDIANS.csv", encoding="utf-8-sig")
    write_json(args.output / "VERIFY.json", dict(official_guarded_offsets_replayed=len(offsets),
        unique_dev_points=int(offsets.development.sum()), support_fallbacks=int(offsets.support_fallback.sum()),
        same_physical_boards_and_source_rows=True,
        reference="one median of the four frozen front-only templates (equal board weight and normalized positive peak)",
        original_score_models=len(FOLDS)*len(VIEWS)*len(MODELS), original_score_max_abs_difference=max(max_difference),
        network_training=False, score_metric_rows=len(df),
        files={p.name: sha(p) for p in sorted(args.output.iterdir())}))


if __name__ == "__main__":
    main()
