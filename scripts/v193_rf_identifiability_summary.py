"""Aggregate and independently recalculate retained v1.9.3 point scores."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v193_rf_identifiability import (
    BUDGETS, FOLDS, MODELS, VIEWS, all_pairs, frozen_labels, load_context, read,
)


METRICS = ["auc", "recall_matched", "recall_deterministic", "fpr_deterministic",
           "recall_train_locked", "fpr_train_locked"]
DIMENSIONS = ["K", "target", "pair", "arm", "view", "model", "support", "budget"]
CONTRASTS = (
    ("target_before", "target"), ("target_after", "target"), ("full", "target"),
    ("target", "abs"), ("target", "spectrum"), ("spectrum_signed", "spectrum"),
    ("spectrum_abs", "spectrum"), ("spectrum_signed", "spectrum_abs"),
)


def write_csv(output, name, data):
    data.to_csv(output / name, encoding="utf-8-sig", index=False)


def combine(output, stem):
    # Rounding a score threshold on CSV readback can flip the whole group of ties.
    return pd.concat([pd.read_csv(output / f"{f}_{stem}.csv", float_precision="round_trip")
                      for f in FOLDS], ignore_index=True)


def wide_keys():
    return ["fold", "K", "target", "pair", "board", "support", "budget", "model"]


def summarize(output, board, support, fit):
    counts = ["negative", "positive", "common_cells"]
    board_mean = board.groupby(["board", *DIMENSIONS], sort=True)[[*METRICS, *counts]].mean().reset_index()
    write_csv(output, "BOARD_MEAN.csv", board_mean)
    summary = board_mean.groupby(DIMENSIONS)[METRICS].agg(["count", "mean", "min", "max"])
    summary.columns = ["_".join(col) for col in summary]
    summary = summary.reset_index()
    write_csv(output, "PAIR_SUMMARY.csv", summary)

    effects = []
    for lhs, rhs in CONTRASTS:
        extra = ["arm"]
        if lhs == "full":
            # The across-input comparison holds model, observation and held-out rows fixed.
            za = board[board.arm == "A"].merge(board[board.arm == "Z"],
                 on=[*wide_keys(), "view"], validate="one_to_one", suffixes=("_A", "_B"))
            za["contrast"], za["arm"] = "A_vs_Z", "A_vs_Z"
            effects.append(effect_rows(za))
        paired = board[board.view == lhs].merge(board[board.view == rhs],
                     on=[*wide_keys(), *extra], validate="one_to_one", suffixes=("_A", "_B"))
        paired["contrast"], paired["view"] = f"{lhs}_vs_{rhs}", lhs
        effects.append(effect_rows(paired))
    event_effects = pd.concat(effects, ignore_index=True)
    keys = [k for k in ["contrast", "view", "arm", *wide_keys()] if k not in ("fold", "board")]
    metrics = [name + "_delta" for name in METRICS]
    board_effects = event_effects.groupby([*keys, "board"])[metrics].mean().reset_index()
    write_csv(output, "PAIRED_BOARD_EFFECTS.csv", board_effects)
    effect_summary = board_effects.groupby(keys)[metrics].agg(["count", "mean", "min", "max"])
    effect_summary.columns = ["_".join(col) for col in effect_summary]
    effect_summary = effect_summary.reset_index()
    focus = "recall_matched_delta"
    win_counts = board_effects.groupby(keys)[focus].agg(
        improved=lambda delta: (delta > 1e-10).sum(),
        declined=lambda delta: (delta < -1e-10).sum(),
        same=lambda delta: (delta.abs() <= 1e-10).sum()).reset_index()
    write_csv(output, "PAIRED_EFFECTS.csv", effect_summary.merge(win_counts, on=keys))

    write_csv(output, "BOARD_RESULTS.csv", board)
    write_csv(output, "FIT_RECEIPTS.csv", fit)
    write_csv(output, "SPATIAL_SUPPORT.csv", support)
    return summary, effect_summary


def effect_rows(paired):
    for col in ("negative", "positive", "weight_negative", "weight_positive", "common_cells"):
        np.testing.assert_array_equal(paired[f"{col}_A"], paired[f"{col}_B"])
    for col in METRICS:
        paired[col + "_delta"] = paired[col + "_A"] - paired[col + "_B"]
    return paired[["contrast", "arm", "view", *wide_keys(), *(name + "_delta" for name in METRICS)]]


def empirical(y, x, w, budget):
    """Explicitly count tied threshold groups and independently interpolate their ROC."""
    order = np.argsort(-x, kind="stable")
    xs = x[order]
    cuts = np.r_[np.flatnonzero(xs[:-1] != xs[1:]), len(xs) - 1]
    pos = np.cumsum(w[order] * y[order])
    neg = np.cumsum(w[order] * (1 - y[order]))
    fpr = np.r_[0., neg[cuts] / neg[-1]]
    tpr = np.r_[0., pos[cuts] / pos[-1]]
    left = max(np.where(fpr <= budget + 1e-12)[0])
    interpolated = np.interp(budget, fpr, tpr)
    if np.isclose(fpr[left], budget, rtol=0, atol=1e-12):
        interpolated = tpr[left]
    area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    threshold = xs[cuts[left - 1]] if left else np.inf
    return area, interpolated, tpr[left], fpr[left], threshold


def verify(output, board, support, fit):
    pair_keys = {(k, target + 1, f"{lo:0{k}b}↔{hi:0{k}b}") for k, target, lo, hi in all_pairs()}
    assert set(zip(support.K, support.target, support.pair)) == pair_keys
    assert len(fit[fit.status != "scored"]) + fit[fit.status == "scored"].groupby(
        ["fold", "K", "target", "pair"]).ngroups == 80
    scored = fit[fit.status == "scored"]
    assert not scored.duplicated(["fold", "K", "target", "pair", "arm", "view", "model", "budget"]).any()
    assert scored.groupby(["fold", "K", "target", "pair"]).size().eq(
        2 * len(VIEWS) * len(MODELS) * len(BUDGETS)).all()
    assert not board.duplicated([*wide_keys(), "arm", "view"]).any()

    count = 0
    weights_checks = 0
    combos = set()
    rng = np.random.default_rng(19323)
    run_dirs = list(output.glob("F*_K*.npz"))
    assert len(run_dirs) == scored.groupby(["fold", "K", "target", "pair"]).ngroups
    fit_groups = {key: val for key, val in scored.groupby(["fold", "K", "target", "pair"])}
    board_groups = {key: val for key, val in board.groupby(["fold", "K", "target", "pair"])}
    for path in run_dirs:
        fold, k, target, lo, hi = re.fullmatch(r"(F\d)_K(\d)_I(\d)_(\d+)_(\d+)", path.stem).groups()
        key = fold, int(k), int(target), f"{lo}↔{hi}"
        budget_records = fit_groups[key]
        observed = board_groups[key]
        with np.load(path, allow_pickle=False) as z:
            dev_ids = set(z["board"])
            assert dev_ids.isdisjoint(z["fit_board"]) and dev_ids.isdisjoint(z["cal_board"])
            frame = pd.DataFrame({nm: z[nm] for nm in ("board", "label", "source_row", "weight", "cell")})
            assert not frame.duplicated(["board", "source_row"]).any()
            for arm in ("A", "Z"):
                for name in MODELS:
                    view = rng.choice(VIEWS)
                    combos.add((arm, name, str(view)))
                    label = f"{arm}__{view}__{name}"
                    frame["score"] = z[label]
                    record = budget_records.query("arm == @arm and view == @view and model == @name")
                    for f in record.itertuples():
                        if f.calibration_points:
                            _, _, _, rate, threshold = empirical(z["cal_label"], z["cal__" + label],
                                                                 z["cal_weight"], f.budget)
                            np.testing.assert_allclose([rate, threshold], [f.train_realized_fpr, f.threshold])
                    for b, d in frame.groupby("board"):
                        at = observed.query("board == @b and arm == @arm and view == @view and model == @name")
                        grouped = d.pivot_table(index="cell", columns="label", values="weight", aggfunc="size")
                        clean = grouped.reindex(columns=[0, 1]).dropna()
                        cells = list(clean.index[(clean >= 5).all(axis=1)])
                        match = d[d.cell.isin(cells)].copy()
                        if len(match):
                            match["weight"] /= match.groupby(["cell", "label"]).weight.transform("sum")
                            masses = match.groupby(["cell", "label"]).weight.sum()
                            np.testing.assert_allclose(masses, 1, atol=1e-12)
                            weights_checks += 1
                        for stage, subset in (("board", d), ("matched_4x4", match)):
                            y, scores, w = (subset[x].to_numpy() for x in ("label", "score", "weight"))
                            for row in at[at.support == stage].itertuples():
                                assert int(sum(y == 0)) == row.negative and int(sum(y == 1)) == row.positive
                                target_threshold = record.loc[record.budget == row.budget, "threshold"].iat[0]
                                for cls, value in ((0, row.fpr_train_locked), (1, row.recall_train_locked)):
                                    if np.isnan(target_threshold) or not np.any(y == cls):
                                        assert np.isnan(value)
                                    else:
                                        hit = scores[y == cls] >= target_threshold
                                        np.testing.assert_allclose(np.average(hit, weights=w[y == cls]), value)
                                if len(set(y)) == 2:
                                    result = empirical(y, scores, w, row.budget)
                                    np.testing.assert_allclose(result[:4], [row.auc, row.recall_matched,
                                        row.recall_deterministic, row.fpr_deterministic], atol=1e-10, rtol=0)
                                else:
                                    assert np.isnan(row.recall_matched)
                                count += 1
    with (output / "VERIFICATION.json").open("w", encoding="utf8") as stream:
        json.dump(dict(fold_pair_slots=80, score_files=len(run_dirs), classical_scored_arms=len(scored)//2,
                       recalled_table_rows=count, matched_cell_weight_checks=weights_checks,
                       arm_model_view_combinations_sampled=len(combos), physical_board_isolation=True,
                       status="passed"), stream, indent=2)
        stream.write("\n")


def input_audits(root, output):
    dataset = root / "experiments/v193_dataalign_rf_20261207/dataset"
    archive = root / "experiments/v192_state_information_20261204/results"
    configs, boards = load_context(dataset)
    rows, inputs, parity = [], [], []
    for fold in FOLDS:
        entry = read(configs["configs"]["A"][fold])["folds"][0]
        dev, checked = frozen_labels(archive / fold / "DEV_RF.npz", boards, entry["validation"], "dev")
        train, _ = frozen_labels(archive / fold / "TRAIN_RF.npz", boards, entry["train"], "train")
        parity.append(dict(fold=fold, target_windows_recomputed=checked, samples_per_window=160))
        for role, frame in (("train", train), ("dev", dev)):
            for (name, k, state), group in frame.groupby(["board", "K", "state"]):
                inputs.append(dict(fold=fold, role=role, board=name, K=k,
                                   state=f"{state:0{k}b}" if state >= 0 else "unknown", rows=len(group),
                                   complete_both=int(group.full_span.sum()),
                                   complete_with_xy=int((group.full_span & (group.cell >= 0)).sum())))
        good = dev[(dev.K == 3) & dev.full_span & (dev.cell >= 0)]
        for name, panel in good.groupby("board"):
            for lo in range(0, 8, 2):
                neg, pos = (boards[name]["xy"][panel.loc[panel.state == state, "row_index"].to_numpy()]
                            for state in (lo, lo + 1))
                row = dict(fold=fold, board=name, state=f"{lo:03b}/{lo+1:03b}",
                           n_negative=len(neg), n_positive=len(pos), nearest_cross_label_mm=None)
                for label, source, other in (("negative", neg, pos), ("positive", pos, neg)):
                    dist = cKDTree(other).query(source)[0] if len(neg) and len(pos) else np.array([])
                    for radius in (1, 2, 5):
                        row[f"{label}_within_{radius}mm"] = int(sum(dist <= radius))
                    if label == "negative" and len(dist):
                        row["nearest_cross_label_mm"] = float(dist.min())
                rows.append(row)
    write_csv(output, "I3_SPATIAL_DISTANCE.csv", pd.DataFrame(rows))
    write_csv(output, "INPUT_SUPPORT.csv", pd.DataFrame(inputs))
    write_csv(output, "TARGET_RF_PARITY.csv", pd.DataFrame(parity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    board, support, fit = [combine(args.output, key) for key in ("BOARD", "SUPPORT", "FIT")]
    verify(args.output, board, support, fit)
    summarize(args.output, board, support, fit)
    input_audits(args.root, args.output)
    files = [p for p in sorted(args.output.iterdir()) if p.name != "ARTIFACTS.csv"]
    write_csv(args.output, "ARTIFACTS.csv", pd.DataFrame([
        dict(file=p.name, bytes=p.stat().st_size, sha256=hash_file(p)) for p in files if p.is_file()]))


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
