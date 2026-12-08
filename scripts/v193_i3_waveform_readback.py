"""Waveform and score readback for the v1.9.3 I3 110/111 development pair."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from v193_rf_identifiability import FOLDS, MODELS, curve, expected_tpr, frozen_labels, load_context, read


BOARDS = ("TCL4-1", "TCL4-2", "TCL4-3", "TCL4-4")
COLORS = ("#0F4D92", "#B64342")
QUANTILES = (.1, .5, .9)


def load_pair(root, dataset, results, configurations, geometry):
    archive = root / "experiments/v192_state_information_20261204/results"
    by_board = {}
    summary = []
    for fold in FOLDS:
        config = read(configurations["configs"]["A"][fold])
        roles = config["folds"][0]
        tbase = {row["board"]: row for row in read(config["timebase_calibration_path"])["rows"]}
        data, _ = frozen_labels(archive / fold / "DEV_RF.npz", geometry, roles["validation"], "dev")
        expected = data[(data.K == 3) & data.state.isin((6, 7)) & data.full_span & (data.cell >= 0)]
        with np.load(results / f"{fold}_K3_I3_110_111.npz", allow_pickle=False) as saved:
            expected_labels = (expected.state == 7).astype("int8")
            for col, values in (("board", expected.board), ("row_index", expected.row_index),
                                ("source_row", expected.source_row), ("label", expected_labels),
                                ("weight", expected.weight), ("cell", expected.cell)):
                np.testing.assert_array_equal(values.to_numpy(), saved[col])
            for name in np.unique(saved["board"]):
                group = np.flatnonzero(saved["board"] == name)
                assert name in roles["validation"] and name not in roles["train"]
                b = geometry[name]
                rows = saved["row_index"][group]
                ids = saved["source_row"][group]
                span = b["spans"][rows]
                y = saved["label"][group]
                xy = b["xy"][rows]
                shifted = b["rf"][span["A_start"][:, None] + np.arange(b["length"])] / b["divisor"]
                if name in by_board:
                    previous = by_board[name]
                    for field, values in (("source_row", ids), ("label", y), ("aligned_rf", shifted), ("xy_mm", xy)):
                        np.testing.assert_array_equal(previous[field], values)
                else:
                    centers = b["centers"]
                    times = (np.arange(b["length"]) - centers[2]) / b["fs"] * 1e6
                    backwall = read(dataset / "RF_VIEW_MANIFEST.json")["boards"][name]["backwall_center"]
                    reference = (np.r_[tbase[name]["t_start"]["median"],
                                  tbase[name]["selected_tau"], backwall] - tbase[name]["selected_tau"][2]) / b["fs"] * 1e6
                    lower = int(np.ceil(centers[2] - 80))
                    by_board[name] = dict(time_us=times, markers_us=reference, source_row=ids, label=y, xy_mm=xy,
                                          lag_samples=span["lag"], aligned_rf=shifted,
                                          target_interval=np.array([lower, lower + 160]))
                for arm in ("A", "Z"):
                    for view in ("target", "target_before", "target_after", "full"):
                        for model in MODELS:
                            value = saved[f"{arm}__{view}__{model}"][group]
                            weight = saved["weight"][group]
                            auc = roc_auc_score(y, value, sample_weight=weight)
                            reversed_recall = expected_tpr(curve(y, -value, weight), .02)
                            summary.append(dict(fold=fold, board=name, arm=arm, view=view, model=model,
                                                auc=auc, reversed_score_recall_at_2pct=reversed_recall,
                                                median_score_110=np.median(value[y == 0]),
                                                median_score_111=np.median(value[y == 1])))
    if set(by_board) != set(BOARDS):
        raise ValueError("Expected the four TCL4 development boards.")
    return by_board, pd.DataFrame(summary)


def limits(records, zoom):
    values = []
    for r in records.values():
        a, b = r["target_interval"]
        rg = slice(a, b) if zoom else slice(None)
        for label in (0, 1):
            values.append(np.max(np.abs(np.quantile(r["aligned_rf"][r["label"] == label, rg], (.1, .9), axis=0))))
    return 1.10 * max(values)


def figures(records, output, arm="A", alignment="DataAlign"):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .85, "font.size": 12, "svg.fonttype": "none",
                         "axes.unicode_minus": True})
    for zoom, region in ((False, "full"), (True, "zoom")):
        fig, axs = plt.subplots(2, 2, figsize=(12.6, 7.5), sharey=True, sharex=True)
        fig.subplots_adjust(left=.10, right=.97, bottom=.13, top=.785, hspace=.37, wspace=.15)
        title = "I3 detail" if zoom else "Full A-scan"
        fig.text(.10, .955, f"{title} after {alignment}", fontsize=20, weight="bold")
        fig.text(.10, .916, "Four held-out development boards  |  Time zero = frozen I3 reference",
                 fontsize=11, color="#4D4D4D")
        ymax = limits(records, zoom)
        xlo = min(r["time_us"][0] for r in records.values())
        xhi = max(r["time_us"][-1] for r in records.values())
        for ax, name in zip(axs.ravel(), BOARDS):
            r = records[name]
            y, x = r["label"], r["time_us"]
            lower, upper = r["target_interval"]
            ax.axhline(0, color="#989898", lw=.6, zorder=1)
            ax.axvspan(x[lower], x[upper], color="#E8EBEF", zorder=0)
            for kind, position in zip(("FS", "I1", "I2", "I3", "BW"), r["markers_us"]):
                if zoom and kind != "I3":
                    continue
                ax.axvline(position, color="#5C6268", lw=.75, ls="--", alpha=.8, zorder=1)
                if not zoom:
                    ax.text(position, .96, kind, transform=ax.get_xaxis_transform(),
                            ha="center", va="top", color="#3F464B", fontsize=9)
            for label, color in enumerate(COLORS):
                low, middle, high = np.quantile(r["aligned_rf"][y == label], QUANTILES, axis=0)
                ax.fill_between(x, low, high, color=color, alpha=.17, lw=0, zorder=2)
                ax.plot(x, middle, color=color, lw=1.5, zorder=3, ls="-" if label == 0 else "--")
            counts = np.bincount(y, minlength=2)
            ax.set_title(f"{name}   |   {counts[0]} / {counts[1]} traces", loc="left", fontsize=13, weight="bold")
            ax.set_ylim(-ymax, ymax)
            ax.set_xlim((-.57, .57) if zoom else (xlo, xhi))
            ax.yaxis.grid(True, lw=.5, color="#E3E5E8")
            ax.tick_params(direction="out", colors="#333333")
        fig.supxlabel("Time relative to I3 (µs)", y=.064, fontsize=12)
        fig.supylabel("Signed RF amplitude (fixed divisor 131)", x=.026, fontsize=12)
        handles = [Line2D([], [], color=color, lw=2, ls=style, label=label) for color, style, label
                   in zip(COLORS, ("-", "--"), ("110 median", "111 median"))]
        handles.extend([Patch(facecolor="#BDC9D8", alpha=.55, label="P10–P90 across traces"),
                        Patch(facecolor="#E8EBEF", label="I3 target window")])
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.095, .884),
                   ncol=4, frameon=False, fontsize=11)
        fig.savefig(output / f"I3_110_111_{arm}_{region}.png", dpi=240, facecolor="white")
        fig.savefig(output / f"I3_110_111_{arm}_{region}.svg", facecolor="white")
        plt.close(fig)


def statistics(records, scores, results, out):
    metric = pd.read_csv(results / "BOARD_RESULTS.csv", float_precision="round_trip")
    metric = metric.query("K == 3 and target == 3 and pair == '110↔111' and support == 'board' and budget == .02")
    auc_check = metric[metric.view.isin(scores.view.unique())].merge(
        scores, on=["fold", "board", "arm", "view", "model"], suffixes=("_archive", "_recomputed"),
        validate="one_to_one")
    assert len(auc_check) == len(scores)
    np.testing.assert_allclose(auc_check.auc_archive, auc_check.auc_recomputed, atol=2e-13, rtol=0)
    scores = scores.merge(metric[["fold", "board", "arm", "view", "model", "recall_matched",
                                 "recall_train_locked", "fpr_train_locked"]],
                          on=["fold", "board", "arm", "view", "model"], validate="one_to_one")
    scores.to_csv(out / "SCORE_READBACK.csv", index=False, encoding="utf-8-sig")
    columns = ["auc", "recall_matched", "recall_train_locked", "fpr_train_locked", "reversed_score_recall_at_2pct"]
    paired = scores.groupby(["board", "arm", "view", "model"])[columns].mean().reset_index()
    paired.groupby(["board", "arm", "view"])[columns].median().to_csv(
        out / "BOARD_SCORE_MEDIANS.csv", encoding="utf-8-sig")

    rows = []
    xy = []
    for name, r in records.items():
        label = r["label"]
        a, b = r["target_interval"]
        x = r["aligned_rf"][:, a:b].astype(np.float64)
        amps = np.sqrt(np.mean(x**2, axis=1))
        medians = [np.median(x[label == cls], axis=0) for cls in (0, 1)]
        corr = np.corrcoef(medians)[0, 1]
        time_us = r["time_us"][a:b]
        early = (time_us >= -.44) & (time_us <= -.13)
        distances = np.sqrt(np.sum((r["xy_mm"][label == 0][:, None] - r["xy_mm"][label == 1][None, :])**2, axis=-1))
        for cls in (0, 1):
            use = label == cls
            qlo, qmed, qhi = np.quantile(amps[use], QUANTILES)
            llo, lmed, lhi = np.quantile(r["lag_samples"][use], QUANTILES)
            rows.append(dict(board=name, state=110 + cls, n=int(use.sum()),
                             rms_p10=qlo, rms_median=qmed, rms_p90=qhi, lag_p10=llo,
                             lag_median=lmed, lag_p90=lhi, nearest_cross_state_mm=distances.min(),
                             early_positive_peak_us=time_us[early][medians[cls][early].argmax()],
                             corr_between_signed_medians=corr, auc_using_ascending_rms=roc_auc_score(label, amps)))
        xy.append(pd.DataFrame(dict(board=name, state=label + 110, source_row=r["source_row"],
                                   x_mm=r["xy_mm"][:, 0], y_mm=r["xy_mm"][:, 1], lag_samples=r["lag_samples"],
                                   local_rms=amps)))
    pd.DataFrame(rows).sort_values(["board", "state"]).to_csv(out / "WAVEFORM_SUMMARY.csv", index=False, encoding="utf-8-sig")
    pd.concat(xy).sort_values(["board", "source_row"]).to_csv(out / "TRACE_INDEX.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "ALIGNED_RF.npz", **{f"{b}_{key}": val for b, r in records.items() for key, val in r.items()})
    return len(auc_check)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    experiment = args.root / "experiments/v193_dataalign_rf_20261207"
    dataset = experiment / "dataset"
    results = experiment / "rf_identifiability_20261207/results"
    args.output.mkdir(exist_ok=False)
    config, geometry = load_context(dataset)
    pair, scores = load_pair(args.root, dataset, results, config, geometry)
    checks = statistics(pair, scores, results, args.output)
    figures(pair, args.output)
    receipt = dict(status="passed", scope="v1.9.3 A view, four held-out K3 boards, 110/111, I3",
                   unique_traces=sum(len(r["label"]) for r in pair.values()),
                   duplicated_validation_board_exact_trace_parity=True,
                   held_out_score_auc_rows_recomputed=checks,
                   script_sha256=sha(Path(__file__)),
                   rf_view_manifest_sha256=config["rf_manifest_sha256"],
                   source_score_files={p.name: sha(p) for p in sorted(results.glob("F*_K3_I3_110_111.npz"))},
                   files={p.name: sha(p) for p in sorted(args.output.iterdir())})
    (args.output / "READBACK.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
