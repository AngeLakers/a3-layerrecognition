"""Offline weighted 110 versus 101 location diagnosis from PRAFE validation exports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from a3_ultrasound.evaluation.v16_metrics import ratio


STATES = ((1, 1, 0), (1, 0, 1))


def weighted_auc(score, positive, weight):
    """Rank AUROC with half credit for ties and product weights for each pair."""
    order = np.argsort(score, kind="stable")
    score, positive, weight = score[order], positive[order], weight[order]
    starts = np.r_[0, np.flatnonzero(score[1:] != score[:-1]) + 1]
    pos = np.add.reduceat(weight * positive, starts)
    neg = np.add.reduceat(weight * ~positive, starts)
    return float(pos @ (np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum()))


def evaluate_board(records):
    if not records:
        logits = np.empty((0, 3))
        positive = np.empty(0, dtype=bool)
        weight = np.empty(0)
    else:
        logits = np.asarray([row[0] for row in records])
        positive = np.asarray([row[1] for row in records], dtype=bool)
        weight = np.asarray([row[2] for row in records])
    truth = np.asarray(STATES)[positive.astype(int)]
    score = logits[:, 2] - logits[:, 1]
    calls = (logits >= 0).astype(int)
    eligible = np.ones(len(truth), dtype=bool)
    supported = positive.any() and (~positive).any()
    error_to_101 = ratio(score > 0, ~positive, weight)
    error_to_110 = ratio(score <= 0, positive, weight)
    metrics = dict(
        pair_auc=weighted_auc(score, positive, weight) if supported else None,
        pair_balanced_accuracy=1 - (error_to_101["value"] + error_to_110["value"]) / 2 if supported else None,
        forced_110_as_101=error_to_101,
        forced_101_as_110=error_to_110,
        exact_110_as_101=ratio((calls == STATES[1]).all(-1), ~positive, weight),
        exact_101_as_110=ratio((calls == STATES[0]).all(-1), positive, weight),
        exact_state_accuracy=ratio((calls == truth).all(-1), eligible, weight),
        pair_score_tie_rate=ratio(score == 0, eligible, weight),
    )
    for k in range(3):
        metrics[f"i{k+1}_miss_rate"] = ratio(calls[:, k] == 0, truth[:, k] == 1, weight)
        metrics[f"i{k+1}_false_positive_rate"] = ratio(calls[:, k] == 1, truth[:, k] == 0, weight)
    counts = {}
    for code, keep in (("110", ~positive), ("101", positive)):
        w = weight[keep]
        counts[code] = dict(records=len(w), weight=float(w.sum()),
                            kish=float(w.sum() ** 2 / (w @ w)) if len(w) else 0.0)
    return dict(support=counts, metrics=metrics)


def validation_boards(path):
    boards = {}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            interface = np.asarray(row["interface_mask"], dtype=bool)
            if interface.sum() != 3:
                continue
            point = row["sample_id"]
            if point in seen:
                raise ValueError("Duplicate K3 point in validation predictions.")
            seen.add(point)
            group = boards.setdefault(row["specimen_id"], dict(observed_k3=0, complete_k3=0, pair=[]))
            group["observed_k3"] += 1
            supported = np.asarray(row["label_mask"], dtype=bool)[interface]
            if not supported.all():
                continue
            group["complete_k3"] += 1
            truth = tuple(np.asarray(row["y"])[interface])
            if truth not in STATES:
                continue
            logits = np.asarray(row["logits"], dtype=float)[interface]
            weight = float(row["sample_weight"])
            if not np.isfinite(logits).all() or not np.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid eligible point in validation predictions.")
            group["pair"].append((logits, truth == STATES[1], weight))
    return {board: dict(evaluate_board(group["pair"]), observed_k3=group["observed_k3"],
                        complete_k3=group["complete_k3"], eligible_pair=len(group["pair"]))
            for board, group in sorted(boards.items())}


def evaluate_files(files):
    folds = {fold: validation_boards(path) for fold, path in files.items()}
    values = {}
    for boards in folds.values():
        for board, result in boards.items():
            for metric, value in result["metrics"].items():
                if isinstance(value, dict):
                    value = value["value"]
                by_board = values.setdefault(metric, {})
                if value is not None:
                    by_board.setdefault(board, []).append(value)
    mean = {metric: dict(value=float(np.mean([np.mean(x) for x in rows.values()])) if rows else None,
                         boards=len(rows))
            for metric, rows in values.items()}
    return dict(scope="development_location_pair", positive_state="101", negative_state="110",
                fold_boards=folds, physical_board_equal_mean=mean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", action="append", nargs=2, metavar=("FOLD", "VALIDATION_JSONL"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = {fold: Path(path) for fold, path in args.predictions}
    if len(inputs) != len(args.predictions) or not set(inputs) <= {"F1", "F2", "F3", "F4", "F5"}:
        parser.error("Supply distinct registered development folds.")
    result = evaluate_files(inputs)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
