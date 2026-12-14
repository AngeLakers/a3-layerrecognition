"""Source-calibrated point threshold and paired development observations."""

import math

import numpy as np

from .prafe_v195_r1_data import CAL_NORMAL_MIN


def complete_normal(meta):
    real = meta["interface"]
    complete = (meta["reliable"] | ~real).all(axis=1)
    normal = ((meta["y"] == 0) | ~real).all(axis=1)
    return complete, normal


def lock_point_threshold(meta, logits, *, budget=.02, min_normal=CAL_NORMAL_MIN):
    real = meta["interface"]
    complete, normal = complete_normal(meta)
    point = np.where(real, logits.astype(np.float64), -np.inf).max(axis=1)
    if not (0 <= budget < 1) or not np.isfinite(logits[real]).all():
        raise ValueError("Invalid point budget or active logit")
    score, weight, counts = [], [], {}
    for plate in np.unique(meta["board"]):
        take = (meta["board"] == plate) & complete & normal
        counts[str(plate)] = int(take.sum())
        w = meta["weight"][take].astype(np.float64)
        if not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Invalid calibration weights")
        if len(w):
            score.extend(point[take])
            weight.extend(w / w.sum())
    if not counts or any(n < min_normal for n in counts.values()):
        return dict(status="insufficient_source_normals", threshold=None, counts=counts)
    score, weight = np.array(score), np.array(weight) / len(counts)
    groups, membership = np.unique(score, return_inverse=True)
    mass = np.bincount(membership, weights=weight)
    above = np.r_[np.cumsum(mass[:0:-1])[::-1], 0.]
    threshold = groups[np.flatnonzero(above <= budget)[0]]
    # Save the realized strict-tie FPR in the same precision as deployment.
    source_fpr = math.fsum(weight[score > threshold])
    if source_fpr > budget + 1e-15:
        raise ValueError("Source threshold exceeds point budget")
    return dict(status="locked", threshold=float(threshold), counts=counts,
                budget=budget, rule="float64_logit_gt_threshold", source_fpr=source_fpr)


def rate(numerator, denominator, weights):
    mass = float(weights[denominator].sum())
    return dict(support=int(denominator.sum()), weight=mass,
                value=float(weights[numerator & denominator].sum()) / mass if mass else None)


def report_arm(meta, logits, cut, eligible):
    if cut is None:
        return {"status": "missing_calibration"}
    complete, normal = complete_normal(meta)
    real = meta["interface"]
    truth = meta["y"].astype(bool)
    pred = (logits.astype(np.float64) > cut) & real
    correct = ((pred == truth) | ~real).all(1)
    alert = pred.any(1)
    weight = meta["weight"]
    y = meta["y"]
    by_board = {}
    for board in np.unique(meta["board"]):
        take = meta["board"] == board
        healthy_deep = complete & ~normal & take
        item = {
            "normal_point_fpr": rate(alert, complete & normal & take, weight),
            "abnormal_exact": rate(correct, complete & ~normal & take, weight),
            "all_exact": rate(correct, complete & take, weight),
            "fallback_slots": int((real[take] & ~eligible[take]).sum()),
            "healthy_deep_fpr": {},
            "positive_recall": {},
            "state_pairs": {},
        }
        for k in (1, 2):
            item["healthy_deep_fpr"][str(k+1)] = rate(pred[:, k], healthy_deep & real[:, k] & ~truth[:, k], weight)
            item["positive_recall"][str(k+1)] = rate(pred[:, k], take & meta["reliable"][:, k] & truth[:, k], weight)
        for key, negative, positive, k in (
                ("10_vs_11", (1, 0), (1, 1), 1),
                ("010_vs_011", (0, 1, 0), (0, 1, 1), 2),
                ("110_vs_111", (1, 1, 0), (1, 1, 1), 2)):
            use = complete & take & (real.sum(axis=1) == k + 1)
            item["state_pairs"][key] = dict(
                fpr=rate(pred[:, k], use & (y[:, :k+1] == negative).all(1), weight),
                recall=rate(pred[:, k], use & (y[:, :k+1] == positive).all(1), weight))
        by_board[str(board)] = item
    return dict(status="locked", by_board=by_board)


def paired_bce(meta, left, right, use, k):
    result = {}
    delta = (np.logaddexp(0, left[:, k]) - meta["y"][:, k]*left[:, k]
             - np.logaddexp(0, right[:, k]) + meta["y"][:, k]*right[:, k])
    for board in np.unique(meta["board"]):
        keep = use & (meta["board"] == board)
        counts = np.bincount(meta["y"][keep, k], minlength=2)
        result[str(board)] = dict(positive=int(counts[1]), negative=int(counts[0]),
            left_minus_right=float(np.average(delta[keep], weights=meta["weight"][keep]))
            if np.all(counts > 0) else None)
    return result
