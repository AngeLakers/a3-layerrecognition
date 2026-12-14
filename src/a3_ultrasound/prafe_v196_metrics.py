"""Fixed operating point and offline ranking for the ten-board v1.9.6 screen."""
from hashlib import sha256
from itertools import product
from math import fsum

import numpy as np

from .prafe_v195_r1_data import PLATES
from .prafe_v195_r1_metrics import rate
from .models.prafe_v196 import OPTIONAL

PRIMARY = {2: "10/11", 3: "101/111"}
PROTECT = ("10/11", "101/111", "100/110", "010/011", "100/101", "110/111")
EXTRA = ("00/01", "000/001", "000/010", "001/011")
SINGLE = ("10", "01", "100", "010", "001")
META = ("board", "row", "weight", "interface", "reliable", "y")
EPS = 1e-12


def historical_digest(meta, board):
    """Exactly the archived pair_support.py identity, including dtype and unknowns."""
    rows = np.flatnonzero(meta["board"] == board)
    order = rows[np.argsort(meta["row"][rows])]
    if not len(rows) or len(np.unique(meta["row"][rows])) != len(rows):
        raise ValueError("Empty or repeated evaluation point")
    digest = sha256()
    for key in ("row", "interface", "reliable", "y", "weight"):
        value = np.ascontiguousarray(meta[key][order])
        digest.update(str((key, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def ranking(score, positive, weight):
    """Highest inclusive threshold reaching 90% weighted recall. Never break a tie."""
    score = np.asarray(score, dtype=float)
    weight = np.asarray(weight, dtype=float)
    positive = np.asarray(positive)
    if (score.ndim != 1 or score.shape != weight.shape or score.shape != positive.shape
            or positive.dtype != bool or not np.isfinite(score).all()
            or not np.isfinite(weight).all() or (weight <= 0).any()):
        raise ValueError("Invalid pair scores, labels or weights")
    result = dict(n_pos=int(positive.sum()), n_neg=int((~positive).sum()),
                  w_pos=float(weight[positive].sum()), w_neg=float(weight[~positive].sum()),
                  threshold=None, fpr90=None, recall=None, fp=None, fp_weight=None, auroc=None)
    if not result["n_pos"] or not result["n_neg"]:
        return result
    levels, group = np.unique(score, return_inverse=True)
    p = np.bincount(group, weights=weight * positive)
    n = np.bincount(group, weights=weight * ~positive)
    # Registered weights are small integers. For fractional weights use the
    # exact common power-of-two denominator of the supplied float64 values.
    if (weight == np.floor(weight)).all() and p.sum() < 2**49:
        mass = p[::-1].cumsum()
        ix = int(np.flatnonzero(10 * mass >= 9 * p.sum())[0])
        cut = float(levels[::-1][ix])
        recall = float(mass[ix] / p.sum())
    else:
        order = np.flatnonzero(positive)
        order = order[np.argsort(score[order])[::-1]]
        ratios = [float(weight[i]).as_integer_ratio() for i in order]
        scale = max(den for _, den in ratios)
        exact = [num * (scale // den) for num, den in ratios]
        total, hits = sum(exact), 0
        for i, mass in zip(order, exact, strict=True):
            hits += mass
            if 10 * hits >= 9 * total:
                cut = float(score[i])
                break
        recall = sum(mass for i, mass in zip(order, exact, strict=True) if score[i] >= cut) / total
    false_alert = (score >= cut) & ~positive
    fp_mass = float(weight[false_alert].sum())
    # Probability a positive outranks a negative, half credit at equal logits.
    auc = np.dot(p, n.cumsum() - n * .5) / (p.sum() * n.sum())
    result.update(threshold=cut, fpr90=fp_mass / result["w_neg"], recall=recall,
                  fp=int(false_alert.sum()), fp_weight=fp_mass, auroc=float(auc))
    return result


def labels(k):
    return ("".join(state) for state in product("01", repeat=k))


def validate(meta, logits, available):
    real, reliable, y, w = (meta[key] for key in ("interface", "reliable", "y", "weight"))
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all() or (w <= 0).any()
            or any(x.shape != (len(w), 3) for x in (real, reliable, y, logits, available))
            or any(x.dtype != bool for x in (real, reliable, available))
            or (reliable & ~real).any() or (available & ~real).any()
            or not np.isfinite(logits[available]).all() or not np.isin(y[reliable], (0, 1)).all()):
        raise ValueError("Invalid prediction panel")
    for board in np.unique(meta["board"]):
        take = meta["board"] == board
        if (board not in PLATES or not (real[take] == (np.arange(3) < PLATES[board])).all()
                or len(np.unique(meta["row"][take])) != int(take.sum())):
            raise ValueError("Invalid board, K or duplicated physical row")


def board_report(meta, logits, available):
    """Rates are fractions. Reliable single bits use all their own rows."""
    validate(meta, logits, available)
    reports = {}
    for board in np.unique(meta["board"]):
        rows = meta["board"] == board
        k = PLATES[board]
        y = meta["y"][rows, :k]
        good = meta["reliable"][rows, :k] & available[rows, :k]
        complete = good.all(1)
        w = meta["weight"][rows].astype(float)
        score = logits[rows, :k]
        pred = score > 0
        truth = y == 1
        correct = (pred == truth).all(1)
        states = {s: complete & (truth == np.array(list(s), int)).all(1) for s in labels(k)}
        neutral = states["0" * k]
        rates, pairs, transitions, by_prefix = {}, {}, {}, {}

        def record(key, event, use):
            rates[key] = rate(event, use, w)

        record("normal_any_fpr", pred.any(1), neutral)
        record("all_exact", correct, complete)
        record("abnormal_exact", correct, complete & ~neutral)
        for j in range(k):
            record(f"I{j+1}_fpr", pred[:, j], good[:, j] & ~truth[:, j])
            record(f"I{j+1}_fnr", ~pred[:, j], good[:, j] & truth[:, j])
            if j:
                for prefix in labels(j):
                    use = good[:, :j+1].all(1) & (truth[:, :j] == np.array(list(prefix), int)).all(1)
                    by_prefix[prefix] = dict(
                        fpr=rate(pred[:, j], use & ~truth[:, j], w),
                        fnr=rate(~pred[:, j], use & truth[:, j], w))
        found = (pred | ~truth).all(1)
        spared = (~pred | truth).all(1)
        for state, use in states.items():
            record(state + "_exact", correct, use)
            if state.count("1") == 1:
                record(state + "_recall", found, use)
            if state in ("110", "111"):
                record(state + "_first_two", pred[:, :2].all(1), use)
            if state == "111":
                for j in range(3):
                    record(f"111_I{j+1}_recall", pred[:, j], use)
            transitions[state] = dict(
                support=int(use.sum()), weight=float(w[use].sum()),
                positive=[rate(pred[:, j], use, w) for j in range(k)],
                outcomes={t: rate((pred == np.array(list(t), int)).all(1), use, w) for t in states})
        if k == 3:
            for key in ("double", "011", "101", "110"):
                use = complete & (truth.sum(1) == 2) if key == "double" else states[key]
                record(key + "_found", found, use)
                record(key + "_spared", spared, use)
                if key == "double":
                    record("double_exact", correct, use)
        for pair in PROTECT + EXTRA:
            low, high = pair.split("/")
            if len(low) != k:
                continue
            j = next(i for i in range(k) if low[i] != high[i])
            neg, pos = states[low], states[high]
            take = neg | pos
            pairs[pair] = ranking(score[take, j], pos[take], w[take])
            record(pair + "_fpr", pred[:, j], neg)
            record(pair + "_fnr", ~pred[:, j], pos)
        reports[str(board)] = dict(K=k, identity=historical_digest(meta, board),
                                   rates=rates, pairs=pairs, confusion=transitions,
                                   prefix=by_prefix, unavailable=(~available[rows, :k]).sum(0).tolist())
    return reports


def paired_changes(meta, other, left, right, left_available, right_available):
    """Left is the candidate. Report same-point changes by board, state and bit."""
    if any(not np.array_equal(meta[key], other[key]) for key in META):
        raise ValueError("Pairing requires identical row order, labels, masks and weights")
    validate(meta, left, left_available)
    validate(other, right, right_available)
    result = {}
    for board in np.unique(meta["board"]):
        rows = meta["board"] == board
        k = PLATES[board]
        w = meta["weight"][rows]
        y = meta["y"][rows, :k]
        known = (meta["reliable"] & left_available & right_available)[rows, :k]
        delta = np.where(known, left[rows, :k] - right[rows, :k], 0)
        ok = (left[rows, :k] > 0) == y
        ref = (right[rows, :k] > 0) == y

        def count(mask):
            return dict(n=int(mask.sum()), weight=float(w[mask].sum()))

        def changed(a, b, keep, flip):
            return dict(total=count(keep), fixed=count(keep & a & ~b), broken=count(keep & ~a & b),
                        flipped=count(keep & flip), flip_rate=rate(flip, keep, w))
        states = {}
        for s in labels(k):
            use = known.all(1) & (y == np.array(list(s), int)).all(1)
            # Two distinct wrong predictions still count as a state flip.
            states[s] = dict(point=changed(ok.all(1), ref.all(1), use, (ok != ref).any(1)),
                             bits=[changed(ok[:, j], ref[:, j], use, ok[:, j] != ref[:, j])
                                   for j in range(k)])
        bits = [dict(changed(ok[:, j], ref[:, j], known[:, j], ok[:, j] != ref[:, j]),
                     max_logit_change=float(np.abs(delta[:, j]).max()) if known[:, j].any() else None) for j in range(k)]
        result[str(board)] = dict(states=states, bits=bits)
    return result


def _mean(values):
    values = list(values)
    return None if not values or None in values else fsum(values) / len(values)


def _delta(x, y):
    return None if x is None or y is None else float(x - y)


def _guard_keys(k):
    keys = ["normal_any_fpr", "I1_fpr", "I1_fnr"]
    for s in SINGLE:
        if len(s) == k:
            keys.extend((s + "_exact", s + "_recall"))
    keys += [p + end for p in PROTECT if len(p.split("/")[0]) == k for end in ("_fpr", "_fnr")]
    if k == 2:
        return keys + ["abnormal_exact"]
    keys += [s + end for s in ("double", "011", "101", "110") for end in ("_found", "_spared", "_exact")]
    return keys + ["110_first_two", "111_first_two", "111_exact",
                   "111_I1_recall", "111_I2_recall", "111_I3_recall"]


def _planned(boards, key, missing_100_board):
    # Only endpoints involving the absent state have a three-board estimand.
    return [b for b in boards if not (b == missing_100_board and "100" in key)]


def compare(left, right, arm, reference, *, missing_100_board):
    """Screen paired full-board reports. Positive decisions require complete support."""
    if PLATES.get(missing_100_board) != 3:
        raise ValueError("Expected the registered K3 support exception")
    if set(left) != set(PLATES) or set(right) != set(PLATES):
        raise ValueError("All ten predeclared boards are required")
    if any(left[b]["identity"] != right[b]["identity"] for b in PLATES):
        raise ValueError("Board row, label, mask or weight identity differs")
    if any(any(item["unavailable"]) for group in (left, right) for item in group.values()):
        raise ValueError("Diagnostic subsets cannot enter the primary comparison")
    weak = arm in OPTIONAL and reference == "C"
    groups, guards, leave_one = {}, {}, {}
    for k in (2, 3):
        boards = [b for b in PLATES if PLATES[b] == k]
        pair = PRIMARY[k]
        diffs = {b: _delta(left[b]["pairs"][pair]["fpr90"], right[b]["pairs"][pair]["fpr90"])
                 for b in boards}
        groups[k] = dict(pair=pair, by_board=diffs, mean=_mean(diffs.values()),
                         improved=sum(d is not None and d < 0 for d in diffs.values()),
                         required={2: 4, 3: 3}[k])
        keys = _guard_keys(k)
        strict = set()
        if weak:
            strict = {s + "_fnr" for s in EXTRA if len(s.split("/")[0]) == k}
            strict.update(f"I{j}_fnr" for j in range(1, k+1))
            if k == 3:
                strict.update(("111_exact", "111_I1_recall", "111_I2_recall", "111_I3_recall"))
        for key in sorted(set(keys) | strict):
            keep = _planned(boards, key, missing_100_board)
            def mean_report(report):
                return _mean(report[b]["rates"][key]["value"] for b in keep)
            c, r = mean_report(left), mean_report(right)
            d = _delta(c, r)
            loss = d if d is None or key.endswith(("_fnr", "_fpr")) else -d
            limit = 0. if key in strict else .02
            guards[f"K{k}:{key}"] = dict(candidate=c, reference=r, delta=d, n_boards=len(keep),
                                        loss_limit=limit, passed=loss is not None and loss <= limit + EPS)
    overall = _mean(g["mean"] for g in groups.values())
    for k, g in groups.items():
        for b in g["by_board"]:
            own = _mean(v for name, v in g["by_board"].items() if name != b)
            leave_one[b] = _mean([own, groups[5-k]["mean"]])
    supported = overall is not None and all(row["delta"] is not None for row in guards.values())
    protected = all(row["passed"] for row in guards.values())
    gains = {}
    if not supported:
        ranking_pass = False
    elif weak:
        gains["single_exact"] = _mean(guards[f"K{len(s)}:{s}_exact"]["delta"] for s in SINGLE)
        gains["first_two"] = _mean(guards[f"K3:{s}_first_two"]["delta"] for s in ("110", "111"))
        ranking_pass = all(g["mean"] <= EPS for g in groups.values()) and max(gains.values()) >= .02 - EPS
    elif (arm, reference) == ("C", "Q"):
        ranking_pass = overall <= -.02 + EPS and all(
            g["mean"] < 0 and g["improved"] >= g["required"] for g in groups.values())
    elif (arm, reference) == ("C", "S"):
        ranking_pass = overall < 0 and all(g["mean"] <= EPS for g in groups.values())
    else:
        ranking_pass = None
    return dict(contrast=[arm, reference], units="fraction", status="assessable" if supported else "NA",
                groups=groups, main_delta=overall, leave_one_board_out=leave_one, guards=guards,
                protected=protected, gains=gains, ranking_pass=ranking_pass,
                passed=(protected and ranking_pass) if ranking_pass is not None else None)
