"""Frozen I2 decision rules. Only calibrate on the two reserved fitting-side boards."""
import numpy as np


class Unsupported(ValueError):
    """Not enough support or no feasible operating point."""


def features(gain):
    delta = np.asarray(gain, dtype=np.float64) - 1
    if delta.ndim != 2 or delta.shape[1] != 16 or not (np.abs(delta) <= .5).all():
        raise ValueError("Invalid 16-channel gain")
    return np.abs(delta).mean(1), delta


def correct(scores, gain, interface, rule):
    z = np.array(scores, dtype=np.float64, copy=True)
    d, x = features(gain)
    k = interface.sum(1)
    if (z.shape != (len(x), 3) or interface.shape != z.shape or
            not np.isin(k, (2, 3)).all() or not np.isfinite(z[interface]).all()):
        raise ValueError("Bad I2 panel")
    if rule["method"] == "T0":
        return z
    correction = (x @ np.asarray(rule["w"]) if rule["method"] == "T3"
                  else rule["beta"] * d)
    z[:, 1] = (z[:, 1] - correction) - np.asarray(rule["b"])[k - 2]
    return z


def _intercept(score, code, other_fp, pairs):
    # Repeated scores change side as a block. All-negative and all-positive included.
    normal = code == 0
    budget = int(normal.sum()) // 50 - int((normal & other_fp).sum())
    if not normal.any() or budget < 0:
        raise Unsupported("Missing normals or excessive I1/I3 errors")
    lo = np.nextafter(score.min(), -np.inf)
    knots = np.unique(np.r_[score, 0., lo])
    clean = np.sort(score[normal & ~other_fp])
    feasible = clean.size - np.searchsorted(clean, knots, side="right") <= budget
    objective = np.zeros(len(knots))
    for neg, pos in pairs:
        for label in (neg, pos):
            values = np.sort(score[code == label])
            if not len(values):
                raise Unsupported("Missing pair class")
            cdf = np.searchsorted(values, knots, side="right") / len(values)
            objective += .5 * (cdf if label == neg else 1 - cdf)
    best = objective[feasible].max()
    ties = knots[feasible & (objective >= best - 1e-12)]
    return float(ties[np.argmin(np.abs(ties))]), float(best), len(ties)


def _direction(x, s, code, k):
    # Fixed regularization, score coefficient one. Equal mass per pair and label.
    from scipy.optimize import minimize
    weight = np.zeros(len(s))
    for size, states in ((2, (2, 3)), (3, (4, 6, 5, 7))):
        for state in states:
            mask = (k == size) & (code == state)
            if not mask.any():
                raise Unsupported("Missing calibration class")
            weight[mask] = 1 / (6 * mask.sum())
    take = weight > 0
    design = np.column_stack((k == 2, k == 3, x))[take]
    sign = np.where(np.isin(code[take], [3, 6, 7]), 1., -1.)
    def loss(p):
        margin = sign * (s[take] - design @ p)
        cost = weight[take] @ np.logaddexp(0, -margin) + .005 * (p[2:] @ p[2:])
        grad = design.T @ (weight[take] * sign * np.exp(-np.logaddexp(0, margin)))
        grad[2:] += .01 * p[2:]
        return cost, grad
    fit = minimize(loss, np.zeros(18), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    if not fit.success or not np.isfinite(fit.x).all():
        raise Unsupported("T3 fit failed")
    return fit.x[2:]


def calibrate(meta, scores, gain):
    real = meta["interface"]
    k = real.sum(1)
    boards = meta["board"]
    if (not np.array_equal(meta["reliable"], real) or
            not np.isin(meta["y"][real], (0, 1)).all() or
            len(set(boards)) != 2 or any(len(set(boards[k == n])) != 1 for n in (2, 3)) or
            any(len(np.unique(meta["row"][boards == b])) != (boards == b).sum()
                for b in set(boards))):
        raise ValueError("Expected one complete unique calibration board per K")
    rules = {"T0": {"method": "T0"}}
    z = correct(scores, gain, real, rules["T0"])
    d, x = features(gain)
    code = (np.where(real, meta["y"], 0) @ [4, 2, 1]) // (4 - k)
    other = ((z > 0) & real)[:, [0, 2]].any(1)
    def candidate(beta, w=None):
        u = z[:, 1] - (beta * d if w is None else x @ w)
        b, ties, total = [], [], 0.
        for n, pairs in ((2, [(2, 3)]), (3, [(4, 6), (5, 7)])):
            m = k == n
            t, ba, count = _intercept(u[m], code[m], other[m], pairs)
            b.append(t)
            ties.append(count)
            total += ba
        return dict(b=b, beta=float(beta), cal_ba=total / 3, ties=ties)
    failures = {}
    try:
        rules["T1"] = dict(method="T1", **candidate(0))
        if all(np.ptp(d[k == n]) <= 1e-12 for n in (2, 3)):
            raise Unsupported("No within-K modulation contrast")
        trials = [candidate(i / 2) for i in range(-32, 33)]
        peak = max(t["cal_ba"] for t in trials)
        equal = [t for t in trials if peak - t["cal_ba"] <= 1e-12]
        winner = min(equal, key=lambda t: (abs(t["beta"]), sum(map(abs, t["b"])),
                                           t["beta"], t["b"]))
        rules["T2"] = dict(method="T2", **winner, tied_slopes=len(equal),
                           boundary=abs(winner["beta"]) == 16)
    except Unsupported as err:
        for name in ("T1", "T2"):
            if name not in rules:
                failures[name] = str(err)
    try:
        w = _direction(x, z[:, 1], code, k)
        rules["T3"] = dict(method="T3", w=w.tolist(), **candidate(0, w))
    except Unsupported as err:
        failures["T3"] = str(err)
    return dict(rules=rules, failures=failures)
