"""Predeclared R4 board-macro endpoints. Ratios, not percentages."""
from statistics import fmean
import math
import numpy as np
from .prafe_v196_metrics import labels
from .prafe_v196_r4 import PAIRS, require


def rate(board, key):
    v = board["rates"][key]["value"]
    require(v is not None and 0 <= v <= 1, f"Invalid rate {key}")
    return v


def pair_values(boards, pair):
    result = {}
    for name, b in boards.items():
        r = b["pairs"].get(pair)
        if r is None or r["auroc"] is None:
            continue
        ba = 1 - .5*(rate(b, pair+"_fpr") + rate(b, pair+"_fnr"))
        result[name] = dict(ba=ba, auroc=r["auroc"], fpr90=r["fpr90"])
        require(all(math.isfinite(v) for v in result[name].values()), "Invalid board metric")
    return result


def summary(boards, support=(6, 3, 4)):
    pairs = {p: pair_values(boards, p) for p in PAIRS}
    if support is not None:
        require(tuple(map(len, pairs.values())) == support, "Unexpected pair coverage")
    means = {p: {k: fmean(v[k] for v in values.values()) for k in ("ba", "auroc", "fpr90")}
             for p, values in pairs.items()}
    macro = {k: fmean(v[k] for v in means.values()) for k in ("ba", "auroc", "fpr90")}
    worst = min((v["ba"], b, p) for p, by_board in pairs.items() for b, v in by_board.items())
    return dict(macro=macro, means=means, pairs=pairs, worst=worst,
                board_ba={b: fmean(rows[b]["ba"] for rows in pairs.values() if b in rows)
                          for b in boards})


def inner(boards):
    require(len(boards) == 2 and {b["K"] for b in boards.values()} == {2, 3}, "Invalid inner split")
    ba = summary(boards, (1, 1, 1))["macro"]["ba"]
    return [ba] + [rate(b, "normal_any_fpr") for b in sorted(boards.values(), key=lambda x:x["K"])]


def guards(boards):
    limits, by_state = {}, {}
    for k in (2, 3):
        rows = {name:b for name,b in boards.items() if b["K"] == k}
        for key in ("normal_any_fpr", "abnormal_exact", "I1_fpr", "I1_fnr"):
            v = fmean(rate(b, key) for b in rows.values())
            limits[f"K{k}_{key}"] = 1-v if key == "abnormal_exact" else v
        for col, states in [(1, ("10", "11") if k==2 else ("100","110","101","111","010","011")),
                            (2, list(labels(3))[1:] if k==3 else ())]:
            for state in states:
                errors = {}
                for name, b in rows.items():
                    row = b["confusion"][state]
                    if row["support"]:
                        v = row["positive"][col]["value"]
                        errors[name] = 1-v if state[col]=="1" else v
                limits[f"{state}_I{col+1}"] = fmean(errors.values())
                by_state.update({f"{b}_{state}_I{col+1}": v for b, v in errors.items()})
    return limits, by_state


def compare(new, ref):
    require(len(new)==10 and new.keys()==ref.keys() and all(
        new[b]["identity"]==ref[b]["identity"] for b in new), "Not paired")
    a, b = summary(new), summary(ref)
    d = {k:a["macro"][k]-b["macro"][k] for k in a["macro"]}
    per = {p:a["means"][p]["ba"]-b["means"][p]["ba"] for p in PAIRS}
    wins = sum(x["ba"] > b["pairs"][PAIRS[0]][n]["ba"] for n,x in a["pairs"][PAIRS[0]].items())
    tests = dict(primary=d["ba"] >= .01, k2=per[PAIRS[0]] > 0 and wins >= 4,
                 k3=min(per[p] for p in PAIRS[1:]) >= -.01,
                 rank=d["auroc"] >= 0, high_recall=d["fpr90"] <= 0,
                 worst=a["worst"][0]-b["worst"][0] >= -.02)
    means, single = guards(new)
    baseline, other = guards(ref)
    require(single.keys() == other.keys(), "Changed state coverage")
    tests.update({k: v<=.02 if k.endswith("normal_any_fpr") else v-baseline[k]<=.02
                  for k,v in means.items()})
    tests.update({k:v-other[k]<=.10 for k,v in single.items()})
    deleted = {}
    for omit in new:
        x,y = [summary({k:v for k,v in z.items() if k!=omit}, None)["macro"] for z in (new,ref)]
        deleted[omit] = {k:x[k]-y[k] for k in x}
    return dict(passed=all(tests.values()), tests=tests, delta=d, pair_ba_delta=per,
                k2_wins=int(wins), delete_one=deleted)


def decision(reports):
    require(set(reports) == set("PABCDE"), "Incomplete main screen")
    tests = {arm:{ref:compare(reports[arm], reports[ref]) for ref in "AP"} for arm in "BCDE"}
    factors = "".join(a for a in "BCDE" if all(v["passed"] for v in tests[a].values()))
    return dict(tests=tests, combination=factors if len(factors)>=2 else "",
                endpoints={arm:summary(x) for arm,x in reports.items()})


def matched_fpr(meta, scores, reference):
    """Offline normal-any matching. Choose the widest attainable tied set."""
    result = {}
    for b in np.unique(meta["board"]):
        rows = (meta["board"]==b) & (meta["reliable"] | ~meta["interface"]).all(1)
        real = meta["interface"][rows]
        truth = (meta["y"][rows]==1) & real
        w = meta["weight"][rows].astype(float)
        neg = ~truth.any(1)
        high = np.where(real, scores[rows], -np.inf).max(1)
        require(w[neg].sum()>0 and w[~neg].sum()>0, "Missing FPR support")
        # Changes to second or third bits can change exactness even at constant normal FPR.
        levels = np.unique(-scores[rows][real])
        idx = np.searchsorted(levels, -high[neg])
        mass = np.bincount(idx, weights=w[neg], minlength=len(levels)).cumsum()/w[neg].sum()
        table = {}
        for name, limit in (("A",rate(reference[b],"normal_any_fpr")),("1pct",.01),("2pct",.02)):
            n = int(np.searchsorted(mass,limit,side="right"))
            cut = float(-levels[n-1]) if n else math.inf
            exact = (((scores[rows]>=cut) & real)==truth).all(1)
            table[name] = dict(target=limit, achieved=float(mass[n-1]) if n else 0.,
                               inclusive_cut=cut if n else None,
                               lower_exclusive=float(-levels[n]) if n < len(levels) else None,
                               all_exact=float(np.average(exact,weights=w)),
                               abnormal_exact=float(np.average(exact[~neg],weights=w[~neg])))
        result[str(b)] = table
    return result
