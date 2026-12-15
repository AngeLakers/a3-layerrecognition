"""Post-run replay. Compare only verified, common development rows and final epochs."""
import csv

import numpy as np

from .models.prafe_v196 import CORE, NEW_HEADS, OPTIONAL
from .models.prafe_v196_r1 import EXECUTIONS
from .prafe_run import execution_identity, fingerprint, read_json, write_json
from .prafe_v195_r1_metrics import rate
from .prafe_v195_r1_run import arrays
from .prafe_v196_data import CONFIG, GROUPS, VERSION, check_score_rows, design
from .prafe_v196_metrics import META, board_report, compare, paired_changes


def matched_point_fpr(meta, score, q):
    """Descriptive strict-tie replay. Maximize admitted levels within each normal-point budget."""
    result = {}
    for b in np.unique(meta["board"]):
        real = meta["interface"]
        complete = (meta["reliable"] | ~real).all(1) & (meta["board"] == b)
        normal = complete & ~((meta["y"] == 1) & real).any(1)
        if not normal.any():
            result[str(b)] = None
            continue
        weight = meta["weight"].astype(float)
        x = np.where(real, score.astype(float), -np.inf).max(1)
        baseline = (q > 0) & real
        q_rate = rate(baseline.any(1), normal, weight)["value"]
        levels, groups = np.unique(x[normal], return_inverse=True)
        mass = np.bincount(groups, weights=weight[normal])
        above = np.r_[mass[:0:-1].cumsum()[::-1], 0.] / mass.sum()
        result[str(b)] = {}
        for name, budget in (("normal_2pct", .02), ("normal_Q_zero", q_rate)):
            if budget == 1:
                cut = float(np.nextafter(score[real].astype(float).min(), -np.inf))
            else:
                cut = float(levels[np.flatnonzero(above <= budget)[0]])
            pred = (score.astype(float) > cut) & real
            exact = ((pred == meta["y"]) | ~real).all(1)
            result[str(b)][name] = dict(budget=budget, threshold=cut,
                fpr=rate(pred.any(1), normal, weight), exact=rate(exact, complete, weight),
                abnormal_exact=rate(exact, complete & ~normal, weight))
    return result


def verify_diagnostics(folder, arm, history):
    """Check fixed rows and per-epoch tensors in the attempts that produced them."""
    if arm not in NEW_HEADS:
        return
    fixed = set()
    for row in history:
        packet = folder / row["attempt"]
        rows, branch = packet/"FIXED_FIT_ROWS.npy", packet/f"branches_{row['epoch']:02d}.npz"
        if not rows.is_file() or not branch.is_file():
            raise ValueError("Missing training diagnostics")
        digest = fingerprint(rows)
        if row.get("diagnostics") != dict(fixed_sha256=digest, branches_sha256=fingerprint(branch)):
            raise ValueError("Changed training diagnostics")
        fixed.add(digest)
    if len(fixed) > 1:
        raise ValueError("Fixed sample for diagnostics changed across attempts")


def collect_arm(run, root, arm, support, cfg, execution="grouped"):
    rows = []
    packages = set()
    for g in GROUPS:
        folder = run / g / arm
        done = read_json(folder/"DONE.json")
        identity = done["identity"]
        source = root/g/"LOCK.json"
        if execution not in EXECUTIONS or identity.get("execution", "grouped") != execution:
            raise ValueError("Mixed or incorrect backbone execution mode")
        if (identity != read_json(folder/"IDENTITY.json") or identity["version"] != VERSION
                or identity["arm"] != arm or identity["group"] != g
                or identity["support_sha256"] != fingerprint(root/"SUPPORT.json")
                or identity["group_lock_sha256"] != support["groups"][g]
                or fingerprint(source) != support["groups"][g]
                or identity["registered"] != read_json(source)["identity"]):
            raise ValueError("Cell identity or source lock differs")
        packets = folder/done["attempt"]
        expected = {"FINAL.pt", "HISTORY.json", "PREDICTIONS.npz", "BOARDS.json"}
        if arm in NEW_HEADS:
            expected.update(("BRANCHES.npz", "INTERVENTIONS.json", "BRANCHES.json"))
        if set(done["files"]) != expected or any(
                fingerprint(packets/file) != digest for file, digest in done["files"].items()):
            raise ValueError("Missing or changed cell result")
        history = read_json(packets/"HISTORY.json")
        if [r["epoch"] for r in history] != list(range(1, cfg["epochs"]+1)):
            raise ValueError("Incomplete trial")
        verify_diagnostics(folder, arm, history)
        packages.add(identity["runtime"]["package_sha256"])
        pred = arrays(packets/"PREDICTIONS.npz")
        check_score_rows(pred, cfg, g)
        if arm != "L" and not np.array_equal(pred["available"], pred["interface"]):
            raise ValueError("Missing real decision")
        rows.append(pred)
    if len(packages) != 1:
        raise ValueError("Several code versions in the same arm")
    joined = {key: np.concatenate([r[key] for r in rows]) for key in (*META, "logit", "available")}
    return joined, packages.pop()


def effect_rows(contrast, boards, flips, cfg):
    """Candidate minus reference, one row per physical board. No pooling of scan points."""
    a, b = contrast["contrast"]
    for k, group in contrast["groups"].items():
        pair = group["pair"]
        for board, delta in group["by_board"].items():
            candidate, reference = (boards[arm][board] for arm in (a, b))
            left, right = (r["pairs"][pair] for r in (candidate, reference))
            row = dict(candidate=a, reference=b, group=cfg["boards"][board]["score_panel"],
                       board=board, K=k, state_pair=pair, n_neg=left["n_neg"], n_pos=left["n_pos"],
                       w_neg=left["w_neg"], w_pos=left["w_pos"],
                       candidate_recall=left["recall"], reference_recall=right["recall"],
                       candidate_fpr90=left["fpr90"], reference_fpr90=right["fpr90"],
                       delta_fpr90_pp=None if delta is None else 100*delta)
            for metric in (pair+"_fpr", pair+"_fnr", "normal_any_fpr", "abnormal_exact"):
                x, y = (r["rates"][metric]["value"] for r in (candidate, reference))
                key = metric.replace(pair, "pair")
                row[f"fixed_delta_{key}_pp"] = None if x is None or y is None else 100*(x-y)
            bit = flips[board]["bits"][1]
            for change in ("total", "flipped", "fixed", "broken"):
                row[f"I2_{change}_n"] = bit[change]["n"]
                row[f"I2_{change}_weight"] = bit[change]["weight"]
            yield row


def aggregate(run, root, output, *, weak_arms=(), execution="grouped"):
    cfg = design()
    support = read_json(root/"SUPPORT.json")
    if (support["version"] != VERSION or support["sealed_opened"] is not False
            or support["config_sha256"] != fingerprint(CONFIG) or set(support["groups"]) != set(GROUPS)):
        raise ValueError("Incorrect run support")
    if not set(weak_arms).issubset(OPTIONAL) or len(weak_arms) != len(set(weak_arms)):
        raise ValueError("Request each approved optional arm at most once")
    # One specific data-support exception may prevent B1 from being defined.
    # An unfinished, failed or unapproved job can never activate this path.
    unsupported = {}
    for group in GROUPS:
        source = root/group/"LOCK.json"
        if fingerprint(source) != support["groups"][group]:
            raise ValueError("Changed support record")
        calibration = read_json(source)["energy"]
        if calibration["status"] == "unavailable":
            unsupported[group] = calibration
        elif calibration["status"] != "fit_only":
            raise ValueError("Unknown B1 support status")
    # Inventory only. A marker on an excluded baseline is not a verified result.
    b1_markers = [g for g in GROUPS if (run/g/"B1"/"DONE.json").is_file()]
    inventory = dict(done_markers=b1_markers, missing_markers=[g for g in GROUPS if g not in b1_markers])
    core = tuple(a for a in CORE if a != "B1" or not unsupported)
    arms = core + tuple(a for a in OPTIONAL if a in weak_arms)
    output.mkdir(parents=True, exist_ok=False)
    missing = [f"{g}/{a}" for g in GROUPS for a in arms if not (run/g/a/"DONE.json").is_file()]
    if missing:
        write_json(output/"INCOMPLETE.json", dict(missing=missing, decision=None,
                                                       unsupported_B1=unsupported, B1_inventory=inventory))
        raise ValueError("Incomplete screen; no partial ranking")
    predictions, boards, versions = {}, {}, set()
    for arm in arms:
        pred, package = collect_arm(run, root, arm, support, cfg, execution)
        versions.add(package)
        predictions[arm] = pred
        boards[arm] = board_report(pred, pred["logit"], pred["available"])
    if len(versions) != 1:
        raise ValueError("Inconsistent training sources across arms")
    pairs = [("C", ref) for ref in ("Q", "S", "W-Q", "B1", "B32") if ref in arms] + [("Q", "W-Q")]
    pairs.extend((a, "C") for a in OPTIONAL if a in arms)
    both_weak = all(a in arms for a in OPTIONAL)
    if both_weak:
        pairs.append(("C-B", "C-W"))
    results, effects = {}, []
    for a, b in pairs:
        x, y = predictions[a], predictions[b]
        name = a+"_vs_"+b
        flip = paired_changes(x, y, x["logit"], y["logit"], x["available"], y["available"])
        write_json(output/(name+"_PAIRED.json"), flip)
        results[name] = compare(boards[a], boards[b], a, b, missing_100_board=cfg["missing_100_board"])
        effects.extend(effect_rows(results[name], boards, flip, cfg))
    table = output/("PARTIAL_EFFECTS.csv" if unsupported else "EFFECTS.csv")
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(effects[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(effects)
    write_json(output/"MATCHED_FPR.json", {a: matched_point_fpr(x, x["logit"], predictions["Q"]["logit"])
                                          for a, x in predictions.items() if a != "L"})
    passed = all(results["C_vs_"+b]["passed"] is True for b in ("Q", "S"))
    summary = dict(scope="development_only", execution=execution, sealed_opened=False, arms=list(arms),
                   status="INCOMPLETE_B1_UNSUPPORTED" if unsupported else "COMPLETE",
                   unsupported_B1=unsupported, B1_inventory=inventory,
                   structural_screen_passed=None if unsupported else passed,
                   conditional_dependence="inspect frozen interventions",
                   weak_candidate_passed=(results["C-B_vs_C"]["passed"] if both_weak and not unsupported
                                          and results["C-B_vs_C"]["status"] == "assessable" else None),
                   comparisons=results, training_code_sha256=versions.pop(),
                   replay_code_sha256=execution_identity("cpu")["package_sha256"],
                   effective_config=fingerprint(CONFIG),
                   support_sha256=fingerprint(root/"SUPPORT.json"))
    write_json(output/"BOARDS.json", boards)
    write_json(output/("PARTIAL_REPORT.json" if unsupported else "REPORT.json"), summary)
    return summary
