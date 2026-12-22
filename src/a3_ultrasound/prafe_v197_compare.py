"""Read-only v1.9.7 development comparison. Missing or mismatched evidence is inconclusive."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
from zipfile import BadZipFile

import numpy as np

from . import prafe_v197_run as runner
from . import prafe_v196_r4_metrics as metrics
from .prafe_run import fingerprint, read_json
from .prafe_v196_metrics import META, board_report
from .prafe_v196_r4 import require

PAIRS = (("I_CNR", "I_NOGAIN"), ("R_CNR", "R_NOGAIN"), ("T_CNR", "T_NOGAIN"),
         ("I_AUX", "I_CNR"), ("I_SHIFT", "I_CNR"))
INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
           ArithmeticError, EOFError, BadZipFile, RuntimeError)
RULES = dict(i2_ba_delta_min=.01, k2_delta_strictly_positive=True, k2_wins_min=4,
             k3_i2_each_delta_min=-.01, i2_auroc_delta_min=0, i2_fpr90_delta_max=0,
             worst_ba_delta_min=-.02, normal_fpr_by_k_max=.02,
             other_guard_error_delta_max=.02, board_state_error_delta_max=.10,
             i3_macro_ba_delta_min=0, shift_k2_i1_fnr_delta_max=0)


def sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def row_digest(meta):
    """Include order, dtype, inactive slots and local shard indices in addition to physical IDs."""
    h = hashlib.sha256()
    for name in (*META, "refs"):
        value = np.ascontiguousarray(meta[name])
        h.update(str((name, value.dtype.str, value.shape)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def check_selection(selection, done, history, arm):
    require(selection["status"] == "SELECTED" and selection["key"] == done["key"]
            and selection["epochs"] == len(history) and 12 <= len(history) <= 30
            and selection["history_sha256"] == done["outputs"]["history.json"],
            "Invalid selection receipt")
    ck = selection["checkpoints"]
    require(ck == done["checkpoints"] and set(ck) == {f"e{i:02d}.pt" for i in range(1, len(history)+1)}
            and all(map(sha, ck.values())), "Checkpoint inventory mismatch")
    selector = runner.Selector()
    shift_draws = shifted = 0
    for epoch, row in enumerate(history, 1):
        m = row["inner"]
        require(row["epoch"] == epoch and sha(row["refs_sha256"])
                and set(row["by_board"]) == set(done["key"]["roles"]["fit4"])
                and 0 <= m["i2"] <= 1 and 0 <= m["i3"] <= 1
                and m["score"] == (m["i2"] + m["i3"])/2, "Invalid training history")
        selector.observe(epoch, m["score"], m["fpr2"], m["fpr3"])
        require(asdict(selector) == row["selector"], "Non-reproducible early stopping")
        if arm == "I_SHIFT":
            counts = row["jitter"]
            require(set(counts) <= {"-1", "0", "1"} and sum(counts.values()) > 0
                    and all(type(n) is int and n >= 0 for n in counts.values())
                    and math.ceil(sum(counts.values()) / runner.BATCH) == row["steps"],
                    "Invalid shift audit")
            shift_draws += sum(counts.values())
            shifted += counts.get("-1", 0) + counts.get("1", 0)
    require(selector.stopped and selector.selected is not None
            and asdict(selector) == selection["selector"] == done["selector"],
            "No valid locked EMA epoch")
    return dict(epoch=selector.selected, epochs=len(history), selected_sha256=ck[f"e{selector.selected:02d}.pt"],
                shifted=shifted, shift_draws=shift_draws)


def verify_inventory(folder, done):
    """Check every advertised file without deserializing any training checkpoint."""
    outputs, checkpoints = done["outputs"], done["checkpoints"]
    n = len(checkpoints)
    require(12 <= n <= 30 and set(checkpoints) == {f"e{i:02d}.pt" for i in range(1, n+1)},
            "Incomplete checkpoint inventory")
    required = {"run.json", "history.json", "selection.json", "reports.json",
                "inner_rows.npz", "ema.npz", "raw.npz"}
    required.update(f"inner_ema_{i:02d}.npy" for i in range(1, n+1))
    require(required <= outputs.keys(), "Incomplete outputs inventory")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+\.(json|npy|npz)", name) and name != "DONE.json"
                for name in outputs), "Invalid output path")
    base = folder.resolve()
    for name, digest in {**outputs, **checkpoints}.items():
        path = folder/name
        require(sha(digest) and not path.is_symlink() and path.resolve() == base/name
                and path.is_file() and path.stat().st_size > 0 and fingerprint(path) == digest,
                f"Changed or missing {name}")


def inner_digest(folder, key):
    with np.load(folder/"inner_rows.npz", allow_pickle=False) as f:
        meta = {k: f[k] for k in (*META, "refs")}
    refs, boards = meta["refs"], meta["board"]
    roles = key["roles"]
    require(refs.shape == (len(boards), 2) and refs.dtype.kind in "iu" and (refs >= 0).all()
            and len(np.unique(refs, axis=0)) == len(refs)
            and set(boards) == set(roles["cal"]) and (refs[:, 0] < len(roles["fit6"])).all()
            and np.array_equal(np.array(roles["fit6"])[refs[:, 0]], boards)
            and np.array_equal(meta["interface"], meta["reliable"]) and (meta["weight"] == 1).all()
            and runner.refs_digest(refs) == key["inner_refs_sha256"], "Changed inner rows")
    return row_digest(meta)


def cell(folder, spec, config_sha, group, arm):
    require(folder.resolve() == folder.parent.resolve()/folder.name
            and not (folder/"DONE.json").is_symlink(), "Invalid receipt path")
    done = read_json(folder/"DONE.json")
    require(done["status"] == "DONE", f"Receipt status {done['status']}")
    key = done["key"]
    roles = spec["groups"][group]
    expected = dict(run_id=folder.name, version=spec["version"], group=group, roles=roles,
                    arm=spec["arms"][arm], mode=spec["mode"], seed=spec["seed"],
                    config_sha256=config_sha, protocol=runner.fit.PROTOCOL,
                    archive=runner.fit.ARCHIVE, r6_design=runner.old.DIGEST)
    require(all(key[k] == v for k, v in expected.items()), "Run/config/role identity mismatch")
    inputs = {k: key[k] for k in ("lock", "pointer", "private_design", "inner_refs_sha256")}
    inputs["package"] = key["execution"]["package_sha256"]
    require(all(map(sha, inputs.values())), "Invalid input identity")
    verify_inventory(folder, done)
    inputs["inner_rows"] = inner_digest(folder, key)
    manifest = read_json(folder/"run.json")
    require(manifest["key"] == key and manifest["config"] == spec, "Wrong run manifest")
    history = read_json(folder/"history.json")
    audit = check_selection(read_json(folder/"selection.json"), done, history, arm)
    with np.load(folder/"ema.npz", allow_pickle=False) as f:
        meta = {k: f[k] for k in (*META, "refs")}
        z = f["score"]
        require(np.array_equal(f["T0"], z), "Changed T0 scores")
    refs = meta["refs"]
    require(refs.shape == (len(z), 2) and refs.dtype.kind in "iu"
            and (refs >= 0).all() and set(refs[:, 0]) == set(range(len(roles["score"])))
            and np.array_equal(np.array(roles["score"])[refs[:, 0]], meta["board"])
            and len(np.unique(refs, axis=0)) == len(refs), "Unexpected score rows or boards")
    boards = board_report(meta, z, meta["interface"])
    reports = read_json(folder/"reports.json")
    require(boards == reports["ema"], "EMA report differs from predictions")
    inputs["rows"] = row_digest(meta)
    with np.load(folder/"raw.npz", allow_pickle=False) as raw:
        require(row_digest(raw) == inputs["rows"], "Raw/EMA row mismatch")
        raw_scores = raw["score"]
        require(np.array_equal(raw_scores, raw["T0"])
                and board_report(meta, raw_scores, meta["interface"]) == reports["raw"],
                "Raw report differs from predictions")
    audit.update(rows=len(z), ema_sha256=done["outputs"]["ema.npz"], row_sha256=inputs["rows"],
                 verified_outputs=len(done["outputs"]), verified_checkpoints=len(done["checkpoints"]),
                 inner_row_sha256=inputs["inner_rows"])
    return boards, audit, inputs, [r["refs_sha256"] for r in history]


def summarize(boards):
    require(set(boards) == set(runner.fit.data.PLATES), "Incomplete ten-board score panel")
    i2 = metrics.summary(boards)
    pairs = {p: metrics.pair_values(boards, p) for p in runner.I3}
    require(tuple(map(len, pairs.values())) == (4, 4, 3), "Unexpected I3 support")
    means = {p: fmean(v["ba"] for v in rows.values()) for p, rows in pairs.items()}
    i3 = dict(ba=fmean(means.values()), pair_ba=means, pairs=pairs)
    guard, single = metrics.guards(boards)
    strict, occluded = {}, {}
    for name, b in boards.items():
        results = {}
        for case, counts in (("single", (1,)), ("double", (2,)), ("multi", (2, 3)),
                             ("abnormal", (1, 2, 3))):
            sub = [b["rates"][s+"_exact"] for s in b["confusion"] if s.count("1") in counts]
            weight = sum(x["weight"] for x in sub)
            require(weight > 0, f"Missing {name} {case} cases")
            correct = math.fsum(x["weight"]*x["value"] for x in sub if x["weight"])
            results[case] = dict(support=sum(x["support"] for x in sub), weight=weight,
                                 exact=correct/weight)
        strict[name] = results
        if b["K"] == 3:
            occluded[name] = {r: b["rates"][r] for r in ("110/111_fpr", "110/111_fnr")}
    macro = {case: dict(exact=fmean(values[case]["exact"] for values in strict.values()),
                        support=sum(values[case]["support"] for values in strict.values()))
             for case in next(iter(strict.values()))}
    return dict(i2=i2, i3=i3, guard_errors=guard, board_state_errors=single, strict=macro,
                strict_by_board=strict, occluded_i3=occluded,
                normal_by_board={b: v["rates"]["normal_any_fpr"] for b, v in boards.items()})


def paired(left, right, summaries, panels, identities):
    for group in runner.fit.data.GROUPS:
        a, seq_a = identities[left][group]
        b, seq_b = identities[right][group]
        require(a == b, f"{group}: input or scoring row mismatch")
        common = min(len(seq_a), len(seq_b))
        require(seq_a[:common] == seq_b[:common], f"{group}: different training rows")
    r4 = metrics.compare(panels[left], panels[right])
    a, b = summaries[left], summaries[right]
    i3_delta = a["i3"]["ba"] - b["i3"]["ba"]
    tests = dict(r4["tests"], i3_macro=i3_delta >= 0)
    err = {k: v-b["guard_errors"][k] for k, v in a["guard_errors"].items()}
    if left == "I_SHIFT":
        tests["shift_k2_i1"] = err["K2_I1_fnr"] <= 0
    passed = all(tests.values())
    return dict(status="PASS" if passed else "FAIL", passed=passed, tests=tests,
                failed=[k for k, value in tests.items() if not value], r4=r4, i3_ba_delta=i3_delta,
                i3_pair_delta={p: a["i3"]["pair_ba"][p] - b["i3"]["pair_ba"][p] for p in runner.I3},
                strict_delta={k: v["exact"]-b["strict"][k]["exact"] for k, v in a["strict"].items()},
                guard_error_delta=err)


def compare(root, config):
    digest = fingerprint(config)
    spec = runner.design(config)
    cells, panels, identities, summaries, issues = {}, {}, {}, {}, {}
    for arm in spec["arms"]:
        boards, ids, audits, missing = {}, {}, {}, {}
        for group in runner.fit.data.GROUPS:
            folder = root/f"{group}-{arm}-s{spec['seed']}"
            try:
                reports, audit, identity, order = cell(folder, spec, digest, group, arm)
                require(boards.keys().isdisjoint(reports), "Repeated score board")
                boards.update(reports)
                audits[group] = audit
                ids[group] = (identity, order)
            except INVALID as exc:
                missing[group] = f"{type(exc).__name__}: {exc}"
        cells[arm] = audits
        if not missing:
            try:
                summary = summarize(boards)
                if arm == "I_SHIFT":
                    draws = sum(a["shift_draws"] for a in audits.values())
                    moved = sum(a["shifted"] for a in audits.values())
                    summary["shift"] = dict(draws=draws, moved=moved, actual_rate=moved/draws)
                summaries[arm], panels[arm], identities[arm] = summary, boards, ids
            except INVALID as exc:
                missing["summary"] = f"{type(exc).__name__}: {exc}"
        if missing:
            issues[arm] = missing
    comparisons = {}
    for left, right in PAIRS:
        key = f"{left}-{right}"
        try:
            affected = [arm for arm in (left, right) if arm in issues]
            require(not affected, "See issues for "+", ".join(affected))
            comparisons[key] = paired(left, right, summaries, panels, identities)
        except INVALID as exc:
            comparisons[key] = dict(status="INCOMPLETE", passed=None, reason=str(exc))
    return dict(config_sha256=digest, units="fractions", weights="selected EMA", threshold="score > 0",
                criteria=RULES, cells=cells, issues=issues, endpoints=summaries, comparisons=comparisons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(args.root, args.config)
    except INVALID as exc:
        result = dict(issues={"config": f"{type(exc).__name__}: {exc}"},
                      comparisons={f"{a}-{b}": dict(status="INCOMPLETE", passed=None) for a, b in PAIRS})
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
