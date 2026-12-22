"""R6 development command. No default training, no test split, one process per GPU."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from . import prafe_v196_r4_fit as r4
from . import prafe_v196_r4_metrics as metrics
from .prafe_run import checkpoint_rng, restore_rng, execution_identity, fingerprint, read_json
from .prafe_v196_metrics import META, board_report
from .prafe_v196_r4 import require, r1
from .prafe_v196_r4_run import publish
from .prafe_v196_r6_cal import calibrate, correct

CONFIG = r4.data.CONFIG.with_name("prafe_v196_r6.json")
DIGEST = "c709a540bafcca464ecd8c89a75d19303e7c13d1513cac3f5a1ba9355dec2c60"


def design():
    require(fingerprint(CONFIG) == DIGEST, "Changed R6 design")
    return read_json(CONFIG)


def partition(bound, group, row):
    ds, reader, val, draws, lock, *_ = bound
    data = ds["fit"]
    names = list(data.entities)
    require(names == group["fit6"] == lock["identity"]["panel"]["fit"]
            and set(val["board"]) == set(group["score"])
            and set(names).isdisjoint(group["score"]) and reader.variant == "A",
            "Panel identity mismatch")
    fit = row["fit"].split()
    hold = row["calibration"].split()
    require(fit == (group["fit4"] if row["stage"] == "C4" else names)
            and hold == (group["cal"] if row["stage"] == "C4" else [])
            and sorted(fit + hold) == sorted(names), "Wrong fitting roles")
    ids = [names.index(b) for b in fit]
    train = [d[np.isin(d[:, 0], ids)] for d in draws]
    require(len(train) == 30 and all(len(d) == int(row["draws_per_epoch"])
            and set(d[:, 0]) == set(ids) for d in train), "Invalid epoch coverage")
    if not hold:
        return train, None
    pools = []
    for board in hold:
        i = names.index(board)
        shard = data.shards[i]
        pool = shard.get("sampling_eligible", shard["arrays"]["eligible"])
        ix = np.flatnonzero(pool)
        pools.append(np.column_stack((np.full_like(ix, i), ix)))
    refs = np.concatenate(pools)
    cal = r4.data.metadata(data, refs, np.ones(len(refs)))
    cal["refs"] = refs
    require(np.array_equal(cal["interface"], cal["reliable"]), "Incomplete calibration labels")
    for b in hold:
        m = cal["board"] == b
        size = int(cal["interface"][m][0].sum())
        labels = cal["y"][m, :size]
        require(np.isin(labels, (0, 1)).all(), "Nonbinary calibration labels")
        values = labels.astype(np.int64) @ (2 ** np.arange(size-1, -1, -1))
        counts = np.bincount(values, minlength=2**size)
        require(len(set(cal["row"][m])) == int(m.sum()) and
                {format(i, f"0{size}b"): int(n) for i, n in enumerate(counts)}
                == group["support"][b], "Changed calibration pool")
    return train, cal


def replay(args, bound, group):
    from . import prafe_v196_r6 as core
    ds, reader, val, *_ = bound
    path = args.r4 / args.group / "G/e30.pt"
    ref = args.r4 / args.group / "predictions/G.npy"
    require(fingerprint(path) == group["G30"] and
            fingerprint(ref) == group["baseline"]["G.npy"], "G30 hash mismatch")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    net, _ = r4.core.network("G", "G", "fused", "cuda")
    net.load_state_dict(weights)
    s = r4.predict(net, ds["val"], reader, val, "cuda")
    old = np.load(ref, allow_pickle=False)
    require(s.shape == old.shape and np.isfinite(s).all(), "Replay shape")
    error = float(np.max(np.abs(s - old)))
    require(error < .005 and np.array_equal(s > 0, old > 0), "G30 replay drift")
    details = {}
    initial = None
    for arm, drop in (("G-Key", 0.), ("G-P", 0.), ("G-Key", .1)):
        trial, _ = core.network(arm, drop, "cuda")
        if initial is None:
            initial = {k: v.detach().cpu() for k,v in trial.state_dict().items()}
        else:
            require(initial.keys() == trial.state_dict().keys() and all(
                torch.equal(v.cpu(), initial[k]) for k,v in trial.state_dict().items()),
                "Unpaired initial parameters")
        del trial
    for arm in ("G-Key", "G-P"):
        model, _ = core.network(arm, 0., "cuda")
        model.load_state_dict(weights)
        z, gain = core.predict_with_gain(model, ds["val"], reader, val, "cuda")
        require(np.allclose(z[:, 0], s[:, 0], rtol=1e-5, atol=1e-5)
                and np.isfinite(gain).all(), "I1 mismatch or invalid gain")
        details[arm] = board_report(val, z, val["interface"])
    return dict(max_error=error, changed_decisions=0, initial_pairing=True, arms=details)


def train(folder, key, bound, draws, resume, device="cuda"):
    from . import prafe_v196_r6 as core
    row = key["row"]
    net, opt = core.network(row["model"], row["dropout"], device)
    ema = core.make_ema(net)
    factors = ("shift",) if row["stage"] == "J6" else ()
    saved = sorted(folder.glob("e??.pt"))
    history = []
    if saved:
        require(resume and len(saved) <= 30 and all(p.name == f"e{i:02}.pt"
                for i, p in enumerate(saved, 1)), "Existing or incomplete checkpoint sequence")
        state = torch.load(saved[-1], map_location="cpu", weights_only=True)
        history = state["history"]
        require(state["key"] == key and len(history) == len(saved) and
                all(h["epoch"] == i for i, h in enumerate(history, 1)), "Wrong resume identity")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], device)
    for e in range(len(history)+1, 31):
        result = core.fit_epoch(net, opt, bound[0]["fit"], bound[1], draws[e-1],
                                e, factors, device, ema)
        require(result["steps"] * 30 == int(row["steps_total"]), "Unexpected step count")
        history.append(result)
        r4.atomic(folder / f"e{e:02}.pt", dict(key=key, history=history,
                  model=net.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                  rng=checkpoint_rng(device)))
        print(row["run_id"], e, result["loss"], flush=True)
    return {p.name: fingerprint(p) for p in sorted(folder.glob("e??.pt"))}


def evaluate(folder, key, bound, cal, device="cuda"):
    from . import prafe_v196_r6 as core
    ds, reader, val, *_ = bound
    row = key["row"]
    state = torch.load(folder / "e30.pt", map_location="cpu", weights_only=True)
    require(state["key"] == key and len(state["history"]) == 30, "Wrong endpoint")
    model, _ = core.network(row["model"], row["dropout"], device)
    model.load_state_dict(state["model"])
    decision = dict(rules={"T0": {"method": "T0"}}, failures={})
    if cal is not None:
        s, gain = core.predict_with_gain(model, ds["fit"], reader, cal, device)
        decision = calibrate(cal, s, gain)
        np.savez(folder / "cal.npz", score=s, gain=gain, **{k: cal[k] for k in META})
    # Persist the fitted rules before reading any scoring predictions.
    publish(folder / "rules.json", dict(key=key, endpoint=fingerprint(folder / "e30.pt"),
                                       **decision))
    saved = read_json(folder / "rules.json")
    require(saved["key"] == key and saved["endpoint"] == fingerprint(folder / "e30.pt")
            and saved["rules"] == decision["rules"], "Changed frozen calibration")
    reports = {}
    for name in row["score_weights"].split():
        model.load_state_dict(state["model" if name == "raw" else "ema"])
        scores, gain = core.predict_with_gain(model, ds["val"], reader, val, device)
        out = dict(score=scores, gain=gain, **{k: val[k] for k in META})
        for method, rule in saved["rules"].items():
            z = correct(scores, gain, val["interface"], rule)
            out[method] = z
            reports[name + "_" + method] = board_report(val, z, val["interface"])
        np.savez(folder / (name + ".npz"), **out)
    publish(folder / "reports.json", reports)
    return decision["failures"]

def summarize(root, old, spec):
    panels, failed = {}, {}
    for arm in ("A", "G"):
        panels[arm] = {}
        for g, info in spec["groups"].items():
            path = old / g / "predictions" / (arm + ".json")
            require(fingerprint(path) == info["baseline"][path.name], "Wrong baseline")
            panels[arm].update(read_json(path))
    reference = None
    for row in spec["runs"]:
        folder = root / row["run_id"]
        done = read_json(folder / "DONE.json")
        key = done["key"]
        require(key["row"] == row and key["design"] == DIGEST and
                fingerprint(folder / "reports.json") == done["outputs"]["reports.json"],
                "Unpaired report")
        common = {k: v for k, v in key.items() if k not in ("row", "cuda")}
        if reference is None:
            reference = common
        require(common == reference, "Mixed code or data")
        if done["failures"]:
            failed[row["run_id"]] = done["failures"]
        reports = read_json(folder / "reports.json")
        expected = {w+"_"+t for w in row["score_weights"].split()
                    for t in row["decisions"].split() if t not in done["failures"]}
        require(set(reports) == expected, "Missing or unexpected reports")
        for tag, report in reports.items():
            require(set(report) == set(row["score"].split()), "Unexpected scoring set")
            label = "_".join([row["stage"], row["model"], tag])
            pool = panels.setdefault(label, {})
            require(not pool.keys() & report.keys(), "Duplicated board")
            pool.update(report)
    comparisons = {}
    def compare(new, ref, dynamic=False):
        label = new + "_vs_" + ref
        if any(len(panels.get(n, {})) != 10 for n in (new, ref)):
            comparisons[label] = {"status": "INCOMPLETE"}
            return
        result = metrics.compare(panels[new], panels[ref])
        if dynamic:
            result["tests"]["delete_one_positive"] = all(x["ba"] > 0 for x in result["delete_one"].values())
            result["passed"] = all(result["tests"].values())
        comparisons[label] = result
    for arm in ("G-Key", "G-P"):
        base = f"F6_{arm}_raw_T0"
        for other in ("A", "G"):
            compare(base, other)
        compare(f"F6_{arm}_ema_T0", base)
        tag = f"C4_{arm}_raw_"
        for new, ref in (("T1","T0"), ("T2","T0"), ("T2","T1"),
                         ("T3","T0"), ("T3","T1"), ("T3","T2")):
            compare(tag+new, tag+ref, new in ("T2","T3") and ref in ("T0","T1"))
    compare("F6_G-P_raw_T0", "F6_G-Key_raw_T0")
    for stage in ("D6", "J6"):
        compare(stage+"_G-Key_raw_T0", "F6_G-Key_raw_T0")
    return dict(identity=reference, failures=failed, comparisons=comparisons,
                endpoints={n:metrics.summary(p) for n,p in panels.items() if len(p)==10})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "check", "fit", "summary"])
    for name in ("pointer", "protocol", "archive", "output", "r4"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--group", choices=r4.data.GROUPS)
    p.add_argument("--run-id")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    spec = design()
    if args.action == "plan":
        print(json.dumps([r["run_id"] for r in spec["runs"]]))
        return
    require(args.output and args.r4, "Need a fresh R6 output root and R4 native root")
    root = args.output.resolve()
    require(not root.is_relative_to(args.r4.resolve()), "Keep R4 immutable")
    if args.action == "summary":
        publish(root / "summary.json", summarize(root, args.r4, spec))
        return
    require(args.execute and args.pointer and args.protocol and args.archive
            and torch.cuda.device_count() == 1, "Explicit execution, inputs and one GPU required")
    require(not root.is_relative_to(args.archive.resolve()), "Archive is read-only")
    if args.action == "fit":
        rows = [r for r in spec["runs"] if r["run_id"] == args.run_id]
        require(len(rows) == 1 and args.group in (None, rows[0]["group"]), "Wrong run")
        row = rows[0]
        args.group = row["group"]
    require(args.group, "Group required")
    group = spec["groups"][args.group]
    root.mkdir(parents=True, exist_ok=True)
    r1.setup(23)
    bound = r4.bind(args, args.group)
    key = dict(design=DIGEST, pointer=fingerprint(args.pointer), protocol=r4.PROTOCOL,
               archive=r4.ARCHIVE, **execution_identity("cuda"))
    key = json.loads(json.dumps(key))
    check = root / (args.group + "_check.json")
    if args.action == "check":
        for row in spec["runs"]:
            if row["group"] == args.group:
                partition(bound, group, row)
        publish(check, dict(key=key, group=args.group, replay=replay(args, bound, group)))
        return
    prior = read_json(check)
    require(prior["key"] == key and prior["group"] == args.group
            and prior["replay"]["max_error"] < .005, "Check required on this device")
    draws, cal = partition(bound, group, row)
    key["row"] = row
    folder = root / row["run_id"]
    folder.mkdir(exist_ok=args.resume)
    import fcntl
    with (folder / "owner.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (folder / "DONE.json").exists(), "Already complete")
        checkpoints = train(folder, key, bound, draws, args.resume)
        failures = evaluate(folder, key, bound, cal)
        outputs = {p.name:fingerprint(p) for p in folder.iterdir()
                   if p.suffix in (".npz", ".json")}
        publish(folder / "DONE.json", dict(key=key, checkpoints=checkpoints,
                                           outputs=outputs, failures=failures))


if __name__ == "__main__":
    main()
