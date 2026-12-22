"""One-group v1.9.7 development runner. Only the plan is available by default."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

import numpy as np
import torch

from . import prafe_v196_r4_fit as fit
from . import prafe_v196_r4_metrics as metrics
from . import prafe_v196_r6 as r6
from . import prafe_v196_r6_nf16_run as old
from . import prafe_v197_aux as aux
from .prafe_run import checkpoint_rng, execution_identity, fingerprint, read_json
from .prafe_v196_metrics import META, board_report
from .prafe_v196_r4 import BATCH, Selector as R4Selector, require, r1
from .prafe_v196_r4_run import publish
from .prafe_v197_backbones import network

CONFIG = fit.data.CONFIG.with_name("prafe_v197_last.json")
I3 = ("000/001", "010/011", "100/101")
ARMS = {
    f"{short}_{name}": dict(backbone=backbone, mechanism=mechanism, variant="base")
    for short, backbone in (("I", "inceptiontime"), ("R", "resnet1d"), ("T", "tcn"))
    for name, mechanism in (("CNR", "cnr"), ("NOGAIN", "no_gain"))
}
ARMS.update({f"I_{v.upper()}": dict(backbone="inceptiontime", mechanism="cnr", variant=v)
             for v in ("shift", "aux")})


class Selector(R4Selector):
    """Patience only applies once a qualifying EMA checkpoint exists."""

    def observe(self, epoch, ba, fpr2, fpr3):
        super().observe(epoch, ba, fpr2, fpr3)
        if self.best is None:
            self.stale = 0
            self.stopped = epoch == 30


def design(path):
    spec = read_json(path)
    fixed = dict(version="v1.9.7-last", seed=23, batch=BATCH, epochs=30, ema_decay=.999,
                 dropout=0., mode="where", arms=ARMS,
                 early_stopping=dict(monitor="ema", start=8, patience=5, min_delta=.002,
                                     max_normal_fpr=.02, weights=[.5, .5],
                                     require_qualified_before_patience=True),
                 aux=dict(weight=aux.AUX_WEIGHT, margin=aux.MARGIN, memory=aux.CAPACITY),
                 shift=dict(probability=aux.SHIFT_PROBABILITY, max_points=1))
    require(type(spec.get("run_authorized")) is bool
            and all(spec.get(k) == v for k, v in fixed.items())
            and spec["early_stopping"]["require_qualified_before_patience"] is True, "Changed v1.9.7 settings")
    prior = old.design()["groups"]
    require(spec.get("groups", {}).keys() == prior.keys(), "Expected all six groups")
    for name, g in spec["groups"].items():
        require(all(g.get(k) == prior[name][k] for k in ("fit6", "fit4", "cal", "score"))
                and re.fullmatch("[0-9a-f]{64}", g.get("region_sha256", "")),
                f"Changed development roles or invalid region digest for {name}")
    return spec


def partition(bound, group):
    """Keep original relative row order. Use cal boards only from the first draw."""
    datasets, reader, val, draws, lock, *_ = bound
    dataset = datasets["fit"]
    names = list(dataset.entities)
    panel = lock["identity"]["panel"]
    require(names == panel["fit"] == group["fit6"] and len(set(names)) == 6
            and list(datasets["val"].entities) == panel["val"] == group["score"]
            and set(val["board"]) == set(group["score"])
            and set(names).isdisjoint(group["score"]) and reader.variant == "A"
            and not lock["identity"]["sealed_opened"], "Development panel mismatch")
    train_ids = [names.index(b) for b in group["fit4"]]
    hold = [names.index(b) for b in group["cal"]]
    require(len(train_ids) == 4 and len(hold) == 2
            and sorted(train_ids + hold) == list(range(6)) and len(draws) == 30,
            "Overlapping or incomplete roles")
    train = [d[np.isin(d[:, 0], train_ids)] for d in draws]
    require(all(len(d) == len(train[0]) and set(d[:, 0]) == set(train_ids) for d in train),
            "Incomplete fit4 epoch")
    refs = draws[0][np.isin(draws[0][:, 0], hold)]
    require(len(np.unique(refs, axis=0)) == len(refs), "Repeated inner row")
    cal = fit.data.metadata(dataset, refs, np.ones(len(refs)))
    cal["refs"] = refs
    require(np.array_equal(cal["reliable"], cal["interface"])
            and set(cal["board"]) == set(group["cal"]), "Invalid inner labels or boards")
    for b in group["cal"]:
        rows = cal["board"] == b
        n = int((cal["y"][rows] == 1).any(1).sum())
        require(n > 0 and 4*n == rows.sum(), "Inner panel is not the frozen 3:1 sample")
    return train, cal


def load_regions(path, group, dataset):
    require(fingerprint(path) == group["region_sha256"], "Changed region mapping")
    result = {}
    with np.load(path, allow_pickle=False) as data:
        require(sorted(data.files) == sorted(group["fit4"]), "Unexpected region board")
        for b in group["fit4"]:
            sid = list(dataset.entities).index(b)
            size = len(dataset.shards[sid]["arrays"]["source_row"])
            ids = data[b]
            require(ids.dtype == np.int64 and ids.shape == (size,) and (ids >= -1).all(),
                    "Invalid per-board region indices")
            result[sid] = ids
    return result


def aligned_regions(regions, refs):
    require(set(regions) == set(refs[:, 0]), "Regions outside fit4")
    result = np.empty(len(refs), dtype=np.int64)
    for sid, values in regions.items():
        use = refs[:, 0] == sid
        idx = refs[use, 1]
        require((idx >= 0).all() and (idx < len(values)).all(), "Invalid regional row")
        result[use] = values[idx]
    return result


def monitor(boards):
    i2, fpr2, fpr3 = metrics.inner(boards)
    pairs = {p: metrics.pair_values(boards, p) for p in I3}
    require(all(len(v) == 1 for v in pairs.values()), "Missing inner I3 contrast")
    i3 = fmean(next(iter(v.values()))["ba"] for v in pairs.values())
    return dict(i2=i2, i3=i3, score=(i2+i3)/2, fpr2=fpr2, fpr3=fpr3)


def refs_digest(refs):
    return hashlib.sha256(np.ascontiguousarray(refs, dtype="<i8").tobytes()).hexdigest()


def train(folder, key, dataset, reader, draws, cal, regions, device):
    arm = key["arm"]
    net, opt = network(arm["backbone"], arm["mechanism"], device, mode=key["mode"])
    ema = r6.make_ema(net)
    selector = Selector()
    history, checkpoints = [], {}
    np.savez(folder/"inner_rows.npz", **cal)
    for epoch, refs in enumerate(draws, 1):
        options = {"regions": aligned_regions(regions, refs)} if arm["variant"] == "aux" else {}
        row = aux.fit_epoch(net, opt, dataset, reader, refs, epoch, arm["variant"],
                            device, ema, **options)
        require(row["epoch"] == epoch and row["steps"] == math.ceil(len(refs)/BATCH)
                and set(row["by_board"]) == set(key["roles"]["fit4"]), "Fitting audit mismatch")
        logits = fit.predict(ema, dataset, reader, cal, device)
        stats = monitor(board_report(cal, logits, cal["interface"]))
        selector.observe(epoch, stats["score"], stats["fpr2"], stats["fpr3"])
        np.save(folder/f"inner_ema_{epoch:02d}.npy", logits, allow_pickle=False)
        row.update(inner=stats, refs_sha256=refs_digest(refs), selector=asdict(selector))
        history.append(row)
        ck = folder/f"e{epoch:02d}.pt"
        fit.atomic(ck, dict(key=key, epoch=epoch, model=net.state_dict(), ema=ema.state_dict(),
                            optimizer=opt.state_dict(), rng=checkpoint_rng(device),
                            selector=asdict(selector)))
        checkpoints[ck.name] = fingerprint(ck)
        publish(folder/"history.json", history)
        print(key["run_id"], epoch, stats, flush=True)
        if selector.stopped:
            break
    require(selector.stopped, "Fitting ended before the stopping rule")
    selection = dict(key=key, selector=asdict(selector), epochs=len(history),
                     status="FAILED_GUARD" if selector.selected is None else "SELECTED",
                     history_sha256=fingerprint(folder/"history.json"), checkpoints=checkpoints)
    publish(folder/"selection.json", selection)
    require(read_json(folder/"selection.json") == selection, "Selection readback failed")
    return selection


def score(folder, selection, dataset, reader, meta, device):
    """No score-board prediction before the epoch and checkpoint digest are locked."""
    key = selection["key"]
    require(read_json(folder/"selection.json") == selection and selection["status"] == "SELECTED"
            and fingerprint(folder/"history.json") == selection["history_sha256"]
            and list(dataset.entities) == key["roles"]["score"], "Unlocked or changed selection")
    epoch = selection["selector"]["selected"]
    ck = folder/f"e{epoch:02d}.pt"
    require(fingerprint(ck) == selection["checkpoints"][ck.name], "Selected checkpoint changed")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    require(state["key"] == key and state["epoch"] == epoch
            and state["selector"]["selected"] == epoch, "Wrong endpoint")
    arm = key["arm"]
    net, _ = network(arm["backbone"], arm["mechanism"], device, mode=key["mode"])
    reports = {}
    for label, field in (("ema", "ema"), ("raw", "model")):
        net.load_state_dict(state[field])
        logits, gains = r6.predict_with_gain(net, dataset, reader, meta, device)
        reports[label] = board_report(meta, logits, meta["interface"])
        np.savez(folder/(label+".npz"), **{k: meta[k] for k in META}, refs=meta["refs"],
                 score=logits, T0=logits, gain=gains)
    publish(folder/"reports.json", reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("plan", "fit"), default="plan")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--group", choices=fit.data.GROUPS)
    parser.add_argument("--arm", choices=sorted(ARMS))
    for name in ("archive", "protocol", "pointer", "regions", "output"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--config-sha256")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    digest = fingerprint(args.config)
    spec = design(args.config)
    if args.action == "plan":
        print(json.dumps(dict(version=spec["version"], run_authorized=spec["run_authorized"],
                              config_sha256=digest, groups=list(spec["groups"]),
                              arms=list(spec["arms"]), epochs=spec["epochs"])))
        return
    require(args.execute and spec["run_authorized"] is True, "Explicit execution and authorization required")
    require(args.config_sha256 == digest == fingerprint(args.config), "Config hash mismatch")
    require(args.arm and args.group and args.output and args.archive and args.pointer and args.protocol,
            "Provide one arm, group, output, R4 archive, input pointer and protocol")
    require(fit.data.CONFIG.is_file(), "Missing private prafe_v196.json")
    group, arm = spec["groups"][args.group], spec["arms"][args.arm]
    require(args.regions is not None or arm["variant"] != "aux", "Auxiliary regions required")
    run_id = f"{args.group}-{args.arm}-s{spec['seed']}"
    folder = args.output.resolve()/run_id
    require(not folder.exists() and not folder.is_relative_to(args.archive.resolve())
            and (args.regions is None or not folder.is_relative_to(args.regions.resolve())),
            "Require a fresh output outside source archives")
    require(torch.cuda.device_count() == 1, "Expose exactly one training GPU")
    device = "cuda"
    r1.setup(spec["seed"])
    bound = fit.bind(args, args.group)
    datasets, reader, val = bound[:3]
    draws, cal = partition(bound, group)
    regions = None
    if arm["variant"] == "aux":
        regions = load_regions(args.regions/(args.group+".npz"), group, datasets["fit"])
    key = dict(run_id=run_id, version=spec["version"], group=args.group, roles=group,
               arm=arm, mode=spec["mode"], seed=spec["seed"], config_sha256=digest,
               pointer=fingerprint(args.pointer), protocol=fit.PROTOCOL, archive=fit.ARCHIVE,
               private_design=fingerprint(fit.data.CONFIG), r6_design=old.DIGEST,
               lock=fingerprint(args.archive/"lock"/args.group/"LOCK.json"),
               inner_refs_sha256=refs_digest(cal["refs"]), execution=execution_identity(device))
    key = json.loads(json.dumps(key))
    folder.mkdir(parents=True, exist_ok=False)
    publish(folder/"run.json", dict(key=key, config=spec))
    selection = train(folder, key, datasets["fit"], reader, draws, cal, regions, device)
    status = selection["status"]
    if status == "SELECTED":
        score(folder, selection, datasets["val"], reader, val, device)
        status = "DONE"
    outputs = {p.name: fingerprint(p) for p in folder.iterdir()
               if p.suffix in (".json", ".npz", ".npy")}
    publish(folder/"DONE.json", dict(status=status, key=key, outputs=outputs,
                                     selector=selection["selector"], checkpoints=selection["checkpoints"]))
    print(run_id, status, flush=True)


if __name__ == "__main__":
    main()
