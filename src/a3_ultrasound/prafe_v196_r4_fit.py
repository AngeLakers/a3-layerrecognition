"""Private R1 development locks, epoch training, inner selection and recovery."""
from copy import copy
from collections import Counter
from dataclasses import asdict, replace
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from . import prafe_v196_data as data
from . import prafe_v196_r4 as core
from .prafe_run import checkpoint_rng, restore_rng, execution_identity, fingerprint, read_json
from .prafe_v196_metrics import META, board_report
from .prafe_v196_r4 import require, BATCH, r1
from .prafe_v196_r4_metrics import inner

PROTOCOL = "579b20ece0ec42c6ecc1c2b108ea927c5564b70e5c8835ad87aff2efb76275e0"
ARCHIVE = "b295ed28430a299250be9d6eed089777088ac06f860669380f1d6781646c1769"


def atomic(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        torch.save(payload, stream)
    Path(stream.name).replace(path)


def bind(args, group):
    root = args.archive
    require(group in data.GROUPS and fingerprint(root/"VERIFIED.json")==ARCHIVE
            and fingerprint(args.protocol)==PROTOCOL, "Unregistered archive or protocol")
    hashes = read_json(root/"VERIFIED.json")

    def checked(name):
        p = root/name
        require(fingerprint(p)==hashes[name], "Archive mismatch: "+name)
        return p

    prefix = f"lock/{group}/"
    lock = read_json(checked(prefix+"LOCK.json"))
    support = read_json(checked("lock/SUPPORT.json"))
    require(support["config_sha256"]==fingerprint(data.CONFIG) and not support["sealed_opened"]
            and hashes[prefix+"LOCK.json"]==support["groups"][group], "Changed design")
    ds, reader, val, identity = data.bind(args.pointer, group)
    prior = lock["identity"]
    diff = {k for k in prior.keys() | identity.keys() if prior.get(k)!=identity.get(k)}
    require(diff <= {"source_sha256","A_sha256"} and not identity["sealed_opened"], "Binding changed")
    with np.load(checked(prefix+"val.npz"), allow_pickle=False) as held:
        require(all(np.array_equal(held[k],v) for k,v in val.items()), "Changed held rows")
    draws = [np.load(checked(prefix+f"fit_{e:02d}.npy"), allow_pickle=False) for e in range(1,31)]
    cell = f"early15/eval/{group}/C-NR/"
    info = read_json(checked(cell+"DONE.json"))["identity"]
    require(info["registered"]==prior and info["training"]["epochs"]==15 and
            info["arm"]=="C-NR" and info["execution"]=="masked-r1", "Wrong reference")
    parent = checked(cell+"attempt_001/FINAL.pt")
    pred = checked(cell+"attempt_001/PREDICTIONS.npz")
    return ds, reader, val, draws, lock, parent, pred


def identity(args):
    return dict(version="v196-r4", mode=args.mode, seed=23, protocol=PROTOCOL,
                archive=ARCHIVE, design=fingerprint(data.CONFIG), pointer=fingerprint(args.pointer),
                package=execution_identity("cpu"), fp32=True, sealed=False)


def partition(lock, ds, draws):
    names = lock["identity"]["panel"]["fit"]
    hold = [next(i for i,b in enumerate(names) if lock["train"][b]["K"]==k and
                 all(s["minimum"]>0 for s in lock["train"][b]["states"].values())) for k in (2,3)]
    refs = np.unique(draws[0][np.isin(draws[0][:,0], hold)], axis=0)
    valid = data.metadata(ds, refs, np.ones(len(refs)))
    valid["refs"] = refs
    train = [d[~np.isin(d[:,0],hold)] for d in draws]
    require(all(len(set(d[:,0]))==4 for d in train) and len(set(valid["board"]))==2,
            "Invalid S partition")
    return train, valid


@torch.no_grad()
def predict(net, dataset, reader, meta, device):
    require(reader.variant=="A", "Perturbed evaluation view")
    net.eval()
    parts = []
    for ids in r1.chunks(len(meta["refs"]), BATCH):
        batch, anchors = r1.batch_at(dataset, meta["refs"], ids, reader, device)
        require(np.array_equal(batch.interface_mask.cpu().numpy(),meta["interface"][ids]) and
                np.array_equal(batch.label_mask.cpu().numpy(),meta["reliable"][ids]) and
                np.array_equal(batch.y.cpu().numpy()[meta["reliable"][ids]],
                               meta["y"][ids][meta["reliable"][ids]]), "Evaluation labels or masks changed")
        out = net.read(replace(batch, y=None, label_mask=None), anchors)
        require(torch.equal(out.available, batch.interface_mask), "Dropped real slot")
        parts.append(out.logits.cpu().numpy())
    return np.concatenate(parts)


def check_reference(group_data, mode, device):
    ds, reader, val, draws, lock, parent, pred = group_data
    net, _ = core.network("A","A",mode,device)
    net.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
    scores = predict(net, ds["val"], reader, val, device)
    with np.load(pred, allow_pickle=False) as p:
        require(all(np.array_equal(p[k], val[k]) for k in META)
                and np.array_equal(p["available"], val["interface"]), "Reference rows")
        error = float(np.abs(scores-p["logit"]).max())
        require(error < .005 and np.array_equal(scores>0,p["logit"]>0), "P replay drift")
    return error


def fit_epoch(net, opt, dataset, reader, refs, epoch, factors, device):
    start = time.monotonic()
    net.train()
    lr = core.epoch_lr(epoch)
    for param_group in opt.param_groups:
        param_group["lr"] = lr
    train_reader = copy(reader)
    dataset.jitter_epoch = epoch
    shifts = Counter()
    shortened = 0
    if "D" in factors:
        train_reader.variant = "A+jitter"
        intervals = train_reader.intervals

        def tracked(ds, shard, rows):
            nonlocal shortened
            start, lengths = intervals(ds, shard, rows)
            origin, _ = reader.intervals(ds, shard, rows)
            shift = start - origin
            require((np.abs(shift)<=4).all(), "Invalid jitter")
            shifts.update(shift.tolist())
            shortened += int((lengths < reader.manifest["boards"][shard["entity"]]["target_stop"]-data.LEFT).sum())
            return start, lengths

        train_reader.intervals = tracked
    meta = data.metadata(dataset, refs, np.ones(len(refs)))
    require(np.array_equal(meta["interface"],meta["reliable"]), "Partial training labels")
    extra, support = core.hard_weights(meta) if "E" in factors else (None, {})
    scale = core.scales(dataset,refs,epoch) if "C" in factors else None
    audit, steps = r1.EpochAudit(), []
    expected = torch.as_tensor(meta["y"],device=device)
    interfaces = torch.as_tensor(meta["interface"],device=device)
    for i in r1.chunks(len(refs), BATCH):
        batch, anchor = r1.batch_at(dataset,refs,i,train_reader,device)
        sl = slice(int(i[0]),int(i[-1])+1)
        ok = (batch.interface_mask == interfaces[sl]) & ((batch.y == expected[sl]) | ~interfaces[sl])
        require(bool(ok.all()), "Training metadata out of order")
        if scale is not None:
            batch = core.amplify(batch,scale[i])
        steps.append(core.update(net,opt,batch,anchor,None if extra is None else extra[i],audit))
    values = np.array(steps)
    require(audit.records==len(refs) and len(steps)==math.ceil(len(refs)/BATCH), "Training coverage")
    records = audit.finish()
    if "D" in factors:
        require(sum(shifts.values()) == len(refs), "Incomplete jitter audit")
    # The same detached tensors also provide per-board, per-state gradient totals.
    boards = {}
    for b in np.unique(meta["board"]):
        subset = r1.EpochAudit()
        take = meta["board"]==b
        subset.records = int(take.sum())
        # Aggregate on CPU once per epoch, never synchronize by board inside the loop.
        if not boards:
            packed = [torch.cat(x).cpu() for x in zip(*audit.pieces)]
        subset.pieces = [tuple(x[take] for x in packed)]
        boards[str(b)] = subset.finish()
    return dict(epoch=epoch,lr=lr,steps=len(steps),loss=float(values[:,0].mean()),
                norm_quantiles=np.quantile(values[:,1],[.5,.95,.99,1]).tolist(),audit=records,
                by_board=boards,hard_support=support,jitter=dict(shifts),shortened=shortened,
                scale_range=None if scale is None else [float(scale.min()),float(scale.max())],
                seconds=time.monotonic()-start)


def fit(folder, key, bound, device, resume):
    ds, reader, _, draws, lock, _, _ = bound
    dataset = ds["fit"]
    arm, factors = key["arm"],key["factors"]
    if arm=="S":
        draws, valid = partition(lock, dataset, draws)
    net,opt = core.network(arm,factors,key["mode"],device)
    selector = core.Selector()
    history = []
    saved = sorted(folder.glob("e??.pt"))
    require(not saved or resume, "Existing run needs explicit resume")
    if saved:
        ck = torch.load(saved[-1],map_location="cpu",weights_only=True)
        require(ck["key"]==key and len(saved)==len(ck["history"]) and all(
            p.name==f"e{i:02d}.pt" and h["epoch"]==i and h["lr"]==core.epoch_lr(i)
            for i,(p,h) in enumerate(zip(saved,ck["history"]),1)), "Incompatible resume")
        history = ck["history"]
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        selector = core.Selector(**ck["selector"])
        restore_rng(ck["rng"],device)
    for e in range(len(history)+1,31):
        if selector.stopped:
            break
        row = fit_epoch(net,opt,dataset,reader,draws[e-1],e,factors,device)
        if arm=="S":
            z = predict(net,dataset,reader,valid,device)
            row["inner"] = inner(board_report(valid,z,valid["interface"]))
            selector.observe(e,*row["inner"])
        history.append(row)
        atomic(folder/f"e{e:02d}.pt",dict(key=key,model=net.state_dict(),optimizer=opt.state_dict(),
               rng=checkpoint_rng(device),history=history,selector=asdict(selector)))
        print(f"{arm} {key['group']} e{e} {row['steps']} steps {row['seconds']:.1f}s",flush=True)
    require(selector.stopped if arm=="S" else len(history)==30, "Incomplete fit")
    return dict(key=key,epochs=len(history),selector=asdict(selector),
                status="FAILED_GUARD" if arm=="S" and selector.selected is None else "DONE",
                checkpoints={p.name:fingerprint(p) for p in sorted(folder.glob("e??.pt"))})
