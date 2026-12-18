"""Independent R4 width contrast. Run from a separate directory, never write into A/S."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from a3_ultrasound import prafe_v196_r4 as core, prafe_v196_r4_fit as fit
from a3_ultrasound import prafe_v196_r4_run as run, prafe_v196_r4_metrics as metrics
from a3_ultrasound.models.backbone import TsaiTimePreservingBackbone, CommonTemporalBackboneAdapter
from a3_ultrasound.prafe_v195_r1_run import move
from a3_ultrasound.prafe_v196_r4 import require
from a3_ultrasound.prafe_run import fingerprint, read_json

COMMON = 12  # first possible S stop, independent of any score-board prediction


def network(nf, device, mode):
    require(nf in (16, 32) and mode in ("where", "fused"), "Invalid contrast")
    net, opt = core.network("A", "A", mode, device)
    if nf == 32:
        return net, opt
    # Keep the initialisation of the unaffected query, scorer and local reader.
    # Reuse the original masked execution and the same adapter class.
    backbone = TsaiTimePreservingBackbone("inceptiontime", inception_nf=nf,
        backbone_norm="group8", canonical_per_trace=False, input_channels=1)
    dim = backbone.output_dim
    require(dim == 64 and len(backbone.trunk[0].inception) == 6 and
            all(layer.bn.num_channels == dim and layer.bn.num_groups == 8
                for layer in backbone.trunk[0].inception), "Unexpected trunk")
    enc = net.encoder
    require(enc.backbone_adapter.output_dim == 128, "Unexpected reader width")
    enc.backbone.trunk = backbone.trunk.to(device)
    enc.backbone.output_dim = dim
    enc.backbone_adapter = CommonTemporalBackboneAdapter(dim, 128).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)


def check(device):
    batch, anchor = core.r1.smoke_batch()
    batch, anchor = move(batch, torch.device(device)), anchor.to(device)
    raw = replace(batch, y=None, label_mask=None)
    ref, _ = network(32, device, "where")
    net, opt = network(16, device, "where")
    same = dict(ref.named_parameters())
    for k, p in net.named_parameters():
        if not k.startswith(("encoder.backbone.", "encoder.backbone_adapter.")):
            require(torch.equal(p, same[k]), k)
    require({id(p) for p in net.parameters()} ==
            {id(p) for g in opt.param_groups for p in g["params"]}, "Incomplete optimizer")
    scores, keep = core.r1.decision(net, raw, anchor)
    require(torch.equal(keep, batch.interface_mask), "Mask changed")
    plain = TsaiTimePreservingBackbone("inceptiontime", inception_nf=16,
        backbone_norm="group8", canonical_per_trace=False, input_channels=1).to(device)
    plain.trunk.load_state_dict(net.encoder.backbone.trunk.state_dict())
    with torch.no_grad():
        grouped = plain(batch.x_raw, batch.length_mask)
        masked = net.encoder.backbone(batch.x_raw, batch.length_mask)
        torch.testing.assert_close(masked.features[masked.feature_mask],
                                   grouped.features[grouped.feature_mask], atol=1e-4, rtol=1e-4)
    if device == "cuda":
        fused, fopt = network(16, device, "fused")
        fused.load_state_dict(net.state_dict(), strict=True)
        actual, mask = core.r1.decision(fused, raw, anchor)
        require(torch.equal(mask, keep), "Fused mask")
        torch.testing.assert_close(actual, scores, atol=2e-5, rtol=1e-4)
        core.update(fused, fopt, batch, anchor, None, core.r1.EpochAudit())
    core.update(net, opt, batch, anchor, None, core.r1.EpochAudit())
    grad = next(net.encoder.backbone.parameters()).grad
    require(grad is not None and grad.norm().item() > 0, "Missing gradient")
    if device == "cuda":
        for p, q in zip(net.parameters(), fused.parameters(), strict=True):
            if p.grad is not None:
                require(q.grad is not None and torch.isfinite(q.grad).all(), "Nonfinite gradient")
                torch.testing.assert_close(q.grad, p.grad, atol=2e-4, rtol=2e-3)
    return {str(n): sum(p.numel() for p in m.parameters()) for n, m in [(32, ref), (16, net)]}


def train(root, key, bound, cap, inner, resume):
    ds, reader, _, draws, lock, *_ = bound
    if inner:
        draws, valid = fit.partition(lock, ds["fit"], draws)
    require(COMMON <= cap <= 30, "Invalid cap")
    root.mkdir(exist_ok=resume)
    net, opt = network(16, "cuda", "fused")
    selector = core.Selector()
    history = []
    ck_key = dict(key, cap=cap, inner=inner)
    saved = sorted(root.glob("e??.pt"))
    if saved:
        ck = torch.load(saved[-1], map_location="cpu", weights_only=True)
        history = ck["history"]
        require(ck["key"] == ck_key and len(saved) == len(history) <= cap and
                all(p.name == f"e{i:02d}.pt" and h["epoch"] == i and h["lr"] == core.epoch_lr(i)
                    for i, (p, h) in enumerate(zip(saved, history), 1)), "Invalid resume")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        selector = core.Selector(**ck["selector"])
        fit.restore_rng(ck["rng"], "cuda")
    for epoch in range(len(history)+1, cap+1):
        if selector.stopped:
            break
        row = fit.fit_epoch(net, opt, ds["fit"], reader, draws[epoch-1], epoch, "A", "cuda")
        if inner:
            logits = fit.predict(net, ds["fit"], reader, valid, "cuda")
            row["inner"] = metrics.inner(run.board_report(valid, logits, valid["interface"]))
            selector.observe(epoch, *row["inner"])
        history.append(row)
        fit.atomic(root/f"e{epoch:02d}.pt", dict(key=ck_key, model=net.state_dict(),
            optimizer=opt.state_dict(), history=history, rng=fit.checkpoint_rng("cuda"),
            selector=asdict(selector)))
        print(root.name, key["group"], epoch, row["steps"], row["seconds"], flush=True)
    require(selector.stopped if inner else len(history) == cap, "Incomplete width fit")
    record = dict(key=ck_key, selector=asdict(selector), epochs=len(history),
                  status="FAILED_GUARD" if inner and selector.selected is None else "DONE",
                  checkpoints={p.name:fingerprint(p) for p in root.glob("e??.pt")})
    run.publish(root/"DONE.json", record)
    return record


def evaluate(args, group, bound, wide_selector, narrow_selector, narrow):
    ds, reader, val, _, _, _, pred = bound
    folder = args.destination/group
    with np.load(pred, allow_pickle=False) as old:
        require(all(np.array_equal(val[k],old[k]) for k in fit.META), "Unpaired rows")
    for nf, selection in [(32,wide_selector),(16,narrow_selector)]:
        net,_ = network(nf,"cuda","fused")
        parent = args.output/group/"A" if nf == 32 else folder/"H16"
        expected = run.job_key(args,group,"A") if nf == 32 else narrow["key"]
        for tag,epoch in (("common",COMMON),("selected",selection["selected"])):
            if epoch is None:
                continue
            path = parent/f"e{epoch:02d}.pt"
            if nf==16:
                require(fingerprint(path)==narrow["checkpoints"][path.name], "H16 digest")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            require(ck["key"] == expected and len(ck["history"]) == epoch, "Unpaired epoch")
            net.load_state_dict(ck["model"], strict=True)
            z = fit.predict(net, ds["val"], reader, val, "cuda")
            name = f"{tag}_{nf}"
            np.save(folder/(name+".npy"),z,allow_pickle=False)
            run.publish(folder/(name+".json"),run.board_report(val,z,val["interface"]))
            run.publish(folder/(name+"_source.json"),dict(epoch=epoch,sha256=fingerprint(path)))


def worker(args):
    group=args.group
    require(torch.cuda.device_count()==1 and group in run.GROUPS, "Expected one device")
    base=read_json(args.output/group/"check.json")
    require(base["identity"]==fit.identity(args) and
            base["cuda"]==json.loads(json.dumps(fit.execution_identity("cuda")["cuda"])),
            "Reference identity changed")
    wide=run.receipt(args,"S",group)
    require((args.output/group/"A"/f"e{COMMON:02d}.pt").exists(), "A12 unavailable")
    folder=args.destination/group
    folder.mkdir(exist_ok=args.resume)
    key=dict(group=group,nf=16,base=base["identity"],cuda=base["cuda"],
             script=fingerprint(Path(__file__)),reference_selector=fingerprint(args.output/group/"S"/"DONE.json"))
    bound=fit.bind(args,group)
    inner=train(folder/"S16",key,bound,30,True,args.resume)
    # Train from scratch on six boards, never reusing inner weights.
    cap=max(COMMON,inner["selector"]["selected"] or 0)
    narrow=train(folder/"H16",key,bound,cap,False,args.resume)
    evaluate(args,group,bound,wide["selector"],inner["selector"],narrow)
    run.publish(folder/"DONE.json",dict(key=key,S32=wide["selector"],S16=inner["selector"],
                epochs_inner=inner["epochs"],epochs_full=cap,common=COMMON))


def aggregate(dest):
    records=[read_json(dest/g/"DONE.json") for g in run.GROUPS]
    require(all(x["key"]["group"]==g and x["key"]["script"]==fingerprint(Path(__file__))
                for x,g in zip(records,run.GROUPS)), "Invalid groups")
    results={"groups":records}
    for tag in ("common","selected"):
        if tag=="selected" and any(x[k]["selected"] is None for k in ("S16","S32") for x in records):
            results[tag]="FAILED_GUARD"
            continue
        panels={}
        for nf in (32,16):
            panel={}
            for g in run.GROUPS:
                rows=read_json(dest/g/f"{tag}_{nf}.json")
                require(panel.keys().isdisjoint(rows), "Duplicated board")
                panel.update(rows)
            panels[nf]=panel
        results[tag]=dict(wide=metrics.summary(panels[32]),narrow=metrics.summary(panels[16]),
                          comparison=metrics.compare(panels[16],panels[32]))
    run.publish(dest/"WIDTH.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage", choices=["check","train","report"])
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--group",choices=run.GROUPS)
    for item in ("archive","protocol","pointer","output","destination"):
        p.add_argument("--"+item,type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--approved",choices=["r4-development"])
    args=p.parse_args()
    args.mode="fused"
    if args.stage=="check":
        print(json.dumps(check(args.device)))
    elif args.stage=="report":
        aggregate(args.destination)
    else:
        require(args.approved=="r4-development" and args.group and
                args.output.resolve()!=args.destination.resolve(), "Independent R4 output required")
        worker(args)
