"""R4 staged two-device development runner. No default training or sealed evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from . import prafe_v196_r4_fit as fit
from . import prafe_v196_r4_metrics as metrics
from .prafe_run import fingerprint, read_json
from .prafe_v196_metrics import board_report, paired_changes
from .prafe_v196_r4 import BATCH, network, require, r1, update
from .prafe_v196_data import GROUPS, metadata

MAIN = "AEBCD"


def publish(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    Path(f.name).replace(path)


def profile(bound, mode, device, warm=8, count=24):
    """Use synthetic supervision on the registered fitting sequence. No weights retained."""
    ds, reader, _, draws, *_ = bound
    net, opt = network("A","A",mode,device)
    audit = r1.EpochAudit()
    for step in range(warm+count):
        if step==warm:
            if device=="cuda":
                torch.cuda.synchronize()
            start = time.monotonic()
        ids = np.arange(step*BATCH,(step+1)*BATCH)
        b,a = r1.batch_at(ds["fit"],draws[0],ids,reader,device)
        y = (torch.arange(BATCH,device=device)[:,None] >> torch.arange(3,device=device)) & 1
        loss,norm = update(net,opt,replace(b,y=y,label_mask=b.interface_mask),a,None,audit)
    return dict(steps_per_second=count/(time.monotonic()-start),loss=loss,norm=norm,
                synthetic_labels=True, warmup=warm, timed=count)


def preflight(bound, mode, device):
    ds, _, _, draws, lock, *_ = bound
    train, valid = fit.partition(lock,ds["fit"],draws)
    peak = 0.
    for d in draws:
        meta = metadata(ds["fit"],d,np.ones(len(d)))
        w,_ = fit.core.hard_weights(meta)
        peak = max(peak,float((.8+.2*w*meta["interface"].sum(1)).max()))
    return dict(max_i2_ratio=peak,inner_train=len(train[0]),inner_valid=len(valid["refs"]),
                P_max_error=fit.check_reference(bound,mode,device),profile=profile(bound,mode,device))


def factors_for(root, arm):
    if arm!="F":
        return arm
    gate = read_json(root/"screen.json")
    expected = metrics.decision({a:load_boards(root,a) for a in "P"+MAIN})
    require(gate==json.loads(json.dumps(expected)) and gate["combination"], "F not eligible")
    return gate["combination"]


def job_key(args, group, arm):
    check = read_json(args.output/group/"check.json")
    return dict(fit.identity(args),group=group,arm=arm,factors=factors_for(args.output,arm),
                cuda=check["cuda"])


def receipt(args, arm, group):
    folder = args.output/group/arm
    record = read_json(folder/"DONE.json")
    require(record["key"]==job_key(args,group,arm), "Changed job identity")
    n = record["epochs"]
    require((arm=="S" and record["selector"]["stopped"] and 12<=n<=30)
            or (arm!="S" and n==30 and record["status"]=="DONE"), "Incomplete training")
    require(set(record["checkpoints"])=={f"e{i:02d}.pt" for i in range(1,n+1)}, "Missing epoch")
    return record


def evaluate(args, group, bound, arms, device):
    ds, reader, val, _, _, _, pred = bound
    root = args.output
    with np.load(pred,allow_pickle=False) as old:
        require(all(np.array_equal(val[k],old[k]) for k in fit.META), "Unpaired P")
        p = old["logit"]
    by_arm = {"P":p}
    target = root/group/"predictions"
    target.mkdir(exist_ok=True)
    if args.stage=="screen":
        publish(target/"P.json",board_report(val,p,val["interface"]))
    else:
        by_arm["A"] = np.load(target/"A.npy",allow_pickle=False)
    for arm in arms:
        folder = root/group/arm
        done = receipt(args,arm,group)
        net,_ = network(arm,done["key"]["factors"],args.mode,device)
        epochs = range(1,31) if args.stage=="curves" else [30]
        for e in epochs:
            path = folder/f"e{e:02d}.pt"
            require(fingerprint(path)==done["checkpoints"][path.name], "Changed checkpoint")
            ck = torch.load(path,map_location="cpu",weights_only=True)
            require(ck["key"]==done["key"] and len(ck["history"])==e, "Wrong epoch")
            net.load_state_dict(ck["model"])
            z = fit.predict(net,ds["val"],reader,val,device)
            name = f"{arm}_{e:02d}" if args.stage=="curves" else arm
            if args.stage=="curves" and e==30:
                require(np.array_equal(z, np.load(target/f"{arm}.npy",allow_pickle=False)), "Endpoint drift")
            np.save(target/f"{name}.npy",z,allow_pickle=False)
            publish(target/f"{name}.json",board_report(val,z,val["interface"]))
            if args.stage!="curves":
                by_arm[arm] = z
                if arm=="G":
                    net.adaptive = None
                    off = fit.predict(net,ds["val"],reader,val,device)
                    publish(target/"G_off.json",board_report(val,off,val["interface"]))
    if args.stage!="curves":
        ref = board_report(val,by_arm["A"],val["interface"])
        if "F" in arms:
            for item in factors_for(root,"F"):
                by_arm[item] = np.load(target/f"{item}.npy",allow_pickle=False)
        for a in arms:
            refs = ("AP"+(factors_for(root,a) if a=="F" else "")).replace(a,"")
            changes = {b:paired_changes(val,val,by_arm[a],by_arm[b],val["interface"],val["interface"])
                       for b in refs}
            publish(target/f"{a}_changes.json",dict(paired=changes,
                    offline=metrics.matched_fpr(val,by_arm[a],ref)))


def load_boards(root, arm):
    boards = {}
    for group in GROUPS:
        name = arm
        if arm=="selected":
            e = read_json(root/group/"S"/"DONE.json")["selector"]["selected"]
            if e is None:
                return None
            name = f"A_{e:02d}"
        batch = read_json(root/group/"predictions"/f"{name}.json")
        require(boards.keys().isdisjoint(batch), "Repeated board")
        boards.update(batch)
    require(len(boards)==10, "Incomplete board coverage")
    return boards

def finish(args, arms):
    root = args.output
    if args.stage=="screen":
        publish(root/"screen.json",metrics.decision({a:load_boards(root,a) for a in "P"+MAIN}))
    if args.stage=="score-g":
        candidate = load_boards(root,"G")
        publish(root/"adaptive.json",dict(
            tests={a:metrics.compare(candidate,load_boards(root,a)) for a in "PA"},
            endpoint=metrics.summary(candidate),off=metrics.summary(load_boards(root,"G_off"))))
    if args.stage=="score-f":
        cand = load_boards(root,"F")
        publish(root/"exploratory.json",{a:metrics.compare(cand,load_boards(root,a))
                                         for a in "PA"+factors_for(root,"F")})
    if args.stage=="curves":
        a30 = load_boards(root,"A")
        selected = load_boards(root,"selected")
        curves = {}
        for arm in arms:
            series = [metrics.summary(load_boards(root,f"{arm}_{e:02d}")) for e in range(1,31)]
            curves[arm] = dict(epochs=series,early_mean={k:float(np.mean(
                [s["macro"][k] for s in series[7:12]])) for k in series[0]["macro"]},
                vs_A15=metrics.compare(load_boards(root,arm+"_15"),load_boards(root,"A_15")))
        publish(root/"curves.json",dict(curves=curves,
                selection=metrics.compare(selected,a30) if selected else "FAILED_GUARD",
                selection_vs_P=metrics.compare(selected,load_boards(root,"P")) if selected else None))


def plan(args):
    root = args.output
    key = fit.identity(args)
    if args.stage=="check":
        return "check"
    for g in GROUPS:
        require(read_json(root/g/"check.json")["identity"]==key, "Run preflight on both devices")
    if args.stage=="baseline":
        return "AS"
    for g in GROUPS:
        for a in "AS":
            receipt(args,a,g)
    if args.stage=="adaptive":
        return "G"
    if args.stage=="train":
        return MAIN[1:]
    for g in GROUPS:
        for a in MAIN[1:]:
            receipt(args,a,g)
    if args.stage=="screen":
        return MAIN
    gate = read_json(root/"screen.json")
    if args.stage=="score-g":
        for g in GROUPS:
            receipt(args,"G",g)
        return "G"
    if args.stage in ("combine","score-f"):
        factors_for(root,"F")
        return "F"
    require(args.stage=="curves", "Unknown stage")
    if gate["combination"]:
        require((root/"exploratory.json").exists(), "Complete F before curves")
        arms = MAIN+"F"
    else:
        arms = MAIN
    return arms+"G" if (root/"adaptive.json").exists() else arms


def assignments(stage, arms):
    jobs = []
    for a in (arms if stage in ("baseline","train","combine","adaptive") else ["panel"]):
        for i,g in enumerate(GROUPS):
            jobs.append((i%2,g,a))
    return jobs


def worker(args, arms):
    group,arm = args.worker
    require(any((g,a)==(group,arm) for _,g,a in assignments(args.stage,arms)), "Wrong stage")
    require(torch.cuda.device_count()==1, "One visible CUDA device per worker")
    root = args.output/group
    root.mkdir(exist_ok=True)
    r1.setup(23)
    cuda = json.loads(json.dumps(fit.execution_identity("cuda")["cuda"]))
    if args.stage!="check":
        require(cuda==read_json(root/"check.json")["cuda"], "GPU, CUDA or cuDNN changed")
    bound = fit.bind(args,group)
    if args.stage=="check":
        result = preflight(bound,args.mode,"cuda")
        publish(root/"check.json",dict(identity=fit.identity(args),cuda=cuda,device=torch.cuda.get_device_name(),
                                       **result))
    elif arm=="panel":
        evaluate(args,group,bound,arms,"cuda")
    else:
        folder = root/arm
        if args.resume and (folder/"DONE.json").exists():
            receipt(args,arm,group)
            return
        folder.mkdir(exist_ok=args.resume)
        key = job_key(args,group,arm)
        record = fit.fit(folder,key,bound,"cuda",args.resume)
        publish(folder/"DONE.json",record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["check","baseline","train","screen","combine","score-f","adaptive","score-g","curves"])
    for name in ("pointer","protocol","archive","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=["original","where","fused"],required=True)
    p.add_argument("--slots",type=int,choices=range(1,7),default=6)
    p.add_argument("--devices",nargs=2,default=["0","1"])
    p.add_argument("--resume",action="store_true")
    p.add_argument("--approved",choices=["preflight","r4-development"],required=True)
    p.add_argument("--worker",nargs=2,help=argparse.SUPPRESS)
    args = p.parse_args()
    require(args.stage=="check" or args.approved=="r4-development", "Development approval required")
    require(len(set(args.devices))==2 and all(d.isdecimal() for d in args.devices), "Two GPUs required")
    if args.worker:
        require(os.name=="posix" and "R4_LEASE_FD" in os.environ and
                os.path.samestat(os.fstat(int(os.environ["R4_LEASE_FD"])), (args.output/"RUNNING").stat()),
                "Missing parent lease")
        worker(args,plan(args))
        return
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    # Linux workers inherit the same open file description. A dead supervisor
    # cannot leave a stale lock, and a surviving worker still holds it.
    if os.name != "posix":
        raise RuntimeError("The dual-device dispatcher requires a Linux host")
    import fcntl

    def launch(item):
        gpu,group,arm = item
        env = dict(os.environ, R4_LEASE_FD=str(guard.fileno()), CUDA_VISIBLE_DEVICES=args.devices[gpu], OMP_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        cmd = [sys.executable,"-B","-u","-m",__spec__.name,*sys.argv[1:],"--worker",group,arm]
        with (root/f"{args.stage}-{group}-{arm}-{time.time_ns()}.log").open("xb") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                           pass_fds=(guard.fileno(),))

    # Keep the same group on its device across arms. Avoid multiple owners of any cell.
    with (root/"RUNNING").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.seek(0)
        guard.truncate()
        guard.write(str(os.getpid()))
        guard.flush()
        arms = plan(args)
        manifest = root/"run.json"
        config = dict(identity=fit.identity(args), devices=args.devices)
        if not manifest.exists():
            require(args.stage=="check", "Missing run manifest")
            publish(manifest,config)
        require(read_json(manifest)==config, "Changed run, use a separate output")
        jobs = assignments(args.stage,arms)

        with ThreadPoolExecutor(args.slots) as left, ThreadPoolExecutor(args.slots) as right:
            futures = [(left,right)[item[0]].submit(launch,item) for item in jobs]
            for f in futures:
                f.result()
        finish(args,arms)


if __name__=="__main__":
    main()
