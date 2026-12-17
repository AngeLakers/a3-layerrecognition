import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from a3_ultrasound.models.prafe_v196 import upstream_mask
from a3_ultrasound.models.prafe_v196_r4 import AdaptiveLocal


from a3_ultrasound import prafe_v196_r4 as core
from a3_ultrasound import prafe_v196_r4_fit as train
from a3_ultrasound import prafe_v196_r4_metrics as metric
from a3_ultrasound import prafe_v196_r4_run as run
from a3_ultrasound.prafe_v196_metrics import board_report, labels, PLATES


def test_two_basis_equivalence_and_direction():
    torch.manual_seed(23)
    layer = AdaptiveLocal(31)
    x = torch.randn(6, 1, 159)
    w = torch.randn(16, 1, 31)
    base = F.conv1d(x, w)
    source = upstream_mask(torch.tensor([[True, True, True], [True, False, True]]))
    out, ref = layer(x, base, source)
    assert torch.equal(out, base)
    out.square().mean().backward()
    assert layer.delta.grad.norm() > 0
    with torch.no_grad():
        layer.delta.normal_(std=.03)
    out, ref = layer(x, base, source)
    for i, j in enumerate([[], [0], [0, 1], [], [], [0]]):
        kernel = w
        if j:
            a = layer.mix(ref[i//3, j].mean(0)).tanh()
            kernel = w + (a[:, None, None, None] * layer.delta).sum(0)
        torch.testing.assert_close(out[i:i+1], F.conv1d(x[i:i+1], kernel), atol=2e-5, rtol=1e-5)
    out.square().mean().backward()
    assert layer.mix.weight.grad.norm() > 0



def test_gain_and_step():
    x, a = core.r1.smoke_batch()
    assert torch.equal(core.amplify(x, [1., 1.]).x_raw, x.x_raw)
    net, _ = core.network("A", "A", "where", "cpu")
    g, opt = core.network("G", "G", "where", "cpu")
    assert torch.equal(g(x, a), net(x, a))
    assert sum(p.numel() for p in g.adaptive.parameters()) == 1184
    audit = core.r1.EpochAudit()
    core.update(g, opt, x, a, None, audit)
    assert g.adaptive.delta.grad.norm() > 0
    core.update(g, opt, x, a, None, audit)
    assert g.adaptive.mix.weight.grad.norm() > 0
    assert audit.finish()["records"] == 4
    _, b = core.network("B", "B", "where", "cpu")
    assert b.param_groups[0]["weight_decay"] == .01


def test_weights_tail_and_missing():
    states = ["10", "11", "100", "110", "101", "111"] + ["00"]*10 + ["10", "110"]
    y = np.array([list(map(int, s.ljust(3, "0"))) for s in states])
    reg = np.arange(3) < np.array(list(map(len, states)))[:, None]
    meta = dict(y=y, interface=reg, reliable=reg, board=np.array(["a"]*17 + ["b"]))
    w, _ = core.hard_weights(meta)
    assert np.allclose(w[[0, 16]]/[16, 2], 1/6)
    assert w[-1] == 0
    assert np.isclose((w[:16].mean()+w[16:].mean())/2, 1.)
    meta["board"][4] = "b"
    with pytest.raises(ValueError, match="101/111"):
        core.hard_weights(meta)


def test_empty_hard_batch():
    x, a = core.r1.smoke_batch()
    z = torch.zeros_like(x.y, dtype=torch.float)
    _, raw = core.loss_terms(z, x, x.interface_mask)
    _, loss = core.loss_terms(z, x, x.interface_mask, [0, 0])
    torch.testing.assert_close(loss, .8*raw)


def test_selector():
    for valid in [True, False]:
        s = core.Selector()
        for e in range(1, 13):
            s.observe(e, .8, .02 if valid else .03, .01)
        assert s.stopped and s.selected == (1 if valid else None)




def panel():
    boards, y, real = [], [], []
    for b, k in PLATES.items():
        for state in labels(k):
            if k==3 and b==next(name for name in PLATES if PLATES[name]==3) and state=="100":
                continue
            boards.append(b)
            y.append([int(c) for c in state.ljust(3,"0")])
            real.append([j<k for j in range(3)])
    return dict(board=np.array(boards),row=np.arange(len(y)),interface=np.array(real),
                reliable=np.array(real),y=np.array(y),weight=np.ones(len(y)))


def test_decision_and_isolation():
    meta = panel()
    z = 2*meta["y"] - 1.
    ref = board_report(meta,z,meta["interface"])
    assert metric.summary(ref)["macro"]["ba"]==1
    z[(meta["y"][:,0]==1)&(meta["y"][:,1]==1),1] *= -1
    bad = board_report(meta,z,meta["interface"])
    outputs = dict.fromkeys("PABCDE",bad)
    outputs.update(E=ref)
    assert run.metrics.decision(outputs)["combination"]==""
    outputs["D"] = ref
    assert run.metrics.decision(outputs)["combination"]=="DE"
    with pytest.raises(ValueError):
        run.metrics.decision({"P":bad})
    for values in metric.matched_fpr(meta,z,ref).values():
        assert values["A"]["achieved"]==0


def test_device_assignments():
    jobs = run.assignments("baseline","AS")
    assert len(jobs)==len(set(jobs))==12
    assert sum(j[0] for j in jobs)==6
    assert len(run.assignments("screen",run.MAIN))==6


def test_synthetic_epoch_and_resume(tmp_path,monkeypatch):
    # Exercise the production checkpoint and resume loop with a tiny synthetic batch.
    dataset = SimpleNamespace(shards=[dict(ordinal=0, arrays=dict(source_row=np.arange(2)))])
    refs = np.array([[0,0],[0,1]])
    batch,anchor = core.r1.smoke_batch()
    monkeypatch.setattr(train.data,"metadata",lambda *a:dict(interface=batch.interface_mask.numpy(),
                       reliable=batch.label_mask.numpy(),y=batch.y.numpy(),board=np.array(["u","v"])))
    monkeypatch.setattr(train.r1,"batch_at",lambda *a:(batch,anchor))
    bound = ({"fit":dataset},SimpleNamespace(variant="A"),None,[refs]*30,{},None,None)
    key = dict(mode="where",arm="C",factors="C",group="simulation")
    original = train.fit_epoch
    def cut(*a):
        if a[5]==2:
            raise InterruptedError()
        return original(*a)
    monkeypatch.setattr(train,"fit_epoch",cut)
    with pytest.raises(InterruptedError):
        train.fit(tmp_path,key,bound,"cpu",False)
    with pytest.raises(ValueError,match="resume"):
        train.fit(tmp_path,dict(key,arm="A",factors="A"),bound,"cpu",True)
    monkeypatch.setattr(train,"fit_epoch",original)
    def stop_after_two(*a):
        if a[5]==3:
            raise InterruptedError()
        return original(*a)
    monkeypatch.setattr(train,"fit_epoch",stop_after_two)
    with pytest.raises(InterruptedError):
        train.fit(tmp_path,key,bound,"cpu",True)
    assert torch.load(tmp_path/"e02.pt",weights_only=True)["history"][-1]["epoch"]==2


def test_offline_threshold_uses_all_bits():
    k = next(b for b in PLATES if PLATES[b]==2)
    meta = dict(board=np.array([k,k]),row=np.arange(2),interface=np.array([[1,1,0]]*2,bool),
                reliable=np.array([[1,1,0]]*2,bool),weight=np.ones(2),y=np.array([[0,0,0],[1,1,0]]))
    scores = np.array([[.5,-1,0],[2.,.9,0]])
    ref = board_report(meta,scores,meta["interface"])
    r = metric.matched_fpr(meta,scores,ref)[k]["1pct"]
    assert r["all_exact"]==1. and r["inclusive_cut"]==.9 and r["lower_exclusive"]==.5


def test_synthetic_registered_pipeline(tmp_path,monkeypatch):
    from test_prafe_v196_data import synthetic_registration, PLATES as artificial
    from a3_ultrasound import prafe_v196_metrics as metrics
    monkeypatch.setattr(train.data,"PLATES",artificial)
    monkeypatch.setattr(metrics,"PLATES",artificial)
    ptr,cfg = synthetic_registration(tmp_path,monkeypatch)
    ds,reader,val,identity = train.data.bind(ptr,"G1")
    fit = ds["fit"]
    draws = [train.data.epoch_refs(fit.shards,23,1)]
    unique = [np.unique(draws[0][draws[0][:,0]==i,1]) for i in range(6)]
    lock = dict(identity=identity,train=train.data.sample_support(fit,draws,unique))
    filtered, valid = train.partition(lock,fit,draws)
    for arm,factors in [("F","BCDE"),("G","G")]:
        net,opt = core.network(arm,factors,"where","cpu")
        row = train.fit_epoch(net,opt,fit,reader,draws[0],1,factors,"cpu")
        if arm=="F":
            assert sum(row["jitter"].values())==len(draws[0])
            assert set(row["hard_support"])==set(core.PAIRS)
        assert reader.variant=="A"
        result = train.predict(net,fit,reader,valid,"cpu")
        assert len(metric.inner(board_report(valid,result,valid["interface"])))==3
        train.predict(net,ds["val"],reader,val,"cpu")


def test_parent_initializes_under_exclusive_lease(tmp_path,monkeypatch):
    events = []
    monkeypatch.setattr(sys,"argv",["run","check","--output",str(tmp_path),"--mode","where",
                        "--archive","a","--pointer","p","--protocol","s","--approved","preflight"])
    monkeypatch.setattr(run,"plan",lambda args: events.append("plan") or "check")
    monkeypatch.setattr(run,"assignments",lambda *args: [])
    monkeypatch.setattr(train,"identity",lambda args: dict(model="test"))
    monkeypatch.setitem(sys.modules,"fcntl",SimpleNamespace(LOCK_EX=2,LOCK_NB=4,
                        flock=lambda guard,mode:events.append("lease")))
    # Patch only the runner namespace. No device, child or platform-dependent lock needed.
    monkeypatch.setattr(run,"os",SimpleNamespace(name="posix",getpid=os.getpid))
    run.main()
    assert events == ["lease","plan"]
    assert train.read_json(tmp_path/"run.json")["identity"]=={"model":"test"}


@pytest.mark.skipif(os.name!="posix",reason="Linux-only dispatcher")
def test_surviving_worker_keeps_lease(tmp_path):
    import fcntl
    import subprocess
    lock = tmp_path/"RUNNING"
    with lock.open("a+") as parent:
        fcntl.flock(parent,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child = subprocess.Popen([sys.executable,"-c","input()"],stdin=subprocess.PIPE,
                                 pass_fds=(parent.fileno(),))
    try:
        with lock.open("a+") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
    finally:
        child.communicate(b"done\n",timeout=20)
    with lock.open("a+") as retry:
        fcntl.flock(retry,fcntl.LOCK_EX|fcntl.LOCK_NB)
