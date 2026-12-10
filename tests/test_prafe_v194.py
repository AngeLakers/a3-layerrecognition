from dataclasses import replace
from pathlib import Path
import json
import math
import numpy as np
import pytest
from scipy.signal import hilbert
import torch
import torch.nn.functional as F
from a3_ultrasound.prafe_run import smoke_batch
from a3_ultrasound.models.prafe_v194 import (
    Learning, Measurement, Alignment, fuse, branch_loss, train_branch_step, historical_local)
from a3_ultrasound.models.prafe_v194_events import EventScale, measure_windows, morphology, read_events
from a3_ultrasound.prafe_v194_fusion import SourcePrediction, lock_from_source, apply_locked


S = EventScale(1e-10,-5,2,-2,1,200e6,5e6,4)
CFG = json.loads((Path(__file__).resolve().parents[1]/"configs/experiment/prafe_v194_engineering.json").read_text())
torch.set_num_threads(2)


def test_core_matches_scipy_and_ignores_padding():
    n=161
    u=torch.arange(n,dtype=torch.float64)[None,None]-80.4
    x=torch.sin(2*math.pi*.025*u); live=(u>-53)&(u<67)
    o,ok,concentration,pairs=morphology(x,u,live,S)
    damaged=x.masked_fill(~live,float("nan"))
    assert torch.equal(o,morphology(damaged,u,live,S)[0]) and ok.item()
    xx=x[0,0].numpy(); mask=live[0,0].numpy(); clean=np.where(mask,xx,0.)
    z=hilbert(np.pad(clean,(n,n)))[n:2*n]
    tt=u.numpy().ravel()/S.fs
    base=z*np.exp(-2j*np.pi*S.f0*tt)
    idx=np.flatnonzero(mask)[S.edge:-S.edge]; j=idx[:-S.lag]; k=idx[S.lag:]
    q=base[idx].sum()/np.abs(base[idx]).sum()
    ph=(base[k]*np.conj(base[j])/np.maximum(abs(base[k])*abs(base[j]),S.floor)).mean()
    expected=[ph.real,ph.imag,np.sum(abs(base[k]-base[j])**2)/np.sum(abs(base[k])**2+abs(base[j])**2),
              np.average(tt[idx],weights=abs(z[idx])**2),q.real,q.imag]
    np.testing.assert_allclose(o.flatten(),expected,rtol=1e-5,atol=1e-12)
    assert pairs.item()==len(j) and concentration.item()==pytest.approx(abs(q))
    live[...,80]=False
    assert not morphology(x,u,live,S)[1].item()


def test_direct_and_reference_support():
    batch,anc=smoke_batch()
    x=torch.ones_like(batch.x_raw)
    batch=replace(batch,x_raw=x); v=read_events(batch,anc,S)
    assert (v.power[v.target_ok]==1).all()
    assert (v.reference_power[v.reference_ok]==1).all()
    assert (v.t_state[:,0]==0).all()
    new=x.clone()
    new[1,int(anc[1,2])+1:]*=23
    changed=read_events(replace(batch,x_raw=new),anc,S)
    assert torch.equal(changed.rho[1,2],v.rho[1,2])
    assert torch.equal(changed.o[:,0],v.o[:,0])
    zero=read_events(replace(batch,x_raw=torch.zeros_like(x)),anc,S)
    assert zero.target_ok.any() and not zero.o_ok.any()
    assert torch.isfinite(zero.e).all() and (zero.power==0).all()


def test_conditional_ablation_and_mode_support():
    batch,anc=smoke_batch(); v=read_events(batch,anc,S)
    p=Measurement()
    with torch.no_grad():
        p.linear.weight.fill_(1);p.linear.bias.zero_()
    add=Measurement("additive");add.load_state_dict(p.state_dict())
    torch.testing.assert_close(p.scores(v)-add.scores(v),(v.e*v.rho).masked_fill(~v.target_ok,0),
                               atol=2e-5,rtol=1e-5)
    assert not p(batch,v)[1].any()
    opt=torch.optim.SGD(p.parameters(),lr=.001)
    assert train_branch_step(p,batch,opt,v) is not None
    assert torch.equal(p(batch,v)[1],batch.interface_mask & v.target_ok)
    missing=replace(v,o_ok=torch.zeros_like(v.o_ok),o=torch.zeros_like(v.o),
                    t_state=torch.ones_like(v.t_state),rho=torch.zeros_like(v.rho))
    assert not p(batch,missing)[1].any()
    train_branch_step(p,batch,opt,missing)
    assert torch.equal(p(batch,missing)[1],batch.interface_mask & v.target_ok)
    assert not p(batch,replace(v,target_ok=torch.zeros_like(v.target_ok)))[1].any()


def test_masked_loss_and_branch_isolation():
    batch,a=smoke_batch(); v=read_events(batch,a,S)
    mask=batch.interface_mask.clone();mask[1,1:]=False
    z=torch.zeros_like(v.e,requires_grad=True);z.data[0,0]=1
    expected=torch.stack([F.binary_cross_entropy_with_logits(z[i,m],batch.y[i,m].float())
                          for i,m in enumerate(mask)]).mean()
    assert torch.allclose(branch_loss(z,batch,mask),expected)
    assert branch_loss(z,batch,mask & False) is None
    b=Learning(CFG["model"]);p=Measurement()
    hits=[]; handle=b.encoder.backbone.register_forward_hook(lambda *args:hits.append(1))
    assert train_branch_step(b,batch,torch.optim.SGD(b.parameters(),lr=.001)) is not None
    assert len(hits)==1 and all(t.grad is None for t in p.parameters())
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in b.parameters() if t.requires_grad)
    handle.remove()
    with pytest.raises(ValueError):
        train_branch_step(p,batch,torch.optim.SGD(b.parameters(),lr=.01),v)
    old=historical_local(CFG["model"]);assert old.frontend.backbone.name=="inceptiontime"
    with pytest.raises(ValueError):Learning(dict(CFG["model"],backbone="resnet1d"))


def test_fusion_missing_and_endpoints():
    b=torch.tensor([[1.,2.,3.]])
    p=torch.tensor([[6.,float("nan"),float("nan")]])
    iv=torch.tensor([[True,True,False]]);valid=torch.tensor([[True,False,False]])
    for w in (0.,.4,1.):
        ba,pa,f,fb=fuse(b,p,valid,iv,Alignment(2,1,1,-2,w))
        assert f.tolist()[0]==pytest.approx([3*(1-w)+4*w,5,0])
        assert fb.tolist()==[[False,True,False]] and pa[0,1]==0


def test_fold_lineage_and_threshold():
    rows=[SourcePrediction(b,i,1,frozenset({other}),float(i),float(2*i) if i!=1 else None,i%2)
          for b,other in (("A","B"),("B","A")) for i in range(5)]
    args=dict(fold="f",source_boards={"A","B"},evaluation_boards={"C"},sealed_boards={"D"},
              expected_source_keys={(r.board,r.row,r.interface) for r in rows},
              weight=.5,max_interface_fpr=0)
    locked=lock_from_source(rows,**args);a=locked.alignment
    assert all(a.b_slope*r.b+a.b_bias < locked.threshold for r in rows if not r.label)
    with pytest.raises(ValueError):lock_from_source([replace(rows[0],fit_boards={"C"})]+rows[1:],**args)
    with pytest.raises(ValueError):lock_from_source(rows[1:],**args)


def test_threshold_ties_survive_float32_and_fallback():
    rows=[SourcePrediction(b,i,1,frozenset({other}),float(i*2),float(i*2),1-i)
          for b,other in (("A","B"),("B","A")) for i in range(2)]
    lock=lock_from_source(rows,fold="F",source_boards={"A","B"},evaluation_boards={"C"},sealed_boards={"D"},
                          expected_source_keys={(r.board,r.row,r.interface) for r in rows},
                          weight=.5,max_interface_fpr=0)
    b=torch.tensor([[2.,2.]],dtype=torch.float32); pv=torch.tensor([[True,False]]);iv=torch.ones_like(pv)
    *_,f,fb,dec=apply_locked(lock,fold="F",boards=["C"],b=b,p=b,p_valid=pv,interface=iv)
    assert f.dtype==torch.float64 and not dec.any() and lock.threshold>1 and fb.tolist()==[[False,True]]
    with pytest.raises(ValueError):apply_locked(lock,fold="other",boards=["C"],b=b,p=b,p_valid=pv,interface=iv)


def test_checkpoint_restores_measured_mode_only(tmp_path):
    batch,anc=smoke_batch(); v=read_events(batch,anc,S); p=Measurement()
    train_branch_step(p,batch,torch.optim.SGD(p.parameters(),lr=.001),v)
    dest=tmp_path/"p.pt";torch.save(p.state_dict(),dest)
    q=Measurement();q.load_state_dict(torch.load(dest,weights_only=True))
    assert all(torch.equal(a,b) for a,b in zip(q(batch,v),p(batch,v)))
    vb=replace(v,o_ok=torch.zeros_like(v.o_ok),o=torch.zeros_like(v.o))
    assert not q(batch,vb)[1].any()
    original=q.support.clone()
    train_branch_step(q,replace(batch,label_mask=torch.zeros_like(batch.interface_mask)),
                      torch.optim.SGD(q.parameters(),lr=.001),vb)
    assert torch.equal(q.support,original)


def test_f0_changes_phase_readout_not_anchor_power_or_centroid():
    batch,anc=smoke_batch()
    events=[read_events(batch,anc,replace(S,f0=f)) for f in (3515625.,3906250.)]
    lo,hi=events
    assert torch.equal(lo.target_count,hi.target_count) and torch.equal(lo.power,hi.power)
    assert torch.equal(lo.o[...,3],hi.o[...,3]) and not torch.allclose(lo.o[...,4:],hi.o[...,4:])
    for f,lag in [(3515625.,14),(3906250.,13)]:
        assert replace(S,f0=f).lag==lag


def test_physical_missing_modes_and_explicit_route_with_tied_scores():
    batch,anc=smoke_batch()
    v=read_events(batch,anc,S)
    p=Measurement(); opt=torch.optim.SGD(p.parameters(),lr=.001)
    train_branch_step(p,batch,opt,v)
    # Inference receives a genuine low-signal target and no O; its mask bit changes.
    no_o=read_events(replace(batch,x_raw=torch.zeros_like(batch.x_raw)),anc,S)
    vals,eligible=p(batch,no_o)
    assert not eligible.any() and no_o.target_ok.any() and not no_o.o_ok.any()
    *_,fb=fuse(vals,vals,eligible,batch.interface_mask,Alignment(1,0,1,0,.5))
    assert torch.equal(fb,batch.interface_mask)
    train_branch_step(p,batch,opt,no_o)
    vals,eligible=p(batch,no_o)
    *_,fb=fuse(vals,vals,eligible,batch.interface_mask,Alignment(1,0,1,0,.5))
    assert eligible.any() and not fb[eligible].any()


def test_gain_scaling_four_states_and_inactive_nonfinite():
    batch,anc=smoke_batch(); v=read_events(batch,anc,S)
    twice=read_events(replace(batch,x_raw=2*batch.x_raw),anc,S)
    torch.testing.assert_close(twice.o,v.o)
    torch.testing.assert_close(twice.raw_diff,4*v.raw_diff)
    torch.testing.assert_close(twice.power,4*v.power)
    quiet=read_events(replace(batch,x_raw=torch.zeros_like(batch.x_raw)),anc,S)
    assert (quiet.t_state[quiet.reference_ok.any(-1),1]==2).all()
    assert 3 in v.t_state and 0 in v.t_state
    bad=v.o.clone(); bad[~v.target_ok]=float("nan")
    p=Measurement(); opt=torch.optim.SGD(p.parameters(),lr=.001)
    train_branch_step(p,batch,opt,replace(v,o=bad))
    assert torch.isfinite(p.linear.weight).all()
    invalid=batch.interface_mask.clone();invalid[:,1:]=False
    with pytest.raises(ValueError): p(replace(batch,interface_mask=invalid,label_mask=invalid),v)
