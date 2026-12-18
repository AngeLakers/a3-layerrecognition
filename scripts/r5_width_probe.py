"""CPU-only C-NR width candidates. Run with the R4 src directory on PYTHONPATH.
Does not train on development data or change the registered R4 factory.
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import r4_width
from a3_ultrasound.models.backbone import CommonTemporalBackboneAdapter
from a3_ultrasound.models.indexed_readout import IndexedReadout
from a3_ultrasound.models.pcc import LocalBaseScorer
from a3_ultrasound.models.query import InterfaceQueryEncoder
from a3_ultrasound.models.prafe_v196 import (
    N, aligned_windows, condition_summary, signed_segments, upstream_mask,
)
from a3_ultrasound.prafe_run import smoke_batch

# (fusion width, position Query, global attention, local filters, classifier)
SIZES = {
    "H16": (128,64,64,16,32),
    "R5": (64,32,32,16,32),
    "W64": (64,32,32,16,16),
    "W64_L12": (64,32,32,12,16),
    "W64_L8": (64,32,32,8,16),
}


class Probe(nn.Module):
    """Standalone shape probe. Keep the matched H16 initialization where shapes agree."""
    def __init__(self, base, size):
        super().__init__()
        d, q, a, l, h = SIZES[size]
        self.encoder = base.encoder
        if size == "H16":
            self.head, self.score = base.head, base.score
            self.local, self.value, self.gate = base.local, base.value, base.gate
            return
        self.encoder.backbone_adapter = CommonTemporalBackboneAdapter(64,d)
        self.encoder.query_encoder = InterfaceQueryEncoder(q,query_view="position2")
        self.encoder.local_readout = IndexedReadout(d,q,a,relative_time_attention=True)
        self.head = LocalBaseScorer(d,hidden_dim=h)
        self.local = base.local if l == 16 else nn.Conv1d(1,l,31,bias=False)
        self.score = nn.Linear(d,l,bias=False)
        self.value = nn.Linear(6*l,d,bias=False)
        self.gate = nn.Linear(6*l,l,bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, batch, anchors):
        mask = batch.interface_mask
        centers = r4_width.core.fast._TimingReader._anchors(batch, anchors)
        ids = torch.arange(mask.size(1),device=mask.device)
        if not torch.equal(mask,ids < mask.sum(1,keepdim=True)) or (
                (centers[:,1:]<=centers[:,:-1]) & mask[:,1:]).any():
            raise ValueError("Invalid interface order")
        window, live = aligned_windows(batch,centers)
        complete = mask & live.all(-1)
        src = upstream_mask(complete)
        x = window.masked_fill(~complete[...,None],0)
        u = self.local(x.reshape(-1,1,N))
        l = u.size(1)
        features = u.transpose(1,2).reshape(*mask.shape,129,l)
        z = signed_segments(features)
        avg = z.mean(-2).flatten(-2)
        g = self.encoder.encode(batch).local_readout.token.masked_fill(~mask[...,None],0)
        keys = F.gelu(u).transpose(1,2).reshape_as(features)
        scores = (self.score(g).unsqueeze(-2)*keys).sum(-1)/math.sqrt(l)
        weights = (0.5/43 + 0.5*scores.unflatten(-1,(3,43)).softmax(-1))
        weights = weights.masked_fill(~complete[...,None,None],0)
        pooled = (weights[...,None]*z).sum(-2).flatten(-2)
        summary = condition_summary(avg,src,self_condition=False)
        gain = 1 + 0.5*self.gate(summary).tanh()
        modulated = pooled.unflatten(-1,(3,2,l))*gain[...,None,None,:]
        value = self.value(modulated.flatten(-3))
        logits = self.head(g+value).masked_fill(~mask,0)
        return logits, g, gain, value, weights


def check(size):
    batch, anchors = smoke_batch()
    raw = replace(batch,y=None,label_mask=None)
    base,_ = r4_width.network(16,"cpu","where")
    net = Probe(base,size)
    if size == "R5":
        from a3_ultrasound.prafe_compact import build_compact
        reference = build_compact()
        reference.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(reference(raw, anchors), net(raw, anchors)[0], atol=0, rtol=0)
    mask = raw.interface_mask
    d,q,a,l,h = SIZES[size]
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0.)
    counts = {k:sum(p.numel() for p in m.parameters()) for k,m in net.named_children()}
    counts.update({k:sum(p.numel() for p in m.parameters()) for k,m in net.encoder.named_children()})
    del counts["encoder"]
    assert counts["backbone"] == 98176
    assert counts["value"] == 6*l*d and counts["gate"] == 6*l*l
    assert counts["local_readout"] == a*(d+q+3)
    assert counts["head"] == (d+2)*h+1
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        y, g, gain, v, att = net(raw,anchors)
        if size=="H16":
            ref = base.read(raw,anchors)
            for x,z in zip((y,g,gain,v,att),(ref.logits,ref.context,ref.gain,ref.value_term,ref.attention)):
                torch.testing.assert_close(x,z,atol=0,rtol=0)
        assert g.shape==v.shape==(*mask.shape,d) and gain.shape==(*mask.shape,l)
        assert torch.isfinite(y).all() and not y[~mask].any()
        assert (gain[:,0]==1).all() and (gain[~mask]==1).all()
        if step==0: assert (gain==1).all()
        else: assert (gain[:,1]!=1).any()
        torch.testing.assert_close(att.sum(-1),mask[...,None].expand(-1,-1,3).float())
        loss = F.binary_cross_entropy_with_logits(y[mask],batch.y[mask].float())
        loss.backward()
        for key,p in net.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),key
        for key,mod in list(net.named_children())+list(net.encoder.named_children()):
            if isinstance(mod,nn.Identity):continue
            assert any(p.grad.abs().sum()>0 for p in mod.parameters()),key
        opt.step()
    net.eval()
    with torch.no_grad():
        direct = net(raw,anchors)[0]
        padded = replace(raw,x_raw=raw.x_raw.masked_fill(~raw.length_mask,999.))
        torch.testing.assert_close(net(padded,anchors)[0],direct,rtol=0,atol=0)
        edge = anchors.clone()
        edge[:,0]=20
        meta=raw.interface_meta.clone()
        meta[:,0,1]=20/raw.length_mask.sum(-1)
        try:
            net(replace(raw,interface_meta=meta),edge)
        except ValueError as error:
            if "window must lie inside" not in str(error):raise
        else:
            raise AssertionError("Invalid global window accepted")
        other,_=r4_width.network(16,"cpu","where")
        restored=Probe(other,size).eval()
        restored.load_state_dict(net.state_dict(),strict=True)
        torch.testing.assert_close(restored(raw,anchors)[0],direct,atol=0,rtol=0)
    return dict(widths=SIZES[size],params=sum(counts.values()),modules=counts,
                input_lengths=[405,560],interfaces=[2,3],synthetic_steps=3,
                finite_gradients=True,padding_and_window_rejection=True,strict_roundtrip=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    rows={size:check(size) for size in SIZES}
    assert rows["H16"]["params"]==143857
    assert rows["R5"]["params"]==117969
    result=dict(torch=torch.__version__,device="cpu",seed=23,mode="where",
                H16_matches_original=True,candidates=rows)
    print(json.dumps(result,indent=2))
    if len(sys.argv)==2:
        with Path(sys.argv[1]).open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
