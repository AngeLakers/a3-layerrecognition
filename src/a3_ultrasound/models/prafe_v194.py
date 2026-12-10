"""One InceptionTime context scorer, one structured RF scorer, static logit fusion."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from a3_ultrasound.models.pcc import LocalBaseScorer
from a3_ultrasound.models.prafe import PrafeModel, supervision_mask
from a3_ultrasound.training import ModelConfig, build_model


def frontend(opts):
    cfg = ModelConfig(**opts)
    if (cfg.backbone, cfg.input_channels, cfg.backbone_stage, cfg.readout_scope,
        cfg.head_type, cfg.query_view, cfg.stage1_donor, cfg.physical_features) != (
            "inceptiontime", 1, "final_pre_pool", "full_waveform", "local_independent",
            "position2", "none", False):
        raise ValueError("v1.9.4 requires the registered single InceptionTime / Query")
    net = build_model(cfg)
    net.pcc = nn.Identity()
    return net


def historical_local(opts):
    return PrafeModel(frontend(opts), arm="local")


class Learning(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.encoder = frontend(opts)
        self.head = LocalBaseScorer(opts["token_dim"], hidden_dim=opts["local_base_hidden_dim"])

    def forward(self, batch):
        h = self.encoder.encode(batch).local_readout.token
        h = h.masked_fill(~batch.interface_mask[..., None], 0)
        if not torch.isfinite(h).all():
            raise ValueError("Nonfinite active context")
        return self.head(h).masked_fill(~batch.interface_mask, 0)


class Measurement(nn.Module):
    def __init__(self, arm="conditional", use_o=True):
        super().__init__()
        if arm not in ("target", "additive", "conditional"):
            raise ValueError("Unknown P ablation")
        self.arm, self.use_o = arm, use_o
        self.linear = nn.Linear(3 + 6, 1)
        # Persistent support for K, target index and structural/observational mode.
        self.register_buffer("support", torch.zeros(2, 3, 8, dtype=torch.long))

    def scores(self, v):
        e = v.e.masked_fill(~v.target_ok, 0)
        rho = (v.rho.masked_fill(~v.target_ok | (v.t_state < 2),0)
               if self.arm != "target" else torch.zeros_like(e))
        cross = e * rho if self.arm == "conditional" else torch.zeros_like(e)
        o = v.o.masked_fill(~(v.target_ok & v.o_ok)[...,None],0) if self.use_o else torch.zeros_like(v.o)
        # Centroid is archived in seconds; fixed unit conversion inside the linear head.
        features = torch.cat((torch.stack((e, rho, cross), -1),
                              o * o.new_tensor([1,1,1,1e6,1,1])), -1)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite active measurement")
        return self.linear(features).squeeze(-1).masked_fill(~v.target_ok, 0)

    def _keys(self, batch, v):
        number = batch.interface_mask.sum(-1, keepdim=True)
        col = torch.arange(batch.interface_mask.shape[-1], device=v.e.device).expand_as(v.e)
        if (((number<2)|(number>3)).any() or
                not torch.equal(batch.interface_mask,col<number) or
                ((v.t_state<0)|(v.t_state>3)).any() or (v.target_ok & ~batch.interface_mask).any()):
            raise ValueError("Invalid interface layout or observation state")
        mode = v.mode
        # Disabled features do not impose an artificial missing-mode requirement.
        if self.arm == "target":
            mode = mode % 2
        if not self.use_o:
            mode = mode - mode % 2
        return (number-2).expand_as(col), col.clamp_max(2), mode

    @torch.no_grad()
    def record_trained(self, batch, v):
        """Call after a successful P optimizer step with this same supervised batch."""
        mask = supervision_mask(batch) & v.target_ok
        if batch.y is None or not mask.any():
            return
        keys = tuple(x[mask] for x in self._keys(batch,v))
        self.support.index_put_(keys, torch.ones_like(keys[0]), accumulate=True)

    def forward(self, batch, v):
        scored = self.scores(v)
        valid = batch.interface_mask & v.target_ok & (self.support[self._keys(batch,v)] > 0)
        return scored, valid


def branch_loss(logits, batch, valid):
    mask = supervision_mask(batch) & valid
    if batch.y is None or not mask.any():
        return None
    labels = batch.y[mask]
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Invalid supervised state")
    terms = torch.zeros_like(logits).masked_scatter(mask, binary_cross_entropy_with_logits(
        logits[mask], labels.to(logits.dtype), reduction="none"))
    counts = mask.sum(-1)
    return (terms.sum(-1) / counts.clamp_min(1))[counts > 0].mean()


def train_branch_step(branch, batch, optimizer, events=None):
    """A single opt-in branch step; engineering readback never invokes training."""
    branch.train()
    owned = {id(p) for p in branch.parameters() if p.requires_grad}
    actual = {id(p) for g in optimizer.param_groups for p in g["params"]}
    if owned != actual:
        raise ValueError("Use an optimizer for exactly one branch")
    optimizer.zero_grad(set_to_none=True)
    if isinstance(branch, Measurement):
        branch._keys(batch,events)
        logits, valid = branch.scores(events), events.target_ok & batch.interface_mask
    elif isinstance(branch, Learning):
        logits, valid = branch(batch), batch.interface_mask
    else:
        raise TypeError("Expected a v1.9.4 branch")
    loss = branch_loss(logits, batch, valid)
    if loss is None:
        return None
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite supervised loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in branch.parameters()):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("Nonfinite gradient; step skipped")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in branch.parameters()):
        raise ValueError("Nonfinite updated weights; discard this step and restore last good checkpoint")
    if isinstance(branch, Measurement):
        branch.record_trained(batch, events)
    return loss.detach()


@dataclass(frozen=True)
class Alignment:
    b_slope: float
    b_bias: float
    p_slope: float
    p_bias: float
    weight: float

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in vars(self).values()) or
                min(self.b_slope,self.p_slope) <= 0 or not 0 <= self.weight <= 1):
            raise ValueError("Expected monotone finite logit maps and a convex weight")


@torch.no_grad()
def fuse(b, p, p_valid, interface, cal):
    if not (b.shape == p.shape == p_valid.shape == interface.shape):
        raise ValueError("Branch rows must match")
    if p_valid.dtype != torch.bool or interface.dtype != torch.bool or (p_valid & ~interface).any():
        raise ValueError("Invalid fusion support")
    if not torch.isfinite(b[interface]).all() or not torch.isfinite(p[p_valid]).all():
        raise ValueError("Nonfinite available score")
    ba = cal.b_slope*b + cal.b_bias
    pa = cal.p_slope*p.masked_fill(~p_valid, 0) + cal.p_bias
    f = torch.where(p_valid, (1-cal.weight)*ba+cal.weight*pa, ba)
    return ba.masked_fill(~interface,0), pa.masked_fill(~p_valid,0), f.masked_fill(~interface,0), interface & ~p_valid
