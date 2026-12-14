"""Training and frozen-model diagnostics. None of these choose a checkpoint."""
from itertools import combinations

import numpy as np
import torch

from .prafe_v196_loss import supervision
from .prafe_v196_metrics import labels


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _ratio(a, b):
    return torch.where(b > 0, a / b, torch.nan)


@torch.no_grad()
def branch_values(net, out):
    """NaNs mark undefined diagnostics only. The usable masks accompany every row."""
    g, x, z = out.context, out.raw_term, out.value_term
    local = x + z
    ng, nx, nz, nl = (_norm(t) for t in (g, x, z, local))
    entropy = -torch.special.xlogy(out.attention, out.attention).sum(-1)
    values = dict(global_norm=ng, raw_norm=nx, value_norm=nz, local_norm=nl,
                  local_to_global=_ratio(nl, ng), local_global_cos=_ratio((g * local).sum(-1), ng * nl),
                  local_cancellation=1 - _ratio(nl, nx + nz),
                  combined_cancellation=1 - _ratio(_norm(g + local), ng + nl),
                  entropy=entropy.masked_fill(~out.complete[..., None], torch.nan),
                  gain=out.gain, saturation=((out.gain-1).abs() >= .49).float().mean(-1),
                  source=out.source, complete=out.complete)
    if net.gate is not None and net.arm != "S":
        # Before tanh, report each W a_j / |J_k| and the two-source cancellation.
        terms = net.gate(out.mean)[:, None] * out.source[..., None]
        terms = terms / out.source.sum(-1, keepdim=True).clamp_min(1)[..., None]
        size = _norm(terms)
        values.update(reference_norm=size.masked_fill(~out.source, torch.nan),
                      reference_cos=_ratio((terms[:, :, 0] * terms[:, :, 1]).sum(-1),
                                           size[:, :, 0] * size[:, :, 1]),
                      reference_cancellation=1 - _ratio(_norm(terms.sum(-2)), size.sum(-1)))
    return values


def gradients(net, batch, anchors, factors=None):
    """Fixed fitting sample, gradients of each interface's contribution to the point loss."""
    if net.training:
        raise ValueError("Frozen diagnostic requires eval mode")
    out = net.read(batch, anchors)
    terms = supervision(out.logits, batch, out.available, net.arm, factors)
    layers = {"conv": net.local}
    if net.encoder is not None:
        layers["backbone"] = net.encoder.backbone
    vectors = {key: {} for key in layers}
    count = terms.mask.any(-1).sum().clamp_min(1)
    for j in range(out.logits.shape[-1]):
        if not terms.mask[:, j].any():
            continue
        value = terms.per_slot[:, j].sum() / count
        for name, layer in layers.items():
            params = [p for p in layer.parameters() if p.requires_grad]
            grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
            flat = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                              for g, p in zip(grads, params, strict=True)])
            if not torch.isfinite(flat).all():
                raise ValueError("Nonfinite diagnostic gradient")
            vectors[name][f"I{j+1}"] = flat
    results = {}
    for name, items in vectors.items():
        norms = {key: float(t.norm().item()) for key, t in items.items()}
        results[name] = dict(norm=norms, rms={key: norms[key]/v.numel()**.5 for key, v in items.items()},
            cosine={a+"_"+b: float(torch.dot(items[a], items[b]).item()) / (norms[a]*norms[b])
                    if norms[a]*norms[b] else None for a, b in combinations(items, 2)})
    return results, branch_values(net, out)


class EpochAudit:
    """Accumulate actual slot exposures, loss coefficients and absolute logit gradients."""
    def __init__(self):
        self.records = 0
        self.skipped = 0
        self.pieces = []

    @torch.no_grad()
    def observe(self, terms, logits, batch):
        keep = terms.mask.any(-1)
        grad = ((logits.sigmoid() - batch.y) * terms.factor).abs() / keep.sum().clamp_min(1)
        bits = torch.tensor([4, 2, 1], device=logits.device)
        state = (batch.y * batch.interface_mask * bits).sum(-1)
        k = batch.interface_mask.sum(-1)
        block = torch.stack((terms.mask, terms.factor, terms.bce, terms.per_slot, grad), dim=-1)
        self.pieces.append((k, state, block))
        self.records += len(logits)

    def finish(self):
        counts, codes, terms = [torch.cat(items).cpu().numpy() for items in zip(*self.pieces)]
        self.skipped = int((terms[:, :, 0].sum(1) == 0).sum())
        rows = {}
        for k in (2, 3):
            for s in labels(k):
                take = (counts == k) & (codes == int(s, 2) * 2**(3-k))
                values = terms[take].astype(np.float64).sum(0)
                rows[s] = [dict(n=int(n), mean_factor=float(f/n) if n else None,
                                sum_bce=float(raw), sum_point_terms=float(weighted),
                                sum_abs_logit_gradient=float(grad))
                           for n, f, raw, weighted, grad in values[:k]]
        return dict(records=self.records, unsupervised=self.skipped, states=rows)


def summarize_branches(meta, values):
    """Board, target, true state and available reference pattern. Never impute zero norms."""
    records = []
    for b in np.unique(meta["board"]):
        rows = meta["board"] == b
        k = int(meta["interface"][rows][0].sum())
        known = meta["reliable"][:, :k].all(1)
        truth = meta["y"][:, :k]
        for state in list(labels(k)) + ["unknown"]:
            use = rows & (~known if state == "unknown" else known & (truth == list(map(int, state))).all(1))
            if not use.any():
                continue
            for j in range(k):
                codes = values["source"][:, j].astype(int) @ np.array([1, 2, 4])
                for code in np.unique(codes[use]):
                    for full in (True, False):
                        keep = use & (codes == code) & (values["complete"][:, j] == full)
                        if not keep.any():
                            continue
                        item = dict(board=str(b), interface=j+1, state=state, reference_bits=int(code),
                                    complete=full, n=int(keep.sum()))
                        for key, array in values.items():
                            if key in ("source", "complete") or key.startswith("off_"):
                                continue
                            v = array[keep, j].reshape(int(keep.sum()), -1)
                            item[key] = [float(col[np.isfinite(col)].mean()) if np.isfinite(col).any() else None
                                         for col in v.T]
                            if key == "gain":
                                item["gain_q05_q50_q95"] = np.quantile(v, [.05,.5,.95]).tolist()
                        records.append(item)
    return records
