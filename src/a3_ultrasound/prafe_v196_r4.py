"""R4 interventions. Validation always uses the unmodified registered reader."""
from dataclasses import dataclass, replace
import math

import numpy as np
import torch

from . import prafe_v196_benchmark as fast
from . import prafe_v196_run as r1
from .models.prafe_v196_r4 import AdaptiveLocal
from .prafe_v196_loss import Terms

PAIRS = ("10/11", "100/110", "101/111")
BATCH = 16
SEED = 23


def require(ok, message):
    if not ok:
        raise ValueError(message)


def network(arm, factors, mode, device):
    require(arm in tuple("ABCDEFGS") and mode in fast.MODES, "Unknown R4 configuration")
    if arm == "F":
        require(len(factors) >= 2 and set(factors) <= set("BCDE")
                and len(set(factors)) == len(factors), "Invalid combination")
    else:
        require(factors == arm, "Use exactly the declared intervention")
    net, opt, _, _ = fast.build("C-NR", device, mode)
    if arm == "G":
        net.adaptive = AdaptiveLocal(net.local.kernel_size[0]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)
    if "B" in factors:
        for group in opt.param_groups:
            group["weight_decay"] = .01
    return net, opt


def epoch_lr(epoch):
    require(1 <= epoch <= 30, "Invalid epoch")
    return .0001 + .5 * (.001 - .0001) * (1 + math.cos(math.pi * (epoch - 1) / 29))


def scales(dataset, refs, epoch):
    def draw(s, i):
        shard = dataset.shards[s]
        key = [SEED, epoch, shard["ordinal"], int(shard["arrays"]["source_row"][i]), 0x194]
        return np.random.default_rng(np.random.SeedSequence(key)).uniform(.9, 1.1)
    return np.fromiter((draw(s, i) for s, i in refs), dtype=np.float32, count=len(refs))


def amplify(batch, scale):
    a = torch.as_tensor(scale, device=batch.x_raw.device, dtype=batch.x_raw.dtype)
    require(a.shape == (len(batch.x_raw),), "One scalar per trace")
    return replace(batch, x_raw=batch.x_raw * a.reshape(-1, *([1] * (batch.x_raw.ndim-1))))


def hard_weights(meta):
    """I2 coefficients BEFORE the batch mean, including partial final batches."""
    y, real, boards = (meta[k] for k in ("y", "interface", "board"))
    require(np.array_equal(real, meta["reliable"]) and np.isin(y[real], [0, 1]).all(),
            "Expected complete fitting labels")
    n = len(y)
    steps = math.ceil(n / BATCH)
    m = np.full(n, BATCH)
    m[-(n % BATCH or BATCH):] = n % BATCH or BATCH
    weights = np.zeros(n)
    support = {}
    for pair in PAIRS:
        k = len(pair.split("/")[0])
        states = [(real.sum(1) == k) & (y[:, :k] == list(map(int, s))).all(1)
                  for s in pair.split("/")]
        eligible = sorted(set(boards[states[0]]) & set(boards[states[1]]))
        require(eligible, f"Missing paired fitting support for {pair}")
        support[pair] = {}
        for b in eligible:
            take = [state & (boards == b) for state in states]
            support[pair][str(b)] = [int(ix.sum()) for ix in take]
            for ix in take:
                weights[ix] = steps * m[ix] / (6 * len(eligible) * ix.sum())
        use = states[0] | states[1]
        require(np.isclose((weights[use]/m[use]).sum()/steps, 1/3), "Invalid pair mass")
    return weights.astype(np.float32), support


def loss_terms(scores, batch, available, extra=None):
    terms, loss = fast._complete_terms(scores, batch, available)
    if extra is None:
        return terms, loss
    w = terms.factor * .8
    w[:, 1] += .2 * torch.as_tensor(extra, device=w.device, dtype=w.dtype)
    mixed = Terms(terms.mask, w, terms.bce, terms.bce * w)
    return mixed, mixed.per_slot.sum(-1).mean()


def update(net, opt, batch, anchors, extra, audit):
    scores, available = r1.decision(net, replace(batch, y=None, label_mask=None), anchors)
    terms, loss = loss_terms(scores, batch, available, extra)
    audit.observe(terms, scores, batch)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
    values = torch.stack((loss.detach(), norm.detach())).cpu().tolist()
    require(all(map(math.isfinite, values)), "Invalid training step")
    opt.step()
    return values


@dataclass
class Selector:
    best: float | None = None
    selected: int | None = None
    stale: int = 0
    stopped: bool = False

    def observe(self, epoch, ba, fpr2, fpr3):
        require(not self.stopped and 1 <= epoch <= 30 and
                all(0 <= x <= 1 for x in (ba, fpr2, fpr3)), "Invalid selection")
        if max(fpr2, fpr3) <= .02 and (self.best is None or ba > self.best + .002):
            self.best, self.selected, self.stale = ba, epoch, 0
        elif epoch >= 8:
            self.stale += 1
        self.stopped = self.stale == 5 or epoch == 30
