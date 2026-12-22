"""Training-only v1.9.7 controls. The model and validation reader stay unchanged."""
from collections import Counter
from copy import copy
from dataclasses import replace
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import prafe_v196_r6 as r6
from .models.prafe_v196 import modulate
from .prafe_backwall_view import LEFT
from .prafe_v196_r4_fit import BATCH, data, r1, require

SHIFT_PROBABILITY = .25
AUX_WEIGHT = .05
MARGIN = .1
CAPACITY = 256


def _sample_shifts(rng, lag, lengths, target_stop):
    """Uniform among feasible signs, preserving exactly the original RF length."""
    start = LEFT + lag
    size = np.minimum(lengths - start, target_stop - LEFT)
    minus, plus = start > 0, start + size < lengths
    selected = (rng.random(len(lag)) < SHIFT_PROBABILITY) & (minus | plus)
    choose_plus = plus & (~minus | (rng.random(len(lag)) < .5))
    return np.where(selected, np.where(choose_plus, 1, -1), 0)


def _shifted_reader(reader, epoch, shifts, shortened):
    shifted = copy(reader)
    rng = np.random.default_rng(np.random.SeedSequence([r6.r4.SEED, epoch, 0x19701]))

    def intervals(dataset, shard, rows):
        if not dataset.training:
            return reader.intervals(dataset, shard, rows)
        board, arrays = shard["entity"], shard["arrays"]
        stop = reader.manifest["boards"][board]["target_stop"]
        lag = reader.indices[board][rows]["lag"].astype(np.int64)
        offsets, lengths = arrays["offsets"][rows], arrays["lengths"][rows]
        starts, sizes = reader.intervals(dataset, shard, rows)
        require(np.array_equal(starts, offsets + LEFT + lag) and
                np.array_equal(sizes, np.minimum(lengths - LEFT - lag, stop - LEFT)),
                "Unexpected original A support")
        delta = _sample_shifts(rng, lag, lengths, stop)
        starts = starts + delta
        require(np.all((sizes > 0) & (starts >= offsets) & (starts + sizes <= offsets + lengths)),
                "Jitter outside source RF support")
        shifts.update(delta.tolist())
        # Count pre-existing short tails relative to the nominal window.
        shortened.append(int((sizes < stop - LEFT).sum()))
        return starts, sizes

    shifted.intervals = intervals
    return shifted


class _Triplets:
    """FIFO of past fitting batches, reset at each epoch. Only anchors receive gradients."""

    def __init__(self, device):
        self.bank = None
        self.counts = torch.zeros(2, dtype=torch.long, device=device)
        self.sums = torch.zeros(2, dtype=torch.float64, device=device)
        self.state_ids = torch.arange(12, device=device)  # K2: 0..3, K3: 4..11
        self.by_state = torch.zeros((2, 12, 2), dtype=torch.long, device=device)

    def loss(self, features, y, active, complete, regions):
        # K2 codes are left justified (10 -> 100). K must also match.
        k = active.sum(-1)
        bits = y.masked_fill(~active, 0).long()
        code = 4 * bits[:, 0] + 2 * bits[:, 1] + bits[:, 2]
        eligible = (code != 0) & (regions >= 0) & (complete | ~active).all(-1)
        values = features[:, 1:3]
        z = F.normalize(values, dim=-1)
        valid = active[:, 1:3] & (values.detach().norm(dim=-1) > 1e-12)
        valid[:, 1] &= code < 6  # No I3 auxiliary pressure for 110/111.
        loss = z.new_zeros(())
        if self.bank is not None and len(self.bank[0]):
            old_k, old_code, old_region, old_valid, old_z = self.bank
            common = (eligible[:, None] & (k[:, None] == old_k) &
                      (regions[:, None] != old_region))
            diff = code[:, None] ^ old_code
            state = torch.where(k == 2, code >> 1, code + 4)
            membership = state[:, None] == self.state_ids
            sums, counts = [], []
            for slot, bit in enumerate((2, 1)):
                allowed = common & valid[:, slot, None] & old_valid[:, slot]
                # Positives share the upstream prefix through this slot. Negatives
                # agree at every other slot. Pick the most recent eligible match.
                positive = allowed & ((diff & (8 - bit)) == 0)
                negative = allowed & (diff == bit)
                use = positive.any(1) & negative.any(1)

                def cosine(mask):
                    index = mask.size(1) - 1 - mask.flip(1).to(torch.int32).argmax(1)
                    return (z[:, slot] * old_z[index, slot]).sum(1)

                penalty = F.relu(MARGIN + cosine(negative) - cosine(positive))
                sums.append(penalty.masked_fill(~use, 0).sum())
                counts.append(use.sum())
                matched = membership & use[:, None]
                self.by_state[slot, :, 0] += matched.sum(0)
                self.by_state[slot, :, 1] += (matched & (penalty.detach() > 0)[:, None]).sum(0)
            sums, counts = torch.stack(sums), torch.stack(counts)
            self.sums += sums.detach()
            self.counts += counts
            loss = sums.sum() / counts.sum().clamp_min(1)
        # Append after matching. No same-batch feedback, future rows or held boards.
        keep = eligible.nonzero(as_tuple=True)[0][-CAPACITY:]
        fresh = tuple(v.detach().index_select(0, keep) for v in (k, code, regions, valid, z))
        if self.bank is None:
            self.bank = fresh
        else:
            self.bank = tuple(torch.cat((old, new))[-CAPACITY:]
                              for old, new in zip(self.bank, fresh, strict=True))
        return loss

    def report(self):
        counts, sums = self.counts.tolist(), self.sums.tolist()
        return {f"I{i+2}": dict(count=n, loss=total/n if n else None)
                for i, (n, total) in enumerate(zip(counts, sums, strict=True))}

    def breakdown(self):
        """Count matched anchors and strictly positive hinges, including zero-support states."""
        counts = self.by_state.tolist()
        detail = {}
        totals = [0, 0]
        for k, offset in ((2, 0), (3, 4)):
            block = detail[f"K{k}"] = {}
            for slot in range(k - 1):
                rows = block[f"I{slot+2}"] = {}
                for code in range(2**k):
                    state = format(code, f"0{k}b")
                    n, active = counts[slot][offset + code]
                    rows[state] = dict(count=n, hinge_positive=active, target=int(state[slot+1]))
                    totals[slot] += n
        require(totals == self.counts.tolist(), "Auxiliary state counts differ from totals")
        return detail


def _aux_epoch(net, opt, dataset, reader, refs, epoch, device, ema, regions):
    start = time.monotonic()
    require(isinstance(regions, np.ndarray) and regions.dtype == np.int64 and
            regions.shape == (len(refs),) and (regions >= -1).all(), "Invalid aligned regions")
    require(len(np.unique(refs, axis=0)) == len(refs), "Repeated fitting reference")
    meta = data.metadata(dataset, refs, np.ones(len(refs)))
    require(np.array_equal(meta["interface"], meta["reliable"]), "Partial training labels")
    expected = torch.as_tensor(meta["y"], device=device)
    active = torch.as_tensor(meta["interface"], device=device)
    region_ids = torch.as_tensor(regions, device=device)
    net.train()
    lr = r6.r4.epoch_lr(epoch)
    for group in opt.param_groups:
        group["lr"] = lr
    memory, audit, steps = _Triplets(device), r1.EpochAudit(), []
    for ids in r1.chunks(len(refs), BATCH):
        batch, anchors = r1.batch_at(dataset, refs, ids, reader, device)
        sl = slice(int(ids[0]), int(ids[-1]) + 1)
        ok = (batch.interface_mask == active[sl]) & ((batch.y == expected[sl]) | ~active[sl])
        require(bool(ok.all()), "Training metadata out of order")
        out = net.read(replace(batch, y=None, label_mask=None), anchors)
        terms, bce = r6.r4.loss_terms(out.logits, batch, out.available)
        audit.observe(terms, out.logits, batch)
        aux = memory.loss(modulate(out.pooled, out.gain), batch.y, batch.interface_mask,
                          out.complete, region_ids[sl])
        loss = bce + AUX_WEIGHT * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        values = torch.stack((loss.detach(), norm.detach(), bce.detach())).cpu().tolist()
        require(all(map(math.isfinite, values)), "Nonfinite training step")
        opt.step()
        r6._update_ema(ema, net)
        steps.append(values)
    require(audit.records == len(refs) and len(steps) == math.ceil(len(refs)/BATCH),
            "Training coverage")
    values = np.array(steps)
    packed = tuple(torch.cat(pieces).cpu() for pieces in zip(*audit.pieces))
    boards = {}
    for board in np.unique(meta["board"]):
        take = meta["board"] == board
        subset = r1.EpochAudit()
        subset.records = int(take.sum())
        subset.pieces = [tuple(piece[take] for piece in packed)]
        boards[str(board)] = subset.finish()
    return dict(epoch=epoch, lr=lr, steps=len(steps), loss=float(values[:, 0].mean()),
                bce=float(values[:, 2].mean()), aux=memory.report(), aux_by_state=memory.breakdown(),
                norm_quantiles=np.quantile(values[:, 1], [.5, .95, .99, 1]).tolist(),
                audit=audit.finish(), by_board=boards, hard_support={}, jitter={},
                shortened=0, scale_range=None, seconds=time.monotonic()-start)


def fit_epoch(net, opt, dataset, reader, refs, epoch, variant, device, ema, *, regions=None):
    """Train on exactly the supplied fitting rows. Regions are used only by aux."""
    require(variant in ("base", "shift", "aux"), "Unknown v1.9.7 variant")
    require(reader.variant == "A" and dataset.training and len(refs) > 0, "Expected A-view fitting data")
    require(ema is not None and ema is not net and not ema.training and
            not any(p.requires_grad for p in ema.parameters()) and
            ema.state_dict().keys() == net.state_dict().keys() and
            ema.local_values == net.local_values, "Incompatible EMA model")
    if variant == "aux":
        return _aux_epoch(net, opt, dataset, reader, refs, epoch, device, ema, regions)
    require(regions is None, "Regions only apply to auxiliary fitting")
    shifts, shortened = Counter(), []
    if variant == "shift":
        reader = _shifted_reader(reader, epoch, shifts, shortened)
    row = r6.fit_epoch(net, opt, dataset, reader, refs, epoch, (), device, ema)
    if variant == "shift":
        require(sum(shifts.values()) == len(refs), "Incomplete shift audit")
        row.update(jitter=dict(shifts), shortened=sum(shortened))
    return row
