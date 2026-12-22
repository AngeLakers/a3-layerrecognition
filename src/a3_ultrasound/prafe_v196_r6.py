"""R6 model, fitting epoch and aligned I2 gain export."""
from collections import Counter
from copy import copy, deepcopy
from dataclasses import replace
import math
import time

import numpy as np
import torch
from torch import nn

from . import prafe_v196_r4 as r4
from .prafe_backwall_view import LEFT, source_spans
from .prafe_v196_r4_fit import data, r1, BATCH, require


def network(arm, dropout, device, *, mode="fused"):
    """Build from the R4 initialization. The where mode is for local checks."""
    require(arm in ("A", "G-Key", "G-P"), "Unknown R6 arm")
    require(type(dropout) in (int, float) and dropout in (0, .1), "Dropout must be 0 or 0.1")
    base_arm = "A" if arm == "A" else "G"
    net, opt = r4.network(base_arm, base_arm, mode, device)
    net.local_values = arm
    if dropout:
        # Leave both Linear layers at their R4 state_dict locations.
        net.head.network[1] = nn.Sequential(net.head.network[1], nn.Dropout(dropout)).to(device)
    return net, opt


def make_ema(net):
    return deepcopy(net).requires_grad_(False).eval()


@torch.no_grad()
def _update_ema(ema, net):
    for target, source in zip(ema.parameters(), net.parameters(), strict=True):
        if torch.is_floating_point(target):
            target.lerp_(source, .001)
        else:
            target.copy_(source)
    for target, source in zip(ema.buffers(), net.buffers(), strict=True):
        target.copy_(source)


def _sample_shifts(rng, lag, lengths, target_stop):
    choices = np.array([-3, -2, -1, 1, 2, 3])
    origin = LEFT + lag
    size = np.minimum(lengths - origin, target_stop - LEFT)
    start = origin[:, None] + choices
    # Keep the fixed windows supported wherever the A view did.
    feasible = (start >= 0) & (start + size[:, None] <= lengths[:, None])
    counts = feasible.sum(1)
    selected = (rng.random(len(lag)) < .5) & (counts > 0)
    rank = (rng.random(len(lag)) * counts).astype(int)
    pick = feasible & (feasible.cumsum(1) == rank[:, None] + 1)
    return np.where(selected, (pick * choices).sum(1), 0)


def _shifted_reader(reader, epoch, shifts, shortened):
    shifted = copy(reader)
    # Independent of initialization, dropout and the historical R4 jitter stream.
    rng = np.random.default_rng(np.random.SeedSequence([r4.SEED, epoch, 0x19606]))

    def intervals(dataset, shard, rows):
        if not dataset.training:
            return reader.intervals(dataset, shard, rows)
        board = shard["entity"]
        target_stop = reader.manifest["boards"][board]["target_stop"]
        lag = reader.indices[board][rows]["lag"].astype(np.int64)
        arrays = shard["arrays"]
        lengths = arrays["lengths"][rows]
        delta = _sample_shifts(rng, lag, lengths, target_stop)
        shifts.update(delta.tolist())
        starts, sizes = source_spans(arrays["offsets"][rows], lengths, lag + delta, target_stop)
        shortened.append(int((sizes < target_stop - LEFT).sum()))
        return starts, sizes

    shifted.intervals = intervals
    return shifted


def fit_epoch(net, opt, dataset, reader, refs, epoch, factors, device, ema):
    """Fit one epoch with R4 coverage, learning rate, objective and audit fields."""
    require(reader.variant == "A" and dataset.training, "Expected A-view fitting data")
    require(isinstance(factors, tuple) and factors in ((), ("shift",)), "Unknown R6 fitting factors")
    require(len(refs) > 0, "Empty fitting epoch")
    if ema is not None:
        require(ema is not net and not ema.training and not any(p.requires_grad for p in ema.parameters())
                and ema.state_dict().keys() == net.state_dict().keys()
                and ema.local_values == net.local_values, "Incompatible EMA model")
    start = time.monotonic()
    net.train()
    lr = r4.epoch_lr(epoch)
    for group in opt.param_groups:
        group["lr"] = lr
    shifts, shortened = Counter(), []
    train_reader = _shifted_reader(reader, epoch, shifts, shortened) if "shift" in factors else reader
    meta = data.metadata(dataset, refs, np.ones(len(refs)))
    require(np.array_equal(meta["interface"], meta["reliable"]), "Partial training labels")
    expected = torch.as_tensor(meta["y"], device=device)
    interfaces = torch.as_tensor(meta["interface"], device=device)
    audit, steps = r1.EpochAudit(), []
    for ids in r1.chunks(len(refs), BATCH):
        batch, anchor = r1.batch_at(dataset, refs, ids, train_reader, device)
        sl = slice(int(ids[0]), int(ids[-1]) + 1)
        ok = (batch.interface_mask == interfaces[sl]) & ((batch.y == expected[sl]) | ~interfaces[sl])
        require(bool(ok.all()), "Training metadata out of order")
        steps.append(r4.update(net, opt, batch, anchor, None, audit))
        if ema is not None:
            _update_ema(ema, net)
    require(audit.records == len(refs) and len(steps) == math.ceil(len(refs) / BATCH), "Training coverage")
    if "shift" in factors:
        require(sum(shifts.values()) == len(refs), "Incomplete shift audit")
    values = np.array(steps)
    records = audit.finish()
    packed = tuple(torch.cat(pieces).cpu() for pieces in zip(*audit.pieces))
    boards = {}
    for board in np.unique(meta["board"]):
        take = meta["board"] == board
        subset = r1.EpochAudit()
        subset.records = int(take.sum())
        subset.pieces = [tuple(piece[take] for piece in packed)]
        boards[str(board)] = subset.finish()
    return dict(epoch=epoch, lr=lr, steps=len(steps), loss=float(values[:, 0].mean()),
                norm_quantiles=np.quantile(values[:, 1], [.5, .95, .99, 1]).tolist(),
                audit=records, by_board=boards, hard_support={}, jitter=dict(shifts),
                shortened=sum(shortened), scale_range=None, seconds=time.monotonic() - start)


@torch.no_grad()
def predict_with_gain(net, dataset, reader, meta, device):
    """Use R4 evaluation row checks and return scores and I2 gains from one forward."""
    require(reader.variant == "A", "Perturbed evaluation view")
    net.eval()
    parts, gains = [], []
    for ids in r1.chunks(len(meta["refs"]), BATCH):
        batch, anchors = r1.batch_at(dataset, meta["refs"], ids, reader, device)
        reliable = meta["reliable"][ids]
        require(np.array_equal(batch.interface_mask.cpu().numpy(), meta["interface"][ids])
                and np.array_equal(batch.label_mask.cpu().numpy(), reliable)
                and np.array_equal(batch.y.cpu().numpy()[reliable], meta["y"][ids][reliable]),
                "Evaluation labels or masks changed")
        out = net.read(replace(batch, y=None, label_mask=None), anchors)
        require(torch.equal(out.available, batch.interface_mask), "Dropped real slot")
        parts.append(out.logits.cpu().numpy())
        gains.append(out.gain[:, 1, :].cpu().numpy())
    return np.concatenate(parts), np.concatenate(gains)
