"""Opt-in timing of disposable FP32 C and C-NR updates.

The frozen fit and admission paths never call this module. The fused trial
uses a different floating point reduction order and is not a resume mode.
"""
import argparse
from dataclasses import replace
import json
import time

import torch
from torch.nn import functional as F

from . import prafe_v196_run as run
from .models.prafe_v196 import ConditionalReader, NO_RAW
from .models.prafe_v196_r1 import MaskedInceptionTime, _normalize
from .prafe_v196_loss import Terms

MODES = ("original", "where", "fused")


class _WhereTrunk(MaskedInceptionTime):
    @staticmethod
    def _fill(x, valid, value=0.0):
        return torch.where(valid, x, value)

    @classmethod
    def _norm(cls, x, norm, valid, lengths):
        return _normalize(x, norm, valid, lengths, fill=cls._fill)


class _FusedTrunk(_WhereTrunk):
    @staticmethod
    def _norm(x, norm, valid, lengths):
        from .models.prafe_v196_groupnorm import fused_norm
        return fused_norm(x, norm, valid)


class _TimingReader(ConditionalReader):
    @staticmethod
    def _anchors(batch, samples):
        # Avoid gathering a variable-length tensor on the host for each check.
        mask = batch.interface_mask
        if samples.shape != mask.shape:
            raise ValueError("Mismatched anchor slots")
        k = mask.sum(-1)
        nominal = batch.interface_meta[..., 1] * batch.length_mask.sum(-1)[:, None]
        anchors = samples.double().masked_fill(~mask, 0)
        ok = (k >= 2).all() & (k <= 3).all() & torch.isfinite(anchors).all()
        close = (anchors - nominal.double()).abs() <= 1e-3
        if not (ok & (~mask | close).all()):
            raise ValueError("Invalid interface count or anchor")
        return anchors


def _complete_terms(scores, batch, available):
    """C and C-NR only. Each row has two or three fully supervised slots."""
    mask = batch.interface_mask
    if (batch.y is None or batch.label_mask is None or batch.y.shape != mask.shape
            or batch.label_mask.shape != mask.shape or batch.label_mask.dtype != torch.bool
            or scores.shape != mask.shape or available.shape != mask.shape
            or available.dtype != torch.bool):
        raise ValueError("Expected aligned labels, masks and logits")
    y = batch.y.masked_fill(~mask, 0)
    ok = ((available == mask).all() & (mask == batch.label_mask).all()
          & mask.any(-1).all() & ((y == 0) | (y == 1)).all())
    raw = F.binary_cross_entropy_with_logits(
        scores.masked_fill(~mask, 0), y.to(scores.dtype), reduction="none")
    bce = raw.masked_fill(~mask, 0)
    factor = mask.to(scores.dtype) / mask.sum(-1, keepdim=True).clamp_min(1)
    terms = Terms(mask, factor, bce, factor * bce)
    loss = terms.per_slot.sum(-1).mean()
    if not (ok & torch.isfinite(loss)):
        raise ValueError("Invalid supervision or nonfinite loss")
    return terms, loss


def build(arm, device, mode):
    """Create a fresh trial. Returns model, optimizer, audit and one-step callable."""
    device = torch.device(device)
    if arm not in ("C", NO_RAW) or mode not in MODES:
        raise ValueError("Unknown profiling arm or mode")
    if mode == "fused" and device.type != "cuda":
        raise ValueError("The fused trial requires CUDA")
    cfg = run.SETTINGS
    audit = run.EpochAudit()
    if mode == "original":
        net, opt, _ = run.factory(arm, cfg, {}, device, execution="masked-r1")

        def step(batch, anchors):
            if batch.label_mask is None or not torch.equal(batch.label_mask, batch.interface_mask):
                raise ValueError("Partial supervision")
            # Keep truth out of the reader for both implementations.
            scores, keep = run.decision(net, replace(batch, y=None, label_mask=None), anchors)
            terms = run.supervision(scores, batch, keep, arm, None)
            audit.observe(terms, scores, batch)
            return run.update(terms.loss(), opt)
    else:
        run.setup(cfg["seed"])
        net = _TimingReader(run.model_settings(), arm)
        trunk = _WhereTrunk if mode == "where" else _FusedTrunk
        net.encoder.backbone = trunk(net.encoder.backbone)
        net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

        def step(batch, anchors):
            scores, keep = run.decision(net, replace(batch, y=None, label_mask=None), anchors)
            terms, loss = _complete_terms(scores, batch, keep)
            audit.observe(terms, scores, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True)
            opt.step()
            return tuple(torch.stack((loss.detach(), norm.detach())).cpu().tolist())

    return net, opt, audit, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--arm", choices=("C", NO_RAW), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    from .prafe_v195_r1_run import move
    device = torch.device(args.device)
    run.setup(run.SETTINGS["seed"])
    batch, anchors = run.smoke_batch()
    batch, anchors = move(batch, device), anchors.to(device)
    _, _, audit, step = build(args.arm, device, args.mode)
    for _ in range(3):
        step(batch, anchors)
    start = time.perf_counter()
    for _ in range(args.steps):
        loss, norm = step(batch, anchors)
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(scope="synthetic_smoke", seed=run.SETTINGS["seed"],
                          arm=args.arm, mode=args.mode, device=str(device),
                          batch=len(anchors), steps=args.steps, warmup=3,
                          seconds=elapsed, loss=loss, grad_norm=norm, records=audit.records)))


if __name__ == "__main__":
    main()
