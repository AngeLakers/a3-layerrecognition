"""Fit and score the ten-plate observation relation development screen."""

import argparse
from dataclasses import fields, replace
from datetime import datetime
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from .models.prafe import rf_window, validate_anchors
from .models.prafe_v194 import Learning, branch_loss
from .models.prafe_v195 import SEGMENTS, _kernel_support, observation_loss
from .models.prafe_v195_r1 import ARMS, CORE_ARMS, OFFSETS, Evidence, RelationHead, prepare_evidence
from .prafe_run import execution_identity, fingerprint, read_json, setup, write_json
from .prafe_v194_run import prepare
from .prafe_v195_r1_data import BASE_EPOCHS, FOLDS, HEAD_EPOCHS, SEED, freeze, metadata, open_lock
from .prafe_v195_r1_metrics import lock_point_threshold, paired_bce, report_arm

BATCH = 16
LR = .001
VERSION = "a3-v195-r1-development"
CACHED = Evidence._fields[:-2]
META = ("board", "row", "interface", "reliable", "y", "weight")


def chunks(n, size=BATCH):
    for lo in range(0, n, size):
        yield np.arange(lo, min(lo + size, n))


def move(batch, device):
    return replace(batch, **{f.name: x.to(device) for f in fields(batch)
                             if isinstance(x := getattr(batch, f.name), torch.Tensor)})


def batch_at(dataset, refs, ids, reader, device):
    dataset.refs = refs
    batch, anchors = prepare(dataset, ids, reader)
    small = replace(batch, interface_meta=batch.interface_meta[:, :3],
                    interface_mask=batch.interface_mask[:, :3],
                    label_mask=batch.label_mask[:, :3], y=batch.y[:, :3])
    return move(small, device), anchors[:, :3].to(device)


def model_settings():
    path = Path(__file__).resolve().parents[2] / "configs/experiment/prafe_v194_engineering.json"
    return read_json(path)["model"]


def model_for(device):
    setup(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return Learning(model_settings()).to(device)


def freeze_base(base):
    return base.requires_grad_(False).eval()


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ref_file(folder, role, epoch=None):
    return folder / (f"fit_{epoch:02d}.npy" if role == "fit" else f"{role}.npz")


def points(folder, role, epoch=None):
    path = ref_file(folder, role, epoch)
    return np.load(path, allow_pickle=False) if role == "fit" else arrays(path)["refs"]


def runtime_identity(device):
    # Match the persisted form of CUDA capability tuples during resume and preflight checks.
    result = execution_identity("cuda" if device.type == "cuda" else "cpu")
    return json.loads(json.dumps(result))


def identity_of(lockroot, lock, device):
    rt = runtime_identity(device)
    return dict(version=VERSION, fold=lock["fold"], seed=SEED, roles=lock["roles"],
                lock_sha256=fingerprint(lockroot / lock["fold"] / "INPUT_LOCK.json"),
                rf_view=lock["rf_view"], model=model_settings(), batch=BATCH, lr=LR,
                base_epochs=BASE_EPOCHS, head_epochs=HEAD_EPOCHS, runtime=rt)


def check_deadline(deadline):
    if deadline is not None and datetime.now(deadline.tzinfo) >= deadline:
        raise TimeoutError("Requested training deadline reached; partial results remain identifiable")


def update(loss, optimizer):
    if loss is None:
        return None
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for group in optimizer.param_groups for p in group["params"]],
        max_norm=float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach().cpu()), float(norm.detach().cpu())


def fit_base(dataset, reader, folder, out, identity, device, deadline):
    checkpoint = out / "BASE.pt"
    marker = out / "BASE.json"
    if marker.exists():
        saved = read_json(marker)
        if saved["identity"] != identity or saved["checkpoint"] != fingerprint(checkpoint):
            raise ValueError("Existing B32 checkpoint or role lineage differs")
        base = model_for(device)
        base.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        return freeze_base(base)
    base = model_for(device)
    optimizer = torch.optim.AdamW(base.parameters(), lr=LR, weight_decay=0)
    with (out / "BASE_LOG.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, BASE_EPOCHS + 1):
            refs = points(folder, "fit", epoch)
            start = time.monotonic()
            losses = []
            base.train()
            for ids in chunks(len(refs)):
                # Checkpoints remain fixed at epoch 30.
                check_deadline(deadline)
                batch, _ = batch_at(dataset, refs, ids, reader, device)
                losses.append(update(branch_loss(base(batch), batch, batch.interface_mask), optimizer)[0])
            log.write(json.dumps(dict(epoch=epoch, loss=float(np.mean(losses)),
                records=len(refs), seconds=time.monotonic()-start)) + "\n")
            log.flush()
    torch.save(base.state_dict(), checkpoint)
    write_json(marker, dict(identity=identity, checkpoint=fingerprint(checkpoint)))
    return freeze_base(base)


@torch.no_grad()
def encode_panel(dataset, refs, reader, base, device, dest, deadline):
    pieces = {name: [] for name in CACHED}
    ages = sha256()
    for ids in chunks(len(refs)):
        check_deadline(deadline)
        b, a = batch_at(dataset, refs, ids, reader, device)
        ages.update(a.cpu().numpy().astype("<f8").tobytes())
        e = prepare_evidence(base, b, a)
        for name in CACHED:
            pieces[name].append(getattr(e, name).cpu().numpy())
    np.savez(dest, **{name: np.concatenate(parts) for name, parts in pieces.items()})
    return dict(sha256=fingerprint(dest), nominal_anchor_sha256=ages.hexdigest(), points=len(refs))


def make_cache(ds, reader, folder, out, identity, base, device, deadline):
    cache = out / "cache"
    expected = dict(identity=identity, checkpoint_sha256=fingerprint(out/"BASE.pt"))
    receipt = cache / "CACHE.json"
    if receipt.exists():
        verified = read_json(receipt)
        if (verified["identity"] != expected
                or any(fingerprint(cache / name) != info["sha256"] for name, info in verified["files"].items())):
            raise ValueError("Frozen B32 cache identity or content differs")
        return cache
    cache.mkdir(exist_ok=False)
    files = {}
    specs = [(f"fit_{i:02d}.npz", "fit", i) for i in range(1, HEAD_EPOCHS+1)]
    specs.extend((role + ".npz", role, None) for role in ("cal", "val"))
    for name, role, epoch in specs:
        refs = points(folder, role, epoch)
        files[name] = encode_panel(ds[role], refs, reader, base, device, cache/name, deadline)
    write_json(receipt, dict(identity=expected, files=files))
    return cache


def evidence_at(payload, ids, device):
    return Evidence(*(torch.from_numpy(payload[name][ids]).to(device) for name in CACHED))


def labels_at(meta, ids, device):
    return SimpleNamespace(interface_mask=torch.from_numpy(meta["interface"][ids]).to(device),
                           label_mask=torch.from_numpy(meta["reliable"][ids]).to(device),
                           y=torch.from_numpy(meta["y"][ids].astype(np.int64)).to(device))


def fit_head(arm, ds, reader, folder, out, base, cache, device, deadline):
    setup(SEED)
    head = RelationHead(arm).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0)
    head.train()
    with (out / "FIT.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, HEAD_EPOCHS + 1):
            start = time.monotonic()
            file = f"fit_{epoch:02d}.npz"
            refs = points(folder, "fit", epoch)
            meta = metadata(ds, refs, np.ones(len(refs)))
            payload = arrays(cache/file)
            losses, norms, viable, suppressed = [], [], 0, 0
            for ids in chunks(len(refs)):
                check_deadline(deadline)
                if arm == "E3":
                    b, a = batch_at(ds, refs, ids, reader, device)
                    online = prepare_evidence(base, b, a, include_e3=True)
                    cached = evidence_at(payload, ids, device)
                    torch.testing.assert_close(online.base, cached.base, rtol=1e-5, atol=1e-6)
                    e = online._replace(base=cached.base)
                else:
                    e = evidence_at(payload, ids, device)
                result = head(e)
                labels = labels_at(meta, ids, device)
                if not torch.equal(labels.interface_mask, e.interface):
                    raise ValueError("Cached feature masks differ from frozen labels")
                viable += int((result.residual_available & labels.label_mask).sum())
                suppressed += int((~result.residual_available & labels.label_mask).sum())
                step = update(observation_loss(result, labels), optimizer)
                if step is not None:
                    loss, norm = step
                    losses.append(loss)
                    norms.append(norm)
            if not losses:
                raise ValueError(f"{arm} has no supported training update")
            log.write(json.dumps(dict(epoch=epoch, updates=len(losses), viable_slots=viable,
                fallback_slots=suppressed, loss=float(np.mean(losses)),
                gradient_norm=float(np.mean(norms)), seconds=time.monotonic()-start)) + "\n")
            log.flush()
    torch.save(head.state_dict(), out / "HEAD.pt")
    return head.eval()


@torch.no_grad()
def predict_arm(head, arm, ds, reader, folder, out, base, cache, device):
    stored = {}
    for role in ("cal", "val"):
        meta = arrays(folder / f"{role}.npz")
        refs = meta.pop("refs")
        payload = arrays(cache / f"{role}.npz")
        pred = {k: [] for k in ("base", "residual", "logit", "residual_ok", "target_ok",
                               "source", "sampled", "earlier", "reference_three_segments", "eligible", "lag_seconds")}
        for ids in chunks(len(refs)):
            if arm == "E3":
                b, a = batch_at(ds[role], refs, ids, reader, device)
                online = prepare_evidence(base, b, a, include_e3=True)
                cached = evidence_at(payload, ids, device)
                torch.testing.assert_close(online.base, cached.base, rtol=1e-5, atol=1e-6)
                e = online._replace(base=cached.base)
            else:
                e = evidence_at(payload, ids, device)
            result = head(e) if head is not None else None
            zero = torch.zeros_like(e.base)
            z = result.logit if result is not None else e.base
            if not torch.isfinite(z[e.interface]).all():
                raise ValueError("Nonfinite scored interface")
            residual_ok = result.residual_available if result is not None else e.interface
            rows = torch.arange(len(ids), device=device)[:, None, None]
            reference_three_segments = (e.source >= 0) & e.target_ok[rows, e.source.clamp_min(0)]
            data = (e.base, result.residual_logit if result is not None else zero, z, residual_ok,
                    e.target_ok, e.source, e.sampled, e.earlier, reference_three_segments,
                    e.eligible, e.lag.double() / 200_000_000)
            for key, value in zip(pred, data, strict=True):
                pred[key].append(value.cpu().numpy())
        stored[role] = dict(meta, **{k: np.concatenate(parts) for k, parts in pred.items()})
    source = stored["cal"]
    cut = lock_point_threshold(source, source["logit"])
    report = report_arm(stored["val"], stored["val"]["logit"], cut["threshold"], stored["val"]["residual_ok"])
    for role, row in stored.items():
        np.savez_compressed(out / f"{role}.npz", **row)
    write_json(out / "METRICS.json", dict(arm=arm, source=cut, validation=report))
    return {"cal": fingerprint(out/"cal.npz"), "val": fingerprint(out/"val.npz")}


def train_fold(pointer, lockroot, fold, output, device, tier, preflight_path, deadline):
    ds, reader, lock = open_lock(pointer, lockroot, fold)
    identity = identity_of(lockroot, lock, device)
    pf = read_json(preflight_path)
    if (pf["scope"] != "real_A_no_fitted_weights" or pf["runtime"] != runtime_identity(device)
            or pf["source_pointer_sha256"] != fingerprint(pointer)
            or pf["data_support_sha256"] != fingerprint(lockroot/"M2_DATA_SUPPORT.json")
            or not pf["cache_equals_online"] or not pf["gradient_ok"]
            or pf["device"] != str(device) or device.type != "cuda"):
        raise ValueError("This CUDA worker requires a matching real-RF GPU preflight")
    if not lock["cal_has_normal_support"]:
        raise ValueError("Missing source threshold support")
    output.mkdir(parents=True, exist_ok=True)
    folder = lockroot / fold
    base = fit_base(ds["fit"], reader, folder, output, identity, device, deadline)
    cache = make_cache(ds, reader, folder, output, identity, base, device, deadline)
    names = ("B32", *CORE_ARMS, *({"core": (), "plus": ("E2",), "full": ("E2", "E1", "E3")}[tier]))
    for arm in names:
        out = output / arm
        receipt = out / "DONE.json"
        if receipt.exists():
            previous = read_json(receipt)
            if (previous["identity"] != identity or previous["arm"] != arm
                    or previous["base_sha256"] != fingerprint(output/"BASE.pt")
                    or (arm != "B32" and previous["head_sha256"] != fingerprint(out/"HEAD.pt"))
                    or previous["metrics_sha256"] != fingerprint(out/"METRICS.json")
                    or any(fingerprint(out/(name+".npz")) != sha
                           for name, sha in previous["predictions"].items())):
                raise ValueError("Existing arm experiment differs")
            continue
        check_deadline(deadline)
        out.mkdir()
        h = None if arm == "B32" else fit_head(arm, ds["fit"], reader, folder, out, base, cache, device, deadline)
        predictions = predict_arm(h, arm, ds, reader, folder, out, base, cache, device)
        write_json(receipt, dict(identity=identity, arm=arm, base_sha256=fingerprint(output/"BASE.pt"),
            head_sha256=None if h is None else fingerprint(out/"HEAD.pt"), predictions=predictions,
            metrics_sha256=fingerprint(out/"METRICS.json")))
    name = "COMPLETE_" + tier + ".json"
    if not (output/name).exists():
        write_json(output/name, dict(fold=fold, status="completed", arms=names, scope="development_only"))


def preflight(pointer, lockroot, output, device):
    info = read_json(lockroot / "M2_DATA_SUPPORT.json")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    base = freeze_base(model_for(device))
    before = {k: v.detach().clone() for k, v in base.state_dict().items()}
    seen, refs = 0, {}
    for fold in FOLDS:
        ds, reader, lock = open_lock(pointer, lockroot, fold)
        fold_ref = {}
        for role in ("fit", "cal", "val"):
            rr = points(lockroot/fold, role, 1 if role == "fit" else None)
            d = ds[role]
            picked = np.concatenate([np.flatnonzero(rr[:, 0] == j)[:3] for j in range(len(d.shards))])
            b, a = batch_at(d, rr, picked, reader, device)
            with torch.no_grad():
                evidence = prepare_evidence(base, b, a)
            packed = BytesIO()
            np.savez(packed, **{key: getattr(evidence, key).cpu().numpy() for key in CACHED})
            packed.seek(0)
            with np.load(packed, allow_pickle=False) as data:
                e = evidence_at(data, np.arange(len(picked)), device)
            for key in CACHED:
                torch.testing.assert_close(getattr(e, key), getattr(evidence, key), rtol=0, atol=0)
            h = RelationHead("JOINT").to(device)
            # Compare also a nonzero head, so identity cannot be vacuous at initialization.
            with torch.no_grad():
                h.score[-1].weight.fill_(.01)
                torch.testing.assert_close(h(e).logit, h(evidence).logit, rtol=0, atol=0)
                for offset in OFFSETS:
                    shifted = shifted_local(evidence, b, a, offset)
                    torch.testing.assert_close(shifted.base, evidence.base, rtol=0, atol=0)
                    if offset == 0:
                        torch.testing.assert_close(shifted.rf, evidence.rf, rtol=0, atol=0)
                        torch.testing.assert_close(shifted.centers, evidence.centers, rtol=0, atol=0)
            # No use of real labels for the transient forward/backward benchmark.
            labels = replace(b, y=(torch.arange(b.interface_mask.numel(),device=device)
                .reshape_as(b.interface_mask).to(torch.int64) % 2), label_mask=b.interface_mask)
            opt = torch.optim.AdamW(h.parameters(), lr=LR, weight_decay=0)
            step = update(observation_loss(h(e), labels), opt)
            if step is None or step[1] <= 0:
                raise ValueError("Preflight did not exercise real-window residual gradients")
            seen += len(picked)
            fold_ref[role] = dict(points=len(picked), eligible_slots=int(e.eligible.sum()),
                                  usable_targets=int(e.target_ok.sum()))
        refs[fold] = fold_ref
    if any(p.grad is not None for p in base.parameters()) or any(
            not torch.equal(v, before[k]) for k, v in base.state_dict().items()):
        raise ValueError("Frozen B32 changed")
    # Profile the dominant cost separately while the preflight base remains frozen.
    # This ephemeral second model uses only synthetic labels, even on recorded RF.
    train_probe = model_for(device).train()
    opt_probe = torch.optim.AdamW(train_probe.parameters(), lr=LR, weight_decay=0)
    fit_refs = points(lockroot / FOLDS[-1], "fit", 1)
    probe_count = 8 if device.type == "cuda" else 1
    probe_start = time.monotonic()
    for step in range(probe_count):
        ids = np.arange(step * BATCH, (step+1) * BATCH)
        b, _ = batch_at(ds["fit"], fit_refs, ids, reader, device)
        labels = replace(b, y=torch.arange(b.interface_mask.numel(), device=device)
                         .reshape_as(b.interface_mask).long() % 2, label_mask=b.interface_mask)
        if update(branch_loss(train_probe(b), labels, labels.interface_mask), opt_probe) is None:
            raise RuntimeError("B32 probe could not execute a backward update")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    probe_seconds = time.monotonic()-probe_start
    runtime = runtime_identity(device)
    write_json(output, dict(scope="real_A_no_fitted_weights", device=str(device), runtime=runtime,
        source_pointer_sha256=fingerprint(pointer), data_support_sha256=fingerprint(lockroot/"M2_DATA_SUPPORT.json"),
        cache_equals_online=True, gradient_ok=True, sealed_opened=False, labels="synthetic_only_for_gradient",
        seconds=time.monotonic()-start, records=seen, folds=refs,
        b32_probe_records=probe_count*BATCH, b32_probe_seconds=probe_seconds,
        b32_probe_records_per_second=probe_count*BATCH/probe_seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        source_roles_verified=all(x["cal_has_normal_support"] for x in info["folds"].values())))



def shifted_local(evidence, batch, anchors, offset):
    """Offset only the E1/E2 local sample read on the prepared RF."""
    if offset not in OFFSETS:
        raise ValueError("Unregistered local offset")
    nominal = validate_anchors(batch, anchors)
    _, _, _, rf, live, _ = rf_window(batch, nominal + offset)
    centers = _kernel_support(live)
    target = torch.stack([centers[..., start:end].any(-1) for start, end in SEGMENTS], -1).all(-1)
    return evidence._replace(rf=rf.masked_fill(~live, 0), centers=centers, target_ok=target)


@torch.no_grad()
def m2_diagnostics(pointer, lockroot, fold, fold_run, output, device):
    ds, reader, lock = open_lock(pointer, lockroot, fold)
    marker = read_json(fold_run / "BASE.json")
    if (marker["identity"]["lock_sha256"] != fingerprint(lockroot/fold/"INPUT_LOCK.json")
            or marker["checkpoint"] != fingerprint(fold_run/"BASE.pt")):
        raise ValueError("M2 B32 came from another lock or changed checkpoint")
    panel = arrays(lockroot/fold/"val.npz")
    refs = panel.pop("refs")
    cache = fold_run / "cache"
    cache_receipt = read_json(cache / "CACHE.json")
    if (cache_receipt["identity"] != dict(identity=marker["identity"], checkpoint_sha256=marker["checkpoint"])
            or fingerprint(cache/"val.npz") != cache_receipt["files"]["val.npz"]["sha256"]):
        raise ValueError("M2 cache is not the original frozen validation cache")
    val_cache = arrays(cache/"val.npz")
    heads, cuts, nominal_predictions = {}, {}, {}
    for arm in ("E1", "E2"):
        folder = fold_run / arm
        if not (folder / "DONE.json").exists():
            continue
        done = read_json(folder/"DONE.json")
        if (done["identity"] != marker["identity"] or done["arm"] != arm
                or done["base_sha256"] != marker["checkpoint"]
                or fingerprint(folder/"HEAD.pt") != done["head_sha256"]
                or fingerprint(folder/"METRICS.json") != done["metrics_sha256"]):
            raise ValueError("M2 head lineage differs from B32")
        h = RelationHead(arm).to(device)
        h.load_state_dict(torch.load(folder/"HEAD.pt", map_location=device, weights_only=True))
        heads[arm] = h.eval()
        cuts[arm] = read_json(folder/"METRICS.json")["source"]["threshold"]
        if fingerprint(folder/"val.npz") != done["predictions"]["val"]:
            raise ValueError("M2 nominal predictions changed")
        saved = arrays(folder/"val.npz")
        if any(not np.array_equal(saved[key], panel[key]) for key in META):
            raise ValueError("M2 nominal prediction keys changed")
        nominal_predictions[arm] = saved["logit"]
    if not heads:
        raise ValueError("M2 requires completed E1 or E2")
    output.mkdir(parents=True, exist_ok=False)
    parts = {(arm, offset): [] for arm in heads for offset in OFFSETS}
    for ids in chunks(len(refs)):
        batch, anchors = batch_at(ds["val"], refs, ids, reader, device)
        fixed = evidence_at(val_cache, ids, device)
        for offset in OFFSETS:
            changed = shifted_local(fixed, batch, anchors, offset)
            if offset == 0 and (not torch.equal(fixed.rf, changed.rf)
                                or not torch.equal(fixed.centers, changed.centers)):
                raise ValueError("M2 zero shift does not reproduce the nominal local input")
            for arm, head in heads.items():
                z = head(changed)
                parts[arm, offset].append((z.logit.cpu().numpy(), z.residual_available.cpu().numpy()))
    report = {}
    for arm, offset in parts:
        logits, available = (np.concatenate(x) for x in zip(*parts[arm, offset], strict=True))
        if offset == 0:
            np.testing.assert_allclose(logits, nominal_predictions[arm], rtol=1e-5, atol=1e-6)
        np.savez_compressed(output / f"{arm}_{offset:+d}.npz", **panel,
                            base=val_cache["base"], logit=logits, available=available)
        report[f"{arm}:{offset}"] = report_arm(panel, logits, cuts[arm], available)
    write_json(output/"M2_REPORT.json", dict(fold=fold, scope="fixed_B32_local_offset_only",
               offsets=OFFSETS, thresholds=cuts, metrics=report, base_sha256=marker["checkpoint"]))


def summarize_runs(run, output):
    folds, pairs, failures = {}, {}, []
    names = ("B32", *ARMS)
    for fold in FOLDS:
        path = run / fold
        by_arm, all_predictions = {}, {}
        for arm in names:
            d = path / arm
            if not (d / "DONE.json").exists():
                if arm == "B32" or arm in CORE_ARMS:
                    failures.append(f"{fold}/{arm}")
                continue
            done = read_json(d / "DONE.json")
            if (done["arm"] != arm or done["identity"]["fold"] != fold
                    or fingerprint(d/"val.npz") != done["predictions"]["val"]
                    or fingerprint(path/"BASE.pt") != done["base_sha256"]
                    or fingerprint(d/"METRICS.json") != done["metrics_sha256"]
                    or (arm != "B32" and fingerprint(d/"HEAD.pt") != done["head_sha256"])):
                raise ValueError("Mismatched prediction provenance")
            by_arm[arm] = read_json(d / "METRICS.json")
            all_predictions[arm] = arrays(d / "val.npz")
        folds[fold] = by_arm
        pairs[fold] = {}
        for left, right in (("JOINT", "SYMMETRIC"), ("JOINT", "ADDITIVE"),
                            ("QT", "Q"), ("QR", "Q"), ("JOINT", "QT"), ("JOINT", "QR")):
            if left not in all_predictions or right not in all_predictions:
                continue
            a, b = all_predictions[left], all_predictions[right]
            if any(not np.array_equal(a[key], b[key]) for key in META):
                raise ValueError("Unequal paired point identities")
            use = a["interface"][:, 2] & a["reliable"][:, 2] & a["target_ok"][:, 2] & b["target_ok"][:, 2]
            use &= a["eligible"][:, 2].all(1) & b["eligible"][:, 2].all(1)
            pairs[fold][left + "-" + right] = paired_bce(a, a["logit"], b["logit"], use, 2)
    metrics = ("normal_point_fpr", "abnormal_exact", "all_exact")
    macro = {}
    for arm in names:
        board_values = {}
        for values in folds.values():
            for board, item in values.get(arm, {}).get("validation", {}).get("by_board", {}).items():
                bucket = board_values.setdefault(board, {k: [] for k in metrics})
                for k in metrics:
                    if item[k]["value"] is not None:
                        bucket[k].append(item[k]["value"])
        macro[arm] = {}
        for k in metrics:
            by_board = {b: float(np.mean(x[k])) for b, x in board_values.items() if x[k]}
            macro[arm][k] = dict(board_count=len(by_board), by_board=by_board,
                value=float(np.mean(list(by_board.values()))) if by_board else None)
    write_json(output, dict(scope="development_only", folds=folds, paired_i3_complete=pairs,
              board_macro=macro, missing=failures))


def parse_deadline(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Deadline must include UTC offset")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    prep = cmd.add_parser("prepare")
    prep.add_argument("--inputs", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    for name in ("preflight", "train-fold"):
        sub = cmd.add_parser(name)
        sub.add_argument("--inputs", type=Path, required=True)
        sub.add_argument("--lock", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--device", required=True)
    train = cmd.choices["train-fold"]
    train.add_argument("--fold", choices=FOLDS, required=True)
    train.add_argument("--tier", choices=("core", "plus", "full"), default="core")
    train.add_argument("--preflight", type=Path, required=True)
    train.add_argument("--deadline", type=parse_deadline)
    m2 = cmd.add_parser("m2")
    m2.add_argument("--inputs", type=Path, required=True)
    m2.add_argument("--lock", type=Path, required=True)
    m2.add_argument("--fold", choices=FOLDS, required=True)
    m2.add_argument("--fold-run", type=Path, required=True)
    m2.add_argument("--output", type=Path, required=True)
    m2.add_argument("--device", required=True)
    report = cmd.add_parser("summarize")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        freeze(args.inputs.resolve(), args.output.resolve())
    elif args.command == "summarize":
        summarize_runs(args.run, args.output)
    else:
        device = torch.device(args.device)
        if args.command == "m2":
            m2_diagnostics(args.inputs, args.lock, args.fold, args.fold_run, args.output, device)
        elif args.command == "preflight":
            preflight(args.inputs, args.lock, args.output, device)
        else:
            torch.cuda.set_device(device)
            train_fold(args.inputs, args.lock, args.fold, args.output, device,
                       args.tier, args.preflight, args.deadline)


if __name__ == "__main__":
    main()
