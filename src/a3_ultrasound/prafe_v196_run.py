"""v1.9.6 development entry. Smoke is synthetic. Other actions require explicit scope."""
import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch

from .models.prafe import EnergySettings
from .models.prafe_v196 import CORE, OPTIONAL, ConditionalReader, build_reader, decision
from .models.prafe_v196_r1 import EXECUTIONS, configure_execution
from .prafe_run import checkpoint_rng, fingerprint, read_json, restore_rng, setup, smoke_batch, write_json
from .prafe_v195_r1_run import (batch_at, check_deadline, chunks, model_settings, parse_deadline,
                                points, runtime_identity, update)
from .prafe_v196_data import GROUPS, SETTINGS, VERSION, design, open_group, prepare_all
from .prafe_v196_diagnostics import EpochAudit, branch_values, gradients, summarize_branches
from .prafe_v196_loss import supervision
from .prafe_v196_metrics import META, board_report, paired_changes
from .prafe_v196_report import aggregate, verify_diagnostics


def factory(arm, cfg, lock, device, *, execution="grouped"):
    setup(cfg["seed"])
    energy = None
    if arm == "B1":
        if lock["energy"]["status"] != "fit_only":
            raise ValueError("Fit-side B1 settings are unavailable")
        energy = EnergySettings(**lock["energy"]["settings"])
    factors = lock["balance"] if arm == "C-B" else None
    if arm == "C-B" and factors is None:
        raise ValueError("No two-class fitting support for C-B")
    net = configure_execution(build_reader(model_settings(), arm, energy), execution).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    return net, opt, factors


def smoke(output: Path, *, execution="grouped"):
    """No pointer, real lock, supervised fit or dispatch."""
    cfg = SETTINGS
    batch, anchors = smoke_batch()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for arm in CORE + OPTIONAL:
        setup(cfg["seed"])
        net = configure_execution(build_reader(model_settings(), arm, EnergySettings(9, 5, .02)), execution).eval()
        scores, available = decision(net, batch, anchors)
        loss = supervision(scores, batch, available, arm, [1., 1.] if arm == "C-B" else None).loss()
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in net.parameters()
                                                if p.grad is not None):
            raise ValueError("Invalid synthetic loss or gradient")
        item = dict(trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    supervised=int(available.sum()), finite_loss=float(loss.detach()))
        if arm == "W-Q":
            ref = net.read(batch, anchors)
            item.update(windows=ref.live.sum(-1).tolist(), centers=ref.centers.sum(-1).tolist())
        if arm == "Q":
            q = scores.detach().clone()
        if arm in ("S", "C", *OPTIONAL):
            torch.testing.assert_close(q, scores, rtol=0, atol=0)
            item.update(unit_gain_equal_Q=True, W_gradient=float(net.gate.weight.grad.norm()))
        results[arm] = item
    write_json(output/"SYNTHETIC.json", dict(scope="synthetic_cpu", version=VERSION, execution=execution,
               optimizer_steps=0, real_inputs=False, seed=cfg["seed"], arms=results))


def _step(net, opt, batch, anchor, arm, factors, audit):
    scores, keep = decision(net, batch, anchor)
    terms = supervision(scores, batch, keep, arm, factors)
    audit.observe(terms, scores, batch)
    return update(terms.loss(), opt)


def profile(ds, reader, lock, folder, arm, device, deadline, *, warm=8, steps=48, execution="grouped"):
    """Disposable optimizer and synthetic labels, on approved fit-only A rows."""
    cfg = design()
    net, opt, factors = factory(arm, cfg, lock, device, execution=execution)
    refs = points(folder, "fit", 1)
    audit = EpochAudit()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for step in range(warm + steps):
        check_deadline(deadline)
        if step == warm:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
        ids = (step * cfg["batch"] + np.arange(cfg["batch"])) % len(refs)
        b, a = batch_at(ds["fit"], refs, ids, reader, device)
        # Include both classes and 11-prefixes, irrespective of manufactured labels.
        y = (torch.arange(len(ids), device=device)[:, None] >> torch.arange(3, device=device)) & 1
        synthetic = replace(b, y=y, label_mask=b.interface_mask)
        if _step(net, opt, synthetic, a, arm, factors, audit) is None:
            raise ValueError("No eligible supervised slot in profile")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    return dict(scope="fit_A_synthetic_labels", steps=steps, warmup=warm, seconds=elapsed,
                seconds_per_step=elapsed/steps, peak_bytes=(
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None))


def _save_tensors(path, tensors):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in tensors.items()})


def _fixed_fit_sample(dataset, refs, reader, device, size):
    # Same fitting rows and order for all epochs and arms. Include both K values.
    first = [int(np.flatnonzero(refs[:, 0] == i)[0]) for i in range(len(dataset.entities))]
    ids = first + [j for j in range(min(2*size, len(refs))) if j not in first]
    ids = np.array(ids[:size])
    return batch_at(dataset, refs, ids, reader, device), refs[ids]


def _snapshot(net, opt, epoch, history, identity, device, dest):
    state = dict(identity=identity, epoch=epoch, history=history, network=net.state_dict(),
                 optimizer=opt.state_dict(), rng=checkpoint_rng(device.type))
    temp = dest/"NEXT.pt"
    torch.save(state, temp)
    temp.replace(dest/"RESUME.pt")


def fit_cell(ds, reader, folder, output, identity, lock, arm, device, deadline, *, resume=False):
    """One declared cell. Interrupted attempts are never counted as completed cells."""
    cfg = design()
    if (output/"DONE.json").exists():
        raise ValueError("Completed cells cannot be overwritten")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/"IDENTITY.json", identity)
    elif read_json(output/"IDENTITY.json") != identity:
        raise ValueError("Different resume identity")
    attempt = output / f"attempt_{len(list(output.glob('attempt_*')))+1:03d}"
    attempt.mkdir()
    try:
        net, opt, factors = factory(arm, cfg, lock, device, execution=identity.get("execution", "grouped"))
        done, history = 0, []
        if resume and (output/"RESUME.pt").is_file():
            saved = torch.load(output/"RESUME.pt", map_location="cpu", weights_only=True)
            if saved["identity"] != identity or not 0 <= saved["epoch"] <= cfg["epochs"]:
                raise ValueError("Different checkpoint lineage")
            net.load_state_dict(saved["network"])
            opt.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"], device.type)
            done, history = saved["epoch"], saved["history"]
        if isinstance(net, ConditionalReader):
            (b, a), fixed_refs = _fixed_fit_sample(ds["fit"], points(folder,"fit",1), reader,
                                                  device, cfg["batch"])
            np.save(attempt/"FIXED_FIT_ROWS.npy", fixed_refs, allow_pickle=False)
            fixed_sha = fingerprint(attempt/"FIXED_FIT_ROWS.npy")
            verify_diagnostics(output, arm, history)
        for epoch in range(done+1, cfg["epochs"]+1):
            check_deadline(deadline)
            start = time.perf_counter()
            refs = points(folder, "fit", epoch)
            net.train()
            audit, losses, norms = EpochAudit(), [], []
            for ids in chunks(len(refs), cfg["batch"]):
                check_deadline(deadline)
                batch, anchor = batch_at(ds["fit"], refs, ids, reader, device)
                step = _step(net, opt, batch, anchor, arm, factors, audit)
                if step is not None:
                    loss, norm = step
                    losses.append(loss)
                    norms.append(norm)
            if not losses or (arm != "L" and len(losses) != (len(refs)+cfg["batch"]-1)//cfg["batch"]):
                raise ValueError("Unexpected empty supervision")
            net.eval()
            record = dict(epoch=epoch, attempt=attempt.name, updates=len(losses),
                          mean_batch_bce=float(np.mean(losses)), mean_grad_norm=float(np.mean(norms)),
                          audit=audit.finish())
            if isinstance(net, ConditionalReader):
                record["gradients"], values = gradients(net, b, a, factors)
                branch = attempt/f"branches_{epoch:02d}.npz"
                _save_tensors(branch, values)
                record["diagnostics"] = dict(fixed_sha256=fixed_sha, branches_sha256=fingerprint(branch))
            record["seconds"] = time.perf_counter() - start
            history.append(record)
            write_json(attempt/f"epoch_{epoch:02d}.json", record)
            _snapshot(net, opt, epoch, history, identity, device, output)
        if [h["epoch"] for h in history] != list(range(1, cfg["epochs"]+1)):
            raise ValueError("Incomplete epoch log")
        check_deadline(deadline)
        torch.save(net.state_dict(), attempt/"FINAL.pt")
        write_json(attempt/"HISTORY.json", history)
        return net.eval(), attempt
    except Exception as exc:
        write_json(attempt/"FIT_FAILED.json", dict(kind=type(exc).__name__, error=str(exc)))
        raise


@torch.no_grad()
def evaluate_cell(net, dataset, reader, val, attempt, identity, device, deadline):
    """Same-point validation and interventions. No threshold moves into training."""
    net.eval()
    pieces = {}
    refs = val["refs"]
    for ids in chunks(len(refs), design()["batch"]):
        check_deadline(deadline)
        b, a = batch_at(dataset, refs, ids, reader, device)
        if (not np.array_equal(b.interface_mask.cpu().numpy(), val["interface"][ids])
                or not np.array_equal(b.label_mask.cpu().numpy(), val["reliable"][ids])
                or not np.array_equal(b.y.cpu().numpy(), val["y"][ids])):
            raise ValueError("Validation labels or masks changed")
        # Forward gets neither labels nor reliability bits.
        free = replace(b, y=None, label_mask=None)
        if isinstance(net, ConditionalReader):
            out = net.read(free, a)
            row = dict(logit=out.logits, available=out.available, **branch_values(net, out))
            if net.arm != "L":
                row.update({"off_"+name: z for name, z in net.interventions(out).items()})
        else:
            logits, available = decision(net, free, a)
            row = dict(logit=logits, available=available)
        for name, x in row.items():
            pieces.setdefault(name, []).append(x.cpu().numpy())
    all_rows = {k: np.concatenate(v) for k, v in pieces.items()}
    score, available = all_rows.pop("logit"), all_rows.pop("available")
    meta = {k: val[k] for k in META}
    report = board_report(meta, score, available)
    np.savez_compressed(attempt/"PREDICTIONS.npz", logit=score, available=available, **meta)
    write_json(attempt/"BOARDS.json", report)
    if all_rows:
        write_json(attempt/"BRANCHES.json", summarize_branches(meta, all_rows))
        changes = {}
        for name in list(all_rows):
            if name.startswith("off_"):
                z = all_rows[name]
                changes[name] = paired_changes(meta, meta, score, z, available, available)
                all_rows[name] = score - z
        write_json(attempt/"INTERVENTIONS.json", changes)
        np.savez_compressed(attempt/"BRANCHES.npz", **all_rows)
    check_deadline(deadline)
    files = {name: fingerprint(attempt/name) for name in (
        "FINAL.pt", "HISTORY.json", "PREDICTIONS.npz", "BOARDS.json",
        *(("BRANCHES.npz", "INTERVENTIONS.json", "BRANCHES.json") if all_rows else ()))}
    verify_diagnostics(attempt.parent, identity["arm"], read_json(attempt/"HISTORY.json"))
    pending, done = attempt/"DONE.pending.json", attempt.parent/"DONE.json"
    write_json(pending, dict(identity=identity, attempt=attempt.name,
               files=files, finished=datetime.now().astimezone().isoformat()))
    check_deadline(deadline)
    if done.exists():
        raise ValueError("Completed cells cannot be overwritten")
    pending.replace(done)


def validate_profile(receipt, identity):
    result = receipt["profile"]
    if (receipt["identity"] != identity or result["scope"] != "fit_A_synthetic_labels"
            or result["steps"] < 1 or not np.isfinite(result["seconds_per_step"])
            or result["seconds_per_step"] <= 0):
        raise ValueError("A matching group, arm, source, CUDA and code preflight is required")


def run_registered(args):
    if args.approved != (args.arm if args.arm in OPTIONAL else "core"):
        raise ValueError("Each scope must be approved independently")
    check_deadline(args.deadline)
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Approved development workers require an explicit CUDA device")
    torch.cuda.set_device(device)
    ds, reader, val, lock = open_group(args.inputs, args.lock, args.group)
    folder = args.lock/args.group
    identity = dict(version=VERSION, group=args.group, arm=args.arm, device=str(device),
                    execution=args.execution,
                    support_sha256=fingerprint(args.lock/"SUPPORT.json"),
                    group_lock_sha256=fingerprint(folder/"LOCK.json"),
                    runtime=runtime_identity(device), registered=lock["identity"])
    if args.action == "profile":
        args.output.mkdir(parents=True, exist_ok=False)
        try:
            data = profile(ds, reader, lock, folder, args.arm, device, args.deadline,
                           execution=args.execution)
            write_json(args.output/"PROFILE.json", dict(identity=identity, profile=data))
        except Exception as exc:
            write_json(args.output/"PROFILE_FAILED.json", dict(kind=type(exc).__name__, error=str(exc)))
            raise
        return
    receipt = read_json(args.profile)
    validate_profile(receipt, identity)
    identity["profile_sha256"] = fingerprint(args.profile)
    output = args.output/args.group/args.arm
    net, attempt = fit_cell(ds, reader, folder, output, identity, lock, args.arm, device,
                            args.deadline, resume=args.resume)
    try:
        evaluate_cell(net, ds["val"], reader, val, attempt, identity, device, args.deadline)
    except Exception as exc:
        write_json(attempt/"EVALUATION_FAILED.json", dict(kind=type(exc).__name__, error=str(exc)))
        raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    engine = argparse.ArgumentParser(add_help=False)
    engine.add_argument("--execution", choices=EXECUTIONS, default="grouped",
                        help="grouped (original) or masked-r1 (single-pass FP32)")
    demo = commands.add_parser("smoke", parents=[engine])
    demo.add_argument("--output", required=True, type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("--inputs", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    prep.add_argument("--approved", required=True, choices=["M0b"])
    for name in ("profile", "fit"):
        run = commands.add_parser(name, parents=[engine])
        run.add_argument("--approved", required=True, choices=["core", *OPTIONAL])
        run.add_argument("--inputs", type=Path, required=True)
        run.add_argument("--lock", type=Path, required=True)
        run.add_argument("--group", choices=GROUPS, required=True)
        run.add_argument("--arm", choices=CORE + OPTIONAL, required=True)
        run.add_argument("--device", required=True)
        run.add_argument("--deadline", type=parse_deadline, required=True)
        run.add_argument("--output", type=Path, required=True)
        if name == "fit":
            run.add_argument("--profile", type=Path, required=True)
            run.add_argument("--resume", action="store_true")
    report = commands.add_parser("report", parents=[engine])
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--lock", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--weak-arms", nargs="+", choices=OPTIONAL, default=())
    return cli


def main():
    args = parser().parse_args()
    if args.action == "smoke":
        smoke(args.output, execution=args.execution)
    elif args.action == "prepare":
        prepare_all(args.inputs, args.output)
    elif args.action == "report":
        aggregate(args.run, args.lock, args.output, weak_arms=args.weak_arms, execution=args.execution)
    else:
        run_registered(args)


if __name__ == "__main__":
    main()
