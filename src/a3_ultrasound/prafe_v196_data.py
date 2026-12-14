"""Approved-only, ten-board A-view binding and preparation. No sealed dataset."""
import hashlib
import math
from pathlib import Path

import numpy as np

from .data.epoch_sampling import epoch_refs
from .models.prafe import EnergySettings, validate_anchors
from .models.prafe_query_waveform import aligned_windows
from .prafe_backwall_view import DEVELOPMENT_PROTOCOL, file_sha
from .prafe_front_alignment import LEFT
from .prafe_run import bind_registered_front_alignment, fingerprint, read_json, write_json
from .prafe_v195_r1_data import FOLDS, PLATES, metadata
from .prafe_v195_r1_run import arrays, batch_at, model_settings
from .prafe_v196_loss import class_multipliers, fit_masses
from .prafe_v196_metrics import PRIMARY, historical_digest, labels
from .speed import dataset_from_config
from .stream_training import catalog_signature, validate_fold

CONFIG = Path(__file__).resolve().parents[2] / "configs/experiment/prafe_v196.json"
VERSION = "a3-v196-development"
GROUPS = tuple(f"G{i}" for i in range(1, 7))


SETTINGS = dict(version=VERSION, seed=23, batch=16, epochs=30, lr=.001,
                weight_decay=0, optimizer="AdamW", precision="fp32", checkpoint="last",
                rf_view="A", divisor=131, left_samples=LEFT, jitter=False, sealed=False)


def panel_digest(panels):
    """Digest the LF-terminated panel CSV in the independent design table's format."""
    table = ["split,parent,fit_K2,fit_K3,validation,closed,unused_open,draws,updates_if_batch16"]
    for group, p in panels.items():
        roles = (p["fit"][:3], p["fit"][3:], p["val"], p["closed"], p["unused_open"])
        table.append(",".join([group, p["parent"], *(" ".join(row) for row in roles),
                               str(p["draws"]), str(math.ceil(p["draws"] / SETTINGS["batch"]))]))
    return hashlib.sha256(("\n".join(table)+"\n").encode()).hexdigest()


def validate_design(cfg):
    if (any(cfg.get(key) != value for key, value in SETTINGS.items())
            or PLATES.get(cfg.get("missing_100_board")) != 3
            or tuple(cfg["panels"]) != GROUPS or set(cfg["boards"]) != set(PLATES)):
        raise ValueError("Different v1.9.6 design or budget")
    scored = []
    for group, p in cfg["panels"].items():
        names = p["fit"] + p["val"] + p["closed"] + p["unused_open"]
        if (len(names) != len(PLATES) or set(names) != set(PLATES) or len(p["closed"]) != 2
                or sorted(PLATES[b] for b in p["fit"]) != [2,2,2,3,3,3]
                or sorted(PLATES[b] for b in p["val"]) != ([2,3] if group in GROUPS[:4] else [2])
                or p["parent"] not in FOLDS
                or any(cfg["boards"][b]["score_panel"] != group for b in p["val"])):
            raise ValueError("Panel roles overlap or differ from the design")
        scored.extend(p["val"])
    if panel_digest(cfg["panels"]) != cfg["design_sha256"]["panels.csv"]:
        raise ValueError("Different registered panel table")
    if sorted(scored) != sorted(PLATES):
        raise ValueError("Expected one score position per board")
    return cfg


def design():
    if not CONFIG.is_file():
        raise FileNotFoundError("Registered commands require a private prafe_v196.json design. "
                                "Use smoke for the standalone synthetic check.")
    return validate_design(read_json(CONFIG))


def check_score_rows(meta, cfg, group):
    if set(meta["board"]) != set(cfg["panels"][group]["val"]):
        raise ValueError("Unexpected validation boards")
    for board in cfg["panels"][group]["val"]:
        info = cfg["boards"][board]
        k = PLATES[board]
        rows = meta["board"] == board
        full = rows & meta["reliable"][:, :k].all(1)
        counts = [int((full & (meta["y"][:, :k] == np.array(list(s), int)).all(1)).sum())
                  for s in PRIMARY[k].split("/")]
        if k == 3:
            has_100 = bool((full & (meta["y"] == [1, 0, 0]).all(1)).any())
            if has_100 == (board == cfg["missing_100_board"]):
                raise ValueError("Changed prespecified 100 support")
        if (rows.sum() != info["rows"] or full.sum() != info["complete"]
                or counts != [info["negative"], info["positive"]]
                or historical_digest(meta, board) != info["sha256"]):
            raise ValueError(f"Changed historical scoring support: {board}")


def _registered(pointer, fold):
    path = Path(pointer["configs"]["A"][fold])
    if fingerprint(path) != pointer["config_sha256"]["A"][fold]:
        raise ValueError("A configuration has changed")
    cfg = read_json(path)
    if (cfg["protocol"] != DEVELOPMENT_PROTOCOL or cfg["outer_evaluation_permitted"] is not False
            or cfg["input_window_policy"] != dict(name="board_timebase", halfwidth_samples=80)
            or cfg["m1_fold"] != fold or 23 not in cfg["seeds"] or cfg["normal_to_positive"] != 3
            or cfg["required_backwall_rf_view"]["variant"] != "A"
            or cfg["required_backwall_rf_view"]["sha256"] != pointer["rf_manifest_sha256"]):
        raise ValueError("Expected a registered A view with sealed evaluation closed")
    original = next(r for r in cfg["folds"] if r["fold"] == fold)
    return cfg, original, path


def validation_rows(dataset, pointer, cfg, signature):
    """Use an old *index* per held board, without instantiating any old fold."""
    refs, weights, sources = [], [], {}
    for sid, board in enumerate(dataset.entities):
        fold = cfg["boards"][board]["historical"]
        source, original, _ = _registered(pointer, fold)
        root = Path(source["validation_selection_root"])
        index = root / (fold + ".npz")
        manifest = read_json(root / "manifest.json")
        saved = fingerprint(index)
        if (source["catalog_signature"] != signature or manifest["catalog_signature"] != signature
                or fingerprint(root / "manifest.json") != source["validation_manifest_sha256"]
                or saved != manifest["folds"][fold]["sha256"]):
            raise ValueError("Changed evaluation selection")
        with np.load(index, allow_pickle=False) as z:
            names = z["entities"].tolist()
            if names != original["validation"] or names.count(board) != 1:
                raise ValueError("Invalid historical score position")
            take = z["refs"][:, 0] == names.index(board)
            idx = z["refs"][take, 1]
            mass = z["weights"][take]
        pool = dataset.refs[dataset.refs[:, 0] == sid, 1]
        if (not len(idx) or len(np.unique(idx)) != len(idx) or not np.isin(idx, pool).all()
                or np.any(mass <= 0) or mass.sum() != len(pool)):
            raise ValueError("Invalid validation rows or weights")
        refs.append(np.column_stack((np.full_like(idx, sid), idx)))
        weights.append(mass)
        sources[board] = dict(fold=fold, selection_sha256=saved)
    refs, weights = np.concatenate(refs), np.concatenate(weights)
    return dict(refs=refs, **metadata(dataset, refs, weights)), sources


def _active_inputs(dataset, reader):
    """Bind full physical sources (including the B1 tail) and effective post-override arrays."""
    result = {}
    for shard in dataset.shards:
        name, a = shard["entity"], shard["arrays"]
        source = file_sha(dataset.path.parent / shard["rf_path"])
        if source != reader.manifest["boards"][name]["source_rf_sha256"]:
            raise ValueError(f"Changed source RF content: {name}")
        inputs = {k: a[k] for k in ("source_row", "offsets", "lengths", "y", "label_mask", "xy")}
        inputs["eligible"] = shard.get("sampling_eligible", a["eligible"])
        digest = hashlib.sha256()
        for key, value in inputs.items():
            digest.update(f"{key}:{value.dtype.str}:{value.shape}\n".encode())
            digest.update(np.ascontiguousarray(value).view(np.uint8))
        result[name] = dict(rf_sha256=source, effective_arrays_sha256=digest.hexdigest())
    return result


def bind(path, group):
    cfg = design()
    p = cfg["panels"][group]
    pointer = read_json(path)
    base, original, source = _registered(pointer, p["parent"])
    catalog = read_json(Path(base["catalog"]))
    signature = catalog_signature(catalog)
    validate_fold(original, catalog)
    retained = {item["entity"]: item["K"] for item in catalog["entities"] if item["entity"] in PLATES}
    if (signature != base["catalog_signature"] or retained != PLATES
            or set(original["test"]) & set(PLATES) != set(p["closed"])):
        raise ValueError("Catalog or parent sealed roles differ")
    # No historical cal/val loader: only this group's newly declared roles.
    roles = dict(original, train=p["fit"], validation=p["val"], test=p["closed"])
    bound = dict(base, fold_name=p["parent"], folds=[roles], seed=cfg["seed"], window_jitter=None,
                 speed=dict(base.get("speed", {}), cpu_structure=False, length_buckets=False,
                            non_blocking=False, pin_memory=False, validation_cache=False,
                            tf32=False, bf16_autocast=False, cudnn_benchmark=False))
    ds = {key: dataset_from_config(bound, role, sampled_validation=False)
          for key, role in (("fit", "train"), ("val", "validation"))}
    if any(list(ds[key].entities) != p[key] for key in ds):
        raise ValueError("Dataset entity order differs from approved group")
    reader = bind_registered_front_alignment(source)
    if (reader.variant != "A" or reader.sha256 != pointer["rf_manifest_sha256"]
            or reader.manifest["divisor"] != cfg["divisor"]
            or reader.manifest["sampling_rate_hz"] != 200_000_000):
        raise ValueError("Unexpected RF view")
    reader.bind(signature, *ds.values())
    active = {key: _active_inputs(dataset, reader) for key, dataset in ds.items()}
    val, sources = validation_rows(ds["val"], pointer, cfg, signature)
    check_score_rows(val, cfg, group)
    identity = dict(group=group, panel=p, version=VERSION, model=model_settings(),
                    proposal_sha256=fingerprint(CONFIG), source_sha256=fingerprint(path),
                    A_sha256=fingerprint(source), catalog_signature=signature,
                    rf_view=reader.contract(), score_indices=sources, active_inputs=active,
                    sealed_opened=False)
    return ds, reader, val, identity


class UnsupportedCalibration(ValueError):
    """An otherwise valid fitting pool does not support the historical B1 rule."""


def _board_energy(shard, calibration, settings, indices):
    """B1 only. Original 2026-12-02 calibration rule on the physical source indices."""
    ids = np.sort(indices)[np.linspace(0, len(indices)-1, min(len(indices), 4096), dtype=int)]
    a = shard["arrays"]
    lengths, starts = a["lengths"][ids], a["offsets"][ids]
    tail = settings["tail"]
    if (lengths < 64).any():
        raise ValueError("B1 quiet interval exceeds a source trace")
    bottom = max(calibration["selected_bottom"],
                 calibration["t_bottom"]["median"] + 3 * calibration["t_bottom"]["iqr"])
    guard = bottom + tail["nominal_backwall_guard_us"] * 1e-6 * settings["sampling_rate_hz"]
    quiet = shard["rf"][(starts + lengths - 64)[:, None] + np.arange(64)].astype(float)
    if not np.isfinite(quiet).all():
        raise ValueError("Invalid energy calibration tail")
    center = np.median(quiet, 1)
    quiet -= center[:, None]
    rms = np.sqrt(np.mean(quiet**2, 1))
    floor = tail["quiet_floor_raw_units"]
    ok = (lengths - 64 > guard) & (np.abs(quiet).max(1) <= floor) & (rms > 0)
    if not ok.any():
        raise UnsupportedCalibration("No qualified quiet interval")
    widths = []
    for tau in calibration["selected_tau"]:
        loc = int(np.floor(tau + .5)) + np.arange(-80, 81)
        use = ok & (loc[0] >= 0) & (loc[-1] < lengths)
        x = shard["rf"][starts[use, None] + loc].astype(float) - center[use, None]
        if not np.isfinite(x).all():
            raise ValueError("Invalid energy calibration window")
        peak = np.abs(x[:, 40:121]).argmax(1) + 40
        value = x[np.arange(len(x)), peak]
        below = (x * np.sign(value)[:, None]) < (np.abs(value) / 2)[:, None]
        axis = np.arange(161)
        left = np.where(below & (axis < peak[:, None]), axis, -1).max(1)
        right = np.where(below & (axis > peak[:, None]), axis, 161).min(1)
        strong = (np.abs(value) >= np.maximum(6 * rms[use], floor + 1)) & (left >= 0) & (right <= 160)
        widths.extend((right - left - 1)[strong].tolist())
    if not widths:
        raise UnsupportedCalibration("No supported half-peak width")
    return dict(sampled=len(ids), quiet=int(ok.sum()), supported=len(widths),
                width=float(np.median(widths)), noise=float(np.median(rms[ok] / settings["normalization_divisor"])))


def energy_from_fit(dataset, refs, boards):
    if not dataset.training or list(dataset.entities) != list(boards):
        raise ValueError("Only the declared fitting pool can set B1 parameters")
    rows = {}
    for sid, shard in enumerate(dataset.shards):
        name = shard["entity"]
        try:
            rows[name] = _board_energy(shard, dataset.timebase_rows[name], dataset.config,
                                       refs[refs[:, 0] == sid, 1])
        except UnsupportedCalibration as exc:
            return dict(status="unavailable", board=name, reason=str(exc))
    width = int(2 * round((np.median([v["width"] for v in rows.values()]) - 1) / 2) + 1)
    scale = float(np.median([v["noise"] for v in rows.values()]))
    return dict(status="fit_only", settings=vars(EnergySettings(width, (width+1)//2, scale)), boards=rows)


def sample_support(dataset, draws, unique):
    """Report absent combinations and distinct row counts alongside presentations."""
    support = {}
    for sid, shard in enumerate(dataset.shards):
        a, k = shard["arrays"], shard["K"]
        pool = shard.get("sampling_eligible", a["eligible"])
        if not a["label_mask"][pool].all() or len(np.unique(a["source_row"][pool])) != pool.sum():
            raise ValueError("Training requires distinct and complete reliable points")
        states = {}
        codes = a["y"].astype(np.int32) @ (2 ** np.arange(k-1, -1, -1))
        for index, state in enumerate(labels(k)):
            valid = (codes == index) & pool
            per_epoch = [int(np.count_nonzero(valid[epoch[epoch[:, 0] == sid, 1]])) for epoch in draws]
            states[state] = dict(pool=int(valid.sum()), first=per_epoch[0], minimum=min(per_epoch),
                                 maximum=max(per_epoch), total=sum(per_epoch),
                                 unique=int(valid[unique[sid]].sum()))
        support[shard["entity"]] = dict(K=k, material=shard.get("material", shard["group"]),
                                        layer_mm=shard["layer_mm"], states=states)
    return support


def check_windows(dataset, reader, refs):
    """Audit actual A span lengths for all used rows, plus one old-path check per board."""
    report = {}
    for sid, shard in enumerate(dataset.shards):
        rows = refs[refs[:, 0] == sid, 1]
        name = shard["entity"]
        _, lengths = reader.intervals(dataset, shard, rows)
        center = np.array(dataset.timebase_rows[name]["selected_tau"], float) - LEFT
        if (not np.isfinite(center).all() or np.any(np.diff(center) <= 0)
                or len(center) != shard["K"] or np.any(center < 80)
                or (center[None, :] + 80 > lengths[:, None] - 1).any()):
            raise ValueError("Registered global window exceeds actual A support")
        full = (np.floor(center - 79) >= 0) & (np.ceil(center + 79) < lengths[:, None])
        sample = np.flatnonzero(refs[:, 0] == sid)[:1]
        batch, anchor = batch_at(dataset, refs, sample, reader, "cpu")
        _, valid = aligned_windows(batch, validate_anchors(batch, anchor))
        if not np.array_equal(valid[0, :len(center)].all(-1).numpy(), full[0]):
            raise ValueError("A-view window mask mismatch")
        report[name] = dict(rows=len(rows), complete=full.sum(0).tolist(),
                            min_length=int(lengths.min()), max_length=int(lengths.max()))
    return report


def prepare_group(pointer, group, folder):
    cfg = design()
    ds, reader, val, identity = bind(pointer, group)
    folder.mkdir()
    train = ds["fit"]
    files, draws = {}, []
    masses = np.zeros((2, 2))
    for epoch in range(1, cfg["epochs"]+1):
        refs = epoch_refs(train.shards, cfg["seed"], epoch)
        if len(refs) != identity["panel"]["draws"]:
            raise ValueError("Different train denominator")
        row = metadata(train, refs, np.ones(len(refs)))
        if (row["interface"] & ~row["reliable"]).any():
            raise ValueError("Unreliable fitting point")
        masses += fit_masses(row["y"], row["reliable"], row["interface"])
        path = folder / f"fit_{epoch:02d}.npy"
        np.save(path, refs, allow_pickle=False)
        files[path.name] = fingerprint(path)
        draws.append(refs)
    unique = [np.unique(np.concatenate([r[r[:, 0] == i, 1] for r in draws]))
              for i in range(len(train.shards))]
    used = np.concatenate([np.column_stack((np.full_like(ids, i), ids)) for i, ids in enumerate(unique)])
    support = sample_support(train, draws, unique)
    windows = dict(fit=check_windows(train, reader, used), val=check_windows(ds["val"], reader, val["refs"]))
    energy = energy_from_fit(train, draws[0], identity["panel"]["fit"])
    np.savez_compressed(folder/"val.npz", **val)
    files["val.npz"] = fingerprint(folder/"val.npz")
    record = dict(identity=identity, files=files, train=support, windows=windows,
                  steps=math.ceil(len(draws[0])/cfg["batch"]) * cfg["epochs"], energy=energy,
                  i3_training_masses=masses.tolist(), balance=class_multipliers(masses))
    write_json(folder/"LOCK.json", record)
    return fingerprint(folder/"LOCK.json")


def prepare_all(pointer, root):
    root.mkdir(parents=True, exist_ok=False)
    records = {g: prepare_group(pointer, g, root/g) for g in GROUPS}
    write_json(root/"SUPPORT.json", dict(version=VERSION, groups=records, sealed_opened=False,
                                        config_sha256=fingerprint(CONFIG), pointer_sha256=fingerprint(pointer)))


def open_group(pointer, root, group):
    receipt = read_json(root/"SUPPORT.json")
    folder = root / group
    if (receipt["config_sha256"] != fingerprint(CONFIG) or receipt["pointer_sha256"] != fingerprint(pointer)
            or receipt["version"] != VERSION or receipt["sealed_opened"] is not False
            or set(receipt["groups"]) != set(GROUPS)
            or receipt["groups"][group] != fingerprint(folder/"LOCK.json")):
        raise ValueError("Changed preflight inputs")
    lock = read_json(folder/"LOCK.json")
    ds, reader, val, identity = bind(pointer, group)
    if lock["identity"] != identity or any(
            fingerprint(folder/name) != expected for name, expected in lock["files"].items()):
        raise ValueError("Changed roles, indices or provenance")
    saved = arrays(folder/"val.npz")
    if any(not np.array_equal(saved[key], value) for key, value in val.items()):
        raise ValueError("Evaluation rows differ from the prepared selection")
    return ds, reader, saved, lock
