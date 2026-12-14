"""Ten-plate A-view registration, separate fit/calibration, no sealed reads."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .data.epoch_sampling import epoch_refs
from .prafe_backwall_view import DEVELOPMENT_PROTOCOL
from .prafe_run import bind_registered_front_alignment, fingerprint, read_json, write_json
from .speed import dataset_from_config
from .stream_training import catalog_signature, validate_fold

FOLDS = ("F1", "F2", "F3", "F4", "F5")
PLATES = {f"TCL3-{i}": 2 for i in range(1, 7)} | {f"TCL4-{i}": 3 for i in range(1, 5)}
SEED = 23
BASE_EPOCHS = 30
HEAD_EPOCHS = 5
CAL_SIZE = 4096
CAL_NORMAL_MIN = 50


def roles_for(original):
    # Keep the historical roles of retained plates, including closed plates in each fold.
    parts = {key: [b for b in original[key] if b in PLATES]
             for key in ("train", "validation", "test")}
    fit_pool = parts["train"]
    cal = []
    for k in (2, 3):
        names = sorted(b for b in fit_pool if PLATES[b] == k)
        if len(names) < 2:
            raise ValueError("Fit and source calibration each require a board of each K")
        cal.append(names[(int(original["fold"][1:]) - 1) % len(names)])
    roles = {"fit": [b for b in fit_pool if b not in cal],
             "cal": cal, "val": parts["validation"], "closed": parts["test"]}
    all_roles = [b for boards in roles.values() for b in boards]
    if any(not b for b in roles.values()) or len(all_roles) != len(set(all_roles)) or set(all_roles) != set(PLATES):
        raise ValueError("R1 roles must partition exactly the ten retained plates")
    return roles


def bind_inputs(pointer, fold):
    ptr = read_json(pointer)
    path = Path(ptr["configs"]["A"][fold])
    cfg_hash = fingerprint(path)
    if cfg_hash != ptr["config_sha256"]["A"][fold]:
        raise ValueError("Registered A config changed")
    cfg = read_json(path)
    if (cfg["protocol"] != DEVELOPMENT_PROTOCOL or cfg["outer_evaluation_permitted"]
            or cfg["input_window_policy"] != {"name": "board_timebase", "halfwidth_samples": 80}
            or cfg["m1_fold"] != fold or SEED not in cfg["seeds"]):
        raise ValueError("Expected the registered A view with sealed evaluation closed")
    registry = read_json(Path(cfg["catalog"]))
    signature = catalog_signature(registry)
    if cfg["catalog_signature"] != signature:
        raise ValueError("Catalog identity mismatch")
    if any(row["K"] != PLATES[row["entity"]] for row in registry["entities"] if row["entity"] in PLATES):
        raise ValueError("Retained board K differs from the R1 registry")
    original = next(f for f in cfg["folds"] if f["fold"] == fold)
    validate_fold(original, registry)
    roles = roles_for(original)
    datasets = {}
    for role, split in (("fit", "train"), ("cal", "validation"), ("val", "validation")):
        bound = dict(cfg, fold_name=fold, seed=SEED, window_jitter=None,
                     folds=[dict(original, **{split: roles[role]})],
                     speed=dict(cfg.get("speed", {}), cpu_structure=False, length_buckets=False,
                                non_blocking=False, pin_memory=False, validation_cache=False,
                                tf32=False, bf16_autocast=False, cudnn_benchmark=False))
        datasets[role] = dataset_from_config(bound, split, sampled_validation=False)
        if set(datasets[role].entities) != set(roles[role]):
            raise ValueError("Unexpected opened role")
    reader = bind_registered_front_alignment(path)
    if reader.variant != "A" or reader.sha256 != ptr["rf_manifest_sha256"]:
        raise ValueError("Unexpected registered RF view")
    reader.bind(signature, *datasets.values())
    identity = dict(fold=fold, roles=roles, input_sha256=cfg_hash, catalog_signature=signature,
                    rf_view=reader.contract(), source_board_order=original["validation"])
    val_root = Path(cfg["validation_selection_root"])
    manifest = read_json(val_root / "manifest.json")
    vpath = val_root / (fold + ".npz")
    identity["source_val_sha256"] = fingerprint(vpath)
    if (fingerprint(val_root / "manifest.json") != cfg["validation_manifest_sha256"]
            or manifest["catalog_signature"] != signature
            or manifest["folds"][fold]["sha256"] != identity["source_val_sha256"]):
        raise ValueError("Historical registered validation selection changed")
    return datasets, reader, identity, vpath


def validation_subset(dataset, path, original):
    """Keep the exact historical sampled rows and weights of retained validation plates."""
    with np.load(path, allow_pickle=False) as z:
        if z["entities"].tolist() != list(original):
            raise ValueError("Historical validation board order mismatch")
        old_refs, weight = z["refs"], z["weights"]
    refs, weights = [], []
    for j, board in enumerate(dataset.entities):
        keep = old_refs[:, 0] == original.index(board)
        v = old_refs[keep, 1]
        w = weight[keep]
        population = dataset.refs[dataset.refs[:, 0] == j, 1]
        if (not len(v) or len(np.unique(v)) != len(v) or np.any(w <= 0)
                or int(w.sum()) != len(population) or not np.isin(v, population).all()):
            raise ValueError(f"Validation population changed for {board}")
        refs.append(np.column_stack((np.full(len(v), j, dtype=np.int64), v)))
        weights.append(w)
    return np.concatenate(refs), np.concatenate(weights)


def calibration_subset(dataset):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 195]))
    refs, weights = [], []
    for j in range(len(dataset.shards)):
        population = dataset.refs[dataset.refs[:, 0] == j]
        edges = np.linspace(0, len(population), min(CAL_SIZE, len(population)) + 1, dtype=np.int64)
        refs.append(population[rng.integers(edges[:-1], edges[1:])])
        weights.append(np.diff(edges))
    return np.concatenate(refs), np.concatenate(weights)


def metadata(dataset, refs, weight):
    # Pad metadata to the three real-interface slots used by the runner.
    shape = (len(refs), 3)
    real = np.zeros(shape, bool)
    reliable = np.zeros(shape, bool)
    y = np.zeros(shape, np.int8)
    row = np.zeros(len(refs), np.int64)
    names = np.array(dataset.entities)[refs[:, 0]]
    for shard_id, shard in enumerate(dataset.shards):
        mask = refs[:, 0] == shard_id
        indices, k = refs[mask, 1], shard["K"]
        a = shard["arrays"]
        row[mask] = a["source_row"][indices]
        real[mask, :k] = True
        reliable[mask, :k] = a["label_mask"][indices]
        y[mask, :k] = a["y"][indices]
    return dict(board=names, row=row, interface=real, reliable=reliable, y=y, weight=weight)


def summarize(meta):
    states = {}
    complete = (meta["reliable"] | ~meta["interface"]).all(1)
    for board in np.unique(meta["board"]):
        select = meta["board"] == board
        k = PLATES[board]
        labels, counts = np.unique(meta["y"][select & complete, :k], axis=0, return_counts=True)
        states[str(board)] = dict(points=int(select.sum()), k=k, states={
            "".join(map(str, label)): int(n) for label, n in zip(labels, counts, strict=True)
        })
    return states


def freeze(pointer, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for fold in FOLDS:
        ds, reader, identity, val_path = bind_inputs(pointer, fold)
        folder = out / fold
        folder.mkdir()
        identity["files"] = {}
        support = {}
        for name, (refs, w) in {
            "cal": calibration_subset(ds["cal"]),
            "val": validation_subset(ds["val"], val_path, identity["source_board_order"]),
        }.items():
            values = metadata(ds[name], refs, w)
            path = folder / f"{name}.npz"
            np.savez_compressed(path, refs=refs, **values)
            identity["files"][path.name] = fingerprint(path)
            support[name] = summarize(values)
        epochs = []
        for epoch in range(1, BASE_EPOCHS + 1):
            refs = epoch_refs(ds["fit"].shards, SEED, epoch)
            path = folder / f"fit_{epoch:02d}.npy"
            np.save(path, refs, allow_pickle=False)
            identity["files"][path.name] = fingerprint(path)
            epochs.append(len(refs))
            if epoch == 1:
                support["fit_epoch_1"] = summarize(metadata(ds["fit"], refs, np.ones(len(refs))))
        identity["fit_epoch_sizes"] = epochs
        identity["support"] = support
        identity["cal_has_normal_support"] = all(
            item["states"].get("0" * item["k"], 0) >= CAL_NORMAL_MIN
            for item in support["cal"].values())
        write_json(folder / "INPUT_LOCK.json", identity)
        summary[fold] = dict(roles=identity["roles"], support=support,
                             fit_epoch_sizes=epochs, cal_has_normal_support=identity["cal_has_normal_support"],
                             lock_sha256=fingerprint(folder / "INPUT_LOCK.json"))
    write_json(out / "M2_DATA_SUPPORT.json", dict(scope="ten_board_development", seed=SEED,
              source_pointer_sha256=fingerprint(pointer), sealed_opened=False, folds=summary))


def open_lock(pointer, root, fold):
    folder = root / fold
    record = read_json(root / "M2_DATA_SUPPORT.json")
    if (record["source_pointer_sha256"] != fingerprint(pointer)
            or record["folds"][fold]["lock_sha256"] != fingerprint(folder / "INPUT_LOCK.json")):
        raise ValueError("Frozen R1 input lock changed")
    ds, reader, identity, _ = bind_inputs(pointer, fold)
    lock = read_json(folder / "INPUT_LOCK.json")
    if any(lock[k] != v for k, v in identity.items()):
        raise ValueError("R1 input roles or RF views changed")
    if any(fingerprint(folder / name) != sha for name, sha in lock["files"].items()):
        raise ValueError("Frozen R1 point index changed")
    return ds, reader, lock
