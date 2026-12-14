"""Synthetic files exercise the registered reader, sampler and per-board remapping."""
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from a3_ultrasound import prafe_backwall_view as view
from a3_ultrasound import prafe_front_alignment as front
from a3_ultrasound import prafe_v196_data as data
from a3_ultrasound import prafe_v196_metrics as metrics
from a3_ultrasound.prafe_run import fingerprint, read_json, write_json


TWO = ("sim-oak", "sim-ash", "sim-elm", "sim-yew", "sim-fir", "sim-pine")
THREE = ("sim-cedar", "sim-birch", "sim-maple", "sim-lime")
PLATES = {name: 2 for name in TWO} | {name: 3 for name in THREE}
HISTORY = ("F3", "F4", "F5", "F1", "F2")


@pytest.fixture(autouse=True)
def simulated_names(monkeypatch):
    monkeypatch.setattr(data, "PLATES", PLATES)
    monkeypatch.setattr(metrics, "PLATES", PLATES)


def simulated_design():
    """Invent roles for ten artificial files. No private panel table or metadata."""
    cfg = dict(data.SETTINGS, panels={}, boards={}, missing_100_board=THREE[2])
    history = {}
    for j in range(4):
        history[TWO[j]] = history[THREE[j]] = HISTORY[j-1]
    history[TWO[4]] = history[TWO[5]] = HISTORY[3]
    for i, g in enumerate(data.GROUPS):
        val = [TWO[i]]
        if i < 4:
            val.append(THREE[(i+1) % 4])
            parent, closed = HISTORY[4], [TWO[4], TWO[5]]
        else:
            j = i - 3
            parent, closed = HISTORY[j], [TWO[j], THREE[j]]
        pool = [b for b in PLATES if b not in val + closed]
        unused = [pool.pop(1)] if i >= 4 else []
        cfg["panels"][g] = dict(parent=parent, fit=pool, val=val, closed=closed,
                                 unused_open=unused, draws=32)
        for b in val:
            cfg["boards"][b] = dict(score_panel=g, historical=history[b])
    cfg["design_sha256"] = {"panels.csv": data.panel_digest(cfg["panels"])}
    return data.validate_design(cfg)


def test_proposal_has_one_position_per_board_and_fixed_budget():
    cfg = simulated_design()
    assert len(cfg["boards"]) == 10 and cfg["epochs"] == 30
    for key, value in (("sealed", True), ("jitter", True), ("epochs", 3)):
        with pytest.raises(ValueError):
            data.validate_design(dict(cfg, **{key: value}))
    bad = deepcopy(cfg)
    bad["panels"]["G1"]["fit"][0] = TWO[4]
    with pytest.raises(ValueError):
        data.validate_design(bad)


def synthetic_registration(tmp_path, monkeypatch):
    """Generate a fully independent mock A registration, design and fit/score table."""
    cfg = simulated_design()
    tb = dict(_artifact_sha256="synthetic", rows=[])
    inputs = dict(normalization_divisor=131, sampling_rate_hz=200_000_000,
                  tail=dict(policy="nominal_fixed", quiet_floor_raw_units=3,
                            nominal_backwall_guard_us=.4, active_boundary_check_samples=4,
                            quiet_run_samples=5, quiet_guard_samples=3))
    catalog = dict(input_config=inputs, entities=[])
    env = SimpleNamespace(config=dict(inputs, window_halfwidth_samples=80))
    archive = {}
    sentinel, spans, shard_map, draw_count = [], {}, {}, {}
    n, length = 32, 960
    for j, (board, k) in enumerate(data.PLATES.items()):
        tau = [220.25, 401., 580.5][:k]
        tb["rows"].append(dict(board=board, selected_tau=tau, selected_bottom=700,
                               t_bottom=dict(median=700, iqr=1)))
        # Distinct rows, known integer shift, signed excursions and quiet residuals.
        rf = np.tile(np.array([1., -1.], np.float32), (n, length//2))
        rf[:, 45] = np.arange(n) + 2
        for t in tau:
            rf[:, int(t)-3:int(t)+4] = 40
        y = np.zeros((n, k), np.int8)
        y[:2**k] = list(product([0, 1], repeat=k))
        if board == cfg["missing_100_board"]:
            y[4] = 0
        mask = np.ones_like(y, bool)
        mask[-1, -1] = False
        a = dict(source_row=np.arange(n), offsets=length*np.arange(n), lengths=np.full(n, length),
                 y=y, label_mask=mask, design_y=y, design_mask=mask, eligible=mask.all(1),
                 xy=np.column_stack((np.arange(n), np.zeros(n))), quality=np.zeros(n))
        draw_count[board] = int(y.any(1).sum()*4)
        path = tmp_path / board
        path.mkdir()
        for key, x in dict(a, rf=rf.ravel()).items():
            np.save(path/(key + ".npy"), x)
        record = dict(entity=board, K=k, ordinal=j, layer_mm=1, group="mock", records=n,
                      index_dir=board, rf_path=board+"/rf.npy", pool_sha256=fingerprint(path/"rf.npy"))
        catalog["entities"].append(record)
        shard = dict(record, arrays=a, rf=rf.ravel())
        shard_map[board] = shard
        sentinel.append(dict(front.shard_identity(shard), t0=100,
                             rf_sample_sha256=front.front_content_sentinel(env, shard, 100)))
        lag = np.full(n, 2, np.int8)
        archive[f"b{j}_lag"] = lag
        idx = np.zeros(n, dtype=view.INDEX_DTYPE)
        idx["source_row"], idx["lag"] = a["source_row"], lag
        for key, shift in (("Z", 0), ("A", lag.astype(np.int64))):
            idx[key+"_start"], idx[key+"_length"] = view.source_spans(a["offsets"], a["lengths"], shift, 861)
        np.save(path/"span.npy", idx)
        spans[board] = dict(target_stop=861, index=board+"/span.npy", sha256=fingerprint(path/"span.npy"),
                            source_rf_sha256=fingerprint(path/"rf.npy"))
        fake = SimpleNamespace(entities=[board], shards=[shard])
        refs = np.column_stack((np.zeros(n, int), np.arange(n)))
        meta = data.metadata(fake, refs, np.ones(n, np.int64))
        stats = cfg["boards"][board]
        states = data.PRIMARY[k].split("/")
        neg, pos = [int(((y == np.array(list(s), int)).all(1) & mask.all(1)).sum()) for s in states]
        stats.update(rows=n, complete=n-1, negative=neg, positive=pos, sha256=data.historical_digest(meta, board))
    for p in cfg["panels"].values():
        p["draws"] = sum(draw_count[b] for b in p["fit"])
    signature = data.catalog_signature(catalog)
    write_json(tmp_path/"catalog.json", catalog)
    common = dict(catalog_signature=signature, timebase_sha256="synthetic")
    table = tmp_path/"offsets.npz"
    np.savez(table, **archive, metadata=json.dumps(dict(common, version=front.VERSION,
             input_support_policy=front.input_support_policy(env), boards=sentinel)))
    rf_file = tmp_path/"rf.json"
    write_json(rf_file, dict(common, version=view.VERSION, divisor=131, sampling_rate_hz=200_000_000,
               front_alignment_sha256=fingerprint(table), boards=spans,
               policy=dict(left_samples=40, backwall_half_width=60, post_window_samples=100, jitter_radius=4)))
    m6 = tmp_path/"m6.json"
    write_json(m6, dict(enable_m6=False, pre_exclude_front_end=None))
    folds, manifest = [], dict(catalog_signature=signature, folds={})
    for i, fold in enumerate(HISTORY):
        val = [b for b, info in cfg["boards"].items() if info["historical"] == fold]
        if i == 1:
            val.append(THREE[0])
        closed = [TWO[i], THREE[i]] if i < 4 else [TWO[4], TWO[5]]
        train = sorted(set(data.PLATES)-set(val)-set(closed))
        folds.append(dict(fold=fold, train=train, validation=val, test=closed))
        path = tmp_path/(fold+".npz")
        refs = np.array(list(product(range(len(val)), range(n))), dtype=np.int64)
        np.savez(path, refs=refs, weights=np.ones(len(refs), np.int64), entities=np.array(val))
        manifest["folds"][fold] = dict(sha256=fingerprint(path))
    write_json(tmp_path/"manifest.json", manifest)
    ptr = dict(configs={"A":{}}, config_sha256={"A":{}}, rf_manifest_sha256=fingerprint(rf_file))
    for f in folds:
        name = f["fold"]
        info = dict(protocol=view.DEVELOPMENT_PROTOCOL, outer_evaluation_permitted=False,
                    input_window_policy=dict(name="board_timebase", halfwidth_samples=80),
                    m1_fold=name, seeds=[23], normal_to_positive=3, model=data.model_settings(),
                    catalog=str(tmp_path/"catalog.json"), catalog_signature=signature,
                    m6_decision_path=str(m6), m6_decision_sha256=fingerprint(m6),
                    required_front_alignment=dict(manifest=str(table), mode="aligned", sha256=fingerprint(table)),
                    required_backwall_rf_view=dict(manifest=str(rf_file), variant="A", sha256=fingerprint(rf_file)),
                    validation_selection_root=str(tmp_path), folds=folds,
                    validation_manifest_sha256=fingerprint(tmp_path/"manifest.json"))
        config = tmp_path/(name+".json")
        write_json(config, info)
        ptr["configs"]["A"][name] = str(config)
        ptr["config_sha256"]["A"][name] = fingerprint(config)
    pointer = tmp_path/"INPUT.json"
    write_json(pointer, ptr)
    monkeypatch.setattr("a3_ultrasound.v16_protocol.load_v16_timebase", lambda _: tb)
    cfg["design_sha256"]["panels.csv"] = data.panel_digest(cfg["panels"])
    private = tmp_path/"simulation.json"
    write_json(private, data.validate_design(cfg))
    monkeypatch.setattr(data, "CONFIG", private)
    monkeypatch.setattr("a3_ultrasound.prafe_v196_report.CONFIG", private)
    assert data.design() == cfg
    monkeypatch.setattr(data, "design", lambda: cfg)
    return pointer, cfg


def test_real_reader_on_synthetic_files_and_no_sealed_open(tmp_path, monkeypatch):
    pointer, cfg = synthetic_registration(tmp_path, monkeypatch)
    root = tmp_path / "fixture"
    data.prepare_all(pointer, root)
    for g in data.GROUPS:
        ds, reader, val, lock = data.open_group(pointer, root, g)
        p = cfg["panels"][g]
        assert set(ds["fit"].entities) == set(p["fit"])
        assert set(ds["val"].entities) == set(p["val"])
        assert set(reader.indices) == set(p["fit"] + p["val"])
        assert len(lock["files"]) == 31 and lock["balance"] is not None
        assert lock["energy"]["settings"]["width"] == 7
        assert lock["energy"]["settings"]["noise_scale"] == pytest.approx(1/131)
        assert lock["identity"]["sealed_opened"] is False
        for board in p["fit"]:
            assert lock["train"][board]["states"]["1"*data.PLATES[board]]["total"] == 30
        b, a = data.batch_at(ds["val"], val["refs"], np.array([0]), reader, "cpu")
        assert a[0, 0] == 180.25 and b.length_mask.sum() == 821
        assert b.x_raw[0, 3].item() == pytest.approx(2/131)
        assert not val["reliable"][31, 1] and val["reliable"][31, 0]
    # The repeated original board has a unique scoring position and exact per-board digest.
    lock = read_json(root/"G4"/"LOCK.json")
    assert lock["identity"]["score_indices"][THREE[0]]["fold"] == HISTORY[-1]
    with (root/"G1"/"fit_05.npy").open("ab") as fh:
        fh.write(b"bad")
    with pytest.raises(ValueError, match="indices"):
        data.open_group(pointer, root, "G1")


def test_historical_row_and_weight_drift_fails_closed(tmp_path, monkeypatch):
    pointer, cfg = synthetic_registration(tmp_path, monkeypatch)
    # Make the two G1 closed pools physically unavailable. Neither may be opened.
    for name in cfg["panels"]["G1"]["closed"]:
        (tmp_path / name / "rf.npy").rename(tmp_path / name / "held.npy")
    ds, _, val, _ = data.bind(pointer, "G1")
    val["weight"][0] += 1
    with pytest.raises(ValueError, match="support"):
        data.check_score_rows(val, cfg, "G1")
    with pytest.raises(ValueError, match="fitting pool"):
        data.energy_from_fit(ds["val"], val["refs"], ds["val"].entities)
    cfg["panels"]["G1"]["closed"] = [TWO[0], TWO[1]]
    with pytest.raises(ValueError, match="parent"):
        data.bind(pointer, "G1")


def test_same_k_unscheduled_swap_rejected():
    bad = simulated_design()
    g = bad["panels"]["G5"]
    g["fit"][0], g["unused_open"][0] = g["unused_open"][0], g["fit"][0]
    with pytest.raises(ValueError, match="panel table"):
        data.validate_design(bad)


@pytest.mark.parametrize("role,part", [("fit", "rf"), ("val", "rf"), ("fit", "y"),
                                       ("fit", "label_mask"), ("fit", "xy")])
def test_changed_active_input_rejected_on_replay(tmp_path, monkeypatch, role, part):
    source, cfg = synthetic_registration(tmp_path, monkeypatch)
    folder = tmp_path / "support"
    data.prepare_all(source, folder)
    board = cfg["panels"]["G1"][role][0]
    selected = np.load(folder/"G1"/"fit_01.npy")
    assert ((selected[:, 0] == 0) & (selected[:, 1] == 1)).any()
    values = np.load(tmp_path/board/(part+".npy"), mmap_mode="r+")
    if part == "rf":
        values[960+330] += 12
    elif part == "y":
        assert values[1].tolist() == [0, 1]
        values[1] = [1, 0]
    elif part == "label_mask":
        values[1, 0] = False
    else:
        values[1, 0] += 1
    values.flush()
    del values
    with pytest.raises(ValueError, match="RF content|provenance"):
        data.open_group(source, folder, "G1")
