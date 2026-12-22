"""CPU, generated labels and synthetic predictions. No RF, archive or GPU."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from a3_ultrasound import prafe_v197_run as run


def synthetic(names):
    shards, refs = [], []
    for i, board in enumerate(names):
        k = run.fit.data.PLATES[board]
        abnormal = np.arange(1, 2**k)
        code = np.r_[abnormal, np.zeros(3*len(abnormal), dtype=int)]
        y = ((code[:, None] >> np.arange(k-1, -1, -1)) & 1).astype(np.int8)
        a = dict(source_row=np.arange(len(y)), y=y, label_mask=np.ones_like(y, dtype=bool))
        shards.append(dict(K=k, arrays=a))
        refs.extend((i, j) for j in range(len(y)))
    ds = SimpleNamespace(entities=names, shards=shards)
    indices = np.random.default_rng(23).permutation(np.array(refs))
    return ds, indices


@pytest.fixture()
def example():
    roles = run.design(run.CONFIG)["groups"]["G1"]
    train, refs = synthetic(roles["fit6"])
    score, target = synthetic(roles["score"])
    val = run.fit.data.metadata(score, target, np.ones(len(target)))
    val["refs"] = target
    draws = [np.roll(refs, i, axis=0) for i in range(30)]
    panel = dict(fit=roles["fit6"], val=roles["score"])
    lock = dict(identity=dict(panel=panel, sealed_opened=False))
    return roles, (dict(fit=train, val=score), SimpleNamespace(variant="A"), val, draws, lock)


def test_plan_and_disabled_execution(capsys):
    run.main([])
    result = json.loads(capsys.readouterr().out)
    assert len(result["groups"]) == 6 and len(result["arms"]) == 8
    assert result["run_authorized"] is False
    with pytest.raises(ValueError, match="authorization"):
        run.main(["fit", "--arm", "I_CNR", "--group", "G1", "--execute"])


@pytest.mark.parametrize("section,key", [("early_stopping", "patience"), ("early_stopping", "weights"),
                                         ("early_stopping", "require_qualified_before_patience"),
                                         ("aux", "weight"), ("shift", "max_points"), ("arms", "I_CNR")])
def test_unregistered_settings(tmp_path, section, key):
    spec = run.read_json(run.CONFIG)
    del spec[section][key]
    path = tmp_path/"trial.json"
    run.publish(path, spec)
    with pytest.raises(ValueError, match="settings"):
        run.design(path)


def test_roles_and_hash(tmp_path):
    spec = run.read_json(run.CONFIG)
    path = tmp_path/"trial.json"
    spec["run_authorized"] = True
    run.publish(path, spec)
    with pytest.raises(ValueError, match="authorization"):
        run.main(["fit", "--config", str(path)])
    with pytest.raises(ValueError, match="hash"):
        run.main(["fit", "--config", str(path), "--execute", "--config-sha256", "0"*64])
    spec["groups"]["G1"]["fit4"][0] = spec["groups"]["G1"]["score"][0]
    run.publish(path, spec)
    with pytest.raises(ValueError, match="roles"):
        run.design(path)


def test_partition(example):
    group, bound = example
    ds, _, _, draws, _ = bound
    train, cal = run.partition(bound, group)
    names = np.array(ds["fit"].entities)
    assert set(cal["board"]) == set(group["cal"])
    hold = np.isin(names[draws[0][:, 0]], group["cal"])
    assert np.array_equal(draws[0][hold], cal["refs"])
    for old, current in zip(draws, train, strict=True):
        take = np.isin(names[old[:, 0]], group["fit4"])
        assert np.array_equal(old[take], current)
    bad = deepcopy(group)
    bad["cal"][0] = group["fit4"][0]
    with pytest.raises(ValueError, match="roles"):
        run.partition(bound, bad)
    pos = np.flatnonzero(hold)
    draws[0][pos[0]] = draws[0][pos[1]]
    with pytest.raises(ValueError, match="Repeated"):
        run.partition(bound, group)


def test_regions(example, tmp_path):
    group, bound = example
    ds = bound[0]["fit"]
    train, _ = run.partition(bound, group)
    p = tmp_path/"G1.npz"
    arrays = {b: np.arange(len(shard["arrays"]["y"]), dtype=np.int64)+100*i
              for i, (b, shard) in enumerate(zip(ds.entities, ds.shards)) if b in group["fit4"]}
    np.savez(p, **arrays)
    group["region_sha256"] = run.fingerprint(p)
    regions = run.load_regions(p, group, ds)
    for refs in train[:2]:
        aligned = run.aligned_regions(regions, refs)
        assert np.array_equal(aligned, 100*refs[:, 0]+refs[:, 1])
    with pytest.raises(ValueError, match="outside fit4"):
        run.aligned_regions(regions, bound[3][0])
    np.savez(p, **dict(arrays, other=np.arange(1)))
    with pytest.raises(ValueError, match="Changed region"):
        run.load_regions(p, group, ds)
    group["region_sha256"] = run.fingerprint(p)
    with pytest.raises(ValueError, match="Unexpected"):
        run.load_regions(p, group, ds)


def test_equal_weight_and_full_i3_reporting(example):
    group, bound = example
    _, cal = run.partition(bound, group)
    score = (2*cal["y"] - 1).astype(float)
    third = cal["interface"][:, 2]
    # Flip the two occluded states and make a false positive on 010.
    flip = third & ((cal["y"][:, :2] == 1).all(1) | (cal["y"] == [0, 1, 0]).all(1))
    score[flip, 2] *= -1
    report = run.board_report(cal, score, cal["interface"])
    monitor = run.monitor(report)
    assert monitor["i2"] == 1. and monitor["i3"] == pytest.approx(5/6)
    assert monitor["score"] == pytest.approx(11/12)
    b = next(row for row in report.values() if row["K"] == 3)
    assert b["rates"]["110/111_fpr"]["value"] == b["rates"]["110/111_fnr"]["value"] == 1.
    del b["pairs"]["010/011"]
    with pytest.raises(ValueError, match="Missing inner I3"):
        run.monitor(report)


def test_selector_limits():
    s = run.Selector()
    s.observe(1, .8, .02, .02)
    s.observe(2, .9, .02001, 0.)
    s.observe(3, .9, 0., .02001)
    s.observe(4, .802, .02, .02)
    assert s.selected == 1
    for e in range(5, 31):
        s.observe(e, .8+.003*e, 0., 0.)
        assert s.stopped == (e == 30)
    assert s.selected == 30


@pytest.mark.parametrize("value", [False, 1])
def test_patience_policy_is_mandatory(tmp_path, value):
    spec = run.read_json(run.CONFIG)
    spec["early_stopping"]["require_qualified_before_patience"] = value
    path = tmp_path/"config.json"
    run.publish(path, spec)
    with pytest.raises(ValueError, match="settings"):
        run.design(path)


def test_prequalification_still_validates():
    s = run.Selector()
    with pytest.raises(ValueError, match="Invalid selection"):
        s.observe(1, float("nan"), 1., 1.)
    for epoch in range(1, 15):
        s.observe(epoch, .95, .021, .01)
        assert s.stale == 0 and s.selected is None and not s.stopped


@pytest.mark.parametrize("first_qualified,stop", [(None, 30), (1, 12), (15, 20)])
def test_epoch_lock_and_replay(monkeypatch, tmp_path, example, first_qualified, stop):
    group, bound = example
    ds, reader, val, *_ = bound
    train, cal = run.partition(bound, group)
    key = dict(run_id="synthetic", roles=group, arm=run.ARMS["I_AUX"], mode="where")
    bank = {i: np.arange(len(shard["arrays"]["y"]), dtype=np.int64)
            for i, shard in enumerate(ds["fit"].shards) if ds["fit"].entities[i] in group["fit4"]}

    def build(*args, **kwargs):
        net = torch.nn.Linear(1, 1)
        return net, torch.optim.SGD(net.parameters(), lr=.01)

    def one(net, opt, dataset, source, refs, epoch, variant, device, ema, *, regions):
        assert variant == "aux" and np.array_equal(regions, refs[:, 1])
        assert dataset is ds["fit"] and source is reader and not ema.training
        with torch.no_grad():
            net.weight.fill_(epoch)
            ema.weight.fill_(-epoch)
        return dict(epoch=epoch, steps=(len(refs)+15)//16, by_board=dict.fromkeys(group["fit4"]))

    def inner(ema, dataset, source, meta, device):
        assert meta is cal and dataset is ds["fit"] and ema.weight.item() < 0
        score = (2*cal["y"] - 1).astype(float)
        if first_qualified is None or -ema.weight.item() < first_qualified:
            score[:, 0] = 1.
        return score

    checked = []

    def held(net, dataset, source, meta, device):
        assert meta is val and dataset is ds["val"]
        assert run.read_json(tmp_path/"selection.json")["status"] == "SELECTED"
        checked.append(net.weight.item())
        return (2*val["y"]-1).astype(float), np.ones((len(val["y"]), 16))

    monkeypatch.setattr(run, "network", build)
    monkeypatch.setattr(run.aux, "fit_epoch", one)
    monkeypatch.setattr(run.fit, "predict", inner)
    monkeypatch.setattr(run.r6, "predict_with_gain", held)
    lock = run.train(tmp_path, key, ds["fit"], reader, train, cal, bank, "cpu")
    assert lock["epochs"] == stop and len(lock["checkpoints"]) == stop
    assert not checked
    if first_qualified is None:
        assert lock["status"] == "FAILED_GUARD" and lock["selector"]["selected"] is None
        with pytest.raises(ValueError, match="selection"):
            run.score(tmp_path, lock, ds["val"], reader, val, "cpu")
        assert not checked and not (tmp_path/"ema.npz").exists()
        return
    assert lock["selector"]["selected"] == first_qualified
    run.score(tmp_path, lock, ds["val"], reader, val, "cpu")
    assert checked == [-first_qualified, first_qualified]
    assert set(run.read_json(tmp_path/"reports.json")) == {"raw", "ema"}
    for weight in ("raw", "ema"):
        with np.load(tmp_path/(weight+".npz")) as data:
            assert all(np.array_equal(data[k], val[k]) for k in (*run.META, "refs"))
            assert np.array_equal(data["score"], data["T0"])
    with (tmp_path/f"e{first_qualified:02d}.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        run.score(tmp_path, lock, ds["val"], reader, val, "cpu")
    assert len(checked) == 2


@pytest.mark.parametrize("arm", ["I_AUX", "R_NOGAIN", "T_CNR"])
def test_real_fit_and_monitor_on_generated_traces(monkeypatch, example, arm):
    from dataclasses import replace

    roles, bound = example
    dataset = bound[0]["fit"]
    dataset.training = True
    draws, cal = run.partition(bound, roles)
    batch, anchors = run.r1.smoke_batch()

    def synthetic_batch(ds, refs, ids, reader, device):
        selected = refs[ids]
        meta = run.fit.data.metadata(ds, selected, np.ones(len(ids)))
        take = torch.from_numpy(meta["interface"][:, 2].astype(np.int64))
        fields = {k: v[take] for k, v in vars(batch).items() if isinstance(v, torch.Tensor)}
        fields["y"] = torch.tensor(meta["y"], dtype=torch.long).masked_fill(~fields["interface_mask"], -1)
        return replace(batch, **fields), anchors[take]

    monkeypatch.setattr(run.r1, "batch_at", synthetic_batch)
    config = run.ARMS[arm]
    net, opt = run.network(config["backbone"], config["mechanism"], "cpu", mode="where")
    ema = run.r6.make_ema(net)
    # Synthetic region codes only. Deliberately do not pass any regions to prediction.
    opts = {"regions": np.arange(len(draws[0]), dtype=np.int64)} if arm == "I_AUX" else {}
    audit = run.aux.fit_epoch(net, opt, dataset, bound[1], draws[0], 1,
                              config["variant"], "cpu", ema, **opts)
    assert set(audit["by_board"]) == set(roles["fit4"])
    json.dumps(audit, allow_nan=False)
    logits = run.fit.predict(ema, dataset, bound[1], cal, "cpu")
    result = run.monitor(run.board_report(cal, logits, cal["interface"]))
    assert 0 <= result["score"] <= 1
