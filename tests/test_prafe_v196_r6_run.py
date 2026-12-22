import json
from types import SimpleNamespace

import numpy as np
import pytest

from a3_ultrasound import prafe_v196_r6_cal as cal
from a3_ultrasound import prafe_v196_r6_run as run


def panel():
    codes = ["00","01","10","11","000","001","010","011","100","110","101","111"]
    k = np.array(list(map(len, codes)))
    y = np.array([list(v.ljust(3, "0")) for v in codes], dtype=np.int8)
    interface = np.arange(3) < k[:, None]
    meta = dict(y=y, board=k, interface=interface, reliable=interface.copy(),
                row=np.arange(len(k)), weight=np.ones(len(k)))
    gain = np.ones((len(k),16))
    gain[[3,9,11]] += .4
    z = np.where(y, 1., -1.)
    z[[3,9,11],1] = -2.
    return meta, z, gain


def test_rules():
    meta, z, gain = panel()
    result = cal.calibrate(meta, z, gain)
    rules = result["rules"]
    assert not result["failures"] and set(rules) == {"T0","T1","T2","T3"}
    assert rules["T2"]["cal_ba"] == 1 and rules["T2"]["beta"] < 0
    assert rules["T1"]["cal_ba"] == .5
    assert rules["T3"]["cal_ba"] == 1
    json.dumps(result, allow_nan=False)
    for name, rule in rules.items():
        new = cal.correct(z, gain, meta["interface"], rule)
        np.testing.assert_array_equal(new[:, [0,2]], z[:, [0,2]])
        if name in ("T2", "T3"):
            np.testing.assert_array_equal(new[:,1] > 0, meta["y"][:,1])
    assert np.array_equal(cal.correct(z, gain, meta["interface"], rules["T0"]), z)


def test_invalid_and_unavailable():
    meta, z, gain = panel()
    z[0,0] = 1.
    result = cal.calibrate(meta, z, gain)
    assert set(result["rules"]) == {"T0"} and set(result["failures"]) == {"T1","T2","T3"}
    gain[0,0] = np.nan
    with pytest.raises(ValueError):
        cal.calibrate(meta, z, gain)
    meta, z, gain = panel()
    meta["row"][1] = 0
    with pytest.raises(ValueError):
        cal.calibrate(meta, z, gain)


def test_exact_ties_and_fpr():
    # One other-slot false alarm exhausts 1/50. It can overlap an I2 error.
    codes = np.r_[np.zeros(50), 2, 3]
    score = np.r_[np.full(49,-2.), 4., 0., 1.]
    other = np.arange(len(score)) == 49
    assert cal._intercept(score, codes, other, [(2,3)])[:2] == (0., 1.)
    score[-1] = 0.
    assert cal._intercept(score, codes, other, [(2,3)])[:2] == (0., .5)


def test_design():
    spec = run.design()
    rows = spec["runs"]
    assert len({r["run_id"] for r in rows}) == len(rows) == 36
    assert sum(int(r["steps_total"]) for r in rows) == 4842660
    for group, info in spec["groups"].items():
        selected = [r for r in rows if r["group"] == group]
        assert len(selected) == 6
        assert not set(info["score"]) & set(info["fit6"])
        assert sorted(info["fit4"] + info["cal"]) == sorted(info["fit6"])
        for r in selected:
            assert (r["stage"] == "J6") == (r["shift_probability"] == .5)
            assert (r["stage"] == "D6") == (r["dropout"] == .1)
            assert not (r["dropout"] and r["shift_probability"])
            assert r["ema_decay"] == .999


@pytest.mark.parametrize("dtype", [np.float32, np.int8])
def test_partition(dtype, monkeypatch):
    meta, _, _ = panel()
    names = list("abcdef")
    shards = []
    for n in [2,3]:
        y = meta["y"][meta["board"] == n,:n]
        arrays = dict(eligible=np.ones(len(y),bool), label_mask=np.ones_like(y, bool),
                      source_row=np.arange(len(y)), y=y)
        shards.append(dict(K=n, arrays=arrays))
    data = SimpleNamespace(entities=names, shards=shards+[shards[0]]*4)
    refs = np.column_stack((np.arange(6), np.zeros(6,int)))
    bound = ({"fit":data}, SimpleNamespace(variant="A"), {"board":["g"]},
             [refs]*30, {"identity":{"panel":{"fit":names}}})
    info = dict(fit6=names, fit4=names[2:], cal=names[:2], score=["g"],
                support={b:{format(i,f"0{n}b"):1 for i in range(2**n)}
                         for b,n in zip(names,(2,3))})
    row = dict(fit="c d e f", calibration="a b", stage="C4", draws_per_epoch=4)
    original = run.r4.data.metadata
    def metadata(*args):
        out = original(*args)
        out["y"] = out["y"].astype(dtype)
        return out
    monkeypatch.setattr(run.r4.data, "metadata", metadata)
    train, held = run.partition(bound, info, row)
    assert len(held["refs"]) == 12 and all(set(x[:,0]) == {2,3,4,5} for x in train)
    with pytest.raises(ValueError):
        run.partition(bound, info, dict(row, calibration="a c"))

@pytest.mark.parametrize("stage", ["J6", "D6"])
def test_epoch_boundary_resume(tmp_path, monkeypatch, stage):
    import torch
    from a3_ultrasound import prafe_v196_r6 as core

    def network(arm, dropout, device):
        torch.manual_seed(23)
        net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(dropout))
        return net, torch.optim.AdamW(net.parameters())

    def step(net, opt, dataset, reader, refs, epoch, factors, device, ema):
        assert factors == (("shift",) if stage == "J6" else ())
        offset = 0
        if factors:
            rng = np.random.default_rng(np.random.SeedSequence([23,epoch,0x19606]))
            offset = int(core._sample_shifts(rng, np.zeros(1,int), np.full(1,500), 300)[0])
        opt.zero_grad()
        loss = net(torch.rand(4, 2) + offset).square().mean()
        loss.backward()
        opt.step()
        core._update_ema(ema, net)
        return dict(loss=float(loss.detach()), steps=1, epoch=epoch)

    monkeypatch.setattr(core, "network", network)
    monkeypatch.setattr(core, "fit_epoch", step)
    key = {"row":dict(run_id="synthetic", model="G-Key", dropout=(.1 if stage == "D6" else 0), stage=stage, steps_total=30)}
    args = (key, ({"fit":None}, None), [None]*30)
    full, part = tmp_path/"whole", tmp_path/"restart"
    full.mkdir()
    part.mkdir()
    run.train(full, *args, False, "cpu")
    import shutil
    for e in range(1, 14):
        shutil.copy2(full/f"e{e:02}.pt", part)
    with pytest.raises(ValueError):
        run.train(part, {"row":dict(key["row"], run_id="incompatible")}, args[1], args[2], True, "cpu")
    run.train(part, *args, True, "cpu")
    first, second = [torch.load(p/"e30.pt", weights_only=True) for p in (full, part)]
    for tag in ("model", "ema"):
        for k,v in first[tag].items():
            assert torch.equal(v, second[tag][k])
    assert first["history"] == second["history"]
    assert torch.equal(first["rng"]["torch"], second["rng"]["torch"])
    for idx, state in first["optimizer"]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, second["optimizer"]["state"][idx][name])


def test_intercept_matches_brute_force():
    rng = np.random.default_rng(23)
    for _ in range(12):
        code = np.repeat([0,4,6,5,7], [100,4,8,7,3])
        score = rng.integers(-3,4,len(code)).astype(float)
        other = np.arange(len(code)) == 0
        pairs = [(4,6), (5,7)]
        t, value, _ = cal._intercept(score, code, other, pairs)
        brute = []
        for x in np.unique(np.r_[score,0.,np.nextafter(score.min(),-np.inf)]):
            if ((other | (score > x))[code == 0]).mean() > .02:
                continue
            ba = sum(((score[code==n] <= x).mean() + (score[code==p] > x).mean())/2
                     for n,p in pairs)
            brute.append((ba, x))
        best = max(v for v,_ in brute)
        assert value == pytest.approx(best)
        assert t == min((x for v,x in brute if v >= best-1e-12), key=lambda x:(abs(x),x))

def test_summary_requires_every_arm_and_matching_reports(tmp_path):
    from a3_ultrasound.prafe_v196_metrics import PLATES
    root = tmp_path/"outputs"
    root.mkdir()
    spec = run.design()
    by_group = {}
    for g, group in spec["groups"].items():
        path = tmp_path/g/"predictions"
        path.mkdir(parents=True)
        report = {}
        for board in group["score"]:
            size = PLATES[board]
            meta, z, _ = panel()
            mask = meta["interface"].sum(1) == size
            if board == spec["groups"]["G1"]["score"][-1]:
                mask &= ~(meta["y"] == [1,0,0]).all(1)
            meta = {k:v[mask] for k,v in meta.items()}
            meta["board"] = np.array([board]*len(meta["row"]))
            report.update(run.board_report(meta, z[mask], meta["interface"]))
        by_group[g] = report
        for name in ("A.json", "G.json"):
            run.publish(path/name, report)
            group["baseline"][name] = run.fingerprint(path/name)
    for row in spec["runs"]:
        folder = root/row["run_id"]
        folder.mkdir()
        reports = {w+"_"+t:by_group[row["group"]] for w in row["score_weights"].split()
                   for t in row["decisions"].split()}
        failures = {}
        if row["stage"] == "C4" and row["group"] == "G2":
            reports.pop("raw_T2")
            failures["T2"] = "synthetic unsupported"
        run.publish(folder/"reports.json", reports)
        run.publish(folder/"DONE.json", dict(key=dict(row=row, design=run.DIGEST),
                    failures=failures, outputs={"reports.json":run.fingerprint(folder/"reports.json")}))
    result = run.summarize(root, tmp_path, spec)
    json.dumps(result, allow_nan=False)
    assert len(result["comparisons"]) == 21
    assert result["comparisons"]["C4_G-P_raw_T2_vs_C4_G-P_raw_T1"]["status"] == "INCOMPLETE"
    assert not result["comparisons"]["D6_G-Key_raw_T0_vs_F6_G-Key_raw_T0"]["passed"]
    run.publish(folder/"reports.json", {})
    with pytest.raises(ValueError):
        run.summarize(root, tmp_path, spec)
