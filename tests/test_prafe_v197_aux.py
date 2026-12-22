"""CPU-only contracts for multi-position supervision and minimal timing jitter."""
from collections import Counter
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from a3_ultrasound import prafe_v196_r6 as r6, prafe_v196_r6_nf16 as nf16, prafe_v197_aux as aux
from a3_ultrasound.prafe_backwall_view import BackwallRFView, INDEX_DTYPE, LEFT


def _points(bank, labels, regions, axes=None, missing=None):
    active = torch.tensor([[j < len(s) for j in range(3)] for s in labels])
    y = torch.tensor([[int(c) for c in s]+[-1]*(3-len(s)) for s in labels])
    complete = active.clone()
    if missing is not None:
        complete[missing] = False
    z = torch.zeros(len(labels), 3, 96)
    z[torch.arange(len(labels)), :, axes if axes is not None else [0]*len(labels)] = 1.
    z.requires_grad_()
    loss = bank.loss(z, y, active, complete, torch.tensor(regions))
    return loss, z


def test_paired_auxiliary_targets_only_receive_anchor_gradient():
    bank = aux._Triplets("cpu")
    # I2: 110 needs 111 (+) and 100 (-). I3: 010 needs 010 (+) and 011 (-).
    initial, past = _points(bank, ["111", "100", "010", "011"], [0, 7, 4, 5], [1, 0, 1, 0])
    assert initial.item() == 0 and not initial.requires_grad
    loss, z = _points(bank, ["110", "010"], [8, 6])
    assert loss.item() == pytest.approx(1.1)
    for target in ("I2", "I3"):
        assert bank.report()[target]["count"] == 1
        assert bank.report()[target]["loss"] == pytest.approx(1.1)
    loss.backward()
    assert past.grad is None and not bank.bank[-1].requires_grad
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum(-1).ne(0).tolist() == [[False, True, False], [False, False, True]]


@pytest.mark.parametrize("prior,regions,anchor", [
    (["111", "100"], [8, 7], "110"),  # same positive region
    (["111", "100"], [0, 8], "110"),  # same negative region
    (["111", "101"], [0, 2], "110"),  # negative flips two bits
    (["011", "100"], [5, 7], "110"),  # different upstream
    (["11", "10"], [0, 7], "110"),    # different K
    (["110", "111"], [1, 0], "110"),  # double obstruction never forces I3 apart
    (["010", "000"], [4, 1], "010"),  # normal negative is ineligible
    (["111", "100"], [-1, 7], "110"), # unavailable region
])
def test_exclusions(prior, regions, anchor):
    bank = aux._Triplets("cpu")
    _points(bank, prior, regions)
    loss, _ = _points(bank, [anchor], [8])
    assert loss.item() == 0
    assert all(t == dict(count=0, loss=None) for t in bank.report().values())


def test_complete_only_and_no_same_batch_future_rows():
    bank = aux._Triplets("cpu")
    _points(bank, ["110", "111", "100"], [8, 0, 7])
    assert bank.report()["I2"]["count"] == 0
    _points(bank, ["110", "110"], [8, -1], missing=(0, 1))
    assert bank.report()["I2"]["count"] == 0
    _points(bank, ["110"], [8])
    assert bank.report()["I2"]["count"] == 1


def test_fifo_eviction_and_k2_positive():
    bank = aux._Triplets("cpu")
    _points(bank, ["11", "10"], [5, 7])
    _points(bank, ["11"], [2])
    assert bank.report()["I2"]["count"] == 1 and bank.report()["I3"]["count"] == 0
    for _ in range(16):
        _points(bank, ["01"]*16, [12]*16)
    assert len(bank.bank[0]) == 256 and (bank.bank[2] == 12).all()
    _points(bank, ["11"], [3])
    assert bank.report()["I2"]["count"] == 1


def test_jitter_frequency_and_edges():
    n = 100_000
    lag = np.zeros(n, dtype=np.int64)
    def sample(lag, length):
        return aux._sample_shifts(np.random.default_rng(23), lag, np.full(n, length), LEFT+50)
    signs = sample(lag, LEFT+51)
    assert set(signs) == {-1, 0, 1}
    assert all(abs(np.mean(signs == sign)-.125) < .005 for sign in (-1, 1))
    assert set(sample(lag-LEFT, 51)) == {0, 1}
    assert set(sample(lag, LEFT+50)) == {0, -1}
    assert not sample(lag-LEFT, 50).any()


def test_short_tail_jitter_translates_exact_original_span(monkeypatch):
    reader = BackwallRFView.__new__(BackwallRFView)
    reader.variant = "A"
    reader.manifest = dict(boards={"demo": {"target_stop": 769}}, divisor=1)
    index = np.zeros(2, dtype=INDEX_DTYPE)
    index["A_start"] = [LEFT, LEFT+1000]
    index["A_length"] = 765-LEFT
    reader.indices = {"demo": index}
    shard = dict(entity="demo", rf=np.arange(2000, dtype=np.float32),
                 arrays=dict(offsets=np.array([0, 1000]), lengths=np.array([765, 765])))
    ds = SimpleNamespace(training=True, shards=[shard], refs=np.array([[0, 0], [0, 1]]),
                         config=dict(window_halfwidth_samples=80))
    batch, anchors = aux.r1.smoke_batch()
    args = (ds, [0, 1], batch, anchors+LEFT)
    original, fixed = reader.apply(*args)
    shifts, shortened = Counter(), []
    shifted = aux._shifted_reader(reader, 2, shifts, shortened)
    moved, actual = shifted.apply(*args)
    assert shifts == {-1: 1, 0: 1}
    assert (moved.x_raw[:, 0]-original.x_raw[:, 0]).tolist() == [-1, 0]
    assert moved.length_mask.sum(1).tolist() == [725, 725]
    assert torch.equal(moved.length_mask, original.length_mask)
    assert torch.equal(moved.interface_meta, original.interface_meta)
    assert torch.equal(actual, fixed) and shortened == [2]
    assert torch.equal(moved.x_raw[0, :725], original.x_raw[0, :725]-1)
    assert not moved.x_raw[~original.length_mask].any()
    monkeypatch.setattr(aux, "_sample_shifts", lambda *args: np.array([1, 0]))
    with pytest.raises(ValueError, match="support"):
        shifted.apply(*args)


def test_jitter_changes_training_rf_only_and_preserves_anchors():
    reader = BackwallRFView.__new__(BackwallRFView)
    reader.variant = "A"
    reader.manifest = dict(boards={"demo": {"target_stop": LEFT+560}}, divisor=1)
    index = np.zeros(2, dtype=INDEX_DTYPE)
    index["A_start"] = [LEFT, LEFT+1000]
    index["A_length"] = 560
    reader.indices = {"demo": index}
    shard = dict(entity="demo", rf=np.arange(2000, dtype=np.float32),
                 arrays=dict(offsets=np.array([0, 1000]), lengths=np.array([1000, 1000])))
    ds = SimpleNamespace(training=True, shards=[shard], refs=np.array([[0, 0], [0, 1]]),
                         config=dict(window_halfwidth_samples=80))
    batch, anchors = aux.r1.smoke_batch()
    args = (ds, [0, 1], batch, anchors+LEFT)
    original, fixed = reader.apply(*args)
    shifts = Counter()
    for epoch in range(1, 11):
        shifted = aux._shifted_reader(reader, epoch, shifts, [])
        moved, actual = shifted.apply(*args)
        replay, _ = aux._shifted_reader(reader, epoch, Counter(), []).apply(*args)
        assert torch.equal(actual, fixed) and torch.equal(moved.x_raw, replay.x_raw)
        delta = moved.x_raw-original.x_raw
        assert torch.equal(delta, delta[:, :1].expand_as(delta)) and delta.abs().max() <= 1
    assert sum(shifts.values()) == 20 and shifts[0] < 20
    ds.training = False
    held, _ = shifted.apply(*args)
    assert torch.equal(held.x_raw, original.x_raw) and sum(shifts.values()) == 20


def test_aux_state_breakdown_one_sided_and_satisfied_margin():
    bank = aux._Triplets("cpu")
    _, past = _points(bank, ["010", "011", "11", "10"], [4, 5, 1, 2], [1, 0, 1, 0])
    # Two 010 anchors match at I3, but the second already meets the margin.
    # 011 has only a same-region positive and cannot serve as an I3 anchor.
    loss, z = _points(bank, ["010", "010", "011", "11"], [6, 6, 5, 3], [0, 1, 0, 0])
    assert loss.item() == pytest.approx(2.2/3)
    loss.backward()
    assert past.grad is None
    assert z.grad.abs().sum(-1).ne(0).tolist() == [
        [False, False, True], [False, False, False], [False, False, False], [False, True, False]]
    detail = bank.breakdown()
    assert detail["K3"]["I3"]["010"] == dict(count=2, hinge_positive=1, target=0)
    assert detail["K3"]["I3"]["011"] == dict(count=0, hinge_positive=0, target=1)
    assert detail["K2"]["I2"]["11"] == dict(count=1, hinge_positive=1, target=1)
    assert "I3" not in detail["K2"]
    assert bank.report()["I3"]["count"] == 2
    assert bank.report()["I3"]["loss"] == pytest.approx(.55)
    for target in ("I2", "I3"):
        rows = [r for block in detail.values() for r in block.get(target, {}).values()]
        assert sum(r["count"] for r in rows) == bank.report()[target]["count"]
        assert sum(r["hinge_positive"] for r in rows) == 1


def _fixture(monkeypatch):
    net, opt = nf16.network("A", 0., "cpu", mode="where")
    batch, anchors = aux.r1.smoke_batch()
    refs = np.column_stack((np.zeros(18, dtype=np.int64), np.arange(18)))
    labels = ["111", "100", "010", "011"]*4 + ["110", "010"]
    regions = np.array([0, 7, 4, 5]*4+[8, 6], dtype=np.int64)
    y = np.array([list(map(int, s)) for s in labels])
    meta = dict(y=y, reliable=np.ones_like(y, bool), interface=np.ones_like(y, bool),
                board=np.array(["a"]*18))
    monkeypatch.setattr(aux.data, "metadata", lambda *args: meta)
    def make_batch(ds, refs, ids, reader, device):
        take = torch.ones(len(ids), dtype=torch.long)
        item = replace(batch, **{k: v[take] for k, v in vars(batch).items() if isinstance(v, torch.Tensor)})
        return replace(item, y=torch.as_tensor(y[ids])), anchors[take]
    monkeypatch.setattr(aux.r1, "batch_at", make_batch)
    return (net, opt, SimpleNamespace(training=True), SimpleNamespace(variant="A"), refs), regions, meta


def test_epoch_ema_partial_batch_reset_and_forward_boundary(monkeypatch):
    args, regions, _ = _fixture(monkeypatch)
    net = args[0]
    ema = r6.make_ema(net)
    original, update = net.read, r6._update_ema
    expected, calls = ema.local.weight.clone(), []
    def read(batch, anchors):
        assert batch.y is None and batch.label_mask is None
        return original(batch, anchors)
    def count_update(held, source):
        expected.lerp_(source.local.weight.detach(), .001)
        calls.append(1)
        update(held, source)
    monkeypatch.setattr(net, "read", read)
    monkeypatch.setattr(r6, "_update_ema", count_update)
    for epoch in (1, 2):
        result = aux.fit_epoch(*args, epoch, "aux", "cpu", ema, regions=regions)
        json.dumps(result, allow_nan=False)
        assert result["steps"] == 2 and result["audit"]["records"] == 18
        assert result["by_board"]["a"]["records"] == 18
        assert result["aux"]["I2"]["count"] == result["aux"]["I3"]["count"] == 1
        assert result["aux_by_state"]["K3"]["I3"]["010"]["count"] == 1
        assert result["aux_by_state"]["K3"]["I2"]["110"]["count"] == 1
        assert torch.equal(ema.local.weight, expected) and len(calls) == 2*epoch
        assert not ema.training and torch.isfinite(net.local.weight.grad).all()


def test_aux_no_pairs_matches_base_and_rejects_bad_metadata(monkeypatch):
    args, regions, meta = _fixture(monkeypatch)
    base, _, _ = _fixture(monkeypatch)
    ema = r6.make_ema(args[0])
    out = aux.fit_epoch(*args, 1, "aux", "cpu", ema, regions=np.full_like(regions, -1))
    raw = aux.fit_epoch(*base, 1, "base", "cpu", r6.make_ema(base[0]))
    assert out["loss"] == out["bce"] == raw["loss"]
    assert all(torch.equal(p, q) for p, q in zip(args[0].parameters(), base[0].parameters()))
    for bad in (regions[:-1], regions.astype(float), None):
        with pytest.raises(ValueError, match="regions"):
            aux.fit_epoch(*args, 2, "aux", "cpu", ema, regions=bad)
    monkeypatch.setattr(aux.data, "metadata", lambda *args: meta)
    meta["reliable"][0, 2] = False
    with pytest.raises(ValueError, match="Partial"):
        aux.fit_epoch(*args, 2, "aux", "cpu", ema, regions=regions)
    meta["reliable"][0, 2] = True
    meta["y"][0, 1] = 0
    with pytest.raises(ValueError, match="out of order"):
        aux.fit_epoch(*base, 2, "aux", "cpu", r6.make_ema(base[0]), regions=regions)


def test_shift_epoch_uses_real_span_counts_and_restores_reader(monkeypatch):
    args, _, _ = _fixture(monkeypatch)
    net, opt, ds, _, refs = args
    reader = BackwallRFView.__new__(BackwallRFView)
    reader.variant = "A"
    reader.manifest = dict(boards={"a": {"target_stop": LEFT+560}}, divisor=1)
    index = np.zeros(len(refs), dtype=INDEX_DTYPE)
    offsets = np.arange(len(refs))*1000
    index["A_start"] = offsets+LEFT
    index["A_length"] = 560
    reader.indices = {"a": index}
    shard = dict(entity="a", rf=np.tile(np.arange(1000, dtype=np.float32), len(refs)),
                 arrays=dict(offsets=offsets, lengths=np.full(len(refs), 1000)))
    ds.shards, ds.config, ds.refs = [shard], dict(window_halfwidth_samples=80), refs
    make_batch = aux.r1.batch_at
    shifts = Counter()

    def shifted_batch(dataset, refs, ids, view, device):
        batch, anchor = make_batch(dataset, refs, ids, view, device)
        moved, fixed = view.apply(dataset, ids, batch, anchor+LEFT)
        shifts.update((moved.x_raw[:, 0]-LEFT).tolist())
        return moved, fixed

    monkeypatch.setattr(aux.r1, "batch_at", shifted_batch)
    row = aux.fit_epoch(net, opt, ds, reader, refs, 1, "shift", "cpu", r6.make_ema(net))
    assert row["jitter"] == dict(shifts) and 0 < shifts[0] < len(refs)
    assert row["shortened"] == 0 and row["steps"] == 2 and row["audit"]["records"] == 18
    assert "intervals" not in vars(reader)
    json.dumps(row, allow_nan=False)
