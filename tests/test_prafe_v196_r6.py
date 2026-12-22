from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from a3_ultrasound import prafe_v196_r4 as r4
from a3_ultrasound import prafe_v196_r4_fit as fit4
from a3_ultrasound import prafe_v196_r6 as r6
from a3_ultrasound.models.prafe_v196 import signed_segments
from a3_ultrasound.prafe_backwall_view import BackwallRFView, INDEX_DTYPE, LEFT


@pytest.mark.parametrize("arm", ["G-Key", "G-P"])
def test_pooling_and_r4_weights(arm):
    batch, anchors = r4.r1.smoke_batch()
    net, opt = r6.network(arm, 0, "cpu", mode="where")
    old, _ = r4.network("G", "G", "where", "cpu")
    a, _ = r6.network("A", 0, "cpu", mode="where")
    assert all(torch.equal(old.state_dict()[k], v) for k, v in net.state_dict().items())
    assert {id(p) for p in net.parameters()} == {id(p) for g in opt.param_groups for p in g["params"]}
    torch.testing.assert_close(net(batch, anchors), a(batch, anchors), rtol=0, atol=0)

    # Nonzero dynamics, negative RF, missing shallow window and a padded slot.
    with torch.no_grad():
        old.adaptive.delta.normal_(std=.05)
        old.gate.weight.normal_(std=.1)
    net.load_state_dict(old.state_dict(), strict=True)
    old.load_state_dict(net.state_dict(), strict=True)
    anchors[0, 0] = 42
    meta = batch.interface_meta.clone()
    meta[0, 0, 1] = 42 / batch.length_mask[0].sum()
    meta[0, 0, 3] = 40 / batch.length_mask[0].sum()
    batch = replace(batch, x_raw=-batch.x_raw, interface_meta=meta)
    result = net.read(batch, anchors)
    old_result = old.read(batch, anchors)
    torch.testing.assert_close(result.gain, old_result.gain, rtol=0, atol=0)
    torch.testing.assert_close(result.score, old_result.score, rtol=0, atol=0)
    assert not result.source[0].any() and not result.complete[0, 0]
    assert not result.pooled[0, 0].any() and not result.logits[0, 2]
    assert torch.all(result.gain[0] == 1)
    torch.testing.assert_close(result.logits[:, 0], old_result.logits[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(result.logits[0, 1], old_result.logits[0, 1], rtol=0, atol=0)

    window = result.window.masked_fill(~result.complete[..., None], 0).reshape(-1, 1, 159)
    base = net.local(window)
    dynamic, _ = net.adaptive(window, base, result.source)
    base_values, dynamic_values = (signed_segments(conv.transpose(1, 2).reshape(2, 3, 129, 16))
                                   for conv in (base, dynamic))
    attention = result.score.reshape(2, 3, 3, 43).softmax(-1)[..., None]
    if arm == "G-Key":
        expected = ((.5 / 43 + .5 * attention) * base_values).sum(-2)
    else:
        expected = .5 * (base_values.mean(-2) + (attention * dynamic_values).sum(-2))
    expected = expected.flatten(-2).masked_fill(~result.complete[..., None], 0)
    torch.testing.assert_close(result.pooled, expected)
    params = (net.local.weight, net.adaptive.delta, net.adaptive.mix.weight)
    actual_grad = torch.autograd.grad(result.pooled.square().sum(), params, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), params)
    for actual, ref in zip(actual_grad, expected_grad):
        assert actual.norm() > 0
        torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)


def test_shift_probability_and_boundaries():
    count = 60000
    lag = np.zeros(count, dtype=int)
    sample = r6._sample_shifts(np.random.default_rng(23), lag, np.full(count, LEFT + 100), LEFT + 50)
    assert .49 < np.count_nonzero(sample) / count < .51
    assert set(sample) == {0, 1, -1, 2, -2, 3, -3}
    assert all(abs((sample == d).mean() - 1/12) < .005 for d in set(sample) - {0})
    left = r6._sample_shifts(np.random.default_rng(23), lag - LEFT, np.full(count, LEFT + 100), LEFT + 50)
    right = r6._sample_shifts(np.random.default_rng(23), lag, np.full(count, LEFT + 51), LEFT + 50)
    no_space = r6._sample_shifts(np.random.default_rng(23), lag - LEFT, np.full(count, 50), LEFT + 50)
    assert set(left) == {0, 1, 2, 3} and set(right) == {0, 1, -1, -2, -3}
    assert not no_space.any()


def test_shift_read_uses_source_and_keeps_anchors():
    reader = BackwallRFView.__new__(BackwallRFView)
    reader.variant = "A"
    reader.manifest = dict(boards={"demo": {"target_stop": LEFT + 560}}, divisor=1)
    index = np.zeros(2, dtype=INDEX_DTYPE)
    index["A_start"] = [LEFT, LEFT + 1000]
    index["A_length"] = 560
    reader.indices = {"demo": index}
    shard = dict(entity="demo", rf=np.arange(2000, dtype=np.float32),
                 arrays=dict(offsets=np.array([0, 1000]), lengths=np.array([1000, 1000])))
    ds = SimpleNamespace(training=True, shards=[shard], refs=np.array([[0, 0], [0, 1]]),
                         config=dict(window_halfwidth_samples=80))
    batch, anchor = r4.r1.smoke_batch()
    original, ref_anchor = reader.apply(ds, [0, 1], batch, anchor + LEFT)
    for epoch in range(1, 5):
        shifts = Counter()
        augmented = r6._shifted_reader(reader, epoch, shifts, [])
        moved, fixed = augmented.apply(ds, [0, 1], batch, anchor + LEFT)
        repeat, _ = r6._shifted_reader(reader, epoch, Counter(), []).apply(ds, [0, 1], batch, anchor + LEFT)
        torch.testing.assert_close(moved.x_raw, repeat.x_raw, rtol=0, atol=0)
        torch.testing.assert_close(fixed, ref_anchor, rtol=0, atol=0)
        delta = moved.x_raw[:, 0] - original.x_raw[:, 0]
        torch.testing.assert_close(moved.x_raw, original.x_raw + delta[:, None], rtol=0, atol=0)
        assert shifts == Counter(delta.tolist())
        if torch.any(delta):
            break
    assert torch.any(delta)
    ds.training = False
    held, _ = augmented.apply(ds, [0, 1], batch, anchor + LEFT)
    torch.testing.assert_close(held.x_raw, original.x_raw, rtol=0, atol=0)


def test_epoch_ema_dropout_and_eval_gain(monkeypatch):
    net, opt = r6.network("G-P", .1, "cpu", mode="where")
    no_dropout, _ = r6.network("G-P", 0, "cpu", mode="where")
    net.eval()
    batch, anchor = r4.r1.smoke_batch()
    assert net.state_dict().keys() == no_dropout.state_dict().keys()
    torch.testing.assert_close(net(batch, anchor), no_dropout.eval()(batch, anchor), atol=0, rtol=0)
    net.train()
    assert not torch.equal(net.head(torch.ones(32, 128)), net.head(torch.ones(32, 128)))
    net.register_buffer("synthetic_counter", torch.zeros((), dtype=torch.long))
    ema = r6.make_ema(net)
    assert not ema.training and not any(p.requires_grad for p in ema.parameters())
    net.synthetic_counter.add_(1)

    refs = np.tile(np.array([[0, 0], [0, 1]]), (9, 1))
    dataset = SimpleNamespace(training=True)
    reader = SimpleNamespace(variant="A")
    ids = torch.arange(len(refs)) % 2
    meta = dict(refs=refs, y=batch.y[ids].numpy(), reliable=batch.label_mask[ids].numpy(),
                interface=batch.interface_mask[ids].numpy(), board=np.array(["a", "b"] * 9))
    monkeypatch.setattr(r6.data, "metadata", lambda *args: meta)

    def fake_batch(dataset, refs, ids, reader, device):
        take = torch.from_numpy(ids) % 2
        sample = replace(batch, **{k: v[take] for k, v in vars(batch).items() if isinstance(v, torch.Tensor)})
        return sample, anchor[take]

    monkeypatch.setattr(r6.r1, "batch_at", fake_batch)
    expected = ema.local.weight.detach().clone()
    calls = []
    original_update = r4.update

    def step(*args):
        result = original_update(*args)
        expected.lerp_(net.local.weight.detach(), .001)
        calls.append(1)
        return result

    monkeypatch.setattr(r4, "update", step)
    row = r6.fit_epoch(net, opt, dataset, reader, refs, 1, (), "cpu", ema)
    assert row["steps"] == len(calls) == 2 and row["audit"]["records"] == 18
    torch.testing.assert_close(ema.local.weight, expected, rtol=0, atol=0)
    assert ema.synthetic_counter == 1 and not ema.training
    scores, gains = r6.predict_with_gain(ema, dataset, reader, meta, "cpu")
    np.testing.assert_array_equal(scores, fit4.predict(ema, dataset, reader, meta, "cpu"))
    assert scores.shape == (18, 3) and gains.shape == (18, 16)
    out = ema.read(batch, anchor)
    np.testing.assert_allclose(gains, np.tile(out.gain[:, 1].numpy(), (9, 1)), atol=1e-7)
