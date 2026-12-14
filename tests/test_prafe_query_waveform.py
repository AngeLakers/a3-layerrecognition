"""Synthetic, CPU-only tests. No fit, validation roster or RF archive is opened."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from a3_ultrasound.models.prafe_query_waveform import (
    FrozenReferenceContrast, QueryWaveformReader, ReferencePair, aligned_windows,
)
from a3_ultrasound.models.prafe_v194 import branch_loss
from a3_ultrasound.prafe_run import setup, smoke_batch


@pytest.fixture
def options():
    setup(23)
    path = Path(__file__).resolve().parents[1] / "configs/experiment/prafe_v194_engineering.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))["model"]


@pytest.mark.parametrize("guided", [True, False])
def test_single_loss_reaches_both_paths(options, guided):
    net = QueryWaveformReader(options, query_guided=guided)
    batch, anchor = smoke_batch()
    out = net.read(batch, anchor)
    mask = batch.interface_mask
    assert out.token.shape == (2, 3, 128)
    assert out.attention.shape == (2, 3, 129)
    assert not out.logits[~mask].any()
    torch.testing.assert_close(out.attention.sum(-1), mask.float())
    loss = branch_loss(out.logits, batch, mask)
    loss.backward()
    encoder = net.global_model.encoder
    for part in (encoder.backbone, encoder.query_encoder, encoder.local_readout,
                 net.local, net.value, net.score, net.global_model.head):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
    net.eval()
    with torch.no_grad():
        free = replace(batch, y=None, label_mask=None)
        assert torch.equal(net(free, anchor), net(batch, anchor))


def test_interpolation_missing_neighbour_and_boundary(options):
    batch, anchor = smoke_batch()
    ramp = torch.arange(560).float().expand(2, -1)
    x = replace(batch, x_raw=ramp)
    y, valid = aligned_windows(x, anchor)
    assert y[0, 1, 79] == 285.25 and y[0, 0, 79] == 100
    assert valid[batch.interface_mask].all() and not valid[0, 2].any()
    keep = x.length_mask.clone()
    keep[0, 286] = False
    edge = anchor.clone()
    edge[1, 0] = 10
    y, valid = aligned_windows(replace(x, length_mask=keep), edge)
    assert not valid[0, 1, 79:81].any() and not y[0, 1, 79:81].any()
    assert valid[0, 1].sum() == 157 and valid[1, 0].sum() == 90
    centers = valid.unfold(-1, 31, 1).all(-1)
    assert not centers[0, 1, 49:81].any() and centers[0, 1].sum() == 97
    net = QueryWaveformReader(options)
    _, weight = net.pool(torch.randn(2, 3, 128), net.encode_window(y), centers)
    assert not weight[~centers].any()


def test_guidance_and_empty_local_fallback(options, monkeypatch):
    guided = QueryWaveformReader(options)
    local = QueryWaveformReader(options, query_guided=False)
    assert sum(p.numel() for p in guided.parameters()) - sum(p.numel() for p in local.parameters()) == 8
    z = torch.randn(2, 2, 129, 16, requires_grad=True)
    q = torch.randn(2, 2, 128, requires_grad=True)
    mask = torch.ones_like(z[..., 0], dtype=torch.bool)
    for net in (guided, local):
        _, a = net.pool(q, z, mask)
        _, b = net.pool(-q, z, mask)
        assert torch.equal(a, b) == (net is local)
    h, w = guided.pool(q, z, ~mask)
    assert torch.equal(q, h) and not w.any()
    h.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.equal(z.grad, torch.zeros_like(z))
    batch, anchor = smoke_batch()
    edge = torch.full_like(anchor, -60.)
    meta = batch.interface_meta.clone()
    meta[..., 1] = edge / batch.length_mask.sum(1, keepdim=True)
    with pytest.raises(ValueError, match="window must lie inside"):
        guided.read(replace(batch, interface_meta=meta), edge)

    # Isolate loss of the local path from invalid global acquisition geometry.
    def unavailable(x, positions):
        y, ok = aligned_windows(x, positions)
        return torch.zeros_like(y), torch.zeros_like(ok)

    monkeypatch.setattr("a3_ultrasound.models.prafe_query_waveform.aligned_windows", unavailable)
    out = guided.read(batch, anchor)
    assert not out.centers.any() and torch.equal(out.logits, out.global_logits)
    out.logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in guided.parameters() if p.grad is not None)


@pytest.mark.parametrize("raw", [False, True])
def test_reference_isolation_and_exact_fallback(options, raw):
    batch, anchor = smoke_batch()
    reader = QueryWaveformReader(options)
    with pytest.raises(ValueError, match="frozen"):
        FrozenReferenceContrast(reader)
    model = FrozenReferenceContrast(reader.eval().requires_grad_(False), raw_distance=raw).train()
    assert not model.reader.training
    ref = torch.randn(2, 3, 159, requires_grad=True)
    mean = torch.zeros_like(ref, requires_grad=True)
    pair = ReferencePair(mean, ref, batch.interface_mask)
    out = model(batch, anchor, pair)
    assert torch.equal(out.logits, reader(batch, anchor))
    assert out.valid.tolist() == [[False, True, False], [False, True, True]]
    with torch.no_grad():
        model.beta.fill_(1.)
    out = model(batch, anchor, pair)
    assert not torch.equal(out.logits[out.valid], out.base_logits[out.valid])
    assert torch.equal(out.logits[~out.valid], out.base_logits[~out.valid])
    out.logits.sum().backward()
    assert model.beta.grad.isfinite() and model.beta.grad != 0
    assert ref.grad is None and mean.grad is None and all(p.grad is None for p in reader.parameters())
    absent = torch.zeros_like(batch.interface_mask)
    missing = torch.full_like(mean, float("nan"))
    for case in (replace(pair, mean=ref), ReferencePair(missing, missing, absent)):
        check = model(batch, anchor, case)
        assert torch.equal(check.logits, check.base_logits)
    with pytest.raises(ValueError, match="Nonfinite"):
        model(batch, anchor, replace(pair, conditional=missing))


def test_prior_support_and_overlap(options):
    batch, anchor = smoke_batch()
    reader = QueryWaveformReader(options).eval().requires_grad_(False)
    model = FrozenReferenceContrast(reader)
    pair = ReferencePair(torch.zeros(2, 3, 159), torch.ones(2, 3, 159), batch.interface_mask)
    raw = batch.x_raw.clone()
    raw[1, :181] = 0
    raw[0, 200:] = 0
    out = model(replace(batch, x_raw=raw), anchor, pair)
    assert not out.valid[1].any() and out.valid[0, 1]
    meta = batch.interface_meta.clone()
    anchor[0, 1] = 258.75
    meta[0, 1, 1] = 258.75 / 405
    out = model(replace(batch, interface_meta=meta), anchor, pair)
    assert not out.valid[0, 1]
