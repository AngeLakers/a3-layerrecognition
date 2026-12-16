"""Independent synthetic checks against the original W-Q reader."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from a3_ultrasound.models import prafe_v196 as v
from a3_ultrasound.models.prafe_v194 import branch_loss
from a3_ultrasound.prafe_run import setup, smoke_batch
from a3_ultrasound.prafe_v195_r1_run import model_settings


def model(arm):
    setup(23)
    return v.build_reader(model_settings(), arm, v.EnergySettings(9, 5, .02)).eval()


def same(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize("arm,n", list(zip(v.CORE + v.OPTIONAL, (
    37297, 425857, 433953, 430449, 461041, 462577, 462577, 462577, 462577))))
def test_budget_no_label_input(arm, n):
    b, a = smoke_batch()
    net = model(arm)
    assert sum(p.numel() for p in net.parameters()) == n
    x, keep = v.decision(net, b, a)
    free = replace(b, y=None, label_mask=None)
    same(x, v.decision(net, free, a)[0])
    assert torch.equal(keep, b.interface_mask) and not x[~keep].any()
    if arm == "L":
        assert net.encoder is None and net.score is None and net.gate is None
    if arm == "B1":
        assert net.head.network[0].in_features == 317
        assert net.arm == "energy-target-only"


def test_original_path_and_segment_oracle():
    b, a = smoke_batch()
    old, q = model("W-Q"), model("Q")
    x, z = old.read(b, a), q.read(b, a)
    same(x.window, z.window)
    same(x.live, z.live)
    old_enc = old.global_model.encoder.encode(b)
    same(old_enc.backbone.features, q.encoder.encode(b).backbone.features)
    same(z.context, old_enc.local_readout.token.masked_fill(~b.interface_mask[..., None], 0))
    same(old.score(z.context), q.score(z.context))
    same(old.local.weight, q.local.weight)
    expected = (old.score(z.context).unsqueeze(-2) * old.encode_window(x.window)).sum(-1) / 4
    same(expected, z.score)
    same(z.logits, q.head(z.context + z.raw_term + z.value_term).masked_fill(~b.interface_mask, 0))
    assert z.attention.shape == (2, 3, 3, 43)
    assert not z.attention[~z.complete].any()
    response = F.conv1d(x.window[1, 2][None, None], q.local.weight)[0].T
    for i in range(3):
        s = slice(43 * i, 43 * (i + 1))
        u = response[s]
        pair = torch.cat((u.clamp_min(0), (-u).clamp_min(0)), -1)
        w = (expected[1, 2, s].softmax(0) + 1/43) / 2
        torch.testing.assert_close(z.attention[1, 2, i], w)
        torch.testing.assert_close(z.pooled[1, 2, i*32:(i+1)*32], w @ pair)
    joint = q.value(torch.cat((x.window, z.pooled), -1))
    torch.testing.assert_close(joint, z.raw_term + z.value_term)
    assert q.value.bias is None and q.local.weight.numel() == 496


def test_sign_and_endpoints():
    net = model("C")
    x = torch.ones(1, 1, 159, requires_grad=True)
    u = F.conv1d(x, torch.ones(1, 1, 31))
    expected = [min(1 + i, 159 - i, 31) for i in range(159)]
    assert torch.autograd.grad(u.sum(), x)[0].flatten().tolist() == expected
    pos = net.local(x).transpose(1, 2)
    z = v.signed_segments(pos)
    same(z[..., :16] - z[..., 16:], pos.unflatten(-2, (3, 43)))
    same(v.signed_segments(net.local(-x).transpose(1, 2)), z.roll(16, -1))
    assert net.value.weight[:, [0, 158]].norm(dim=0).min() > 0


def test_common_initialization_and_gradients():
    b, a = smoke_batch()
    q, c = model("Q"), model("C")
    old = q.read(b, a)
    for other in (c, model("S"), model("C-W"), model("C-B")):
        cur = other.read(b, a)
        same(old.logits, cur.logits)
        same(cur.gain, torch.ones_like(cur.gain))
        assert other.gate.bias is None
    same(model("L").value.weight, q.value.weight)
    same(model("B32")(b), c.interventions(c.read(b, a))["no_local"])
    for key, param in model("B1").frontend.state_dict().items():
        same(param, q.encoder.state_dict()[key])
    loss = branch_loss(c(b, a), b, b.interface_mask)
    loss.backward()
    for layer in (c.encoder.backbone, c.encoder.query_encoder, c.encoder.local_readout,
                  c.local, c.value, c.score, c.gate, c.head):
        gs = [p.grad for p in layer.parameters() if p.grad is not None]
        assert gs and all(g.isfinite().all() for g in gs)
        assert sum(g.abs().sum().item() for g in gs) > 0


@pytest.mark.parametrize("execution", ["grouped", "masked-r1"])
def test_c_no_raw_projection_and_training(execution):
    from a3_ultrasound.models.prafe_v196_r1 import configure_execution
    from a3_ultrasound.prafe_v196_loss import supervision

    b, a = smoke_batch()
    c, slim = (configure_execution(model(arm), execution) for arm in ("C", v.NO_RAW))
    assert v.NO_RAW not in v.CORE + v.OPTIONAL
    assert slim.value.weight.shape == (128, 96) and slim.value.in_features == 96
    assert sum(p.numel() for p in slim.parameters()) == 442225
    for key, tensor in c.state_dict().items():
        same(slim.state_dict()[key], tensor[:, v.N:] if key == "value.weight" else tensor)
    with torch.no_grad():
        c.gate.weight.fill_(.01)
        slim.gate.weight.copy_(c.gate.weight)
    out = slim.read(b, a)
    assert not out.raw_term.any()
    torch.testing.assert_close(out.logits, c.interventions(c.read(b, a))["no_raw"])
    same(out.logits, slim.interventions(out)["no_raw"])
    same(out.logits, slim(replace(b, y=None, label_mask=None), a))
    loss = supervision(out.logits, b, out.available, v.NO_RAW)
    same(loss.factor, supervision(out.logits, b, out.available, "C").factor)
    loss.loss().backward()
    for layer in (slim.gate, slim.score, slim.value, slim.local, slim.head.network[0]):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0


def test_nonzero_gate_route_detach_symmetry_and_subsets():
    m = torch.arange(1., 289.).view(1, 3, 96).requires_grad_()
    c, s = model("C"), model("S")
    for net in (c, s):
        with torch.no_grad():
            net.gate.weight[:, 0] = torch.linspace(-.004, .004, 16)
    for mask in ([1,1,1], [1,0,1], [0,1,1], [0,0,1], [1,1,0]):
        complete = torch.tensor([mask], dtype=torch.bool)
        src = v.upstream_mask(complete)
        for net in (c, s):
            gain = net.gains(m, src)
            assert gain.min() >= .5 and gain.max() <= 1.5
            for k in range(3):
                eligible = [j for j in range(k) if mask[j] and mask[k]]
                assert src[0, k].nonzero().flatten().tolist() == eligible
                value = (m[0, k] if net is s else m[0, eligible].mean(0)) if eligible else torch.zeros(96)
                same(gain[0, k], 1 + .5 * torch.tanh(value[0] * net.gate.weight[:, 0]))
            assert torch.autograd.grad(gain.sum(), m, allow_unused=True)[0] is None
    full = v.upstream_mask(torch.ones(1, 3, dtype=torch.bool))
    swapped = m[:, [1,0,2]]
    same(c.gains(m, full)[:, 2], c.gains(swapped, full)[:, 2])
    assert not torch.equal(c.gains(m, full)[:, 1], c.gains(swapped, full)[:, 1])
    change_target = m.detach().clone()
    change_target[:, 2] *= 2
    same(c.gains(m, full), c.gains(change_target, full))
    assert not torch.equal(s.gains(m, full), s.gains(change_target, full))
    same(v.modulate(torch.ones(1, 3, 96), gain), gain.repeat(1, 1, 6))


def test_fallback_and_diagnostics_with_one_missing_neighbour(monkeypatch):
    b, a = smoke_batch()
    original = v.aligned_windows

    def missing(batch, anchor):
        y, live = original(batch, anchor)
        live[1, 0, -1] = False
        live[0, 1, 0] = False
        return y.masked_fill(~live, 0), live

    monkeypatch.setattr(v, "aligned_windows", missing)
    for arm in v.NEW_HEADS:
        net = model(arm)
        if net.gate is not None:
            with torch.no_grad():
                net.gate.weight.fill_(.05)
        out = net.read(b, a)
        missing_slot = b.interface_mask & ~out.complete
        assert missing_slot.sum() == 2 and not out.raw_term[missing_slot].any()
        assert not out.value_term[missing_slot].any()
        if arm == "L":
            same(out.available, out.complete)
            assert not out.logits[missing_slot].any()
            continue
        same(out.available, b.interface_mask)
        comparisons = net.interventions(out)
        same(out.logits[missing_slot], comparisons["no_local"][missing_slot])
        same(out.logits[:, 0], comparisons["unit_gain"][:, 0])
        same(out.logits[:, 1], comparisons["unit_gain"][:, 1])
        assert out.source[1, 2].tolist() == [False, True, False]
        if arm != "Q":
            assert not torch.equal(out.logits[1, 2], comparisons["unit_gain"][1, 2])
        assert len(comparisons) == 6
        same(comparisons["no_global_residual"],
             net.head(out.raw_term + out.value_term).masked_fill(~b.interface_mask, 0))


def test_invalid_and_padding():
    net = model("C")
    b, a = smoke_batch()
    x = b.x_raw.masked_fill(~b.length_mask, torch.nan)
    same(net(b, a), net(replace(b, x_raw=x), a))
    x[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        net(replace(b, x_raw=x), a)
    with pytest.raises(ValueError, match="disagree"):
        net(b, a.round())
    with pytest.raises(ValueError, match="finite"):
        net(b, a * torch.nan)
    with pytest.raises(ValueError, match="group8"):
        v.ConditionalReader(dict(model_settings(), relative_time_scale="board_interval"), "C")
    with pytest.raises(ValueError, match="energy"):
        v.build_reader(model_settings(), "B1")


def test_true_global_out_of_bounds_is_not_a_local_fallback():
    b, a = smoke_batch()
    live, meta = b.length_mask.clone(), b.interface_meta.clone()
    live[1, 500:] = False
    meta[1, :, 1] = a[1] / 500
    meta[1, :, 3:] = 80 / 500
    short = replace(b, length_mask=live, interface_meta=meta, x_raw=b.x_raw.masked_fill(~live, 0))
    _, keep = v.decision(model("L"), short, a)
    assert keep.tolist() == [[True, True, False], [True, True, False]]
    for arm in ("B32", "Q", "S", "C"):
        with pytest.raises(ValueError, match="window must lie inside"):
            v.decision(model(arm), short, a)


def test_backward_only_reference_summary_is_detached():
    b, a = smoke_batch()
    net = model("C")
    with torch.no_grad():
        net.gate.weight.fill_(.01)
    out = net.read(b, a)
    out.mean.retain_grad()
    out.pooled.retain_grad()
    # I3 may learn from I1/I2 values but cannot send updates through their summary.
    out.logits[1, 2].backward()
    assert out.mean.grad is None
    assert out.pooled.grad[1, 2].abs().sum() > 0
    assert not out.pooled.grad[1, :2].any()
    assert net.gate.weight.grad.abs().sum() > 0 and net.local.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.encoder.parameters())
