"""Regression tests for the opt-in v1.9.6-r1 masked execution."""
import pytest
import torch

from a3_ultrasound import prafe_v196_run as run
from a3_ultrasound.models.prafe_v196_r1 import MaskedInceptionTime, _normalize
from a3_ultrasound.prafe_run import smoke_batch


def pair():
    old = run.factory("C", run.SETTINGS, {}, "cpu")[0]
    new = run.factory("C", run.SETTINGS, {}, "cpu", execution="masked-r1")[0]
    assert list(old.state_dict()) == list(new.state_dict())
    new.load_state_dict(old.state_dict(), strict=True)
    assert isinstance(new.encoder.backbone, MaskedInceptionTime)
    return old, new


def test_masked_groupnorm_matches_cropped_reference_and_gradients():
    torch.manual_seed(12)
    norm = torch.nn.GroupNorm(8, 16).double()
    lengths = torch.tensor([5, 1, 9])
    valid = (torch.arange(11) < lengths[:, None])[:, None]
    x = torch.randn(3, 16, 11, dtype=torch.float64, requires_grad=True)
    ref = torch.cat([torch.nn.functional.pad(norm(x[i:i+1, :, :n]), (0, 11-n))
                     for i, n in enumerate(lengths)])
    actual = _normalize(x, norm, valid, lengths)
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    v = torch.randn_like(ref)
    args = (x, norm.weight, norm.bias)
    for left, right in zip(torch.autograd.grad(ref, args, v), torch.autograd.grad(actual, args, v)):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)


def test_negative_boundaries_padding_and_single_pass():
    old, new = pair()
    lengths = torch.tensor([213, 329, 213, 180])
    mask = torch.arange(367) < lengths[:, None]
    raw = -torch.rand(4, 367) - .2
    clean = raw.masked_fill(~mask, 0.)
    dirty = raw.masked_fill(~mask, float("nan")).requires_grad_()
    calls = []
    conv = new.encoder.backbone.trunk[0].inception[0].convs[0]
    hook = conv.register_forward_hook(lambda m, x, y: calls.append(tuple(y.shape)))
    out = new.encoder.backbone(dirty, mask)
    hook.remove()
    assert calls == [(4, 32, 329)]
    ref = old.encoder.backbone(clean, mask)
    assert torch.equal(out.feature_centers, ref.feature_centers)
    assert torch.equal(out.feature_mask, ref.feature_mask)
    assert not out.features[~out.feature_mask].any()
    torch.testing.assert_close(out.features, ref.features, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(new.encoder.backbone(clean[:, None], mask).features,
                               out.features, atol=0, rtol=0)
    out.features.square().mean().backward()
    assert torch.isfinite(dirty.grad).all() and not dirty.grad[~mask].any()
    for bad in [mask & (torch.arange(367) != 23), torch.zeros_like(mask)]:
        with pytest.raises(ValueError):
            new.encoder.backbone(clean, bad)


def test_readout_and_update_safety():
    old, new = pair()
    batch, anchors = smoke_batch()
    with torch.no_grad():
        old.gate.weight.fill_(.04)
        new.gate.weight.copy_(old.gate.weight)
    outputs = []
    for net in (old, new):
        scores, keep = run.decision(net, batch, anchors)
        loss = run.supervision(scores, batch, keep, "C").loss()
        loss.backward()
        assert torch.equal(keep, batch.interface_mask)
        grads = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
        outputs.append((scores, loss, grads))
    for a, b in zip(*outputs):
        assert torch.isfinite(b).all()
        if a.ndim < 2 and a.numel() > 1:
            assert torch.nn.functional.cosine_similarity(a, b, dim=0) > .999
        else:
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_mode_selection_and_profile_identity():
    cli = run.parser()
    args = ["smoke", "--output", "unused"]
    assert cli.parse_args(args).execution == "grouped"
    assert cli.parse_args(args + ["--execution", "masked-r1"]).execution == "masked-r1"
    with pytest.raises(ValueError):
        run.factory("Q", run.SETTINGS, {}, "cpu", execution="typo")
    receipt = dict(identity={"execution": "grouped"},
                   profile=dict(scope="fit_A_synthetic_labels", steps=1, seconds_per_step=.1))
    with pytest.raises(ValueError, match="matching"):
        run.validate_profile(receipt, {"execution": "masked-r1"})


def test_report_rejects_grouped_result_for_r1(tmp_path):
    from a3_ultrasound.prafe_v196_report import collect_arm

    cell = tmp_path / "G1" / "Q"
    cell.mkdir(parents=True)
    # A historical DONE without the execution field always means grouped.
    (cell / "DONE.json").write_text('{"identity": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="execution mode"):
        collect_arm(tmp_path, tmp_path, "Q", {}, {}, "masked-r1")


def test_masked_trunk_preserves_single_trace_and_valid_input_gradient():
    old, new = pair()
    mask = torch.arange(256)[None] < 181
    x = torch.randn(1, 256, requires_grad=True)
    dirty = x.detach().clone().masked_fill(~mask, -1e6).requires_grad_()
    a = old.encoder.backbone(x, mask).features
    b = new.encoder.backbone(dirty, mask).features
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    v = torch.randn_like(a)
    ref = torch.autograd.grad(a, x, v)[0]
    grad = torch.autograd.grad(b, dirty, v)[0]
    assert torch.nn.functional.cosine_similarity(ref, grad).item() > .999
    assert not grad[~mask].any()
