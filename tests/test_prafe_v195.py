import json
from pathlib import Path

import torch

from a3_ultrasound.models.prafe_v194 import Learning
from a3_ultrasound.models.prafe_v195 import ObservationFusion
from a3_ultrasound.prafe_run import smoke_batch


def make_base():
    cfg = Path(__file__).resolve().parents[1] / "configs/experiment/prafe_v194_engineering.json"
    return Learning(json.loads(cfg.read_text(encoding="utf-8"))["model"])


def test_e0_matches_learning():
    batch, anchors = smoke_batch()
    base = make_base().eval()
    with torch.no_grad():
        expected = base(batch)
    model = ObservationFusion(base).train()
    calls = []
    hook = base.encoder.backbone.register_forward_hook(lambda *_: calls.append(1))
    result = model(batch, anchors)
    hook.remove()
    assert calls == [1]
    torch.testing.assert_close(result.base_logit, expected, rtol=0, atol=0)
    torch.testing.assert_close(result.logit, expected, rtol=0, atol=0)
    assert not result.residual_available.any()
    assert not torch.count_nonzero(result.residual_logit)
    assert all(not module.training for module in base.modules())
    assert all(not p.requires_grad for p in base.parameters())


def test_local_readouts():
    batch, anchors = smoke_batch()
    expected = {"E1": 162, "E2": 561, "E3": 529}
    base = make_base()
    for arm, count in expected.items():
        model = ObservationFusion(base, arm)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
        result = model(batch, anchors)
        assert torch.equal(result.logit, result.base_logit)
        assert torch.equal(result.residual_available, batch.interface_mask)
        with torch.no_grad():
            model.residual_head.bias.fill_(2)
        result = model(batch, anchors)
        torch.testing.assert_close(result.residual_logit, 2 * batch.interface_mask.float())


def test_backbone_local_positions():
    from a3_ultrasound.models.backbone import BackboneOutput
    from a3_ultrasound.models.prafe_v195 import _backbone_window

    features = torch.arange(12.0).reshape(1, 4, 3)
    pos = torch.tensor([[[-1, 0, 1, 2, 3, 4]]])
    centers = torch.tensor([[0., 1., 2.5, 3.]])
    mask = torch.tensor([[True, False, True, True]])
    local, live = _backbone_window(
        BackboneOutput(features, centers, mask), pos, torch.ones_like(pos, dtype=torch.bool)
    )
    assert live.tolist() == [[[False, True, False, False, True, False]]]
    torch.testing.assert_close(local[live], features[:, [0, 3]].reshape(2, 3))
    assert not torch.count_nonzero(local[~live])


def test_backbone_lookup_uses_native_centers_with_offsets_and_gaps():
    from a3_ultrasound.models.backbone import BackboneOutput
    from a3_ultrasound.models.prafe_v195 import _backbone_window

    features = torch.arange(20.0).reshape(2, 5, 2)
    pos = torch.tensor([[[8, 10, 12, 13, 14, 16, 17]], [[-3, -2, 0, 1, 2, 3, 4]]])
    centers = torch.tensor([[10., 12., 14., 16., 0.], [-2., 0., 2., 4., 0.]])
    mask = torch.tensor([[True, False, True, True, False], [True, True, True, True, False]])
    support = torch.ones_like(pos, dtype=torch.bool)
    support[1, 0, -1] = False
    actual, live = _backbone_window(BackboneOutput(features, centers, mask), pos, support)
    assert live.tolist() == [
        [[False, True, False, False, True, True, False]],
        [[False, True, True, False, True, False, False]],
    ]
    torch.testing.assert_close(actual[0, 0, live[0, 0]], features[0, [0, 2, 3]])
    torch.testing.assert_close(actual[1, 0, live[1, 0]], features[1, [0, 1, 2]])
    assert not torch.count_nonzero(actual[~live])

    # Shared native grid, including a masked interior slot and a padded tail.
    shared, valid = _backbone_window(
        BackboneOutput(features, centers[0], mask[:1].expand(2, -1)),
        pos[:1].expand(2, -1, -1),
        support,
    )
    assert torch.equal(valid[0], valid[1])
    torch.testing.assert_close(shared[1, 0, valid[1, 0]], features[1, [0, 2, 3]])


def test_three_segment_pooling_preserves_adaptive_boundary_and_masks():
    from a3_ultrasound.models.prafe_v195 import SEGMENTS, _three_segment_max

    assert SEGMENTS == ((0, 54), (53, 108), (107, 161))
    values = torch.zeros(1, 2, 161, 2)
    values[..., 53, 0] = 5
    values[..., 107, 1] = 8
    values[..., 0, :] = 99
    support = torch.ones(1, 2, 161, dtype=torch.bool)
    support[..., 0] = False
    support[0, 1, :54] = False
    pooled, available = _three_segment_max(values, support)
    assert available.tolist() == [[True, False]]
    assert pooled[0, 0].tolist() == [5, 0, 5, 8, 0, 8]
    assert not torch.count_nonzero(pooled[0, 1])
    x = values[:, 0].masked_fill(~support[:, 0, :, None], -torch.inf).transpose(1, 2)
    expect = torch.nn.functional.adaptive_max_pool1d(x, 3).transpose(1, 2).flatten(1)
    torch.testing.assert_close(pooled[:, 0], expect)


def test_reference_selection_and_masked_mean():
    from a3_ultrasound.models.prafe_v195 import _aggregate_references

    interface = torch.tensor([[True, True, True], [True, True, False]])
    starts = torch.tensor([[0, 159, 320], [0, 160, 0]])
    positions = starts[..., None] + torch.arange(161)
    live = interface[..., None].expand_as(positions).clone()
    live[0, 1, -1] = False  # End at 318, immediately before the I3 window.
    live[1, 0, -1] = False  # End at 159, immediately before I2.
    local = torch.tensor([[[2.], [6.], [100.]], [[5.], [7.], [0.]]])
    mean, ref = _aggregate_references(local, positions, live, interface, interface)
    assert ref.candidate[0, 1, 0]
    assert not ref.before_target[0, 1, 0]  # I1 and I2 share early target samples.
    assert ref.eligible[0, 2].tolist() == [True, True, False]
    assert ref.eligible[1, 1].tolist() == [True, False, False]
    assert not ref.eligible[:, 0].any()
    assert not ref.eligible[1, 2].any()
    assert mean.squeeze(-1).tolist() == [[0., 0., 4.], [0., 5., 0.]]


def test_context_arms_use_target_only_in_e5():
    from dataclasses import replace

    batch, anchors = smoke_batch()
    base = make_base()
    zero_mask = torch.zeros_like(batch.interface_mask)
    relabeled = replace(batch, y=torch.zeros_like(batch.y), label_mask=zero_mask)
    for arm in ("E4", "E5"):
        model = ObservationFusion(base, arm)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4145
        output = model(batch, anchors)
        assert torch.equal(output.logit, output.base_logit)
        assert output.references.eligible[1, 2].sum().item() == 2

        # Exercise just the target input slot of one hidden unit.
        with torch.no_grad():
            model.rf_conv.weight.zero_()
            model.rf_conv.bias.fill_(1)
            model.residual_head[0].weight.zero_()
            model.residual_head[0].bias.zero_()
            model.residual_head[0].weight[0, 0] = 2
            model.residual_head[-1].weight[0, 0] = 1
        out = model(batch, anchors)
        other = model(relabeled, anchors)
        expected = (2 if arm == "E5" else 0) * batch.interface_mask.float()
        torch.testing.assert_close(out.residual_logit, expected)
        torch.testing.assert_close(out.logit, other.logit, rtol=0, atol=0)


def test_invalid_target_falls_back_and_can_leave_query_context():
    from dataclasses import replace

    from a3_ultrasound.models.prafe_v195 import observation_loss

    batch, anchors = smoke_batch()
    anchors[1, 2] = 551.5  # A real target too close to the RF boundary to have three segments.
    meta = batch.interface_meta.clone()
    meta[..., 1] = anchors.float() / batch.length_mask.sum(-1, keepdim=True)
    meta[1, 2, 4] = 7 / 560  # The original Query window must remain in the trace.
    batch = replace(batch, interface_meta=meta)
    base = make_base()
    for arm in ("E1", "E2", "E3", "E4", "E5"):
        model = ObservationFusion(base, arm)
        last = model.residual_head[-1] if arm in {"E4", "E5"} else model.residual_head
        with torch.no_grad():
            last.bias.fill_(2)
        result = model(batch, anchors)
        assert not result.target_available[1, 2]
        assert result.residual_available[1, 2].item() == (arm == "E4")
        assert result.residual_logit[1, 2].item() == (2 if arm == "E4" else 0)
        assert result.logit[0, 2].item() == 0
        assert torch.isfinite(result.logit).all()
        if arm == "E5":
            labels = batch.y.float()
            point0 = torch.nn.functional.binary_cross_entropy_with_logits(result.logit[0, :2], labels[0, :2])
            point1 = torch.nn.functional.binary_cross_entropy_with_logits(result.logit[1], labels[1])
            torch.testing.assert_close(observation_loss(result, batch), (point0 + point1) / 2)


def test_context_training_and_loss_use_frozen_b32():
    from dataclasses import replace

    from a3_ultrasound.models.prafe_v194 import branch_loss
    from a3_ultrasound.models.prafe_v195 import observation_loss

    torch.manual_seed(23)
    batch, anchors = smoke_batch()
    model = ObservationFusion(make_base(), "E5").train()
    base_before = {k: v.clone() for k, v in model.base.state_dict().items()}
    opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.01)
    for _ in range(2):
        opt.zero_grad()
        out = model(batch, anchors)
        loss = observation_loss(out, batch)
        torch.testing.assert_close(loss, branch_loss(out.logit, batch, batch.interface_mask))
        loss.backward()
        opt.step()
    assert all(torch.equal(v, base_before[k]) for k, v in model.base.state_dict().items())
    assert all(p.grad is None for p in model.base.parameters())
    assert torch.count_nonzero(model.rf_conv.weight.grad)
    assert observation_loss(out, replace(batch, y=None)) is None
    assert observation_loss(replace(out, residual_available=torch.zeros_like(batch.interface_mask)), batch) is None
