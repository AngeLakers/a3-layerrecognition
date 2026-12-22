from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from a3_ultrasound import prafe_v196_r6_nf16 as nf16
from a3_ultrasound import prafe_v196_run as run
from a3_ultrasound import prafe_v197_backbones as pairs


@pytest.mark.parametrize("backbone", ["inceptiontime", "resnet1d", "tcn"])
def test_paired_backbone(backbone):
    batch, anchors = run.smoke_batch()
    cnr, cnr_opt = pairs.network(backbone, "cnr", "cpu", mode="where")
    unit, unit_opt = pairs.network(backbone, "no_gain", "cpu")

    assert cnr.state_dict().keys() - unit.state_dict().keys() == {"gate.weight"}
    assert unit.state_dict().keys() <= cnr.state_dict().keys()
    for key, value in unit.state_dict().items():
        torch.testing.assert_close(value, cnr.state_dict()[key], atol=0, rtol=0)

    trunk = cnr.encoder.backbone
    assert cnr.encoder.backbone_adapter.output_dim == 128
    norms = [m for m in trunk.modules() if isinstance(m, (nn.GroupNorm, nn.BatchNorm1d))]
    assert norms and all(isinstance(m, nn.GroupNorm) and m.num_groups == 8 for m in norms)
    assert not any(m.p for m in cnr.modules() if isinstance(m, nn.Dropout))
    encoding = trunk(batch.x_raw, batch.length_mask)
    width = int(batch.length_mask.sum(1).max())
    mask = batch.length_mask[:, :width]
    assert encoding.temporal_length == width and encoding.effective_stride == 1
    assert torch.equal(encoding.feature_mask, mask)
    expected_centers = torch.arange(width).expand_as(mask)[mask]
    torch.testing.assert_close(encoding.feature_centers[mask], expected_centers.to(batch.x_raw))
    expanded_mask = batch.length_mask.reshape(len(mask), *([1] * (batch.x_raw.ndim - 2)), -1)
    changed = trunk(batch.x_raw.masked_fill(~expanded_mask, 999), batch.length_mask)
    torch.testing.assert_close(changed.features[mask], encoding.features[mask], atol=0, rtol=0)

    with torch.no_grad():
        cnr.eval()
        unit.eval()
        base = cnr.read(batch, anchors)
        unit_read = unit.read(batch, anchors)
        assert torch.all(base.gain == 1) and torch.all(unit_read.gain == 1)
        torch.testing.assert_close(unit_read.logits, base.logits, atol=0, rtol=0)
        cnr.gate.weight.copy_(torch.linspace(-0.3, 0.2, cnr.gate.weight.numel()).reshape_as(cnr.gate.weight))
        changed_gain = cnr.read(batch, anchors)
        assert torch.any(changed_gain.gain != 1)
        torch.testing.assert_close(cnr.interventions(changed_gain)["unit_gain"], unit_read.logits)

    for net, opt in ((cnr, cnr_opt), (unit, unit_opt)):
        assert {id(p) for p in net.parameters() if p.requires_grad} == {
            id(p) for group in opt.param_groups for p in group["params"]
        }
        count = sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert abs(count - 143857) / 143857 < 0.05
        net.train()
        loss = net(batch, anchors)[batch.interface_mask].square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert any(torch.count_nonzero(p.grad) for p in net.encoder.backbone.parameters())
        opt.step()
        net.eval()
        mechanism = "cnr" if net.gate is not None else "no_gain"
        restored, _ = pairs.network(backbone, mechanism, "cpu")
        restored.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            expected = net(batch, anchors)
            torch.testing.assert_close(restored.eval()(batch, anchors), expected, atol=0, rtol=0)
            torch.testing.assert_close(deepcopy(net)(batch, anchors), expected, atol=0, rtol=0)


def test_inception_matches_nf16(monkeypatch):
    batch, anchors = run.smoke_batch()
    old, _ = nf16.network("A", 0.0, "cpu", mode="where")
    net, _ = pairs.network("inceptiontime", "cnr", "cpu")
    assert sum(p.numel() for p in net.parameters()) == 143857
    assert old.state_dict().keys() == net.state_dict().keys()
    for name, weight in net.state_dict().items():
        torch.testing.assert_close(weight, old.state_dict()[name], rtol=0, atol=0)
    meta = dict(refs=np.zeros((len(anchors), 2), dtype=int),
                y=batch.y.numpy(), reliable=batch.label_mask.numpy(),
                interface=batch.interface_mask.numpy())
    monkeypatch.setattr(run, "batch_at", lambda *args: (batch, anchors))
    with torch.no_grad():
        torch.testing.assert_close(net.eval()(batch, anchors), old.eval()(batch, anchors), rtol=0, atol=0)
        for backbone in ("inceptiontime", "resnet1d", "tcn"):
            unit, _ = pairs.network(backbone, "no_gain", "cpu")
            scores, gains = pairs.predict_with_gain(unit, None, SimpleNamespace(variant="A"), meta, "cpu")
            np.testing.assert_array_equal(scores, unit(batch, anchors).numpy())
            np.testing.assert_array_equal(gains, np.ones((len(anchors), 16)))


@pytest.mark.parametrize("backbone,mechanism,mode", [
    ("other", "cnr", "where"), ("tcn", "other", "where"), ("tcn", "cnr", "other"),
])
def test_rejects_invalid_pair(backbone, mechanism, mode):
    with pytest.raises(ValueError, match="Unknown v1.9.7"):
        pairs.network(backbone, mechanism, "cpu", mode=mode)
