"""Synthetic integration tests for the optional compact reader."""
from dataclasses import replace

import pytest
import torch

from a3_ultrasound import prafe_v196_r4 as core
from a3_ultrasound.prafe_compact import MODEL_ID, PROTOTYPE_ID, build_compact
from a3_ultrasound.prafe_run import setup, smoke_batch


@pytest.mark.parametrize("adaptive", [False, True])
def test_compact(adaptive):
    setup(23)
    batch, anchors = smoke_batch()
    raw = replace(batch, y=None, label_mask=None)
    mask = raw.interface_mask
    model = build_compact(adaptive=adaptive)
    assert sum(p.numel() for p in model.parameters()) == 117969 + 1184 * adaptive
    assert model.model_id == "cnr-nf16-d64-q32-a32-l16-h32-v1" + ("-adaptive" if adaptive else "")
    assert model.head.network[0].weight.shape == (32, 64)
    assert model.head.network[-1].weight.shape == (1, 32)
    out = model.read(raw, anchors)
    assert out.context.shape == out.value_term.shape == (*mask.shape, 64)
    assert out.mean.shape == out.pooled.shape == (*mask.shape, 96)
    assert out.gain.shape == (*mask.shape, 16)
    assert out.attention.shape == (*mask.shape, 3, 43)
    assert torch.equal(out.available, mask) and torch.all(out.gain == 1)
    assert not out.raw_term.any() and not out.logits[~mask].any()
    assert not out.source.triu().any()
    torch.testing.assert_close(out.attention.sum(-1), mask[..., None].float().expand(-1, -1, 3))
    padded = replace(raw, x_raw=raw.x_raw.masked_fill(~raw.length_mask, 999.))
    torch.testing.assert_close(model(padded, anchors), out.logits, atol=0, rtol=0)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    for _ in range(3):
        core.update(model, opt, batch, anchors, None, core.r1.EpochAudit())
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name, layer in [*model.named_children(), *model.encoder.named_children()]:
        if not isinstance(layer, torch.nn.Identity):
            assert any(p.grad.abs().sum() > 0 for p in layer.parameters()), name
    if adaptive:
        assert model.adaptive.mix.weight.grad.abs().sum() > 0
    out = model.eval().read(raw, anchors)
    assert torch.all(out.gain[:, 0] == 1) and torch.any(out.gain[:, 1] != 1)
    assert torch.all(out.gain[~mask] == 1)
    for z in model.interventions(out).values():
        assert z.shape == mask.shape and torch.isfinite(z).all()
    restored = build_compact(adaptive=adaptive).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(raw, anchors), out.logits, rtol=0, atol=0)


def test_compact_does_not_change_r4():
    base, _ = core.network("A", "A", "where", "cpu")
    compact = build_compact()
    assert compact.model_id == MODEL_ID and not hasattr(compact, "adaptive")
    prototype = build_compact(hidden_dim=16)
    assert prototype.model_id == PROTOTYPE_ID != MODEL_ID
    assert sum(p.numel() for p in prototype.parameters()) == 116913
    with pytest.raises(RuntimeError, match="size mismatch"):
        compact.load_state_dict(prototype.state_dict(), strict=True)
    with pytest.raises(ValueError, match="hidden_dim"):
        build_compact(hidden_dim=24)
    assert sum(p.numel() for p in base.parameters()) == 442225
    with pytest.raises(RuntimeError, match="size mismatch"):
        compact.load_state_dict(base.state_dict(), strict=True)
    with pytest.raises(ValueError):
        build_compact(mode="unexpected")


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs CUDA")
def test_r5_fused_cuda_matches_where():
    from a3_ultrasound.prafe_v195_r1_run import move

    setup(23)
    batch, anchors = smoke_batch()
    batch, anchors = move(batch, torch.device("cuda")), anchors.cuda()
    raw = replace(batch, y=None, label_mask=None)
    ref, fused = [build_compact(mode=mode).cuda() for mode in ("where", "fused")]
    fused.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(fused(raw, anchors), ref(raw, anchors), atol=2e-5, rtol=1e-4)
    for model in (ref, fused):
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        core.update(model, optimizer, batch, anchors, None, core.r1.EpochAudit())
    for p, q in zip(ref.parameters(), fused.parameters(), strict=True):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(q.grad, p.grad, atol=2e-4, rtol=2e-3)
