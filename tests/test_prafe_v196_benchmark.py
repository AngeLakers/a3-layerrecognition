"""The timing alternatives must preserve the C/C-NR architecture and mask."""
from dataclasses import replace

import pytest
import torch

from a3_ultrasound import prafe_v196_benchmark as timing
from a3_ultrasound import prafe_v196_run as run
from a3_ultrasound.models.prafe_v196_r1 import EXECUTIONS, _normalize
from a3_ultrasound.prafe_v195_r1_run import move


@pytest.mark.parametrize("arm,parameters", [("C", 462577), ("C-NR", 442225)])
def test_where_exact_updates_and_audit(arm, parameters):
    batch, anchors = run.smoke_batch()
    batch = replace(batch, x_raw=batch.x_raw.masked_fill(~batch.length_mask, torch.nan))
    old, new = [timing.build(arm, "cpu", name) for name in ("original", "where")]
    assert set(old[0].state_dict()) == set(new[0].state_dict())
    assert sum(p.numel() for p in new[0].parameters()) == parameters
    for model, opt, _, _ in (old, new):
        assert {id(p) for p in model.parameters()} == {
            id(p) for group in opt.param_groups for p in group["params"]}
    for i in range(3):
        for key, value in old[0].state_dict().items():
            torch.testing.assert_close(value, new[0].state_dict()[key], rtol=0, atol=0)
        changed = replace(batch, x_raw=batch.x_raw * (1 + i / 10))
        assert old[3](changed, anchors) == new[3](changed, anchors)
    for p, q in zip(old[0].parameters(), new[0].parameters(), strict=True):
        assert torch.equal(p, q)
        if p.grad is not None:
            assert torch.equal(p.grad, q.grad)
            for key, value in old[1].state[p].items():
                assert torch.equal(value, new[1].state[q][key])
    assert old[2].finish() == new[2].finish()


def test_reject_invalid_before_update():
    b, a = run.smoke_batch()
    net, opt, audit, step = timing.build("C-NR", "cpu", "where")
    y = b.y.clone()
    y[0, 0] = 2
    for batch, anchor in ((b, a + 1), (b, torch.full_like(a, torch.nan)),
                          (replace(b, y=y), a), (replace(b, label_mask=~b.label_mask), a),
                          (replace(b, x_raw=torch.full_like(b.x_raw, torch.nan)), a)):
        with pytest.raises(ValueError):
            step(batch, anchor)
    assert not opt.state and audit.records == 0
    assert EXECUTIONS == ("grouped", "masked-r1")
    for arm, mode in (("Q", "where"), ("C", "fused"), ("C", "typo")):
        with pytest.raises(ValueError):
            timing.build(arm, "cpu", mode)


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs CUDA")
def test_cuda_norm_support_and_gradients():
    from a3_ultrasound.models.prafe_v196_groupnorm import fused_norm
    torch.manual_seed(23)
    norm = torch.nn.GroupNorm(8, 128).cuda()
    with torch.no_grad():
        norm.weight.uniform_(-1.1, 1.1)
        norm.bias.uniform_(-.3, .3)
    lengths = torch.tensor([1, 725, 934, 1133], device="cuda")
    valid = (torch.arange(1133, device="cuda") < lengths[:, None])[:, None]
    for magnitude in (0., 1e-5, 1., 50.):
        x = torch.randn(4, 128, 1133, device="cuda") * magnitude
        x = x.masked_fill(~valid, torch.nan).requires_grad_()
        upstream = torch.randn_like(x)
        ref = _normalize(x, norm, valid, lengths)
        out = fused_norm(x, norm, valid)
        inputs = (x, norm.weight, norm.bias)
        grads = torch.autograd.grad(out, inputs, upstream)
        expected = torch.autograd.grad(ref, inputs, upstream)
        assert not out.masked_select(~valid).count_nonzero()
        assert not grads[0].masked_select(~valid).count_nonzero()
        for actual, target in zip((out, *grads), (ref, *expected), strict=True):
            assert torch.isfinite(actual).all()
            assert (actual - target).norm() <= 5e-5 * target.norm() + 2e-5


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs CUDA")
@pytest.mark.parametrize("arm", ["C", "C-NR"])
def test_cuda_full_reader(arm):
    b, a = run.smoke_batch()
    b, a = move(b, torch.device("cuda")), a.cuda()
    ref, exact, fused = [timing.build(arm, "cuda", mode) for mode in timing.MODES]
    for trial in (exact, fused):
        trial[0].load_state_dict(ref[0].state_dict(), strict=True)
    with torch.no_grad():
        result = [run.decision(net, replace(b, y=None, label_mask=None), a) for net, *_ in (ref, exact, fused)]
        assert torch.equal(result[0][0], result[1][0])
        assert all(torch.equal(keep, b.interface_mask) for _, keep in result)
        torch.testing.assert_close(result[2][0], result[0][0], rtol=1e-4, atol=1e-5)
    assert ref[3](b, a) == exact[3](b, a)
    assert all(torch.equal(p, q) for p, q in zip(ref[0].parameters(), exact[0].parameters(), strict=True))
    assert torch.isfinite(torch.tensor(fused[3](b, a))).all()
