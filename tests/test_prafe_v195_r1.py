from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from a3_ultrasound.models.prafe_v195_r1 import (
    ARMS, OFFSETS, RelationHead, prepare_evidence, reference_slots, reference_vectors,
)
from a3_ultrasound.models.prafe_v195 import observation_loss
from a3_ultrasound.prafe_run import smoke_batch
from a3_ultrasound.prafe_v195_r1_metrics import lock_point_threshold
from a3_ultrasound import prafe_v195_r1_run as engine


def test_fixed_slots_no_compaction_overlap_and_available_zero():
    interface = torch.tensor([[True, True, True], [True, True, False]])
    positions = torch.tensor([[0, 180, 330], [0, 190, 0]])[..., None] + torch.arange(161)
    live = interface[..., None].expand_as(positions)
    ids, sampled, earlier, ok, lag = reference_slots(interface, positions, live, interface,
                                                     positions[..., 80].double())
    assert ids.tolist() == [[[-1, -1], [0, -1], [1, 0]], [[-1, -1], [0, -1], [-1, -1]]]
    assert sampled[0, 2].tolist() == [True, True]
    assert earlier[0, 2].tolist() == [False, True]
    assert ok[0, 2].tolist() == [False, True]
    assert lag[0, 2].tolist() == [150, 330]
    x = torch.zeros(2, 3, 48)
    x[0, 1] = 5
    slots = reference_vectors(x, ids, ok)
    assert slots[0, 2, 0].sum() == 0
    assert slots[0, 2, 1, -1] == 1
    assert not slots[0, 2, 1, :-1].count_nonzero()


def test_compare_order_and_symmetry_with_nonzero_weights():
    ordered, symmetric = RelationHead("JOINT"), RelationHead("SYMMETRIC")
    with torch.no_grad():
        for p in ordered.parameters():
            p.zero_()
        ordered.score[0].weight[0, 176] = 1
        ordered.score[-1].weight[0, 0] = 1
    symmetric.load_state_dict(ordered.state_dict())
    q, local, slots = torch.zeros(2, 128), torch.zeros(2, 48), torch.zeros(2, 2, 49)
    slots[:, :, -1] = 1
    slots[:, 0, 0] = 1
    slots[:, 1, 0] = 3
    assert ordered.joint_score(q, local, slots).flatten().tolist() == [1, 1]
    assert ordered.joint_score(q, local, slots.flip(-2)).flatten().tolist() == [3, 3]
    assert symmetric.joint_score(q, local, slots).flatten().tolist() == [2, 2]
    torch.testing.assert_close(symmetric.joint_score(q, local, slots),
                               symmetric.joint_score(q, local, slots.flip(-2)), rtol=0, atol=0)


def test_hold_fixed_b32_on_local_shift_and_missing_target():
    b, a = smoke_batch()
    base = engine.freeze_base(engine.model_for("cpu"))
    fixed = prepare_evidence(base, b, a, include_e3=True)
    for arm, count in zip(ARMS, (4941,4963,4845,4929,4929,4980,561,162,529), strict=True):
        h = RelationHead(arm)
        assert sum(p.numel() for p in h.parameters()) == count
        assert torch.equal(h(fixed).logit, fixed.base)
    for offset in OFFSETS:
        e = engine.shifted_local(fixed, b, a, offset)
        torch.testing.assert_close(e.base, fixed.base, rtol=0, atol=0)
        if offset:
            assert not torch.equal(e.rf, fixed.rf)
        else:
            assert torch.equal(e.rf, fixed.rf)
    missing = fixed._replace(centers=torch.zeros_like(fixed.centers),
                             target_ok=torch.zeros_like(fixed.target_ok))
    h = RelationHead("ADDITIVE")
    with torch.no_grad():
        h.context[-1].bias.fill_(3)
    assert torch.equal(h(missing).logit, missing.base)
    assert observation_loss(h(missing), b) is None


def test_point_budget_masks_ties_with_equal_board_weight():
    n = 200
    real = np.ones((n,3), bool)
    real[:100, 2] = False
    meta = dict(board=np.repeat(["a","b"],100), interface=real, y=np.zeros(real.shape, np.int8),
                reliable=real.copy(), weight=np.r_[np.ones(100), np.ones(100)*3])
    logits = np.zeros(real.shape)
    logits[:100, 2] = 100
    logits[[3,4,5], [0,1,1]] = 1
    logits[[105,106], [1,2]] = 1
    full = lock_point_threshold(meta, logits)
    assert full["threshold"] == 1 and full["source_fpr"] == 0
    logits[5,1] = logits[106,2] = 0
    eligible = lock_point_threshold(meta, logits)
    assert eligible["threshold"] == 0 and eligible["source_fpr"] == pytest.approx(.015)
    meta["reliable"][:60, 1] = False
    assert lock_point_threshold(meta, logits)["status"] == "insufficient_source_normals"


def test_fit_checkpoint_cache_predict_spine(tmp_path, monkeypatch):
    folder, out = tmp_path/"input", tmp_path/"fold"
    folder.mkdir()
    out.mkdir()
    b, a = smoke_batch()
    refs = np.array([[0,0],[1,0]], dtype=np.int64)
    meta = dict(board=np.array(["x", "y"]), row=np.array([0,0]),
                interface=b.interface_mask.numpy(), reliable=b.interface_mask.numpy(),
                y=np.zeros((2,3), np.int8), weight=np.ones(2))
    for role in ("cal","val"):
        np.savez(folder/f"{role}.npz", refs=refs, **meta)
    np.save(folder/"fit_01.npy", refs)
    monkeypatch.setattr(engine, "BASE_EPOCHS", 1)
    monkeypatch.setattr(engine, "HEAD_EPOCHS", 1)
    monkeypatch.setattr(engine, "batch_at", lambda *args: (b,a))
    monkeypatch.setattr(engine, "metadata", lambda *args: meta)
    base = engine.fit_base(None, None, folder, out, {"fold":"synthetic"}, "cpu", None)
    cache = engine.make_cache(dict.fromkeys(("fit","cal","val")), None, folder, out,
                              {"fold":"synthetic"}, base, "cpu", None)
    cell = out/"JOINT"
    cell.mkdir()
    head = engine.fit_head("JOINT", None, None, folder, cell, base, cache, "cpu", None)
    engine.predict_arm(head,"JOINT",dict.fromkeys(("cal","val")),None,folder,cell,base,cache,"cpu")
    pred = engine.arrays(cell/"val.npz")
    assert np.array_equal(pred["row"], meta["row"])
    assert np.array_equal(pred["reference_slots"] if "reference_slots" in pred else pred["source"],
                          np.array([[[-1,-1],[0,-1],[-1,-1]],[[-1,-1],[0,-1],[1,0]]]))
    assert np.isfinite(pred["logit"]).all()
    assert (cell/"HEAD.pt").is_file()
    assert engine.read_json(cell/"METRICS.json")["source"]["status"] == "insufficient_source_normals"



def test_gpu_runtime_capabilities_keep_json_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "execution_identity",
        lambda device: {"cuda": {"devices": [("A", (8, 6)), ("B", (8, 6))]}})
    original = engine.runtime_identity(torch.device("cuda:1"))
    engine.write_json(tmp_path/"preflight.json", {"runtime": original})
    assert engine.read_json(tmp_path/"preflight.json")["runtime"] == engine.runtime_identity(torch.device("cuda:1"))
