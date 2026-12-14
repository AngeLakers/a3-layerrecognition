"""Synthetic mathematical oracles for losses, weighted thresholds and guards."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
from functools import partial

import numpy as np
import pytest
import torch

from a3_ultrasound.models.prafe_v194 import branch_loss
from a3_ultrasound.prafe_run import smoke_batch
from a3_ultrasound.prafe_v196_loss import class_multipliers, fit_masses, supervision
from a3_ultrasound.prafe_v196_metrics import (
    board_report, compare as compare_panels, paired_changes, ranking,
)


from test_prafe_v196_data import PLATES, THREE, TWO, simulated_names

# Synthetic support exception, supplied explicitly by the test.
compare = partial(compare_panels, missing_100_board=THREE[2])


def test_masked_loss_and_gradient_oracle():
    batch, _ = smoke_batch()
    for last in (0, 1):
        b = replace(batch, y=torch.tensor([[1, 1, -1], [1, 1, last]]))
        z = torch.zeros(2, 3, requires_grad=True)
        z.data[0, 2] = torch.nan
        plain = supervision(z, b, b.interface_mask, "C")
        torch.testing.assert_close(plain.loss(), branch_loss(z, b, b.interface_mask))
        t = supervision(z, b, b.interface_mask, "C-W")
        torch.testing.assert_close(t.factor, torch.tensor([[.5, .5, 0], [1/3, 1/3, 1/6]]))
        assert t.loss().item() == pytest.approx(np.log(2) * (1 + 5/6)/2)
        t.loss().backward()
        torch.testing.assert_close(z.grad.abs(), t.factor/4)
        known = b.interface_mask.clone()
        known[1, 0] = False
        missing = supervision(z, replace(b, label_mask=known), b.interface_mask, "C-W")
        torch.testing.assert_close(missing.factor[1], torch.tensor([0., .5, .5]))
    vacant = torch.zeros_like(batch.interface_mask)
    assert supervision(z, replace(batch, label_mask=vacant), batch.interface_mask, "Q").loss() is None
    assert supervision(z, batch, vacant, "L").loss() is None
    with pytest.raises(ValueError, match="Only L"):
        supervision(z, batch, vacant, "C")
    with pytest.raises(ValueError, match="class factors"):
        supervision(z, batch, batch.interface_mask, "C-B")
    with pytest.raises(ValueError, match="class factors"):
        supervision(z, batch, batch.interface_mask, "Q", [1, 1])


def test_weighted_balance_recovers_ratio_preserving_reduced_mass():
    y = np.array([[1,1,1],[1,1,0],[0,0,0],[0,1,1],[0,0,0],[1,1,1]])
    real = np.ones_like(y, bool)
    real[-1, 2] = False
    reliable = real.copy()
    reliable[3, 0] = False
    m = fit_masses(y, reliable, real)
    np.testing.assert_allclose(m, [[1., 5/6], [5/6, 2/3]])
    factors = class_multipliers(m)
    corrected = factors * m[1]
    assert corrected.sum() == pytest.approx(m[1].sum())
    np.testing.assert_allclose(corrected / corrected.sum(), m[0] / m[0].sum())
    assert class_multipliers([[10, 0], [8, 0]]) is None
    b, _ = smoke_batch()
    b = replace(b, y=torch.tensor([[1,1,-1],[1,1,1]]))
    t = supervision(torch.zeros(2,3), b, b.interface_mask, "C-B", factors)
    torch.testing.assert_close(t.factor[1], torch.tensor([1/3,1/3,factors[1]/6]))
    assert supervision(torch.zeros(2,3), b, b.interface_mask, "C").factor[1, 2] == pytest.approx(1/3)


def test_grouped_recall_and_midranks():
    score = np.array([2, 1, 1, -3, 1, 1, 0, 3.])
    pos = np.arange(8) < 4
    weight = np.array([7, 1, 1, 1, 20, 1, 9, 1])
    r = ranking(score, pos, weight)
    assert r["threshold"] == 1 and r["recall"] == .9
    assert r["fp"] == 3 and r["fp_weight"] == 22 and r["fpr90"] == pytest.approx(22/31)
    assert ranking([0, 0], [True, False], [1, 2])["auroc"] == .5
    assert ranking([0, 0], [True, True], [1, 2])["fpr90"] is None
    rng = np.random.default_rng(196)
    for _ in range(100):
        scores = rng.integers(-3, 3, 8)
        w = rng.integers(1, 25, 8)
        out = ranking(scores, pos, w)
        cuts = [s for s in scores if 10*w[pos & (scores >= s)].sum() >= 9*w[pos].sum()]
        assert out["threshold"] == max(cuts)
        comparisons = scores[pos, None] - scores[~pos]
        golden = np.average((comparisons > 0) + .5 * (comparisons == 0),
                            weights=w[pos, None] * w[~pos])
        assert out["auroc"] == pytest.approx(golden)
    with pytest.raises(ValueError, match="Invalid"):
        ranking([0, 0], [True, False], [1, 0])


def synthetic():
    rows = [(b, i, state) for b, k in PLATES.items()
            for i, state in enumerate(product([0, 1], repeat=k))
            if not (b == THREE[2] and state == (1, 0, 0))]
    interface = np.array([[1,1,len(t)==3] for _, _, t in rows], bool)
    return dict(board=np.array([b for b, _, _ in rows]), row=np.array([i for _, i, _ in rows]),
                interface=interface, reliable=interface.copy(),
                weight=np.arange(1, len(rows)+1),
                y=np.array([list(t) + ([0] if len(t) == 2 else []) for _, _, t in rows]))


def test_fixed_ties_known_bits_and_unchanged_denominator():
    m = synthetic()
    x = np.zeros_like(m["y"], float)
    x[~m["interface"]] = np.nan
    b = board_report(m, x, m["interface"])
    assert b[THREE[2]]["rates"]["100_exact"]["value"] is None
    assert b[THREE[2]]["rates"]["111_exact"]["value"] == 0
    assert b[TWO[1]]["rates"]["normal_any_fpr"]["value"] == 0
    assert b[TWO[1]]["pairs"]["10/11"]["fpr90"] == 1
    m["reliable"][3, 0] = False
    report = board_report(m, x, m["interface"])
    assert report[TWO[0]]["rates"]["I2_fnr"]["support"] == 2
    assert report[TWO[0]]["rates"]["all_exact"]["support"] == 3
    with pytest.raises(ValueError, match="identity"):
        compare(report, b, "C", "Q")
    assert compare(report, report, "C", "Q")["status"] == "NA"
    with pytest.raises(ValueError, match="ten"):
        compare({}, b, "C", "Q")


def test_board_weights_direction_counts_and_missing_guards():
    m = synthetic()
    ref = board_report(m, m["y"], m["interface"])
    candidate = deepcopy(ref)
    for b, k in PLATES.items():
        p = "10/11" if k == 2 else "101/111"
        ref[b]["pairs"][p]["fpr90"] = .4
        candidate[b]["pairs"][p]["fpr90"] = .4 - (.03 if k == 2 else .01)
    r = compare(candidate, ref, "C", "Q")
    assert r["passed"] and r["main_delta"] == pytest.approx(-.02)
    assert len(r["leave_one_board_out"]) == 10
    assert r["guards"]["K3:100/110_fpr"]["n_boards"] == 3
    assert r["guards"]["K3:101/111_fpr"]["n_boards"] == 4
    assert r["guards"]["K3:100_recall"]["n_boards"] == 3
    assert compare(candidate, ref, "C", "S")["passed"]
    for b in (TWO[0], TWO[1], TWO[2]):
        candidate[b]["pairs"]["10/11"]["fpr90"] = .4
    candidate[TWO[3]]["pairs"]["10/11"]["fpr90"] = 0.
    r = compare(candidate, ref, "C", "Q")
    assert r["main_delta"] < -.02 and not r["passed"]
    candidate[THREE[2]]["rates"]["011_spared"]["value"] = .9
    r = compare(candidate, ref, "C", "S")
    assert r["ranking_pass"] and not r["protected"]
    candidate[THREE[3]]["rates"]["001_recall"]["value"] = None
    assert compare(candidate, ref, "C", "S")["status"] == "NA"


def test_weak_requires_all_extra_guards_and_actual_benefit():
    m = synthetic()
    ref = board_report(m, m["y"], m["interface"])
    new = deepcopy(ref)
    assert not compare(new, ref, "C-B", "C")["passed"]
    for b in PLATES:
        if PLATES[b] == 3:
            ref[b]["rates"]["110_first_two"]["value"] = .96
    for arm in ("C-W", "C-B"):
        assert compare(new, ref, arm, "C")["passed"]
    for name in ("111_exact", "111_I2_recall", "I3_fnr", "001/011_fnr"):
        row = new[THREE[1]]["rates"][name]
        value = row["value"]
        row["value"] = .001 if name.endswith("fnr") else .999
        assert not compare(new, ref, "C-B", "C")["passed"]
        row["value"] = value


def test_identity_and_point_changes():
    m = synthetic()
    bad = dict(m, row=m["row"][::-1])
    z = m["y"].astype(float)
    with pytest.raises(ValueError, match="identical"):
        paired_changes(m, bad, z, z, m["interface"], m["interface"])
    other = z.copy()
    other[0, 0] = 1
    out = paired_changes(m, m, z, other, m["interface"], m["interface"])
    assert out[TWO[0]]["states"]["00"]["point"]["fixed"]["n"] == 1
    assert out[TWO[0]]["bits"][0]["flip_rate"]["support"] == 4


def test_scale_independent_r90_and_just_below_cut():
    s = np.arange(11)
    for unit in (1., .1, .01, 1.7, 5.):
        r = ranking(s, s != 1, np.full(len(s), unit))
        assert r["threshold"] == 2 and r["fpr90"] == 0 and r["recall"] == .9
    w = [np.nextafter(9., 0.), 1., 1.]
    r = ranking([2, 1, 0], [True, False, True], w)
    assert r["threshold"] == 0 and r["fpr90"] == 1


def test_compare_rejects_disjoint_points_and_weight_change():
    m = synthetic()
    x = m["y"]
    a = board_report(m, x, m["interface"])
    for bad in (dict(m, row=m["row"]+10000), dict(m, weight=m["weight"]*2)):
        with pytest.raises(ValueError, match="identity"):
            compare(a, board_report(bad, x, m["interface"]), "C", "Q")


def test_l_unavailable_does_not_correct_a_point():
    m = synthetic()
    z = m["y"].astype(float)
    ref = z.copy()
    ref[0, 1] = 1
    available = m["interface"].copy()
    available[0, 1] = False
    out = paired_changes(m, m, z, ref, available, m["interface"])[TWO[0]]
    assert out["states"]["00"]["point"]["total"]["n"] == 0
    assert out["states"]["00"]["point"]["fixed"]["n"] == 0
    assert out["bits"][1]["total"]["n"] == 3
    assert out["bits"][1]["fixed"]["n"] == 0
    assert out["bits"][0]["total"]["n"] == 4


def test_wrong_to_wrong_state_transfer_is_still_a_prediction_flip():
    meta = synthetic()
    lhs = meta["y"].astype(float)
    rhs = lhs.copy()
    lhs[0, 0], rhs[0, 1] = 1, 1
    out = paired_changes(meta, meta, lhs, rhs, meta["interface"], meta["interface"])
    point = out[TWO[0]]["states"]["00"]["point"]
    assert point["flipped"]["n"] == 1 and point["flip_rate"]["value"] == 1.
    assert point["fixed"]["n"] == 0 and point["broken"]["n"] == 0


def test_k_groups_are_equally_weighted_despite_six_and_four_distinct_boards():
    meta = synthetic()
    ref = board_report(meta, meta["y"], meta["interface"])
    new = deepcopy(ref)
    for board, k in PLATES.items():
        pair = "10/11" if k == 2 else "101/111"
        ref[board]["pairs"][pair]["fpr90"] = .5
        new[board]["pairs"][pair]["fpr90"] = .5
    new[TWO[1]]["pairs"]["10/11"]["fpr90"] = .14
    new[THREE[2]]["pairs"]["101/111"]["fpr90"] = .58
    for control in ("S", "Q"):
        diff = compare(new, ref, "C", control)
        assert diff["groups"][2]["mean"] == pytest.approx(-.06)
        assert diff["groups"][3]["mean"] == pytest.approx(.02)
        assert diff["main_delta"] == pytest.approx(-.02)
        assert not diff["passed"]
