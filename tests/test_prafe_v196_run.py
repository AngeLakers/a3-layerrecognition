"""Smoke the full plumbing only on short-lived artificial fixtures."""
import csv
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from a3_ultrasound import prafe_v196_data as data
from a3_ultrasound import prafe_v196_report as report
from a3_ultrasound import prafe_v196_run as run
from a3_ultrasound.models.prafe_v196 import CORE, OPTIONAL
from a3_ultrasound.prafe_run import fingerprint, read_json, smoke_batch
from a3_ultrasound.prafe_v195_r1_run import arrays
from a3_ultrasound.prafe_v196_diagnostics import EpochAudit, branch_values, gradients
from a3_ultrasound.prafe_v196_loss import supervision
from test_prafe_v196_data import TWO, simulated_names, synthetic_registration


def fixture(tmp_path, monkeypatch, epochs=1):
    source, cfg = synthetic_registration(tmp_path, monkeypatch)
    # Only this artificial test changes the number of iterations.
    cfg["epochs"] = epochs
    monkeypatch.setattr(run, "design", lambda: cfg)
    monkeypatch.setattr(report, "design", lambda: cfg)
    lock = tmp_path/"generated"
    data.prepare_all(source, lock)
    return source, lock, cfg


def identity(group, arm, lock, record):
    return dict(group=group, arm=arm, version=data.VERSION, registered=record["identity"],
                runtime=dict(package_sha256="synthetic"), support_sha256=fingerprint(lock/"SUPPORT.json"),
                group_lock_sha256=fingerprint(lock/group/"LOCK.json"))


def test_no_implicit_launch_missing_permission_or_expired_deadline(tmp_path):
    args = run.parser()
    for cmd in ([], ["prepare", "--inputs", "x", "--output", "y"],
                ["smoke", "--inputs", "x", "--output", "y"], ["fit"]):
        with pytest.raises(SystemExit):
            args.parse_args(cmd)
    with pytest.raises(ValueError, match="offset"):
        run.parse_deadline("2026-12-15T03:00:00")
    expired = datetime(2020,1,1,tzinfo=timezone.utc)
    with pytest.raises(TimeoutError):
        run.run_registered(SimpleNamespace(deadline=expired, arm="Q", approved="core"))
    with pytest.raises(ValueError, match="scope"):
        run.run_registered(SimpleNamespace(arm="C-B", approved="core"))
    with pytest.raises(ValueError, match="scope"):
        run.run_registered(SimpleNamespace(arm="C-B", approved="C-W"))
    with pytest.raises(ValueError, match="CUDA"):
        run.run_registered(SimpleNamespace(arm="L", approved="core", deadline=None, device="cpu"))


def test_branch_diagnostics_masked_zero_and_gradient_oracle():
    b, a = smoke_batch()
    net, _, _ = run.factory("C", data.SETTINGS, {}, "cpu")
    net.eval()
    out = net.read(b, a)
    stats = branch_values(net, out)
    assert stats["reference_cos"].isnan().all()
    with torch.no_grad():
        net.gate.weight.fill_(.01)
    grad, stats = gradients(net, b, a)
    assert all(v > 0 for v in grad["conv"]["rms"].values())
    assert set(grad["backbone"]["cosine"]) == {"I1_I2", "I1_I3", "I2_I3"}
    assert all(x.grad is None for x in net.parameters())
    assert stats["reference_cos"][1, 2] == pytest.approx(1.)
    assert stats["reference_cancellation"][1, 2] == pytest.approx(0., abs=1e-6)
    labels = replace(b, y=torch.tensor([[1,0,-1],[1,1,1]]))
    logits = torch.randn(2, 3, requires_grad=True)
    terms = supervision(logits, labels, b.interface_mask, "C-W")
    terms.loss().backward()
    audit = EpochAudit()
    audit.observe(terms, logits, labels)
    row = audit.finish()
    for i, key in enumerate(("10", "111")):
        for j, item in enumerate(row["states"][key]):
            assert item["sum_abs_logit_gradient"] == pytest.approx(abs(logits.grad[i,j].item()))


def test_emulated_profile_and_resume_reproduce_uninterrupted_state(tmp_path, monkeypatch):
    src, lock, cfg = fixture(tmp_path, monkeypatch, epochs=2)
    group, arm = "G1", "C"
    ds, rd, val, rec = data.open_group(src, lock, group)
    ident = identity(group, arm, lock, rec)
    device = torch.device("cpu")
    p = run.profile(ds, rd, rec, lock/group, arm, device, None, warm=1, steps=1)
    receipt = dict(identity=ident, profile=p)
    run.validate_profile(receipt, ident)
    with pytest.raises(ValueError, match="matching"):
        run.validate_profile(receipt, dict(ident, arm="S"))
    raw = tmp_path/"fresh"
    clean, _ = run.fit_cell(ds, rd, lock/group, raw, ident, rec, arm, device, None)
    path = tmp_path/"restored"
    clock = run.check_deadline

    def interrupt(_):
        if (path/"RESUME.pt").exists():
            raise TimeoutError("simulated pause")

    monkeypatch.setattr(run, "check_deadline", interrupt)
    with pytest.raises(TimeoutError):
        run.fit_cell(ds, rd, lock/group, path, ident, rec, arm, device, None)
    assert (path/"attempt_001"/"FIT_FAILED.json").is_file() and not (path/"DONE.json").exists()
    monkeypatch.setattr(run, "check_deadline", clock)
    with pytest.raises(ValueError, match="resume"):
        run.fit_cell(ds, rd, lock/group, path, dict(ident, arm="S"), rec, arm, device, None, resume=True)
    resumed, attempt = run.fit_cell(ds, rd, lock/group, path, ident, rec, arm, device, None, resume=True)
    assert len(read_json(attempt/"HISTORY.json")) == 2
    for k, x in clean.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[k], x, atol=0, rtol=0)
    original = Path.replace

    def interrupt_publish(self, target):
        if target.name == "DONE.json":
            raise OSError("simulated interruption during publish")
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_publish)
        with pytest.raises(OSError, match="publish"):
            run.evaluate_cell(resumed, ds["val"], rd, val, attempt, ident, device, None)
    assert not (path/"DONE.json").exists()
    restored, attempt = run.fit_cell(ds, rd, lock/group, path, ident, rec, arm, device, None, resume=True)
    run.evaluate_cell(restored, ds["val"], rd, val, attempt, ident, device, None)
    history = read_json(attempt/"HISTORY.json")
    assert [row["attempt"] for row in history] == ["attempt_001", "attempt_002"]
    report.verify_diagnostics(path, arm, history)
    with (path/"attempt_001"/"branches_01.npz").open("ab") as fh:
        fh.write(b"bad")
    with pytest.raises(ValueError, match="diagnostics"):
        report.verify_diagnostics(path, arm, history)
    values = arrays(attempt/"BRANCHES.npz")
    assert not values["off_unit_gain"][:, 0].any()
    assert (values["off_unit_gain"][:, 1] != 0).any()
    d = read_json(attempt/"INTERVENTIONS.json")
    assert d["off_unit_gain"][TWO[0]]["bits"][0]["flipped"]["n"] == 0
    with pytest.raises(ValueError, match="overwritten"):
        run.fit_cell(ds, rd, lock/group, path, ident, rec, arm, device, None, resume=True)


def test_artificial_screen_roundtrip_and_refuse_corrupt_or_incomplete(tmp_path, monkeypatch):
    src, lock, cfg = fixture(tmp_path, monkeypatch)
    root = tmp_path/"artificial"
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(root, lock, tmp_path/"initial")
    assert len(read_json(tmp_path/"initial"/"INCOMPLETE.json")["missing"]) == 42
    for g in data.GROUPS:
        ds, rd, val, rec = data.open_group(src, lock, g)
        for arm in CORE + OPTIONAL:
            ident = identity(g, arm, lock, rec)
            net, attempt = run.fit_cell(ds, rd, lock/g, root/g/arm, ident, rec, arm, device, None)
            run.evaluate_cell(net, ds["val"], rd, val, attempt, ident, device, None)
    (root/"G1"/"C-B").rename(root/"G1"/"deferred")
    cw = report.aggregate(root, lock, tmp_path/"only_cw", weak_arms=("C-W",))
    assert "C-W_vs_C" in cw["comparisons"] and "C-B_vs_C" not in cw["comparisons"]
    assert cw["weak_candidate_passed"] is None
    assert cw["training_code_sha256"] == "synthetic" and len(cw["replay_code_sha256"]) == 64
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(root, lock, tmp_path/"incomplete", weak_arms=OPTIONAL)
    (root/"G1"/"deferred").rename(root/"G1"/"C-B")
    result = report.aggregate(root, lock, tmp_path/"synthetic_replay", weak_arms=OPTIONAL)
    assert result["arms"] == list(CORE + OPTIONAL)
    with (tmp_path/"synthetic_replay"/"EFFECTS.csv").open(encoding="utf-8", newline="") as stream:
        effects = list(csv.DictReader(stream))
    assert len(effects) == 10 * len(result["comparisons"])
    cq = [r for r in effects if r["candidate"] == "C" and r["reference"] == "Q"]
    assert len({row["board"] for row in cq}) == len(cq) == 10
    for row in cq:
        assert row["group"] == cfg["boards"][row["board"]]["score_panel"]
        assert float(row["delta_fpr90_pp"]) == pytest.approx(
            100*result["comparisons"]["C_vs_Q"]["groups"][int(row["K"])]["by_board"][row["board"]])
    assert result["comparisons"]["C_vs_Q"]["status"] == "assessable"
    assert result["comparisons"]["C-B_vs_C"]["status"] == "assessable"
    assert result["comparisons"]["C_vs_S"]["groups"][2]["required"] == 4
    assert result["comparisons"]["C_vs_S"]["groups"][3]["required"] == 3
    assert len(result["comparisons"]["C_vs_Q"]["leave_one_board_out"]) == 10
    matched = read_json(tmp_path/"synthetic_replay"/"MATCHED_FPR.json")
    assert "L" not in matched and len(matched["C"]) == 10
    for arms in matched.values():
        for budgets in arms.values():
            for rec in budgets.values():
                assert rec["fpr"]["value"] <= rec["budget"]
    with (root/"G1"/"C-B"/"attempt_001"/"FIXED_FIT_ROWS.npy").open("ab") as fh:
        fh.write(b"bad")
    with pytest.raises(ValueError, match="diagnostics"):
        report.aggregate(root, lock, tmp_path/"missing_diagnostics", weak_arms=OPTIONAL)
    with (root/"G1"/"S"/"attempt_001"/"FINAL.pt").open("ab") as fh:
        fh.write(b"bad")
    with pytest.raises(ValueError, match="changed cell"):
        report.aggregate(root, lock, tmp_path/"bad")


def test_missing_i3_class_blocks_only_the_balanced_candidate():
    cfg = data.SETTINGS
    rec = dict(balance=data.class_multipliers([[4., 0.], [3., 0.]]))
    with pytest.raises(ValueError, match="two-class"):
        run.factory("C-B", cfg, rec, "cpu")
    for arm in ("C-W", "C"):
        assert run.factory(arm, cfg, rec, "cpu")[2] is None


@pytest.mark.parametrize("arms,count", [((), 42), (("C-W",), 48), (("C-B",), 48), (OPTIONAL, 54)])
def test_explicit_reporting_scope(tmp_path, monkeypatch, arms, count):
    _, lock, _ = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(tmp_path/"cells", lock, tmp_path/"out", weak_arms=arms)
    missing = read_json(tmp_path/"out"/"INCOMPLETE.json")["missing"]
    assert len(missing) == count and set(s.split("/")[1] for s in missing) == set(CORE + arms)


def test_b1_unsupported_does_not_mask_remaining_comparisons(tmp_path, monkeypatch):
    # Synthetic support failure at preparation, not a missing or failed training cell.
    energy = data.energy_from_fit
    groups = iter(data.GROUPS)

    def unavailable_first(*args):
        if next(groups) == data.GROUPS[0]:
            return dict(status="unavailable", reason="mock")
        return energy(*args)

    monkeypatch.setattr(data, "energy_from_fit", unavailable_first)
    _, lock, cfg = fixture(tmp_path, monkeypatch)
    root = tmp_path/"cells"
    from test_prafe_v196_metrics import synthetic
    meta = synthetic()
    mock = dict(meta, logit=meta["y"].astype(float), available=meta["interface"])
    monkeypatch.setattr(report, "collect_arm", lambda *args: (mock, "synthetic"))
    for g in data.GROUPS:
        for arm in CORE:
            if arm != "B1" or g == data.GROUPS[1]:
                cell = root/g/arm
                cell.mkdir(parents=True)
                (cell/"DONE.json").touch()
    out = tmp_path/"partial"
    result = report.aggregate(root, lock, out)
    assert result["status"] == "INCOMPLETE_B1_UNSUPPORTED"
    assert set(result["unsupported_B1"]) == {"G1"}
    assert result["B1_inventory"]["done_markers"] == ["G2"]
    assert result["B1_inventory"]["missing_markers"] == ["G1", "G3", "G4", "G5", "G6"]
    assert result["structural_screen_passed"] is None and result["weak_candidate_passed"] is None
    assert "C_vs_Q" in result["comparisons"] and "C_vs_B1" not in result["comparisons"]
    assert (out/"PARTIAL_REPORT.json").exists() and not (out/"REPORT.json").exists()
    assert (out/"PARTIAL_EFFECTS.csv").exists() and not (out/"EFFECTS.csv").exists()


def test_matched_q_replay_keeps_budget_but_can_change_decisions():
    from test_prafe_v196_metrics import synthetic
    meta = synthetic()
    score = meta["y"].astype(float)*.5-1
    row = report.matched_point_fpr(meta, score, score)[TWO[0]]["normal_Q_zero"]
    assert row["threshold"] == -1 and row["budget"] == 0
    assert row["abnormal_exact"]["value"] == 1 and not (score > 0).any()


def test_effect_direction_denominator_and_zero_logit():
    from test_prafe_v196_metrics import synthetic
    from test_prafe_v196_data import simulated_design
    cfg = simulated_design()
    m = synthetic()
    ref = m["y"].astype(float)
    cand = ref.copy()
    cand[2, 1] = 2  # 10 becomes 11
    cand[3, 1] = 0  # 11 becomes 10
    assert m["y"][:4, :2].tolist() == [[0,0], [0,1], [1,0], [1,1]]
    scores = {name: report.board_report(m, x, m["interface"]) for name, x in (("C",cand),("Q",ref))}
    contrast = report.compare(scores["C"], scores["Q"], "C", "Q",
                              missing_100_board=cfg["missing_100_board"])
    flips = report.paired_changes(m, m, cand, ref, m["interface"], m["interface"])
    rows = list(report.effect_rows(contrast, scores, flips, cfg))
    first = next(r for r in rows if r["board"] == TWO[0])
    assert len(rows) == 10 and first["delta_fpr90_pp"] == 100
    assert first["fixed_delta_pair_fnr_pp"] == 100 and first["fixed_delta_pair_fpr_pp"] == 100
    assert first["I2_broken_n"] == 2 and first["I2_broken_weight"] == 7
    assert first["I2_fixed_n"] == 0 and first["I2_total_n"] == 4
