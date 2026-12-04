from dataclasses import replace
from pathlib import Path

import json

import numpy as np
import pytest
import torch

from a3_ultrasound.models.prafe import (
    EnergySettings, OverlapGeometry, OverlapSettings, energy_statistics, prafe_loss, rf_window,
)
from a3_ultrasound.prafe_run import model_for, read_json, setup, smoke_batch


CONFIG = Path(__file__).resolve().parents[1] / "configs/experiment/prafe_v19_dev16.json"
ENERGY_CONFIG = CONFIG.with_name("prafe_v19_energy20.json")


@pytest.fixture
def inputs():
    setup(23)
    return read_json(CONFIG), smoke_batch()


def geometry(anchors, m):
    shape = (*anchors.shape, m)
    low = (anchors[..., None] - 80).expand(shape)
    high = (anchors[..., None] + 80).expand(shape)
    return OverlapGeometry(torch.zeros(shape), low, high, low, high, torch.ones(shape, dtype=torch.bool))


def test_real_frontend_token_and_bce_gradients(inputs):
    config, (batch, anchors) = inputs
    model = model_for(config["model"], "t1")
    with torch.no_grad():
        original = model.frontend.encode(batch).local_readout.token
    out = model(batch, anchors)
    torch.testing.assert_close(out.global_token, original)
    assert out.local_token.shape == (2, 3, 159)
    assert model.head.network[0].weight.numel() == 9184
    assert int(torch.count_nonzero(out.local_token[0, 2])) == 0
    assert torch.equal(out.gains, torch.ones_like(out.gains))
    loss = prafe_loss(out, batch)
    loss.backward()
    assert model.projection.weight.grad.abs().sum() > 0
    assert model.gate.weight.grad.abs().sum() > 0
    assert prafe_loss(out, replace(batch, label_mask=torch.zeros_like(batch.interface_mask))) is None
    with torch.no_grad():
        relabeled = model(replace(batch, y=1 - batch.y), anchors)
    torch.testing.assert_close(out.logits, relabeled.logits)


def test_gate_bound_and_metadata_shape(inputs):
    config, (batch, anchors) = inputs
    for arm in ("joint", "metadata", "t1"):
        model = model_for(config["model"], arm)
        assert sum(p.numel() for p in model.gate.parameters()) == 304
        model.gate.bias.data.fill_(-100)
        with torch.no_grad():
            out = model(batch, anchors)
        assert torch.all(out.gains >= 0.5)
        assert torch.all(out.gains <= 2)
        torch.testing.assert_close(out.gains[:, 0], torch.ones_like(out.gains[:, 0]))
        torch.testing.assert_close(out.gains[1, 2], torch.full_like(out.gains[1, 2], 0.5))
        assert not out.support[0, 2].any()


@pytest.mark.parametrize("m,width", [(1, 299), (2, 311)])
def test_o_slot_duplicate_zeros_and_geometry(inputs, m, width):
    config, (batch, anchors) = inputs
    model = model_for(config["model"], "local", overlap_slots=m,
                      overlap_settings=OverlapSettings(5, 3, 0.02))
    relation = geometry(anchors, m)
    with torch.no_grad():
        nominal = model(batch, anchors, relation)
        only_mask = model(batch, anchors, relation, mask_only=True)
        empty = model(batch, anchors, replace(relation, eligible=torch.zeros_like(relation.eligible)))
        real_zero = model(replace(batch, x_raw=torch.zeros_like(batch.x_raw)), anchors, relation)
        outside = model(batch, anchors, replace(relation, shift=relation.shift + 999))
    assert model.head.network[0].in_features == width
    with pytest.raises(ValueError, match="explicit O geometry"):
        model(batch, anchors)
    assert torch.equal(nominal.support, only_mask.support)
    assert not empty.support[..., -m:].any()
    assert not outside.support[..., -m:].any()
    assert real_zero.support[..., 2].any()
    if m == 2:
        assert not nominal.support[..., 3].any()
    assert not torch.equal(nominal.local_token, only_mask.local_token)
    assert torch.isfinite(real_zero.local_token).all()


@pytest.mark.parametrize("shift", [0.5, 1e-6])
def test_fractional_overlap_requires_both_native_reference_samples(inputs, shift):
    config, (batch, anchors) = inputs
    model = model_for(config["model"], "local", overlap_slots=1,
                      overlap_settings=OverlapSettings(3, 1, 0.02))
    relation = geometry(anchors, 1)
    eligible = torch.zeros_like(relation.eligible)
    eligible[0, 0, 0] = True
    point = torch.full_like(relation.target_start, 100)
    exact = replace(relation, eligible=eligible, target_start=point, target_end=point,
                    reference_start=point, reference_end=point)
    with torch.no_grad():
        supported = model(batch, anchors, exact)
        unsupported = model(batch, anchors, replace(exact, shift=exact.shift + shift))
    assert supported.support[0, 0, 1, 2]
    assert not unsupported.support[..., 2].any()


def test_joint_and_t1_share_single_reference_gain(inputs):
    config, (batch, anchors) = inputs
    t1 = model_for(config["model"], "t1")
    joint = model_for(config["model"], "joint")
    with torch.no_grad():
        t1.gate.weight.normal_(std=0.02)
        t1.gate.bias.fill_(0.2)
        joint.load_state_dict(t1.state_dict())
        a = t1(batch, anchors).gains
        b = joint(batch, anchors).gains
    torch.testing.assert_close(a[:, :2], b[:, :2])


@pytest.mark.parametrize("o1_mode", ["off", "score", "mask-only"])
def test_development_writer_with_synthetic_panels(inputs, tmp_path, monkeypatch, o1_mode):
    from a3_ultrasound.prafe_o1 import O1Manifest
    from a3_ultrasound import prafe_run

    config, (batch, anchors) = inputs

    class ToyPanel:
        refs = np.array([[0, 0], [1, 0]])
        shards = [{"entity": "toy-a"}, {"entity": "toy-b"}]
        timebase_rows = {
            entity: {"selected_tau": center[:count].tolist()}
            for entity, center, count in zip(("toy-a", "toy-b"), anchors, (2, 3))
        }
        evaluation_weights = np.array([3.0, 0.5])
        validation_sampling = {"policy": "synthetic"}
        config = {"timebase_calibration_sha256": "synthetic-timebase"}

        def batches(self, size, device, generator=None):
            assert generator is None
            yield replace(batch, label_mask=None), torch.tensor([0, 1])

        def identity(self, index):
            return "toy-point-" + str(index), self.shards[index]["entity"]

        def __len__(self):
            return 2

    panel = ToyPanel()
    frozen = tmp_path / "synthetic-inputs.json"
    frozen.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(prafe_run, "load_panels",
                        lambda *_: ({"epoch_selection_root": "synthetic"},
                                    {"fold": "F1"}, "toy-signature", panel, panel))
    monkeypatch.setattr(prafe_run, "use_epoch", lambda *args, **kw: "toy-epoch")
    config["optimization"]["epochs"] = 1
    output = tmp_path / "toy-run"
    kwargs = {}
    if o1_mode != "off":
        slot = dict(path_id="synthetic-path", reference_id="synthetic-first-echo",
                    arrival=285.25, reference_center=100, target_start=275, target_end=295,
                    reference_start=90, reference_end=110, support_source="synthetic")
        manifest = dict(version="a3-prafe-o1-geometry-v1", fold="F1", purpose="diagnostic",
                        source_timebase_sha256="synthetic-timebase",
                        slots=1, settings_source="synthetic", settings=dict(
                            width=3, minimum_pairs=2, noise_scale=0.02), boards={
                            "toy-a": dict(targets=[[None], [slot]], missing_reason="not supplied"),
                            "toy-b": dict(targets=[[None], [None], [None]], missing_reason="not supplied"),
                        })
        manifest_path = tmp_path / "o1.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        o1 = O1Manifest(manifest_path)
        with pytest.raises(ValueError, match="different fold"):
            o1.bind("F2", panel)
        monkeypatch.setitem(panel.config, "timebase_calibration_sha256", "other-timebase")
        with pytest.raises(ValueError, match="loaded RF timebase"):
            o1.bind("F1", panel)
        monkeypatch.setitem(panel.config, "timebase_calibration_sha256", "synthetic-timebase")
        with pytest.raises(ValueError, match="requires reviewed geometry"):
            prafe_run.run_development(config, frozen, "F1", output, "t1", "cpu", o1=o1)
        monkeypatch.setattr(prafe_run, "load_panels", lambda *_: (
            {"epoch_selection_root": "synthetic", "validation_manifest_sha256": "toy-val"},
            {"fold": "F1"}, "toy-signature", panel, panel))
        audit = tmp_path / "audit"
        prafe_run.run_o1_audit(config, frozen, "F1", audit, "cpu", o1)
        coverage = read_json(audit / "O1_AUDIT.json")["panels"]["validation"]["support"]
        assert coverage[0]["supported_records"] == 0
        assert coverage[1]["supported_records"] == 1
        assert coverage[1]["supported_centers"] == 20
        bad_meta = batch.interface_meta.clone()
        bad_meta[0, 1, 1] += 0.01
        with monkeypatch.context() as inconsistent:
            inconsistent.setattr(panel, "batches", lambda *_: [
                (replace(batch, interface_meta=bad_meta), torch.tensor([0, 1]))
            ])
            with pytest.raises(ValueError, match="Structural Query and native anchors disagree"):
                prafe_run.run_o1_audit(config, frozen, "F1", tmp_path / "invalid", "cpu", o1)
        manifest["purpose"] = "reviewed"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        reviewed = O1Manifest(manifest_path)
        assert reviewed.sha256 != o1.sha256
        kwargs = dict(o1=reviewed, mask_only=o1_mode == "mask-only")
    result = prafe_run.run_development(config, frozen, "F1", output, "t1", "cpu", **kwargs)
    assert result["validation_records"] == 2
    rows = [json.loads(line) for line in (output / "VALIDATION.jsonl").read_text().splitlines()]
    assert [row["sample_weight"] for row in rows] == [3.0, 0.5]
    assert rows[0]["label_mask"] == [True, True, False]
    assert [row["sample_id"] for row in rows] == ["toy-point-0", "toy-point-1"]
    assert read_json(output / "RESOLVED.json")["o1_mode"] == o1_mode
    if o1_mode != "off":
        checkpoint = torch.load(output / "FINAL.pt", weights_only=True)
        assert checkpoint["o1_mode"] == o1_mode
        assert checkpoint["o1_manifest_sha256"] == reviewed.sha256
        assert rows[0]["o1_support"][1] == [[False], [True], [False]]
        assert rows[1]["o1_support"][1] == [[False], [False], [False]]
    assert (output / "FINAL.pt").is_file()
    assert (output / "EPOCHS.jsonl").is_file()


def test_partially_overlapping_o_slots_keep_each_support(inputs):
    config, (batch, anchors) = inputs
    model = model_for(config["model"], "local", overlap_slots=2,
                      overlap_settings=OverlapSettings(3, 3, 0.02))
    relation = geometry(anchors, 2)
    eligible = torch.zeros_like(relation.eligible)
    eligible[0, 0, :] = True
    start = torch.full_like(relation.target_start, 95)
    end = torch.full_like(start, 100)
    start[..., 1] = 98
    end[..., 1] = 102
    relation = replace(relation, eligible=eligible, target_start=start, target_end=end)
    with torch.no_grad():
        result = model(batch, anchors, relation)
    assert result.support[0, 0, 1, 2:].tolist() == [True, True]


def test_energy_masks_and_exact_power_statistics(inputs):
    _, (batch, anchors) = inputs
    _, _, _, waveform, valid, bins = rf_window(batch, anchors)
    values = torch.zeros_like(waveform)
    values[1, 1] = 4
    values[1, 2] = 8
    valid[0, 0] = False
    valid[0, 0, 4:6] = True  # Two points cannot support a three-point relation.
    valid[1, 2, :60] = False
    stats, reference, support = energy_statistics(values, valid, bins, EnergySettings(5, 3, 0.5))
    assert not support[0].any() and not support[1, 0].any()
    assert support[1, 1, :, 0].all() and not support[1, 1, :, 1].any()
    assert not support[1, 2, 0].any() and support[1, 2, 1:].all()
    torch.testing.assert_close(reference[1, 2, 1], torch.tensor([0.25, 16.25]).log())
    torch.testing.assert_close(stats[1, 2, 1], torch.full((2, 3), 64.25).log())
    assert torch.count_nonzero(stats[~support]) == 0


def test_te_a_and_energy_stats_share_information_and_o_support(inputs):
    config, (batch, anchors) = inputs
    kwargs = dict(energy_settings=EnergySettings(9, 5, 0.02),
                  overlap_slots=1, overlap_settings=OverlapSettings(5, 3, 0.02))
    ordinary = model_for(config["model"], "energy-stats", **kwargs).eval()
    relative = model_for(config["model"], "te-a", **kwargs).eval()
    relation = geometry(anchors, 1)
    with torch.no_grad():
        relative.load_state_dict(ordinary.state_dict())
        # Transform the first layer so the two coordinates give the same initial function.
        weights = relative.head.network[0].weight[:, -30:].reshape(-1, 6, 5)
        weights[..., 3] += weights[..., :3].sum(-1)
        a = ordinary(batch, anchors, relation)
        b = relative(batch, anchors, relation)
        assert ordinary.head.network[0].in_features == relative.head.network[0].in_features == 329
        assert torch.equal(a.support, b.support) and torch.equal(a.energy_support, b.energy_support)
        torch.testing.assert_close(a.logits, b.logits, atol=2e-6, rtol=1e-5)
        masked_o = relative(batch, anchors, relation, mask_only=True)
        assert torch.equal(b.energy_support, masked_o.energy_support)
        torch.testing.assert_close(b.local_token[..., -30:], masked_o.local_token[..., -30:])
        r = b.local_token[..., -30:].reshape(2, 3, 3, 2, 5)
        q = a.local_token[..., -30:].reshape_as(r)
        torch.testing.assert_close(r[..., :3] + r[..., 3:4], q[..., :3])


def test_target_only_energy_matches_support_without_reference_amplitude(inputs, tmp_path):
    from a3_ultrasound.prafe_run import save_predictions

    config, (batch, anchors) = inputs
    settings = EnergySettings(9, 5, 0.02)
    models = {arm: model_for(config["model"], arm, energy_settings=settings).eval()
              for arm in ("energy-target-only", "energy-stats", "te-a")}
    target_model = models["energy-target-only"]
    assert {m.head.network[0].in_features for m in models.values()} == {317}
    assert len({sum(p.numel() for p in m.parameters()) for m in models.values()}) == 1

    waveform = batch.x_raw.clone()
    waveform[..., 20:125] = 0  # A valid zero upstream window for the perturbation.
    zero = replace(batch, x_raw=waveform)
    shifted = waveform.clone()
    shifted[..., 20:125] = 4
    changed = replace(batch, x_raw=shifted)
    with torch.no_grad():
        outputs = {arm: model(zero, anchors) for arm, model in models.items()}
        target = outputs["energy-target-only"]
        ablated = target.local_token[..., -30:].reshape(2, 3, 3, 2, 5)
        ordinary = outputs["energy-stats"].local_token[..., -30:].reshape_as(ablated)
        assert target.energy_support[1, 2, :, 0].all()
        assert not target.energy_support[0, 2].any()
        assert all(torch.equal(target.energy_support, out.energy_support) for out in outputs.values())
        torch.testing.assert_close(ablated[..., :3], ordinary[..., :3])
        torch.testing.assert_close(ablated[..., 4], ordinary[..., 4])
        assert torch.count_nonzero(ablated[..., 3]) == 0
        target_changed = target_model(changed, anchors).local_token[..., -30:].reshape_as(ablated)
        ordinary_changed = models["energy-stats"](changed, anchors).local_token[..., -30:].reshape_as(ablated)
        torch.testing.assert_close(target_changed[:, 2], ablated[:, 2])
        assert not torch.equal(ordinary_changed[1, 2, :, 0, 3], ordinary[1, 2, :, 0, 3])

    class Panel:
        refs = np.array([[0, 0], [1, 0]])
        shards = [{"entity": "K2"}, {"entity": "K3"}]
        timebase_rows = {"K2": {"selected_tau": [100.0, 285.25]},
                         "K3": {"selected_tau": [100.25, 260.0, 425.5]}}
        evaluation_weights = np.ones(2)

        def batches(self, _size, _device):
            yield zero, [0, 1]

        def identity(self, index):
            return str(index), ("K2", "K3")[index]

    prediction_path = tmp_path / "VALIDATION.jsonl"
    save_predictions(target_model, Panel(), "cpu", 2, prediction_path)
    predictions = [json.loads(line) for line in prediction_path.read_text(encoding="utf8").splitlines()]
    assert [row["energy_support"] for row in predictions] == target.energy_support.tolist()


def test_epoch_checkpoint_can_resume_with_same_optimizer_and_rng(inputs, tmp_path, monkeypatch):
    from a3_ultrasound import prafe_run
    from a3_ultrasound.models.prafe import PrafeOutput

    config, (batch, _) = inputs
    config["optimization"]["epochs"] = 6

    class ToyPanel:
        evaluation_weights = np.ones(2)
        validation_sampling = {"policy": "synthetic"}

        def __len__(self):
            return 2

        def batches(self, _size, _device):
            yield batch, [0, 1]

        def identity(self, index):
            return f"toy-{index}", "toy-board"

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(1, 1))

    def predict(model, batch, *_):
        logits = model.head(batch.interface_meta[..., :1]).squeeze(-1)
        return PrafeOutput(logits, logits, logits, logits, logits.bool())

    panel = ToyPanel()
    frozen = tmp_path / "frozen.json"
    frozen.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(prafe_run, "load_panels", lambda *_: (
        {"epoch_selection_root": "synthetic"}, {"fold": "F1"}, "toy-signature", panel, panel))
    monkeypatch.setattr(prafe_run, "use_epoch", lambda *a, **k: "toy-epoch")
    monkeypatch.setattr(prafe_run, "model_for", lambda *a, **k: ToyModel())
    monkeypatch.setattr(prafe_run, "predict", predict)
    complete, restored = tmp_path / "complete", tmp_path / "restored"
    prafe_run.run_development(config, frozen, "F1", complete, "local", "cpu")
    resume = complete / "EPOCH_05.pt"
    prafe_run.run_development(config, frozen, "F1", restored, "local", "cpu", resume=resume)
    assert (complete / "VALIDATION.jsonl").read_bytes() == (restored / "VALIDATION.jsonl").read_bytes()
    assert read_json(restored / "RESOLVED.json")["start_epoch"] == 6
    with pytest.raises(ValueError, match="differs from the cell contract"):
        prafe_run.run_development(config, frozen, "F2", tmp_path / "wrong", "local", "cpu", resume=resume)
    monkeypatch.setattr(prafe_run, "execution_identity", lambda _: {"torch": "other-build"})
    with pytest.raises(ValueError, match="differs from the cell contract"):
        prafe_run.run_development(config, frozen, "F1", tmp_path / "wrong-build", "local", "cpu", resume=resume)


@pytest.mark.parametrize("changed", [{"epochs": 0}, {"epochs": 15}, {"batch_size": 32}])
def test_energy20_rejects_unregistered_training_budget(changed, tmp_path):
    from a3_ultrasound import prafe_run

    config = read_json(ENERGY_CONFIG)
    config["optimization"].update(changed)
    with pytest.raises(ValueError, match="epochs|budget"):
        prafe_run.check_epochs(None, {}, config, None)
    with pytest.raises(ValueError, match="epochs|budget"):
        prafe_run.run_development(config, tmp_path / "missing", "F1", tmp_path / "out", "local", "cpu")
    assert not (tmp_path / "out").exists()
