from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from a3_ultrasound.prafe_front_alignment import (
    EDGE, HALF, LEFT, RIGHT, SOURCE_MANIFEST, VERSION, FrontAlignment, estimate, realign_batch,
)
from a3_ultrasound.prafe_run import smoke_batch


def test_front_estimator_recovers_signed_integer_delays_and_keeps_boundary_candidate():
    rng = np.random.default_rng(23)
    template = rng.normal(size=2 * HALF + 1)
    expected = np.array([-LEFT, -23, 0, 32, RIGHT])
    samples = np.full((len(expected) + 1, LEFT + RIGHT + len(template)), np.float32(0.1),
                      dtype=np.float64)
    for row, shift in enumerate(expected):
        start = LEFT + shift
        samples[row, start:start + len(template)] += 2 * template
    lag, score, flags = estimate(samples, template)
    np.testing.assert_array_equal(lag[:-1], expected)
    np.testing.assert_allclose(score[:-1], 1)
    np.testing.assert_array_equal((flags[:-1] & EDGE) > 0, [True, False, False, False, True])
    assert not np.isfinite(score[-1])


def test_front_transition_resolves_a_later_normalized_cycle_tie():
    lag, then = -15, 35
    t = np.arange(-HALF, HALF + 1)
    reference = -t * np.exp(-0.03 * t**2)
    x = np.zeros((1, LEFT + RIGHT + len(t)))
    width = len(t)
    x[0, LEFT + lag:LEFT + lag + width] += 3.0 * reference + 0.02 * np.cos(t)
    x[0, LEFT + then:LEFT + then + width] += reference
    actual, _, _ = estimate(x, reference)
    assert actual.item() == lag


def test_rigid_translation_preserves_signed_rf_and_relative_frozen_geometry():
    batch, anchors = smoke_batch()
    for shifts in ([-LEFT, RIGHT], [0, 0]):
        aligned, new_anchors = realign_batch(batch, anchors, shifts)
        expected_lengths = batch.length_mask.sum(-1) - LEFT - RIGHT
        torch.testing.assert_close(aligned.length_mask.sum(-1), expected_lengths)
        for row, (length, shift) in enumerate(zip(expected_lengths, shifts, strict=True)):
            start = LEFT + shift
            assert torch.equal(aligned.x_raw[row, :length], batch.x_raw[row, start:start + length])
            assert (aligned.x_raw[row, length:] == 0).all()
        assert torch.equal(new_anchors[batch.interface_mask], anchors[batch.interface_mask] - LEFT)
        assert torch.equal(aligned.y, batch.y)
        assert torch.equal(aligned.label_mask, batch.label_mask)
        original_widths = batch.interface_meta[..., 3:] * batch.length_mask.sum(-1)[:, None, None]
        torch.testing.assert_close(aligned.interface_meta[..., 3:] * expected_lengths[:, None, None],
                                   original_widths)


def test_front_alignment_reads_source_manifest_and_verifies_table(tmp_path):
    table = tmp_path / "source_offsets.npz"
    policy = {"name": "guarded", "maximum_residual_samples": 3}
    np.savez(table, metadata=json.dumps({"version": VERSION, "offset_policy": policy,
                                       "boards": [{"board": "b", "records": 3}]}),
             b0_lag=np.array([-2, 0, 4], dtype=np.int8))
    manifest = tmp_path / "CURRENT.json"
    definition = dict(schema=SOURCE_MANIFEST, offset_table=table.name,
                      offset_table_sha256=sha256(table.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(definition), encoding="utf8")
    loaded = FrontAlignment(manifest, "aligned")
    np.testing.assert_array_equal(loaded.shifts["b"], FrontAlignment(table, "aligned").shifts["b"])
    assert loaded.contract()["offset_policy"] == policy
    definition["offset_table_sha256"] = "0" * 64
    manifest.write_text(json.dumps(definition), encoding="utf8")
    with pytest.raises(ValueError, match="offset table hash mismatch"):
        FrontAlignment(manifest, "aligned")
