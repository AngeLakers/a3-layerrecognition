import json

import pytest

from a3_ultrasound.evaluation.prafe_location import evaluate_files


def test_location_requires_complete_labels_and_uses_weighted_ties(tmp_path):
    first = tmp_path / "f1.jsonl"
    second = tmp_path / "f2.jsonl"

    def row(point, state, logits, weight, *, mask=(True, True, True), board="toy"):
        return dict(sample_id=point, specimen_id=board, y=[*map(int, state), -1],
                    logits=[*logits, 0], sample_weight=weight,
                    interface_mask=[True, True, True, False], label_mask=[*mask, False])

    def write(path, rows):
        path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    write(first, [
        row("a", "110", [2, 1, 0], 2),
        row("b", "110", [2, 0, 0], 1),
        row("c", "101", [2, 0, 0], 3),
        row("d", "101", [2, -1, 1], 1),
        row("e", "101", [1, 30, -30], 100, mask=(True, False, True)),
        row("f", "101", [1, 30, -30], 100, mask=(True, False, True), board="incomplete"),
    ])
    write(second, [row("a", "110", [2, -1, 1], 1), row("d", "101", [2, 1, -1], 1)])
    result = evaluate_files({"F1": first, "F2": second})
    a = result["fold_boards"]["F1"]["toy"]
    assert a["support"]["101"]["records"] == 2
    assert (a["observed_k3"], a["complete_k3"], a["eligible_pair"]) == (5, 4, 4)
    no_labels = result["fold_boards"]["F1"]["incomplete"]
    assert (no_labels["observed_k3"], no_labels["complete_k3"], no_labels["eligible_pair"]) == (1, 0, 0)
    assert no_labels["metrics"]["pair_auc"] is None
    assert a["metrics"]["pair_auc"] == pytest.approx(0.875)
    assert a["metrics"]["pair_balanced_accuracy"] == pytest.approx(0.625)
    assert a["metrics"]["i1_false_positive_rate"]["value"] is None
    assert a["metrics"]["forced_101_as_110"]["value"] == pytest.approx(0.75)
    assert a["metrics"]["exact_101_as_110"]["value"] == pytest.approx(0)
    assert result["physical_board_equal_mean"]["pair_auc"] == {"value": 0.4375, "boards": 1}
