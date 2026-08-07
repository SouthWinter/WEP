import numpy as np
import pytest

from recap.qwdc_matched_budget_baselines import _select_hidden_columns, matched_budget_baseline_analysis


def test_hidden_column_selection_uses_training_association():
    x = np.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.asarray([0, 1, 0, 1])
    assert _select_hidden_columns(x, y, 1).tolist() == [1]
from recap.qwdc_witness_route import _fold_bucket


def test_matched_budget_report_includes_calibration_and_hidden_probes():
    rows = []
    score_rows = []
    for index in range(40):
        sample_id = f"sample-{index}"
        error = float(index % 5 == 0 or index % 7 == 0)
        confidence = -2.0 + 0.8 * error + 0.01 * index
        hidden = [
            error + 0.01 * index,
            -error + 0.02 * index,
            0.1 * (index % 3),
            0.2 * (index % 4),
            error - 0.03 * index,
            0.04 * index,
            -0.05 * index,
            error + 0.06 * index,
        ]
        rows.append(
            {
                "sample_id": sample_id,
                "error": error,
                "confidence_risk": confidence,
                "hidden_probe_layers": [1, 3],
                "hidden_probe_dim_per_layer": 4,
                "hidden_probe_features": hidden,
                "layer_risks": {"original": 0.0},
            }
        )
        fold = _fold_bucket(sample_id, seed=0, folds=5)
        score_rows.append(
            {
                "sample_id": sample_id,
                "error": error,
                "confidence": confidence,
                "ensemble_fused": confidence + 0.5 * error,
                "selected_k": 2 + (fold % 2),
            }
        )
    report = matched_budget_baseline_analysis(rows, score_rows, folds=5, seed=0)
    names = {method["name"] for method in report["methods"]}
    assert {
        "confidence",
        "temperature",
        "platt",
        "isotonic",
        "hidden_matched",
        "hidden_matched_conf",
        "hidden_full_conf",
        "hidden_mlp_conf",
        "wep",
    } <= names
    assert report["hidden_feature_dim"] == 8
    assert report["hidden_mlp_architecture"] == [64, 16, 1]
    assert report["hidden_mlp_parameter_count"] > 0


def test_matched_budget_grouped_folds_keep_images_together():
    rows = []
    score_rows = []
    for image_index in range(20):
        for question_index in range(2):
            sample_id = f"image-{image_index}-question-{question_index}"
            error = float((image_index + question_index) % 4 == 0)
            confidence = float(error + image_index / 100.0)
            rows.append(
                {
                    "sample_id": sample_id,
                    "image_group": f"image-{image_index}",
                    "hidden_probe_layers": [1],
                    "hidden_probe_dim_per_layer": 2,
                    "hidden_probe_features": [error, confidence],
                    "layer_risks": {"original": 0.0},
                }
            )
            fold = _fold_bucket(f"image-{image_index}", seed=0, folds=5)
            score_rows.append(
                {
                    "sample_id": sample_id,
                    "error": error,
                    "confidence": confidence,
                    "ensemble_fused": confidence + error,
                    "selected_k": 1 + (fold % 2),
                }
            )
    report = matched_budget_baseline_analysis(
        rows, score_rows, folds=5, seed=0, fold_key="image_group"
    )
    assert report["fold_key"] == "image_group"


def test_matched_budget_grouped_folds_fail_on_missing_group():
    rows = [{"sample_id": "a", "layer_risks": {"original": 0.0}}]
    scores = [{"sample_id": "a", "error": 0.0, "confidence": 0.0, "ensemble_fused": 0.0}]
    with pytest.raises(ValueError, match="image_group"):
        matched_budget_baseline_analysis(rows, scores, fold_key="image_group")
