import numpy as np

from recap.qwdc_overthinking_baseline import (
    candidate_overthinking_features,
    overthinking_baseline_analysis,
)
from recap.qwdc_witness_route import _fold_bucket


def test_candidate_overthinking_increases_with_hypothesis_flips():
    stable = candidate_overthinking_features([[3.0, -3.0]] * 6)
    flipping = candidate_overthinking_features(
        [[3.0, -3.0], [-0.2, 0.2], [0.1, -0.1], [-0.1, 0.1], [2.0, -2.0], [-2.0, 2.0]]
    )
    assert flipping["overthinking_score"] > stable["overthinking_score"]
    assert flipping["flip_rate"] > stable["flip_rate"]


def test_overthinking_analysis_uses_grouped_oof_folds():
    rows, scores = [], []
    for image in range(20):
        for question in range(2):
            sample_id = f"{image}-{question}"
            error = int((image + question) % 4 == 0)
            trajectory = [[2.0, -2.0]] * 6
            if error:
                trajectory = [[2.0, -2.0], [-1.0, 1.0]] * 3
            rows.append(
                {
                    "sample_id": sample_id,
                    "image_group": f"image-{image}",
                    "hidden_probe_candidate_margins": trajectory,
                }
            )
            scores.append(
                {
                    "sample_id": sample_id,
                    "error": error,
                    "confidence": -1.0 + 0.1 * image,
                    "ensemble_fused": 0.0,
                }
            )
    report = overthinking_baseline_analysis(rows, scores, fold_key="image_group")
    names = {method["name"] for method in report["methods"]}
    assert "candidate_overthinking" in names
    assert "trajectory_conf_logistic" in names
    assert report["fold_key"] == "image_group"
