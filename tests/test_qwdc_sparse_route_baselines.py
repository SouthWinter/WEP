from __future__ import annotations

import random

from recap.qwdc_sparse_route_baselines import (
    sparse_route_baseline_analysis,
    sparse_route_transfer_analysis,
)


def _rows(offset: int, count: int = 120):
    rng = random.Random(17 + offset)
    rows = []
    for index in range(count):
        signal = rng.gauss(0.0, 1.0)
        label = int(signal + 0.25 * rng.gauss(0.0, 1.0) > 0.0)
        rows.append(
            {
                "sample_id": f"{offset}-{index}",
                "image_group": f"{offset}-image-{index // 2}",
                "error": label,
                "confidence_risk": 0.2 * signal + rng.gauss(0.0, 1.0),
                "layer_risks": {
                    "global_layer0_positive": signal,
                    "global_layer0_negative": rng.gauss(0.0, 1.0),
                    "question_layer0_positive": rng.gauss(0.0, 1.0),
                },
            }
        )
    return rows


def test_sparse_route_baselines_find_sparse_signal():
    report = sparse_route_baseline_analysis(
        _rows(0), folds=3, stability_repeats=4, c_grid=(0.03, 0.1, 0.3, 1.0)
    )
    methods = {row["name"]: row for row in report["methods"]}
    assert methods["l1_route_logistic"]["error_average_precision"] > methods["confidence"][
        "error_average_precision"
    ]
    assert methods["stability_l1_route_logistic"]["error_average_precision"] > 0.8
    assert all(row["stable_route_count"] >= 1 for row in report["fold_details"])


def test_sparse_route_transfer_uses_only_sources():
    sources = [
        {"name": "a", "rows": _rows(1)},
        {"name": "b", "rows": _rows(2)},
        {"name": "c", "rows": _rows(3)},
    ]
    report = sparse_route_transfer_analysis(
        sources,
        _rows(4),
        stability_repeats=4,
        c_grid=(0.03, 0.1, 0.3, 1.0),
    )
    methods = {row["name"]: row for row in report["methods"]}
    assert methods["l1_route_logistic"]["error_average_precision"] > 0.8
    assert report["stable_route_count"] >= 1
