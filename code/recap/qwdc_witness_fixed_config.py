"""Evaluate a frozen QWDC witness-route layer/sign config."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_artifact_weight_sweep import _fixed_config_analysis
from recap.qwdc_witness_route import read_feature_rows, write_report


def run_fixed_config(
    *,
    features_path: str | Path,
    output_path: str | Path,
    config: str,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> dict[str, Any]:
    rows = read_feature_rows(features_path)
    report = _fixed_config_analysis(
        rows,
        config=config,
        betas=list(default_betas() if betas is None else betas),
        folds=folds,
        seed=seed,
        review_budgets=review_budgets,
        high_confidence_fractions=high_confidence_fractions,
    )
    report["features"] = str(features_path)
    report["fixed_config"] = str(config)
    report["selection_metric"] = "fixed_config_no_target_dataset_layer_selection"
    write_report(output_path, report)
    return report
