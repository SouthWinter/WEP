"""Sanity checks for top-k QWDC evidence ensemble portfolios."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_evidence_ensemble_portfolio import _ensemble_scores, evidence_ensemble_portfolio_analysis
from recap.qwdc_global_fused_portfolio import _combine_standardized, _delta, _full_risk_metrics, _split_fold
from recap.qwdc_portfolio_sanity import _shuffled_rows, _summarize_trials, write_sanity_markdown
from recap.qwdc_witness_route import read_feature_rows, write_report


def evidence_ensemble_portfolio_sanity(
    rows: list[dict[str, Any]],
    *,
    modes: Sequence[str] = ("evidence_shuffle", "label_shuffle", "confidence_shuffle"),
    repeats: int = 50,
    top_k: int | None = None,
    top_k_rule: str = "select",
    top_k_candidates: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 36),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    fixed_real_route: bool = True,
    fold_key: str = "sample_id",
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    real_report = evidence_ensemble_portfolio_analysis(
        usable,
        top_k=top_k,
        top_k_rule=top_k_rule,
        top_k_candidates=top_k_candidates,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        fold_key=fold_key,
    )
    real_summary = _ensemble_summary(real_report)
    rng = random.Random(seed)
    mode_reports = []
    for mode in modes:
        trials = []
        for repeat in range(int(repeats)):
            trial_rng = random.Random(rng.randrange(2**63))
            shuffled = _shuffled_rows(usable, mode=str(mode), rng=trial_rng)
            if fixed_real_route:
                report = _score_fixed_real_ensemble_routes(
                    shuffled,
                    real_report=real_report,
                    folds=folds,
                    seed=seed,
                    review_budgets=review_budgets,
                    fold_key=fold_key,
                )
            else:
                report = evidence_ensemble_portfolio_analysis(
                    shuffled,
                    top_k=top_k,
                    top_k_rule=top_k_rule,
                    top_k_candidates=top_k_candidates,
                    betas=betas,
                    folds=folds,
                    seed=seed,
                    selection_metric=selection_metric,
                    review_budgets=review_budgets,
                    fold_key=fold_key,
                )
            summary = _ensemble_summary(report)
            trials.append(
                {
                    "repeat": repeat,
                    "confidence_ap": summary["confidence_ap"],
                    "fused_ap": summary["fused_ap"],
                    "ap_delta": summary["ap_delta"],
                    "confidence_auroc": summary["confidence_auroc"],
                    "fused_auroc": summary["fused_auroc"],
                    "auroc_delta": summary["auroc_delta"],
                    "selected_portfolio": report.get("portfolio", ""),
                    "fused_selection_top_share": 0.0,
                }
            )
        mode_reports.append(_summarize_trials(str(mode), trials, real_summary))
    return {
        "num_samples": len(usable),
        "repeats": int(repeats),
        "seed": int(seed),
        "folds": int(folds),
        "selection_metric": selection_metric,
        "fold_key": fold_key,
        "top_k": real_report.get("top_k"),
        "top_k_rule": real_report.get("top_k_rule", ""),
        "fixed_real_route": bool(fixed_real_route),
        "real": {
            **real_summary,
            "selected_portfolio": real_report.get("portfolio", ""),
            "top_k_counts": real_report.get("top_k_counts", []),
            "config_counts": real_report.get("config_counts", []),
            "beta_counts": real_report.get("beta_counts", []),
        },
        "sanity": mode_reports,
    }


def run_evidence_ensemble_portfolio_sanity(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = evidence_ensemble_portfolio_sanity(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def _score_fixed_real_ensemble_routes(
    rows: list[dict[str, Any]],
    *,
    real_report: dict[str, Any],
    folds: int,
    seed: int,
    review_budgets: Sequence[float],
    fold_key: str,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    evidence = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    route_by_fold = {int(row.get("fold", fold)): row for fold, row in enumerate(real_report.get("folds", []))}
    folds_out = []
    for fold in range(int(folds)):
        route = route_by_fold.get(fold)
        if route is None:
            continue
        configs = [str(value) for value in route.get("selected_configs", [])]
        beta = float(route.get("selected_beta", 0.0))
        train_indices, test_indices = _split_fold(
            rows, fold=fold, seed=seed, folds=folds, key_field=fold_key
        )
        train_ensemble = _ensemble_scores(rows, train_indices, train_indices, configs)
        test_ensemble = _ensemble_scores(rows, train_indices, test_indices, configs)
        test_fused = _combine_standardized(
            [confidence[index] for index in train_indices],
            train_ensemble,
            [confidence[index] for index in test_indices],
            test_ensemble,
            beta,
        )
        for index, evidence_score, fused_score in zip(test_indices, test_ensemble, test_fused):
            evidence[index] = float(evidence_score)
            fused[index] = float(fused_score)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **route})

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    evidence_report = {"name": "evidence_ensemble", **_full_risk_metrics(labels, evidence, review_budgets=review_budgets)}
    fused_report = {"name": "ensemble_fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)}
    evidence_report["delta_vs_confidence"] = _delta(confidence_report, evidence_report)
    fused_report["delta_vs_confidence"] = _delta(confidence_report, fused_report)
    return {
        "num_samples": len(rows),
        "portfolio": "fixed_real_ensemble_sanity",
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "fold_count": int(folds),
        "fold_key": fold_key,
        "folds": folds_out,
        "methods": [confidence_report, evidence_report, fused_report],
        "fusion_minus_confidence": _delta(confidence_report, fused_report),
    }


def _ensemble_summary(report: dict[str, Any]) -> dict[str, Any]:
    methods = {row["name"]: row for row in report.get("methods", [])}
    confidence = methods.get("confidence", {})
    fused = methods.get("ensemble_fused", methods.get("fused", {}))
    return {
        "portfolio": report.get("portfolio", ""),
        "num_samples": report.get("num_samples", 0),
        "confidence_ap": confidence.get("error_average_precision", 0.0),
        "fused_ap": fused.get("error_average_precision", 0.0),
        "ap_delta": float(fused.get("error_average_precision", 0.0)) - float(confidence.get("error_average_precision", 0.0)),
        "confidence_auroc": confidence.get("error_auroc", 0.0),
        "fused_auroc": fused.get("error_auroc", 0.0),
        "auroc_delta": float(fused.get("error_auroc", 0.0)) - float(confidence.get("error_auroc", 0.0)),
    }


__all__ = [
    "evidence_ensemble_portfolio_sanity",
    "run_evidence_ensemble_portfolio_sanity",
    "write_sanity_markdown",
]
