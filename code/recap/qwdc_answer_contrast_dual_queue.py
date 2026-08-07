"""Specialized held-out dual queue selector for answer-contrastive features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_budget_residual import _dual_risk_breakdown, _slice_breakdown
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_feature_router import _select_beta_for_scores, _split_fold
from recap.qwdc_witness_route import (
    _combine_standardized,
    _config_sort_key,
    _full_risk_metrics,
    _risk_for_config,
    _selection_value,
    read_feature_rows,
    write_report,
)


def answer_contrast_dual_queue_analysis(
    rows: list[dict[str, Any]],
    *,
    no_prefixes: Sequence[str] = ("omission::", "dual::"),
    yes_prefixes: Sequence[str] = ("fabrication::", "dual::"),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "top_10_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}
    labels = [float(row["error"]) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    no_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in no_prefixes)]
    yes_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in yes_prefixes)]
    eval_result = _heldout_dual_queue(
        usable,
        labels=labels,
        confidence=confidence,
        no_configs=no_configs,
        yes_configs=yes_configs,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
    )
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "no_prefixes": list(no_prefixes),
        "yes_prefixes": list(yes_prefixes),
        "num_no_configs": len(no_configs),
        "num_yes_configs": len(yes_configs),
        "methods": [
            {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)},
            {"name": "answer_contrast_dual_queue", **_full_risk_metrics(labels, eval_result["qwdc"], review_budgets=review_budgets)},
            {"name": "fused", **_full_risk_metrics(labels, eval_result["fused"], review_budgets=review_budgets)},
        ],
        "slice_breakdown": _slice_breakdown(
            usable,
            labels=labels,
            base_scores=confidence,
            bucket_scores=eval_result["qwdc"],
            residual_scores=eval_result["fused"],
            review_budgets=review_budgets,
        ),
        "dual_risk_breakdown": _dual_risk_breakdown(
            usable,
            labels=labels,
            base_scores=confidence,
            bucket_scores=eval_result["qwdc"],
            residual_scores=eval_result["fused"],
            review_budgets=review_budgets,
        ),
        "selection_counts": _selection_counts(eval_result["folds"]),
        "folds": eval_result["folds"],
    }


def run_answer_contrast_dual_queue(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = answer_contrast_dual_queue_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def _heldout_dual_queue(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    no_configs: list[str],
    yes_configs: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
) -> dict[str, Any]:
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        no_train = [index for index in train_indices if str(rows[index].get("pred_answer", "")).lower() == "no"]
        yes_train = [index for index in train_indices if str(rows[index].get("pred_answer", "")).lower() == "yes"]
        selected_no = _select_config(rows, labels, no_train or train_indices, no_configs, selection_metric)
        selected_yes = _select_config(rows, labels, yes_train or train_indices, yes_configs, selection_metric)
        train_qwdc = [_queue_score(rows[index], selected_no, selected_yes) for index in train_indices]
        beta = _select_beta_for_scores(rows, train_indices, train_qwdc, betas)
        train_conf = [confidence[index] for index in train_indices]
        test_conf = [confidence[index] for index in test_indices]
        test_qwdc = [_queue_score(rows[index], selected_no, selected_yes) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
        folds_out.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "selected_no_config": selected_no["config"],
                "selected_no_train_metric": selected_no["metric"],
                "selected_yes_config": selected_yes["config"],
                "selected_yes_train_metric": selected_yes["metric"],
                "selected_beta": float(beta),
            }
        )
    return {"qwdc": qwdc, "fused": fused, "folds": folds_out}


def _select_config(
    rows: list[dict[str, Any]],
    labels: list[float],
    indices: list[int],
    configs: list[str],
    selection_metric: str,
) -> dict[str, Any]:
    if not configs:
        return {"config": "", "metric": 0.0, "ap": 0.0, "auroc": 0.5}
    best: dict[str, Any] | None = None
    slice_labels = [labels[index] for index in indices]
    for config in configs:
        scores = [_risk_for_config(rows[index], config) for index in indices]
        metrics = {"error_average_precision": average_precision(slice_labels, scores), "error_auroc": roc_auc(slice_labels, scores)}
        metric = _selection_value(metrics, slice_labels, scores, selection_metric)
        candidate = {"config": config, "metric": float(metric), "ap": metrics["error_average_precision"], "auroc": metrics["error_auroc"]}
        if best is None or (candidate["metric"], candidate["ap"], candidate["auroc"], candidate["config"]) > (
            best["metric"],
            best["ap"],
            best["auroc"],
            best["config"],
        ):
            best = candidate
    return best or {"config": "", "metric": 0.0, "ap": 0.0, "auroc": 0.5}


def _queue_score(row: dict[str, Any], selected_no: dict[str, Any], selected_yes: dict[str, Any]) -> float:
    pred = str(row.get("pred_answer", "")).lower()
    if pred == "no":
        return _risk_for_config(row, str(selected_no.get("config", "")))
    if pred == "yes":
        return _risk_for_config(row, str(selected_yes.get("config", "")))
    return 0.0


def _selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for fold in folds:
        key = f"no={fold.get('selected_no_config')}:yes={fold.get('selected_yes_config')}:beta={float(fold.get('selected_beta', 0.0))}"
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
