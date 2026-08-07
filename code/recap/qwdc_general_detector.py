"""General hallucination risk detector from single-forward QWDC features.

The detector is a validation-gated portfolio.  It treats confidence risk as the
fallback and only switches to an evidence route when that route improves held-
out training folds by a configurable margin.  This lets witness evidence help
on datasets where it is complementary while avoiding negative transfer on
datasets such as HallusionBench.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Any, Sequence

from recap.io import write_json
from recap.qwdc_fusion import default_betas
from recap.qwdc_route_triage import DEFAULT_COVERAGES, DEFAULT_REVIEW_BUDGETS, _triage_metrics
from recap.qwdc_witness_route import _config_sort_key, _fold_bucket, _selection_value, read_feature_rows
from recap.qwdc_witness_router_selection import _heldout_global, _heldout_selected_router


DEFAULT_CANDIDATES = ("confidence", "global_fused", "selected_fused")


def general_detector_report(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    candidates: Sequence[str] = DEFAULT_CANDIDATES,
    folds: int | None = None,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    min_gain: float = 0.01,
    fallback_method: str = "confidence",
    score_calibration: str = "percentile",
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """Evaluate a guarded evidence portfolio with out-of-fold base scores."""

    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}
    fold_count = int(folds or route_report.get("fold_count", 5))
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    betas = list(default_betas())
    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]

    global_eval = _heldout_global(
        usable,
        config_names=config_names,
        betas=betas,
        folds=fold_count,
        seed=seed,
        selection_metric=str(route_report.get("selection_metric", selection_metric)),
        config_selection_method=str(route_report.get("config_selection_method", "qwdc")),
    )
    selected_eval = _heldout_selected_router(
        usable,
        config_names=config_names,
        router_specs=list(route_report.get("router_specs", [])),
        betas=betas,
        folds=fold_count,
        inner_folds=int(route_report.get("inner_fold_count", 5)),
        seed=seed,
        selection_metric=str(route_report.get("selection_metric", selection_metric)),
        config_selection_method=str(route_report.get("config_selection_method", "qwdc")),
        router_selection_method=str(route_report.get("router_selection_method", "fused")),
        include_confidence_fallback=bool(route_report.get("include_confidence_fallback", False)),
        min_router_gain=float(route_report.get("min_router_gain", 0.0)),
        min_bucket_train=int(route_report.get("min_bucket_train", 100)),
        min_bucket_gain=float(route_report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(route_report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(route_report.get("max_bucket_train_auroc", 0.995)),
    )
    score_bank = {
        "confidence": confidence,
        "global_qwdc": [float(value) for value in global_eval["qwdc"]],
        "global_fused": [float(value) for value in global_eval["fused"]],
        "selected_qwdc": [float(value) for value in selected_eval["qwdc"]],
        "selected_fused": [float(value) for value in selected_eval["fused"]],
    }
    candidate_names = [str(name) for name in candidates if str(name) in score_bank]
    if fallback_method not in candidate_names:
        candidate_names = [fallback_method, *candidate_names] if fallback_method in score_bank else candidate_names
    candidate_names = _unique(candidate_names)
    portfolio_scores, selected_methods, audit = _heldout_method_gate(
        usable,
        labels=labels,
        score_bank=score_bank,
        candidates=candidate_names,
        folds=fold_count,
        seed=seed,
        selection_metric=selection_metric,
        min_gain=min_gain,
        fallback_method=fallback_method,
        score_calibration=score_calibration,
    )

    methods = [
        _triage_metrics(labels, score_bank[name], name=name, review_budgets=review_budgets, coverages=coverages)
        for name in candidate_names
    ]
    methods.append(
        _triage_metrics(
            labels,
            portfolio_scores,
            name="validation_gated_portfolio",
            review_budgets=review_budgets,
            coverages=coverages,
        )
    )
    return {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels),
        "base_accuracy": 1.0 - sum(labels) / len(labels),
        "fold_count": fold_count,
        "selection_metric": selection_metric,
        "min_gain": float(min_gain),
        "fallback_method": fallback_method,
        "score_calibration": score_calibration,
        "candidates": candidate_names,
        "review_budgets": [float(value) for value in review_budgets],
        "coverages": [float(value) for value in coverages],
        "methods": methods,
        "method_counts": _counts(selected_methods),
        "selection_audit": audit,
        "route_report_summary": {
            "selection_metric": route_report.get("selection_metric"),
            "router_selection_method": route_report.get("router_selection_method"),
            "min_router_gain": route_report.get("min_router_gain"),
            "router_specs": route_report.get("router_specs", []),
        },
    }


def run_general_detector(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    report = general_detector_report(read_feature_rows(features_path), route_report=route_report, **kwargs)
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path)
    write_json(output_path, report)
    return report


def _heldout_method_gate(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    score_bank: dict[str, list[float]],
    candidates: list[str],
    folds: int,
    seed: int,
    selection_metric: str,
    min_gain: float,
    fallback_method: str,
    score_calibration: str,
) -> tuple[list[float], list[str], list[dict[str, Any]]]:
    scores = [0.0] * len(rows)
    selected_methods = [""] * len(rows)
    audit: list[dict[str, Any]] = []
    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test_indices if bucket == fold else train_indices).append(index)
        selected = _select_method(
            labels=labels,
            score_bank=score_bank,
            candidates=candidates,
            train_indices=train_indices,
            selection_metric=selection_metric,
            min_gain=min_gain,
            fallback_method=fallback_method,
        )
        method = selected["selected_method"]
        calibration_values = [score_bank[method][index] for index in train_indices]
        sorted_values = sorted(calibration_values)
        for index in test_indices:
            scores[index] = _calibrate_score(score_bank[method][index], sorted_values, mode=score_calibration)
            selected_methods[index] = method
        audit.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return scores, selected_methods, audit


def _calibrate_score(score: float, sorted_train_scores: list[float], *, mode: str) -> float:
    """Map a risk score into a fold-comparable scale."""

    if mode == "none":
        return float(score)
    if not sorted_train_scores:
        return float(score)
    if mode == "percentile":
        if len(sorted_train_scores) == 1:
            return 0.5
        return bisect_right(sorted_train_scores, float(score)) / len(sorted_train_scores)
    raise ValueError(f"Unknown score_calibration: {mode}")


def _select_method(
    *,
    labels: list[float],
    score_bank: dict[str, list[float]],
    candidates: list[str],
    train_indices: list[int],
    selection_metric: str,
    min_gain: float,
    fallback_method: str,
) -> dict[str, Any]:
    rows = []
    train_labels = [labels[index] for index in train_indices]
    for name in candidates:
        train_scores = [score_bank[name][index] for index in train_indices]
        metrics = _triage_metrics(train_labels, train_scores, name=name, review_budgets=(0.1,), coverages=(0.9,))
        value = _selection_value(metrics, train_labels, train_scores, selection_metric)
        rows.append(
            {
                "method": name,
                "validation_metric": float(value),
                "validation_ap": float(metrics["error_average_precision"]),
                "validation_auroc": float(metrics["error_auroc"]),
            }
        )
    fallback = next((row for row in rows if row["method"] == fallback_method), rows[0])
    best = max(rows, key=lambda row: (row["validation_metric"], row["validation_ap"], row["method"]))
    reason = "method_gain"
    if best["method"] != fallback_method and best["validation_metric"] - fallback["validation_metric"] < float(min_gain):
        best = fallback
        reason = "fallback_min_gain"
    elif best["method"] == fallback_method:
        reason = "fallback_best"
    return {
        "selected_method": best["method"],
        "reason": reason,
        "fallback_method": fallback_method,
        "fallback_validation_metric": float(fallback["validation_metric"]),
        "selected_validation_metric": float(best["validation_metric"]),
        "validation_gain": float(best["validation_metric"] - fallback["validation_metric"]),
        "candidates": rows,
    }


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return [{"value": key, "count": value} for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _unique(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out
