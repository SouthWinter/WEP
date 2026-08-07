"""Selective triage reports for witness-route risk.

This module treats witness routing as a first-pass risk estimator: high-risk
answers can be reviewed or deferred, while low-risk answers are auto-accepted.
It deliberately does not change predictions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.io import write_json
from recap.metrics import average_precision, aurc, mean, roc_auc
from recap.qwdc_budget_residual import _reconstruct_bucket, _reconstruct_consistent
from recap.qwdc_witness_route import read_feature_rows


DEFAULT_REVIEW_BUDGETS = (0.01, 0.05, 0.1, 0.2, 0.3)
DEFAULT_COVERAGES = (0.5, 0.7, 0.8, 0.9, 0.95)


def route_triage_report(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}

    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    consistent = _reconstruct_consistent(usable, route_report)
    bucket = _reconstruct_bucket(usable, route_report, consistent)

    method_scores = [
        ("confidence", confidence),
        ("consistent_witness", [float(value) for value in consistent["fused"]]),
        ("bucket_consistent_witness", [float(value) for value in bucket["fused"]]),
    ]
    methods = [
        _triage_metrics(labels, scores, name=name, review_budgets=review_budgets, coverages=coverages)
        for name, scores in method_scores
    ]
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "base_accuracy": 1.0 - mean(labels),
        "review_budgets": [float(value) for value in review_budgets],
        "coverages": [float(value) for value in coverages],
        "methods": methods,
        "deltas_vs_confidence": _deltas(methods),
        "best_by_top_10_precision": _best_method(methods, key=("review", 0.1, "review_precision")),
        "best_by_90_coverage_accuracy": _best_method(methods, key=("coverage", 0.9, "auto_accuracy")),
    }


def run_route_triage(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    report = route_triage_report(
        read_feature_rows(features_path),
        route_report=route_report,
        review_budgets=review_budgets,
        coverages=coverages,
    )
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path)
    write_json(output_path, report)
    return report


def _triage_metrics(
    labels: list[float],
    scores: list[float],
    *,
    name: str,
    review_budgets: Sequence[float],
    coverages: Sequence[float],
) -> dict[str, Any]:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    oracle_aurc = aurc(labels, labels)
    risk_aurc = aurc(labels, scores)
    return {
        "name": name,
        "error_auroc": roc_auc(labels, scores),
        "error_average_precision": average_precision(labels, scores),
        "aurc": risk_aurc,
        "eaurc": risk_aurc - oracle_aurc,
        "review": [_review_row(labels, scores, budget) for budget in review_budgets],
        "coverage": [_coverage_row(labels, scores, coverage) for coverage in coverages],
    }


def _review_row(labels: list[float], scores: list[float], budget: float) -> dict[str, float]:
    total = len(labels)
    total_errors = sum(1 for label in labels if label > 0.5)
    base_accuracy = 1.0 - mean(labels)
    count = _fraction_count(total, budget)
    order = sorted(range(total), key=lambda index: scores[index], reverse=True)
    reviewed = order[:count]
    accepted = order[count:]
    reviewed_errors = sum(1 for index in reviewed if labels[index] > 0.5)
    accepted_errors = sum(1 for index in accepted if labels[index] > 0.5)
    auto_accuracy = 1.0 - accepted_errors / len(accepted) if accepted else 0.0
    oracle_review_accuracy = base_accuracy + reviewed_errors / total if total else 0.0
    return {
        "budget": float(budget),
        "num_reviewed": count,
        "review_precision": reviewed_errors / count if count else 0.0,
        "error_recall": reviewed_errors / total_errors if total_errors else 0.0,
        "remaining_auto_count": len(accepted),
        "remaining_auto_accuracy": auto_accuracy,
        "remaining_auto_error_rate": 1.0 - auto_accuracy,
        "remaining_auto_accuracy_gain": auto_accuracy - base_accuracy,
        "oracle_review_accuracy": oracle_review_accuracy,
        "oracle_review_accuracy_gain": oracle_review_accuracy - base_accuracy,
    }


def _coverage_row(labels: list[float], scores: list[float], coverage: float) -> dict[str, float]:
    total = len(labels)
    total_errors = sum(1 for label in labels if label > 0.5)
    base_accuracy = 1.0 - mean(labels)
    count = _fraction_count(total, coverage)
    order = sorted(range(total), key=lambda index: scores[index])
    accepted = order[:count]
    deferred = order[count:]
    accepted_errors = sum(1 for index in accepted if labels[index] > 0.5)
    deferred_errors = sum(1 for index in deferred if labels[index] > 0.5)
    auto_accuracy = 1.0 - accepted_errors / count if count else 0.0
    return {
        "coverage": float(coverage),
        "num_auto": count,
        "auto_accuracy": auto_accuracy,
        "auto_error_rate": 1.0 - auto_accuracy,
        "auto_accuracy_gain": auto_accuracy - base_accuracy,
        "num_deferred": len(deferred),
        "deferred_error_rate": deferred_errors / len(deferred) if deferred else 0.0,
        "deferred_error_recall": deferred_errors / total_errors if total_errors else 0.0,
    }


def _fraction_count(total: int, fraction: float) -> int:
    return max(1, min(total, int(math.ceil(total * float(fraction))))) if total else 0


def _deltas(methods: list[dict[str, Any]]) -> list[dict[str, float]]:
    by_name = {method["name"]: method for method in methods}
    confidence = by_name.get("confidence")
    if confidence is None:
        return []
    rows = []
    for method in methods:
        if method["name"] == "confidence":
            continue
        rows.append(
            {
                "name": method["name"],
                "error_auroc_delta": float(method["error_auroc"] - confidence["error_auroc"]),
                "error_average_precision_delta": float(
                    method["error_average_precision"] - confidence["error_average_precision"]
                ),
                "aurc_delta": float(method["aurc"] - confidence["aurc"]),
                "eaurc_delta": float(method["eaurc"] - confidence["eaurc"]),
            }
        )
    return rows


def _best_method(methods: list[dict[str, Any]], *, key: tuple[str, float, str]) -> dict[str, Any]:
    section, fraction, metric = key
    candidates = []
    for method in methods:
        row = _find_fraction_row(method.get(section, []), section=section, fraction=fraction)
        if row:
            candidates.append({"name": method["name"], metric: float(row.get(metric, 0.0)), **row})
    return max(candidates, key=lambda row: row.get(metric, 0.0)) if candidates else {}


def _find_fraction_row(rows: Sequence[dict[str, Any]], *, section: str, fraction: float) -> dict[str, Any] | None:
    field = "budget" if section == "review" else "coverage"
    for row in rows:
        if abs(float(row.get(field, -1.0)) - float(fraction)) < 1e-9:
            return dict(row)
    return None
