"""Risk report for direct yes/no likelihood scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.io import read_jsonl, write_json
from recap.metrics import average_precision, mean, roc_auc


DEFAULT_BUDGETS = (0.01, 0.05, 0.10, 0.20)


def direct_risk_report(
    rows: list[dict[str, Any]],
    *,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    usable = [row for row in rows if "correct" in row and "margin" in row]
    if not usable:
        return {"num_samples": 0, "methods": []}
    labels = [0.0 if bool(row.get("correct")) else 1.0 for row in usable]
    confidence_risk = [-abs(float(row.get("margin", 0.0))) for row in usable]
    entropy_risk = [_binary_entropy(float(row.get("margin", 0.0))) for row in usable]
    return {
        "num_samples": len(usable),
        "accuracy": 1.0 - mean(labels),
        "error_rate": mean(labels),
        "model": _common_value(usable, "model"),
        "pretrained": _common_value(usable, "pretrained"),
        "dataset": _common_value(usable, "dataset"),
        "methods": [
            _method_metrics(labels, confidence_risk, name="confidence_risk", budgets=budgets),
            _method_metrics(labels, entropy_risk, name="entropy_risk", budgets=budgets),
        ],
    }


def run_direct_risk_report(*, scores_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    report = direct_risk_report(read_jsonl(scores_path))
    report["scores"] = str(scores_path)
    write_json(output_path, report)
    return report


def _method_metrics(labels: list[float], scores: list[float], *, name: str, budgets: Sequence[float]) -> dict[str, Any]:
    return {
        "name": name,
        "error_auroc": roc_auc(labels, scores),
        "error_average_precision": average_precision(labels, scores),
        "top_risk": [_top_risk(labels, scores, float(budget)) for budget in budgets],
    }


def _top_risk(labels: list[float], scores: list[float], budget: float) -> dict[str, Any]:
    count = max(1, min(len(labels), int(len(labels) * float(budget) + 0.999999)))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    total_errors = sum(1 for label in labels if label > 0.5)
    return {
        "budget": float(budget),
        "num_reviewed": int(count),
        "precision": mean(selected),
        "recall": sum(1 for label in selected if label > 0.5) / total_errors if total_errors else 0.0,
    }


def _binary_entropy(margin: float) -> float:
    import math

    p = 1.0 / (1.0 + math.exp(-max(min(float(margin), 60.0), -60.0)))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def _common_value(rows: list[dict[str, Any]], key: str) -> str:
    values = sorted({str(row.get(key, "")) for row in rows if row.get(key, "")})
    if len(values) == 1:
        return values[0]
    return ""
