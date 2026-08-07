"""Selective prediction validation for QWDC witness risk."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

from recap.metrics import average_precision, aurc, mean, roc_auc
from recap.qwdc_fusion import default_betas, extract_error_features


def parse_fractions(text: str | None, default: Sequence[float]) -> list[float]:
    if not text:
        return [float(value) for value in default]
    return [float(value.strip()) for value in str(text).split(",") if value.strip()]


def selective_analysis(
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    coverages: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95),
) -> dict[str, Any]:
    """Evaluate top-risk triage and risk-coverage curves.

    Confidence and QWDC risks are evaluated directly. The fused risk is built in
    held-out folds: beta is selected on the training fold, then applied to the
    held-out fold after train-stat standardization.
    """

    betas = list(default_betas() if betas is None else betas)
    usable = [record for record in records if record.get("candidate_logits") and record.get("qwdc_groundedness")]
    features = extract_error_features(usable)
    labels = [float(value) for value in features["labels"]]
    confidence = [float(value) for value in features["confidence"]]
    qwdc = [float(value) for value in features["qwdc"]]
    if not labels:
        return {"num_samples": 0, "methods": [], "folds": []}

    fused = [0.0] * len(labels)
    fold_rows = []
    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, record in enumerate(usable):
            key = str(record.get("sample_id", index))
            digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % int(folds)
            (test_indices if bucket == fold else train_indices).append(index)
        if not train_indices or not test_indices:
            continue
        selected = _select_beta(
            [labels[index] for index in train_indices],
            [confidence[index] for index in train_indices],
            [qwdc[index] for index in train_indices],
            betas,
            selection_metric=selection_metric,
        )
        fused_test = _combine_standardized(
            [confidence[index] for index in train_indices],
            [qwdc[index] for index in train_indices],
            [confidence[index] for index in test_indices],
            [qwdc[index] for index in test_indices],
            float(selected["beta"]),
        )
        for index, score in zip(test_indices, fused_test):
            fused[index] = float(score)
        fold_rows.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "selected_beta": float(selected["beta"]),
                "selected_train_metric": float(selected[selection_metric]),
            }
        )

    methods = [
        {"name": "confidence", **selective_metrics(labels, confidence, review_budgets=review_budgets, coverages=coverages)},
        {"name": "qwdc", **selective_metrics(labels, qwdc, review_budgets=review_budgets, coverages=coverages)},
        {"name": "fused", **selective_metrics(labels, fused, review_budgets=review_budgets, coverages=coverages)},
    ]
    return {
        "num_samples": len(labels),
        "error_rate": mean(labels),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "review_budgets": [float(value) for value in review_budgets],
        "coverages": [float(value) for value in coverages],
        "folds": fold_rows,
        "methods": methods,
        "deltas_vs_confidence": _method_deltas(methods),
    }


def selective_metrics(
    labels: list[float],
    risks: list[float],
    *,
    review_budgets: Sequence[float],
    coverages: Sequence[float],
) -> dict[str, Any]:
    if len(labels) != len(risks):
        raise ValueError("labels and risks must have the same length")
    total_errors = sum(1 for label in labels if label > 0.5)
    base_error_rate = mean(labels)
    curve_auc = aurc(labels, risks)
    oracle_auc = aurc(labels, labels)
    return {
        "error_auroc": roc_auc(labels, risks),
        "error_average_precision": average_precision(labels, risks),
        "aurc": curve_auc,
        "eaurc": curve_auc - oracle_auc,
        "top_risk": [
            _top_risk_metrics(labels, risks, budget, total_errors, base_error_rate)
            for budget in review_budgets
        ],
        "risk_coverage": [_coverage_metrics(labels, risks, coverage) for coverage in coverages],
    }


def _top_risk_metrics(
    labels: list[float],
    risks: list[float],
    budget: float,
    total_errors: int,
    base_error_rate: float,
) -> dict[str, float]:
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
    selected = [label for _, label in sorted(zip(risks, labels), key=lambda item: item[0], reverse=True)[:count]]
    precision = mean(selected)
    recall = sum(1 for label in selected if label > 0.5) / total_errors if total_errors else 0.0
    return {
        "budget": float(budget),
        "num_reviewed": count,
        "precision": precision,
        "recall": recall,
        "lift": precision / base_error_rate if base_error_rate > 0.0 else 0.0,
    }


def _coverage_metrics(labels: list[float], risks: list[float], coverage: float) -> dict[str, float]:
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(coverage)))))
    accepted = [label for _, label in sorted(zip(risks, labels), key=lambda item: item[0])[:count]]
    risk = mean(accepted)
    return {
        "coverage": float(coverage),
        "num_accepted": count,
        "risk": risk,
        "accuracy": 1.0 - risk,
    }


def _select_beta(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    betas: Sequence[float],
    *,
    selection_metric: str,
) -> dict[str, float]:
    rows = []
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        rows.append(
            {
                "beta": float(beta),
                "error_auroc": roc_auc(labels, fused),
                "error_average_precision": average_precision(labels, fused),
                "aurc_negative": -aurc(labels, fused),
            }
        )
    if selection_metric not in rows[0]:
        raise ValueError(f"Unknown selection metric: {selection_metric}")
    return max(rows, key=lambda row: (row[selection_metric], row["error_average_precision"]))


def _combine_standardized(
    train_confidence: list[float],
    train_qwdc: list[float],
    eval_confidence: list[float],
    eval_qwdc: list[float],
    beta: float,
) -> list[float]:
    conf_mean, conf_std = _mean_std(train_confidence)
    qwdc_mean, qwdc_std = _mean_std(train_qwdc)
    return [
        (conf - conf_mean) / conf_std + beta * ((q - qwdc_mean) / qwdc_std)
        for conf, q in zip(eval_confidence, eval_qwdc)
    ]


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = mean(values)
    variance = mean([(value - center) ** 2 for value in values])
    std = variance ** 0.5
    return center, std if std > 1e-8 else 1.0


def _method_deltas(methods: list[dict[str, Any]]) -> list[dict[str, float]]:
    by_name = {method["name"]: method for method in methods}
    confidence = by_name.get("confidence")
    if confidence is None:
        return []
    rows = []
    for name, method in by_name.items():
        if name == "confidence":
            continue
        rows.append(
            {
                "name": name,
                "error_auroc_delta": float(method["error_auroc"] - confidence["error_auroc"]),
                "error_average_precision_delta": float(
                    method["error_average_precision"] - confidence["error_average_precision"]
                ),
                "aurc_delta": float(method["aurc"] - confidence["aurc"]),
                "eaurc_delta": float(method["eaurc"] - confidence["eaurc"]),
            }
        )
    return rows
