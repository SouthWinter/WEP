"""Confidence/QWDC complementarity analysis."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc


def default_betas() -> list[float]:
    return [round(-3.0 + 0.25 * index, 6) for index in range(25)]


def parse_betas(text: str | None) -> list[float]:
    if not text:
        return default_betas()
    return [float(value.strip()) for value in str(text).split(",") if value.strip()]


def extract_error_features(records: list[dict[str, Any]]) -> dict[str, list[Any]]:
    usable = [record for record in records if record.get("candidate_logits") and record.get("qwdc_groundedness")]
    labels = []
    confidence = []
    qwdc = []
    groups = []
    for record in usable:
        logits = [float(value) for value in record["candidate_logits"]]
        if len(logits) < 2:
            continue
        ordered = sorted(logits, reverse=True)
        predicted_index = max(range(len(logits)), key=logits.__getitem__)
        grounding = [float(value) for value in record["qwdc_groundedness"]]
        if predicted_index >= len(grounding):
            continue
        labels.append(0.0 if bool(record.get("correct", False)) else 1.0)
        confidence.append(-(ordered[0] - ordered[1]))
        qwdc.append(-grounding[predicted_index])
        groups.append(str(record.get("relation", record.get("base_relation", ""))))
    return {"labels": labels, "confidence": confidence, "qwdc": qwdc, "groups": groups}


def summarize_risk(labels: list[float], scores: list[float]) -> dict[str, float]:
    return {
        "error_auroc": roc_auc(labels, scores),
        "error_average_precision": average_precision(labels, scores),
    }


def fusion_analysis(
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    bootstrap_repeats: int = 1000,
    group_key: str = "relation",
) -> dict[str, Any]:
    """Evaluate whether QWDC risk adds held-out signal beyond confidence."""

    betas = list(default_betas() if betas is None else betas)
    usable = [record for record in records if record.get("candidate_logits") and record.get("qwdc_groundedness")]
    if not usable:
        return {"num_samples": 0, "folds": [], "mean": {}, "heldout_pooled": {}}

    features = extract_error_features(usable)
    labels = features["labels"]
    confidence = features["confidence"]
    qwdc = features["qwdc"]
    full_sweep = _sweep_betas(labels, confidence, qwdc, betas)

    heldout_labels = []
    heldout_confidence = []
    heldout_qwdc = []
    heldout_fused = []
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
        train = _select(features, train_indices)
        test = _select(features, test_indices)
        train_sweep = _sweep_betas(train["labels"], train["confidence"], train["qwdc"], betas)
        selected = train_sweep[0]
        fused_test = _combine_standardized(
            train["confidence"],
            train["qwdc"],
            test["confidence"],
            test["qwdc"],
            float(selected["beta"]),
        )
        heldout_labels.extend(test["labels"])
        heldout_confidence.extend(test["confidence"])
        heldout_qwdc.extend(test["qwdc"])
        heldout_fused.extend(fused_test)
        fold_rows.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "selected_beta": float(selected["beta"]),
                "selected_train_auroc": float(selected["error_auroc"]),
                "confidence_error_auroc": roc_auc(test["labels"], test["confidence"]),
                "confidence_error_average_precision": average_precision(test["labels"], test["confidence"]),
                "qwdc_error_auroc": roc_auc(test["labels"], test["qwdc"]),
                "qwdc_error_average_precision": average_precision(test["labels"], test["qwdc"]),
                "fused_error_auroc": roc_auc(test["labels"], fused_test),
                "fused_error_average_precision": average_precision(test["labels"], fused_test),
            }
        )

    return {
        "num_samples": len(labels),
        "fold_count": int(folds),
        "betas": betas,
        "full_sweep": full_sweep,
        "folds": fold_rows,
        "mean": _mean_fold_metrics(fold_rows),
        "heldout_pooled": _pooled_heldout_metrics(
            heldout_labels,
            heldout_confidence,
            heldout_qwdc,
            heldout_fused,
            bootstrap_repeats=bootstrap_repeats,
            seed=seed,
        ),
        "by_group": group_breakdown(usable, group_key=group_key),
    }


def group_breakdown(records: list[dict[str, Any]], *, group_key: str = "relation") -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get(group_key, record.get("relation", ""))), []).append(record)
    rows = []
    for group, group_records in sorted(grouped.items()):
        features = extract_error_features(group_records)
        labels = features["labels"]
        if not labels:
            continue
        confidence = summarize_risk(labels, features["confidence"])
        qwdc = summarize_risk(labels, features["qwdc"])
        rows.append(
            {
                "group": group,
                "num_samples": len(labels),
                "error_rate": mean(labels),
                "confidence_error_auroc": confidence["error_auroc"],
                "qwdc_error_auroc": qwdc["error_auroc"],
                "qwdc_minus_confidence_auroc": qwdc["error_auroc"] - confidence["error_auroc"],
                "confidence_error_average_precision": confidence["error_average_precision"],
                "qwdc_error_average_precision": qwdc["error_average_precision"],
            }
        )
    return sorted(rows, key=lambda row: row["qwdc_minus_confidence_auroc"], reverse=True)


def _select(features: dict[str, list[Any]], indices: list[int]) -> dict[str, list[Any]]:
    return {key: [values[index] for index in indices] for key, values in features.items()}


def _sweep_betas(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    betas: Sequence[float],
) -> list[dict[str, float]]:
    rows = []
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        rows.append({"beta": float(beta), **summarize_risk(labels, fused)})
    return sorted(rows, key=lambda row: (row["error_auroc"], row["error_average_precision"]), reverse=True)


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


def _pooled_heldout_metrics(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    *,
    bootstrap_repeats: int,
    seed: int,
) -> dict[str, Any]:
    if not labels:
        return {}
    confidence_auroc = roc_auc(labels, confidence)
    confidence_ap = average_precision(labels, confidence)
    qwdc_auroc = roc_auc(labels, qwdc)
    qwdc_ap = average_precision(labels, qwdc)
    fused_auroc = roc_auc(labels, fused)
    fused_ap = average_precision(labels, fused)
    return {
        "confidence_error_auroc": confidence_auroc,
        "confidence_error_average_precision": confidence_ap,
        "qwdc_error_auroc": qwdc_auroc,
        "qwdc_error_average_precision": qwdc_ap,
        "fused_error_auroc": fused_auroc,
        "fused_error_average_precision": fused_ap,
        "fused_minus_confidence_auroc": fused_auroc - confidence_auroc,
        "fused_minus_confidence_average_precision": fused_ap - confidence_ap,
        "fused_minus_confidence_auroc_ci95": _bootstrap_delta_ci(
            labels,
            confidence,
            fused,
            metric="auroc",
            repeats=bootstrap_repeats,
            seed=seed + 17,
        ),
        "fused_minus_confidence_average_precision_ci95": _bootstrap_delta_ci(
            labels,
            confidence,
            fused,
            metric="ap",
            repeats=bootstrap_repeats,
            seed=seed + 31,
        ),
    }


def _bootstrap_delta_ci(
    labels: list[float],
    baseline: list[float],
    candidate: list[float],
    *,
    metric: str,
    repeats: int,
    seed: int,
) -> list[float]:
    if repeats <= 0 or not labels:
        return [0.0, 0.0]
    rng = random.Random(seed)
    values = []
    metric_fn = roc_auc if metric == "auroc" else average_precision
    for _ in range(int(repeats)):
        indices = [rng.randrange(len(labels)) for _ in labels]
        sampled_labels = [labels[index] for index in indices]
        if all(label <= 0.5 for label in sampled_labels) or all(label > 0.5 for label in sampled_labels):
            continue
        sampled_baseline = [baseline[index] for index in indices]
        sampled_candidate = [candidate[index] for index in indices]
        values.append(metric_fn(sampled_labels, sampled_candidate) - metric_fn(sampled_labels, sampled_baseline))
    if not values:
        return [0.0, 0.0]
    values.sort()
    return [
        values[int(0.025 * len(values))],
        values[min(len(values) - 1, int(0.975 * len(values)))],
    ]


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = mean(values)
    variance = mean([(value - center) ** 2 for value in values])
    std = variance ** 0.5
    return center, std if std > 1e-8 else 1.0


def _mean_fold_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = [
        "confidence_error_auroc",
        "confidence_error_average_precision",
        "qwdc_error_auroc",
        "qwdc_error_average_precision",
        "fused_error_auroc",
        "fused_error_average_precision",
    ]
    return {key: mean([float(row[key]) for row in rows]) for key in keys}
