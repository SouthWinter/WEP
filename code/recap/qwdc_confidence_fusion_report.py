"""AP-first held-out fusion report for confidence and QWDC risk."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc


def default_fusion_betas() -> list[float]:
    return [round(index / 20.0, 6) for index in range(21)]


def parse_fusion_betas(text: str | None) -> list[float]:
    values = [item.strip() for item in str(text or "").split(",") if item.strip()]
    return [float(value) for value in values] if values else default_fusion_betas()


def build_confidence_qwdc_fusion_report(
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    selection_metric: str = "ap",
) -> dict[str, Any]:
    rows = _extract_rows(records)
    if not rows:
        return {"num_samples": 0, "methods": [], "folds": []}
    betas = list(default_fusion_betas() if betas is None else betas)
    labels = [row["error"] for row in rows]
    confidence = [row["confidence_risk"] for row in rows]
    qwdc = [row["qwdc_risk"] for row in rows]
    heldout_fused = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _hash_fold_indices(rows, fold=fold, folds=folds, seed=seed)
        selected = _select_beta(
            labels,
            confidence,
            qwdc,
            train_indices,
            betas=betas,
            selection_metric=selection_metric,
        )
        train_conf = [confidence[index] for index in train_indices]
        train_qwdc = [qwdc[index] for index in train_indices]
        test_conf = [confidence[index] for index in test_indices]
        test_qwdc = [qwdc[index] for index in test_indices]
        fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, selected["beta"])
        for index, score in zip(test_indices, fused, strict=True):
            heldout_fused[index] = float(score)
        folds_out.append(
            {
                "fold": int(fold),
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "selected_beta": float(selected["beta"]),
                "selected_train_ap": float(selected["ap"]),
                "selected_train_auroc": float(selected["auroc"]),
            }
        )
    methods = [
        _method_report("confidence", labels, confidence, budgets=budgets),
        _method_report("qwdc", labels, qwdc, budgets=budgets),
        _method_report("heldout_fusion", labels, heldout_fused, budgets=budgets),
    ]
    deltas = _deltas(methods[0], methods[2])
    return {
        "num_samples": len(rows),
        "error_rate": sum(labels) / len(labels),
        "accuracy": 1.0 - sum(labels) / len(labels),
        "selection_metric": selection_metric,
        "betas": list(betas),
        "folds": folds_out,
        "methods": methods,
        "fusion_minus_confidence": deltas,
    }


def write_confidence_qwdc_fusion_report(
    *,
    scores_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    records = []
    with Path(scores_path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    report = build_confidence_qwdc_fusion_report(records, **kwargs)
    report["scores"] = str(scores_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _extract_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, record in enumerate(records):
        logits = record.get("candidate_logits")
        groundedness = record.get("qwdc_groundedness")
        if not logits or not groundedness:
            continue
        logits = [float(value) for value in logits]
        groundedness = [float(value) for value in groundedness]
        if len(logits) < 2 or len(groundedness) <= max(range(len(logits)), key=logits.__getitem__):
            continue
        ordered = sorted(logits, reverse=True)
        pred_index = max(range(len(logits)), key=logits.__getitem__)
        rows.append(
            {
                "id": str(record.get("sample_id", index)),
                "error": 0.0 if bool(record.get("correct", False)) else 1.0,
                "confidence_risk": -(ordered[0] - ordered[1]),
                "qwdc_risk": -groundedness[pred_index],
            }
        )
    return rows


def _hash_fold_indices(rows: list[dict[str, Any]], *, fold: int, folds: int, seed: int) -> tuple[list[int], list[int]]:
    train = []
    test = []
    for index, row in enumerate(rows):
        digest = hashlib.md5(f"{seed}:{row['id']}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % int(folds)
        (test if bucket == int(fold) else train).append(index)
    return train, test


def _select_beta(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    indices: list[int],
    *,
    betas: Sequence[float],
    selection_metric: str,
) -> dict[str, float]:
    train_labels = [labels[index] for index in indices]
    train_conf = [confidence[index] for index in indices]
    train_qwdc = [qwdc[index] for index in indices]
    best: dict[str, float] | None = None
    for beta in betas:
        fused = _combine_standardized(train_conf, train_qwdc, train_conf, train_qwdc, float(beta))
        row = {
            "beta": float(beta),
            "ap": average_precision(train_labels, fused),
            "auroc": roc_auc(train_labels, fused),
        }
        key = (row["ap"], row["auroc"]) if selection_metric == "ap" else (row["auroc"], row["ap"])
        if best is None:
            best = row
            best_key = key
        elif key > best_key:
            best = row
            best_key = key
    return best or {"beta": 0.0, "ap": 0.0, "auroc": 0.0}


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
        (conf - conf_mean) / conf_std + float(beta) * ((q - qwdc_mean) / qwdc_std)
        for conf, q in zip(eval_confidence, eval_qwdc, strict=True)
    ]


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = sum(values) / len(values)
    std = (sum((value - center) ** 2 for value in values) / len(values)) ** 0.5
    return center, std if std > 1e-8 else 1.0


def _method_report(name: str, labels: list[float], scores: list[float], *, budgets: Sequence[float]) -> dict[str, Any]:
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    error_rate = sum(labels) / len(labels)
    top_risk = []
    for budget in budgets:
        count = max(1, int(len(labels) * float(budget)))
        precision = sum(labels[index] for index in order[:count]) / count
        top_risk.append(
            {
                "budget": float(budget),
                "num_reviewed": int(count),
                "precision": float(precision),
                "lift": float(precision / error_rate) if error_rate > 0 else 0.0,
            }
        )
    return {
        "name": name,
        "error_average_precision": average_precision(labels, scores),
        "error_auroc": roc_auc(labels, scores),
        "top_risk": top_risk,
    }


def _deltas(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "error_average_precision": float(candidate["error_average_precision"]) - float(baseline["error_average_precision"]),
        "error_auroc": float(candidate["error_auroc"]) - float(baseline["error_auroc"]),
        "top_risk": [
            {
                "budget": float(c_item["budget"]),
                "precision": float(c_item["precision"]) - float(b_item["precision"]),
                "lift": float(c_item["lift"]) - float(b_item["lift"]),
            }
            for b_item, c_item in zip(baseline.get("top_risk", []), candidate.get("top_risk", []), strict=True)
        ],
    }
