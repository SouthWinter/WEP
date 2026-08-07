"""Bootstrap confidence intervals for confidence/QWDC fusion deltas."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_confidence_fusion_report import _combine_standardized, _extract_rows, _select_beta, default_fusion_betas


METRICS = ("ap", "auroc", "p1", "p5", "p10")


def build_fusion_bootstrap_ci_report(
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    num_bootstrap: int = 500,
    selection_metric: str = "ap",
) -> dict[str, Any]:
    rows = _extract_rows(records)
    return build_fusion_bootstrap_ci_report_from_rows(
        rows,
        betas=betas,
        folds=folds,
        seed=seed,
        num_bootstrap=num_bootstrap,
        selection_metric=selection_metric,
    )


def build_fusion_bootstrap_ci_report_from_rows(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    num_bootstrap: int = 500,
    selection_metric: str = "ap",
) -> dict[str, Any]:
    if not rows:
        return {"num_samples": 0, "metrics": []}
    labels = [row["error"] for row in rows]
    confidence = [row["confidence_risk"] for row in rows]
    qwdc = [row["qwdc_risk"] for row in rows]
    fused, fold_rows = _heldout_fused_scores(
        rows,
        labels,
        confidence,
        qwdc,
        betas=list(default_fusion_betas() if betas is None else betas),
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
    )
    rng = random.Random(seed)
    samples = [[rng.randrange(len(labels)) for _ in labels] for _ in range(int(num_bootstrap))]
    metrics = []
    for metric in METRICS:
        base = _metric(metric, labels, confidence)
        method = _metric(metric, labels, fused)
        delta = method - base
        dist = [
            _metric_on_indices(metric, labels, fused, sample) - _metric_on_indices(metric, labels, confidence, sample)
            for sample in samples
        ]
        metrics.append(
            {
                "metric": metric,
                "confidence": base,
                "fusion": method,
                "delta": delta,
                "delta_ci95": _percentile_ci(dist),
            }
        )
    return {
        "num_samples": len(rows),
        "error_rate": sum(labels) / len(labels),
        "folds": fold_rows,
        "selection_metric": selection_metric,
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
        "metrics": metrics,
    }


def write_fusion_bootstrap_ci_report(
    *,
    scores_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    rows = _read_rows_jsonl(scores_path)
    report = build_fusion_bootstrap_ci_report_from_rows(rows, **kwargs)
    report["scores"] = str(scores_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _heldout_fused_scores(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    *,
    betas: Sequence[float],
    folds: int,
    seed: int,
    selection_metric: str,
) -> tuple[list[float], list[dict[str, Any]]]:
    fused = [0.0] * len(rows)
    fold_rows = []
    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            import hashlib

            digest = hashlib.md5(f"{seed}:{row['id']}".encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % int(folds)
            (test_indices if bucket == fold else train_indices).append(index)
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
        fold_scores = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, selected["beta"])
        for index, score in zip(test_indices, fold_scores, strict=True):
            fused[index] = float(score)
        fold_rows.append(
            {
                "fold": int(fold),
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "selected_beta": float(selected["beta"]),
                "selected_train_ap": float(selected["ap"]),
                "selected_train_auroc": float(selected["auroc"]),
            }
        )
    return fused, fold_rows


def _metric(metric: str, labels: list[float], scores: list[float]) -> float:
    if metric == "ap":
        return average_precision(labels, scores)
    if metric == "auroc":
        return roc_auc(labels, scores)
    if metric == "p1":
        return _top_precision(labels, scores, 0.01)
    if metric == "p5":
        return _top_precision(labels, scores, 0.05)
    if metric == "p10":
        return _top_precision(labels, scores, 0.10)
    raise ValueError(f"Unknown metric: {metric}")


def _metric_on_indices(metric: str, labels: list[float], scores: list[float], indices: list[int]) -> float:
    return _metric(metric, [labels[index] for index in indices], [scores[index] for index in indices])


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    count = max(1, int(len(labels) * float(budget)))
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    return sum(labels[index] for index in order[:count]) / count


def _percentile_ci(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0]
    values = sorted(values)
    return [
        values[int(0.025 * len(values))],
        values[min(len(values) - 1, int(0.975 * len(values)))],
    ]


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _read_rows_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            rows.extend(_extract_rows([json.loads(line)]))
    return rows
