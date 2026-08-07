"""Complementarity diagnostics for confidence and QWDC risk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_confidence_fusion_report import _extract_rows, default_fusion_betas
from recap.qwdc_fusion_bootstrap_ci import _heldout_fused_scores


def build_complementarity_report(
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2),
    confidence_bins: int = 5,
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    examples: int = 20,
) -> dict[str, Any]:
    rows = _extract_rows(records)
    return build_complementarity_report_from_rows_and_records(
        rows,
        records,
        betas=betas,
        folds=folds,
        seed=seed,
        budgets=budgets,
        confidence_bins=confidence_bins,
        high_confidence_fractions=high_confidence_fractions,
        examples=examples,
    )


def build_complementarity_report_from_rows_and_records(
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2),
    confidence_bins: int = 5,
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    examples: int = 20,
) -> dict[str, Any]:
    if not rows:
        return {"num_samples": 0}
    labels = [row["error"] for row in rows]
    confidence = [row["confidence_risk"] for row in rows]
    qwdc = [row["qwdc_risk"] for row in rows]
    fused, folds_out = _heldout_fused_scores(
        rows,
        labels,
        confidence,
        qwdc,
        betas=list(default_fusion_betas() if betas is None else betas),
        folds=folds,
        seed=seed,
        selection_metric="ap",
    )
    return {
        "num_samples": len(rows),
        "error_rate": sum(labels) / len(labels),
        "folds": folds_out,
        "top_risk_overlap": _top_risk_overlap(labels, confidence, qwdc, fused, budgets=budgets),
        "high_confidence_errors": _high_confidence_errors(
            records,
            rows,
            labels,
            confidence,
            qwdc,
            fused,
            fractions=high_confidence_fractions,
            examples=examples,
        ),
        "confidence_bins": _confidence_bin_report(
            labels,
            confidence,
            qwdc,
            fused,
            bins=confidence_bins,
            budgets=budgets,
        ),
    }


def write_complementarity_report(
    *,
    scores_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    rows, records = _read_rows_and_minimal_records_jsonl(scores_path)
    report = build_complementarity_report_from_rows_and_records(rows, records, **kwargs)
    report["scores"] = str(scores_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _top_risk_overlap(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    *,
    budgets: Sequence[float],
) -> list[dict[str, Any]]:
    rows = []
    orders = {
        "confidence": sorted(range(len(labels)), key=lambda index: confidence[index], reverse=True),
        "qwdc": sorted(range(len(labels)), key=lambda index: qwdc[index], reverse=True),
        "fusion": sorted(range(len(labels)), key=lambda index: fused[index], reverse=True),
    }
    for budget in budgets:
        count = max(1, int(len(labels) * float(budget)))
        sets = {name: set(order[:count]) for name, order in orders.items()}
        row = {"budget": float(budget), "num_reviewed": count}
        for name, members in sets.items():
            row[f"{name}_precision"] = sum(labels[index] for index in members) / count
        row["confidence_qwdc_jaccard"] = _jaccard(sets["confidence"], sets["qwdc"])
        row["confidence_fusion_jaccard"] = _jaccard(sets["confidence"], sets["fusion"])
        row["qwdc_fusion_jaccard"] = _jaccard(sets["qwdc"], sets["fusion"])
        row["qwdc_only_error_count"] = int(sum(labels[index] for index in sets["qwdc"] - sets["confidence"]))
        row["fusion_only_error_count"] = int(sum(labels[index] for index in sets["fusion"] - sets["confidence"]))
        rows.append(row)
    return rows


def _high_confidence_errors(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    *,
    fractions: Sequence[float],
    examples: int,
) -> list[dict[str, Any]]:
    confidence_margin = [-score for score in confidence]
    by_confidence = sorted(range(len(rows)), key=lambda index: confidence_margin[index], reverse=True)
    qwdc_rank = _rank_map(qwdc)
    fused_rank = _rank_map(fused)
    out = []
    for fraction in fractions:
        count = max(1, int(len(rows) * float(fraction)))
        subset = by_confidence[:count]
        error_indices = [index for index in subset if labels[index] > 0.5]
        if error_indices:
            qwdc_percentile = sum(1.0 - qwdc_rank[index] / max(1, len(rows) - 1) for index in error_indices) / len(error_indices)
            fused_percentile = sum(1.0 - fused_rank[index] / max(1, len(rows) - 1) for index in error_indices) / len(error_indices)
            top_qwdc = sorted(error_indices, key=lambda index: qwdc[index], reverse=True)[: int(examples)]
        else:
            qwdc_percentile = 0.0
            fused_percentile = 0.0
            top_qwdc = []
        out.append(
            {
                "high_confidence_fraction": float(fraction),
                "num_samples": count,
                "num_errors": len(error_indices),
                "error_rate": len(error_indices) / count,
                "mean_qwdc_risk_percentile_among_errors": qwdc_percentile,
                "mean_fusion_risk_percentile_among_errors": fused_percentile,
                "examples": [_example(records[index], qwdc[index], fused[index]) for index in top_qwdc],
            }
        )
    return out


def _confidence_bin_report(
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    *,
    bins: int,
    budgets: Sequence[float],
) -> list[dict[str, Any]]:
    margin = [-score for score in confidence]
    order = sorted(range(len(labels)), key=lambda index: margin[index])
    out = []
    for bin_index in range(int(bins)):
        start = int(len(order) * bin_index / int(bins))
        end = int(len(order) * (bin_index + 1) / int(bins))
        indices = order[start:end]
        if not indices:
            continue
        sub_labels = [labels[index] for index in indices]
        sub_conf = [confidence[index] for index in indices]
        sub_qwdc = [qwdc[index] for index in indices]
        sub_fused = [fused[index] for index in indices]
        row = {
            "bin": bin_index,
            "num_samples": len(indices),
            "confidence_margin_min": min(margin[index] for index in indices),
            "confidence_margin_max": max(margin[index] for index in indices),
            "error_rate": sum(sub_labels) / len(sub_labels),
            "confidence_ap": average_precision(sub_labels, sub_conf),
            "qwdc_ap": average_precision(sub_labels, sub_qwdc),
            "fusion_ap": average_precision(sub_labels, sub_fused),
            "confidence_auroc": roc_auc(sub_labels, sub_conf),
            "qwdc_auroc": roc_auc(sub_labels, sub_qwdc),
            "fusion_auroc": roc_auc(sub_labels, sub_fused),
            "top_risk": [],
        }
        for budget in budgets:
            row["top_risk"].append(
                {
                    "budget": float(budget),
                    "confidence_precision": _top_precision(sub_labels, sub_conf, budget),
                    "qwdc_precision": _top_precision(sub_labels, sub_qwdc, budget),
                    "fusion_precision": _top_precision(sub_labels, sub_fused, budget),
                }
            )
        out.append(row)
    return out


def _rank_map(scores: list[float]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    ranks = [0] * len(scores)
    for rank, index in enumerate(order):
        ranks[index] = rank
    return ranks


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    count = max(1, int(len(labels) * float(budget)))
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    return sum(labels[index] for index in order[:count]) / count


def _jaccard(left: set[int], right: set[int]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def _example(record: dict[str, Any], qwdc_score: float, fused_score: float) -> dict[str, Any]:
    return {
        "sample_id": record.get("sample_id", ""),
        "question": record.get("question", ""),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", ""),
        "qwdc_risk": float(qwdc_score),
        "fusion_risk": float(fused_score),
        "image": record.get("image", ""),
    }


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _read_rows_and_minimal_records_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            extracted = _extract_rows([record])
            if not extracted:
                continue
            rows.extend(extracted)
            records.append(_minimal_record(record))
    return rows, records


def _minimal_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": record.get("sample_id", ""),
        "question": record.get("question", ""),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", ""),
        "image": record.get("image", ""),
    }
