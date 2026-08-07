"""Typed slice routing between confidence and witness risk.

The router is intentionally narrow: for each held-out fold, it uses an inner
validation split to decide whether a slice should be ranked by answer
confidence risk or by witness-route risk.  This tests whether the observed
AMBER-D slice gains can be retained without manually hard-coding categories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.io import write_json
from recap.metrics import mean
from recap.qwdc_budget_residual import _reconstruct_bucket, _reconstruct_consistent
from recap.qwdc_route_triage import DEFAULT_COVERAGES, DEFAULT_REVIEW_BUDGETS, _triage_metrics
from recap.qwdc_witness_route import _fold_bucket, _risk_metrics, _selection_value, read_feature_rows


def typed_slice_router_report(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    slice_field: str = "group",
    witness_source: str = "consistent",
    folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    selection_metric: str = "top_10_precision",
    min_slice_train: int = 100,
    min_slice_val: int = 40,
    min_slice_errors: int = 5,
    min_witness_gain: float = 0.0,
    fallback_method: str = "confidence",
    score_calibration: str = "slice_z",
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}

    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    witness_eval = _witness_eval(usable, route_report=route_report, witness_source=witness_source)
    witness = [float(value) for value in witness_eval["fused"]]
    typed_scores, selected_methods, audit = _heldout_typed_scores(
        usable,
        labels=labels,
        confidence=confidence,
        witness=witness,
        slice_field=slice_field,
        folds=folds,
        inner_folds=inner_folds,
        seed=seed,
        selection_metric=selection_metric,
        min_slice_train=min_slice_train,
        min_slice_val=min_slice_val,
        min_slice_errors=min_slice_errors,
        min_witness_gain=min_witness_gain,
        fallback_method=fallback_method,
        score_calibration=score_calibration,
    )

    method_scores = [
        ("confidence", confidence),
        (f"{witness_source}_witness", witness),
        ("typed_slice_router", typed_scores),
    ]
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "base_accuracy": 1.0 - mean(labels),
        "slice_field": slice_field,
        "witness_source": witness_source,
        "fold_count": int(folds),
        "inner_fold_count": int(inner_folds),
        "selection_metric": selection_metric,
        "min_slice_train": int(min_slice_train),
        "min_slice_val": int(min_slice_val),
        "min_slice_errors": int(min_slice_errors),
        "min_witness_gain": float(min_witness_gain),
        "fallback_method": fallback_method,
        "score_calibration": score_calibration,
        "review_budgets": [float(value) for value in review_budgets],
        "coverages": [float(value) for value in coverages],
        "methods": [
            _triage_metrics(labels, scores, name=name, review_budgets=review_budgets, coverages=coverages)
            for name, scores in method_scores
        ],
        "method_counts": _counts(selected_methods),
        "by_slice": _by_slice_rows(
            usable,
            labels=labels,
            confidence=confidence,
            witness=witness,
            typed_scores=typed_scores,
            selected_methods=selected_methods,
            slice_field=slice_field,
            review_budgets=review_budgets,
            coverages=coverages,
        ),
        "selection_audit": audit,
    }


def run_typed_slice_router(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    report = typed_slice_router_report(read_feature_rows(features_path), route_report=route_report, **kwargs)
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path)
    write_json(output_path, report)
    return report


def _witness_eval(rows: list[dict[str, Any]], *, route_report: dict[str, Any], witness_source: str) -> dict[str, Any]:
    source = str(witness_source)
    consistent = _reconstruct_consistent(rows, route_report)
    if source == "consistent":
        return consistent
    if source == "bucket_consistent":
        return _reconstruct_bucket(rows, route_report, consistent)
    raise ValueError(f"Unknown witness_source: {witness_source}")


def _heldout_typed_scores(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    slice_field: str,
    folds: int,
    inner_folds: int,
    seed: int,
    selection_metric: str,
    min_slice_train: int,
    min_slice_val: int,
    min_slice_errors: int,
    min_witness_gain: float,
    fallback_method: str,
    score_calibration: str,
) -> tuple[list[float], list[str], list[dict[str, Any]]]:
    typed_scores = [0.0] * len(rows)
    selected_methods = [""] * len(rows)
    audit: list[dict[str, Any]] = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds, slice_field=slice_field)
        inner_train, inner_val = _inner_split(
            rows,
            train_indices,
            outer_fold=fold,
            seed=seed,
            inner_folds=inner_folds,
            slice_field=slice_field,
        )
        plan, plan_rows = _select_slice_plan(
            rows,
            labels=labels,
            confidence=confidence,
            witness=witness,
            inner_train=inner_train,
            inner_val=inner_val,
            test_indices=test_indices,
            slice_field=slice_field,
            selection_metric=selection_metric,
            min_slice_train=min_slice_train,
            min_slice_val=min_slice_val,
            min_slice_errors=min_slice_errors,
            min_witness_gain=min_witness_gain,
            fallback_method=fallback_method,
        )
        stats = _calibration_stats(
            rows,
            train_indices=train_indices,
            confidence=confidence,
            witness=witness,
            plan=plan,
            slice_field=slice_field,
            mode=score_calibration,
        )
        audit.extend({"fold": fold, **row} for row in plan_rows)
        for index in test_indices:
            slice_value = _slice_key(rows[index], slice_field)
            method = plan.get(slice_value, fallback_method)
            selected_methods[index] = method
            raw_score = witness[index] if method == "witness" else confidence[index]
            typed_scores[index] = _apply_calibration(raw_score, method=method, slice_value=slice_value, stats=stats, mode=score_calibration)
    return typed_scores, selected_methods, audit


def _select_slice_plan(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    inner_train: list[int],
    inner_val: list[int],
    test_indices: list[int],
    slice_field: str,
    selection_metric: str,
    min_slice_train: int,
    min_slice_val: int,
    min_slice_errors: int,
    min_witness_gain: float,
    fallback_method: str,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    plan: dict[str, str] = {}
    audit_rows = []
    all_slices = sorted({_slice_key(rows[index], slice_field) for index in test_indices})
    for slice_value in all_slices:
        train_slice = [index for index in inner_train if _slice_key(rows[index], slice_field) == slice_value]
        val_slice = [index for index in inner_val if _slice_key(rows[index], slice_field) == slice_value]
        val_errors = sum(1 for index in val_slice if labels[index] > 0.5)
        if len(train_slice) < int(min_slice_train) or len(val_slice) < int(min_slice_val) or val_errors < int(min_slice_errors):
            selected = _normalize_method(fallback_method)
            reason = "fallback_small_slice"
            confidence_metric = witness_metric = 0.0
            gain = 0.0
        else:
            val_labels = [labels[index] for index in val_slice]
            confidence_scores = [confidence[index] for index in val_slice]
            witness_scores = [witness[index] for index in val_slice]
            confidence_metric = _metric_value(val_labels, confidence_scores, selection_metric)
            witness_metric = _metric_value(val_labels, witness_scores, selection_metric)
            gain = witness_metric - confidence_metric
            selected = "witness" if gain >= float(min_witness_gain) else "confidence"
            reason = "witness_gain" if selected == "witness" else "confidence_guard"
        plan[slice_value] = selected
        audit_rows.append(
            {
                "slice": slice_value,
                "selected_method": selected,
                "reason": reason,
                "num_inner_train": len(train_slice),
                "num_inner_val": len(val_slice),
                "num_inner_val_errors": int(val_errors),
                "num_test": sum(1 for index in test_indices if _slice_key(rows[index], slice_field) == slice_value),
                "confidence_validation_metric": float(confidence_metric),
                "witness_validation_metric": float(witness_metric),
                "witness_gain": float(gain),
            }
        )
    return plan, audit_rows


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    metrics = _risk_metrics(labels, scores)
    return _selection_value(metrics, labels, scores, selection_metric)


def _calibration_stats(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    confidence: list[float],
    witness: list[float],
    plan: dict[str, str],
    slice_field: str,
    mode: str,
) -> dict[tuple[str, str], tuple[float, float]]:
    normalized = str(mode)
    if normalized == "none":
        return {}
    if normalized not in {"global_z", "slice_z", "witness_to_confidence_slice_z"}:
        raise ValueError(f"Unknown score_calibration: {mode}")
    stats: dict[tuple[str, str], tuple[float, float]] = {}
    for method in ("confidence", "witness"):
        values = [confidence[index] if method == "confidence" else witness[index] for index in train_indices]
        stats[(method, "__global__")] = _mean_std(values)
    if normalized in {"slice_z", "witness_to_confidence_slice_z"}:
        for slice_value, method in plan.items():
            slice_indices = [index for index in train_indices if _slice_key(rows[index], slice_field) == slice_value]
            for stat_method in ("confidence", "witness"):
                values = [confidence[index] if stat_method == "confidence" else witness[index] for index in slice_indices]
                if len(values) >= 2:
                    stats[(stat_method, slice_value)] = _mean_std(values)
    return stats


def _apply_calibration(
    score: float,
    *,
    method: str,
    slice_value: str,
    stats: dict[tuple[str, str], tuple[float, float]],
    mode: str,
) -> float:
    normalized = str(mode)
    if normalized == "none":
        return float(score)
    if normalized == "witness_to_confidence_slice_z":
        if method == "confidence":
            return float(score)
        witness_mean, witness_std = stats.get((method, slice_value), stats.get((method, "__global__"), (0.0, 1.0)))
        confidence_mean, confidence_std = stats.get(("confidence", "__global__"), (0.0, 1.0))
        return ((float(score) - witness_mean) / witness_std) * confidence_std + confidence_mean
    key = (method, slice_value) if normalized == "slice_z" else (method, "__global__")
    mean_value, std_value = stats.get(key, stats.get((method, "__global__"), (0.0, 1.0)))
    return (float(score) - mean_value) / std_value


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    center = mean(values)
    variance = mean([(float(value) - center) ** 2 for value in values])
    std = variance ** 0.5
    return center, std if std > 1e-8 else 1.0


def _by_slice_rows(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    typed_scores: list[float],
    selected_methods: list[str],
    slice_field: str,
    review_budgets: Sequence[float],
    coverages: Sequence[float],
) -> list[dict[str, Any]]:
    out = []
    for slice_value in sorted({_slice_key(row, slice_field) for row in rows}):
        indices = [index for index, row in enumerate(rows) if _slice_key(row, slice_field) == slice_value]
        group_labels = [labels[index] for index in indices]
        methods = {
            "confidence": [confidence[index] for index in indices],
            "witness": [witness[index] for index in indices],
            "typed_slice_router": [typed_scores[index] for index in indices],
        }
        row = {
            "slice": slice_value,
            "num_samples": len(indices),
            "error_rate": mean(group_labels),
            "selected_method_counts": _counts([selected_methods[index] for index in indices]),
        }
        for method, scores in methods.items():
            metrics = _triage_metrics(group_labels, scores, name=method, review_budgets=review_budgets, coverages=coverages)
            review10 = _find_fraction(metrics["review"], "budget", 0.1)
            coverage90 = _find_fraction(metrics["coverage"], "coverage", 0.9)
            row[f"{method}_ap"] = metrics["error_average_precision"]
            row[f"{method}_auroc"] = metrics["error_auroc"]
            row[f"{method}_p10"] = review10.get("review_precision", 0.0)
            row[f"{method}_auto90"] = coverage90.get("auto_accuracy", 0.0)
        row["typed_ap_delta_vs_confidence"] = row["typed_slice_router_ap"] - row["confidence_ap"]
        row["typed_p10_delta_vs_confidence"] = row["typed_slice_router_p10"] - row["confidence_p10"]
        out.append(row)
    return sorted(out, key=lambda item: -float(item["typed_ap_delta_vs_confidence"]))


def _split_fold(
    rows: list[dict[str, Any]],
    *,
    fold: int,
    seed: int,
    folds: int,
    slice_field: str,
) -> tuple[list[int], list[int]]:
    train_indices = []
    test_indices = []
    for index, row in enumerate(rows):
        bucket = _fold_bucket(_row_key(row, index=index, slice_field=slice_field), seed=seed, folds=folds)
        (test_indices if bucket == fold else train_indices).append(index)
    return train_indices, test_indices


def _inner_split(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    *,
    outer_fold: int,
    seed: int,
    inner_folds: int,
    slice_field: str,
) -> tuple[list[int], list[int]]:
    inner_train = []
    inner_val = []
    val_bucket = int(outer_fold) % int(inner_folds)
    for index in train_indices:
        bucket = _fold_bucket(
            _row_key(rows[index], index=index, slice_field=slice_field),
            seed=seed + 1009 * (outer_fold + 1),
            folds=inner_folds,
        )
        (inner_val if bucket == val_bucket else inner_train).append(index)
    return inner_train, inner_val


def _row_key(row: dict[str, Any], *, index: int, slice_field: str) -> str:
    sample_id = str(row.get("sample_id", index))
    group = _slice_key(row, slice_field)
    return f"{group}::{sample_id}" if group else sample_id


def _slice_key(row: dict[str, Any], slice_field: str) -> str:
    value = row.get(slice_field, "")
    return str(value).strip() or "unknown"


def _normalize_method(value: str) -> str:
    method = str(value)
    if method in {"confidence", "witness"}:
        return method
    raise ValueError(f"Unknown fallback_method: {value}")


def _find_fraction(rows: Sequence[dict[str, Any]], field: str, value: float) -> dict[str, Any]:
    for row in rows:
        if abs(float(row.get(field, -1.0)) - float(value)) < 1e-9:
            return row
    return {}


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        text = str(value)
        counts[text] = counts.get(text, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
