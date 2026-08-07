"""Confidence-anchored witness residual risk.

The score keeps answer-confidence risk as the anchor and only adds witness risk
when the calibrated witness score exceeds calibrated confidence:

    score = z(confidence) + beta * max(0, z(witness) - z(confidence))

Beta is selected on an inner validation split, either globally or per slice.
Beta is non-negative and can be zero, so the method can fall back to confidence
when witness adds no validation signal.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Any, Sequence

from recap.io import write_json
from recap.metrics import mean
from recap.qwdc_budget_residual import _reconstruct_bucket, _reconstruct_consistent
from recap.qwdc_route_triage import DEFAULT_COVERAGES, DEFAULT_REVIEW_BUDGETS, _triage_metrics
from recap.qwdc_witness_route import _fold_bucket, _risk_metrics, _selection_value, read_feature_rows


DEFAULT_BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_TAUS = (0.0, 0.05, 0.1, 0.2, 0.3)


def witness_residual_report(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    witness_source: str = "consistent",
    slice_field: str = "group",
    beta_grid: Sequence[float] = DEFAULT_BETAS,
    tau_grid: Sequence[float] = (0.0,),
    folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    calibration: str = "global_z",
    residual_mode: str = "score_delta",
    min_beta_gain: float = 0.0,
    min_slice_train: int = 100,
    min_slice_val: int = 40,
    min_slice_errors: int = 5,
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}
    betas = sorted({float(value) for value in beta_grid if float(value) >= 0.0})
    if 0.0 not in betas:
        betas = [0.0, *betas]
    taus = sorted({float(value) for value in tau_grid if float(value) >= 0.0})
    if not taus:
        taus = [0.0]
    if str(residual_mode) == "score_delta":
        taus = [0.0]

    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    witness_eval = _witness_eval(usable, route_report=route_report, witness_source=witness_source)
    witness = [float(value) for value in witness_eval["fused"]]
    residual_scores, selected_betas, selected_taus, audit = _heldout_residual_scores(
        usable,
        labels=labels,
        confidence=confidence,
        witness=witness,
        slice_field=slice_field,
        betas=betas,
        taus=taus,
        folds=folds,
        inner_folds=inner_folds,
        seed=seed,
        selection_metric=selection_metric,
        calibration=calibration,
        residual_mode=residual_mode,
        min_beta_gain=min_beta_gain,
        min_slice_train=min_slice_train,
        min_slice_val=min_slice_val,
        min_slice_errors=min_slice_errors,
    )

    method_scores = [
        ("confidence", confidence),
        (f"{witness_source}_witness", witness),
        ("witness_residual", residual_scores),
    ]
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "base_accuracy": 1.0 - mean(labels),
        "witness_source": witness_source,
        "slice_field": slice_field,
        "beta_grid": betas,
        "tau_grid": taus,
        "fold_count": int(folds),
        "inner_fold_count": int(inner_folds),
        "selection_metric": selection_metric,
        "calibration": calibration,
        "residual_mode": residual_mode,
        "min_beta_gain": float(min_beta_gain),
        "min_slice_train": int(min_slice_train),
        "min_slice_val": int(min_slice_val),
        "min_slice_errors": int(min_slice_errors),
        "review_budgets": [float(value) for value in review_budgets],
        "coverages": [float(value) for value in coverages],
        "methods": [
            _triage_metrics(labels, scores, name=name, review_budgets=review_budgets, coverages=coverages)
            for name, scores in method_scores
        ],
        "beta_counts": _counts([str(beta) for beta in selected_betas]),
        "tau_counts": _counts([str(tau) for tau in selected_taus]),
        "by_slice": _by_slice_rows(
            usable,
            labels=labels,
            confidence=confidence,
            witness=witness,
            residual_scores=residual_scores,
            selected_betas=selected_betas,
            selected_taus=selected_taus,
            slice_field=slice_field,
            review_budgets=review_budgets,
            coverages=coverages,
        ),
        "selection_audit": audit,
    }


def run_witness_residual(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    report = witness_residual_report(read_feature_rows(features_path), route_report=route_report, **kwargs)
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path)
    write_json(output_path, report)
    return report


def _witness_eval(rows: list[dict[str, Any]], *, route_report: dict[str, Any], witness_source: str) -> dict[str, Any]:
    consistent = _reconstruct_consistent(rows, route_report)
    if witness_source == "consistent":
        return consistent
    if witness_source == "bucket_consistent":
        return _reconstruct_bucket(rows, route_report, consistent)
    raise ValueError(f"Unknown witness_source: {witness_source}")


def _heldout_residual_scores(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    slice_field: str,
    betas: list[float],
    taus: list[float],
    folds: int,
    inner_folds: int,
    seed: int,
    selection_metric: str,
    calibration: str,
    residual_mode: str,
    min_beta_gain: float,
    min_slice_train: int,
    min_slice_val: int,
    min_slice_errors: int,
) -> tuple[list[float], list[float], list[float], list[dict[str, Any]]]:
    residual_scores = [0.0] * len(rows)
    selected_betas = [0.0] * len(rows)
    selected_taus = [0.0] * len(rows)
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
        plan, plan_rows = _select_beta_plan(
            rows,
            labels=labels,
            confidence=confidence,
            witness=witness,
            inner_train=inner_train,
            inner_val=inner_val,
            test_indices=test_indices,
            slice_field=slice_field,
            betas=betas,
            taus=taus,
            selection_metric=selection_metric,
            calibration=calibration,
            residual_mode=residual_mode,
            min_beta_gain=min_beta_gain,
            min_slice_train=min_slice_train,
            min_slice_val=min_slice_val,
            min_slice_errors=min_slice_errors,
        )
        stats = _calibration_stats(
            rows,
            train_indices=train_indices,
            confidence=confidence,
            witness=witness,
            slice_field=slice_field,
            calibration=calibration,
        )
        audit.extend({"fold": fold, **row} for row in plan_rows)
        for index in test_indices:
            slice_value = _slice_key(rows[index], slice_field)
            beta, tau = plan.get(slice_value, (0.0, 0.0))
            selected_betas[index] = beta
            selected_taus[index] = tau
            residual_scores[index] = _residual_score(
                confidence[index],
                witness[index],
                beta=beta,
                tau=tau,
                stats=stats,
                slice_value=slice_value,
                calibration=calibration,
                residual_mode=residual_mode,
            )
    return residual_scores, selected_betas, selected_taus, audit


def _select_beta_plan(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    inner_train: list[int],
    inner_val: list[int],
    test_indices: list[int],
    slice_field: str,
    betas: list[float],
    taus: list[float],
    selection_metric: str,
    calibration: str,
    residual_mode: str,
    min_beta_gain: float,
    min_slice_train: int,
    min_slice_val: int,
    min_slice_errors: int,
) -> tuple[dict[str, tuple[float, float]], list[dict[str, Any]]]:
    stats = _calibration_stats(
        rows,
        train_indices=inner_train,
        confidence=confidence,
        witness=witness,
        slice_field=slice_field,
        calibration=calibration,
    )
    plan: dict[str, tuple[float, float]] = {}
    audit_rows = []
    for slice_value in sorted({_slice_key(rows[index], slice_field) for index in test_indices}):
        train_slice = [index for index in inner_train if _slice_key(rows[index], slice_field) == slice_value]
        val_slice = [index for index in inner_val if _slice_key(rows[index], slice_field) == slice_value]
        val_errors = sum(1 for index in val_slice if labels[index] > 0.5)
        if len(train_slice) < int(min_slice_train) or len(val_slice) < int(min_slice_val) or val_errors < int(min_slice_errors):
            selected_beta = 0.0
            selected_tau = 0.0
            selected_metric = base_metric = 0.0
            reason = "fallback_small_slice"
        else:
            val_labels = [labels[index] for index in val_slice]
            rows_for_beta = []
            for beta in betas:
                for tau in taus:
                    scores = [
                        _residual_score(
                            confidence[index],
                            witness[index],
                            beta=float(beta),
                            tau=float(tau),
                            stats=stats,
                            slice_value=slice_value,
                            calibration=calibration,
                            residual_mode=residual_mode,
                        )
                        for index in val_slice
                    ]
                    value = _metric_value(val_labels, scores, selection_metric)
                    rows_for_beta.append({"beta": float(beta), "tau": float(tau), "metric": float(value)})
            base_metric = next(row["metric"] for row in rows_for_beta if row["beta"] == 0.0)
            best = max(rows_for_beta, key=lambda row: (row["metric"], -row["tau"], -row["beta"]))
            if float(best["metric"]) - float(base_metric) >= float(min_beta_gain):
                selected_beta = float(best["beta"])
                selected_tau = float(best["tau"])
                selected_metric = float(best["metric"])
                reason = "residual_gain" if selected_beta > 0.0 else "confidence_best"
            else:
                selected_beta = 0.0
                selected_tau = 0.0
                selected_metric = float(base_metric)
                reason = "confidence_guard"
        plan[slice_value] = (selected_beta, selected_tau)
        audit_rows.append(
            {
                "slice": slice_value,
                "selected_beta": selected_beta,
                "selected_tau": selected_tau,
                "reason": reason,
                "num_inner_train": len(train_slice),
                "num_inner_val": len(val_slice),
                "num_inner_val_errors": int(val_errors),
                "num_test": sum(1 for index in test_indices if _slice_key(rows[index], slice_field) == slice_value),
                "base_validation_metric": float(base_metric),
                "selected_validation_metric": float(selected_metric),
                "validation_gain": float(selected_metric) - float(base_metric),
            }
        )
    return plan, audit_rows


def _residual_score(
    confidence_score: float,
    witness_score: float,
    *,
    beta: float,
    tau: float,
    stats: dict[Any, Any],
    slice_value: str,
    calibration: str,
    residual_mode: str,
) -> float:
    c = _z_score(confidence_score, "confidence", slice_value=slice_value, stats=stats, calibration=calibration)
    if str(residual_mode) == "score_delta":
        w = _z_score(witness_score, "witness", slice_value=slice_value, stats=stats, calibration=calibration)
        residual = max(0.0, w - c)
    elif str(residual_mode) == "rank_delta":
        c_rank = _rank_percentile(confidence_score, "confidence", slice_value=slice_value, stats=stats, calibration=calibration)
        w_rank = _rank_percentile(witness_score, "witness", slice_value=slice_value, stats=stats, calibration=calibration)
        residual = max(0.0, w_rank - c_rank - float(tau))
    else:
        raise ValueError(f"Unknown residual_mode: {residual_mode}")
    return c + float(beta) * residual


def _calibration_stats(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    confidence: list[float],
    witness: list[float],
    slice_field: str,
    calibration: str,
) -> dict[Any, Any]:
    mode = str(calibration)
    if mode not in {"global_z", "slice_z"}:
        raise ValueError(f"Unknown calibration: {calibration}")
    confidence_global = [confidence[index] for index in train_indices]
    witness_global = [witness[index] for index in train_indices]
    stats: dict[Any, Any] = {
        ("confidence", "__global__"): _mean_std(confidence_global),
        ("witness", "__global__"): _mean_std(witness_global),
        ("confidence", "__global__", "values"): sorted(confidence_global),
        ("witness", "__global__", "values"): sorted(witness_global),
    }
    if mode == "slice_z":
        for slice_value in sorted({_slice_key(rows[index], slice_field) for index in train_indices}):
            slice_indices = [index for index in train_indices if _slice_key(rows[index], slice_field) == slice_value]
            if len(slice_indices) >= 2:
                confidence_values = [confidence[index] for index in slice_indices]
                witness_values = [witness[index] for index in slice_indices]
                stats[("confidence", slice_value)] = _mean_std(confidence_values)
                stats[("witness", slice_value)] = _mean_std(witness_values)
                stats[("confidence", slice_value, "values")] = sorted(confidence_values)
                stats[("witness", slice_value, "values")] = sorted(witness_values)
    return stats


def _z_score(
    score: float,
    method: str,
    *,
    slice_value: str,
    stats: dict[Any, Any],
    calibration: str,
) -> float:
    key = (method, slice_value) if str(calibration) == "slice_z" else (method, "__global__")
    center, std = stats.get(key, stats.get((method, "__global__"), (0.0, 1.0)))
    return (float(score) - center) / std


def _rank_percentile(
    score: float,
    method: str,
    *,
    slice_value: str,
    stats: dict[Any, Any],
    calibration: str,
) -> float:
    key = (method, slice_value, "values") if str(calibration) == "slice_z" else (method, "__global__", "values")
    values = stats.get(key, stats.get((method, "__global__", "values"), []))
    if not values:
        return 0.5
    return bisect_right(values, float(score)) / len(values)


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    metrics = _risk_metrics(labels, scores)
    return _selection_value(metrics, labels, scores, selection_metric)


def _by_slice_rows(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    residual_scores: list[float],
    selected_betas: list[float],
    selected_taus: list[float],
    slice_field: str,
    review_budgets: Sequence[float],
    coverages: Sequence[float],
) -> list[dict[str, Any]]:
    out = []
    for slice_value in sorted({_slice_key(row, slice_field) for row in rows}):
        indices = [index for index, row in enumerate(rows) if _slice_key(row, slice_field) == slice_value]
        group_labels = [labels[index] for index in indices]
        method_scores = {
            "confidence": [confidence[index] for index in indices],
            "witness": [witness[index] for index in indices],
            "witness_residual": [residual_scores[index] for index in indices],
        }
        row: dict[str, Any] = {
            "slice": slice_value,
            "num_samples": len(indices),
            "error_rate": mean(group_labels),
            "beta_counts": _counts([str(selected_betas[index]) for index in indices]),
            "tau_counts": _counts([str(selected_taus[index]) for index in indices]),
        }
        for method, scores in method_scores.items():
            metrics = _triage_metrics(group_labels, scores, name=method, review_budgets=review_budgets, coverages=coverages)
            review10 = _find_fraction(metrics["review"], "budget", 0.1)
            coverage90 = _find_fraction(metrics["coverage"], "coverage", 0.9)
            row[f"{method}_ap"] = metrics["error_average_precision"]
            row[f"{method}_auroc"] = metrics["error_auroc"]
            row[f"{method}_p10"] = review10.get("review_precision", 0.0)
            row[f"{method}_auto90"] = coverage90.get("auto_accuracy", 0.0)
        row["residual_ap_delta_vs_confidence"] = row["witness_residual_ap"] - row["confidence_ap"]
        row["residual_p10_delta_vs_confidence"] = row["witness_residual_p10"] - row["confidence_p10"]
        out.append(row)
    return sorted(out, key=lambda item: -float(item["residual_ap_delta_vs_confidence"]))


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
    slice_value = _slice_key(row, slice_field)
    return f"{slice_value}::{sample_id}" if slice_value else sample_id


def _slice_key(row: dict[str, Any], slice_field: str) -> str:
    return str(row.get(slice_field, "")).strip() or "unknown"


def _find_fraction(rows: Sequence[dict[str, Any]], field: str, value: float) -> dict[str, Any]:
    for row in rows:
        if abs(float(row.get(field, -1.0)) - float(value)) < 1e-9:
            return row
    return {}


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    center = mean([float(value) for value in values])
    variance = mean([(float(value) - center) ** 2 for value in values])
    std = variance ** 0.5
    return center, std if std > 1e-8 else 1.0


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        text = str(value)
        counts[text] = counts.get(text, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
