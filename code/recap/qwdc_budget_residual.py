"""Budget-aware residual reranking for QWDC polarity routes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_polarity_guard import _heldout_bucket_consistent_router
from recap.qwdc_witness_route import (
    _config_sort_key,
    _fold_bucket,
    _full_risk_metrics,
    _selection_value,
    read_feature_rows,
    write_report,
)
from recap.qwdc_witness_router_selection import _heldout_global, _heldout_selected_router


def budget_residual_analysis(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    gammas: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0),
    gate_fractions: Sequence[float] = (0.01, 0.02, 0.05, 0.1),
    folds: int | None = None,
    seed: int = 0,
    selection_metric: str = "top_1_precision",
    min_train_ap_delta: float = -0.002,
    min_train_metric_gain: float = 0.0,
    residual_group_field: str = "",
    min_group_train: int = 100,
    guard_slice_field: str = "",
    max_guard_slice_metric_loss: float = 1.0,
    guard_slice_loss_penalty: float = 0.0,
    min_guard_slice_train: int = 100,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "base": {}, "bucket": {}, "residual": {}}
    folds = int(folds or route_report.get("fold_count", 5))
    base_eval = _reconstruct_consistent(usable, route_report)
    bucket_eval = _reconstruct_bucket(usable, route_report, base_eval)
    residual_kwargs = {
        "labels": [float(row["error"]) for row in usable],
        "base_scores": [float(value) for value in base_eval["fused"]],
        "bucket_scores": [float(value) for value in bucket_eval["fused"]],
        "gammas": [float(value) for value in gammas],
        "gate_fractions": [float(value) for value in gate_fractions],
        "folds": folds,
        "seed": seed,
        "selection_metric": selection_metric,
        "min_train_ap_delta": float(min_train_ap_delta),
        "min_train_metric_gain": float(min_train_metric_gain),
        "guard_values": [_group_key(row, str(guard_slice_field)) for row in usable] if guard_slice_field else None,
        "max_guard_slice_metric_loss": float(max_guard_slice_metric_loss),
        "guard_slice_loss_penalty": float(guard_slice_loss_penalty),
        "min_guard_slice_train": int(min_guard_slice_train),
    }
    residual_eval = (
        _heldout_group_residual(
            usable,
            group_field=str(residual_group_field),
            min_group_train=int(min_group_train),
            **residual_kwargs,
        )
        if residual_group_field
        else _heldout_residual(usable, **residual_kwargs)
    )
    labels = residual_eval["labels"]
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "fold_count": folds,
        "selection_metric": selection_metric,
        "min_train_ap_delta": float(min_train_ap_delta),
        "min_train_metric_gain": float(min_train_metric_gain),
        "residual_group_field": str(residual_group_field),
        "min_group_train": int(min_group_train),
        "guard_slice_field": str(guard_slice_field),
        "max_guard_slice_metric_loss": float(max_guard_slice_metric_loss),
        "guard_slice_loss_penalty": float(guard_slice_loss_penalty),
        "min_guard_slice_train": int(min_guard_slice_train),
        "gammas": [float(value) for value in gammas],
        "gate_fractions": [float(value) for value in gate_fractions],
        "source_report": route_report.get("source_report", ""),
        "features": route_report.get("features", ""),
        "bucket_guard_enabled": bool(route_report.get("bucket_guard_enabled", False)),
        "base": {"name": "consistent", **_full_risk_metrics(labels, base_eval["fused"], review_budgets=review_budgets)},
        "bucket": {"name": "bucket_consistent", **_full_risk_metrics(labels, bucket_eval["fused"], review_budgets=review_budgets)},
        "residual": {"name": "budget_residual", **_full_risk_metrics(labels, residual_eval["scores"], review_budgets=review_budgets)},
        "slice_breakdown": _slice_breakdown(
            usable,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=bucket_eval["fused"],
            residual_scores=residual_eval["scores"],
            review_budgets=review_budgets,
        ),
        "dual_risk_breakdown": _dual_risk_breakdown(
            usable,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=bucket_eval["fused"],
            residual_scores=residual_eval["scores"],
            review_budgets=review_budgets,
        ),
        "folds": residual_eval["folds"],
        "selection_counts": _selection_counts(residual_eval["folds"]),
        "group_selection_counts": _group_selection_counts(residual_eval["folds"]),
    }


def run_budget_residual(
    *,
    route_report_path: str | Path,
    output_path: str | Path,
    features_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    route_report["source_report"] = str(route_report_path)
    features = str(features_path or route_report.get("features", ""))
    if not features:
        raise ValueError("Budget residual analysis needs --features or a report with a features field")
    route_report["features"] = features
    report = budget_residual_analysis(read_feature_rows(features), route_report=route_report, **kwargs)
    write_report(output_path, report)
    return report


def _reconstruct_consistent(rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, Any]:
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})}, key=_config_sort_key)
    if not bool(report.get("consistent_enabled", False)):
        return _heldout_global(
            rows,
            config_names=config_names,
            betas=default_betas(),
            folds=int(report.get("fold_count", 5)),
            seed=0,
            selection_metric=str(report.get("selection_metric", "error_average_precision")),
            config_selection_method=str(report.get("config_selection_method", "qwdc")),
        )
    return _heldout_selected_router(
        rows,
        config_names=config_names,
        router_specs=list(report.get("router_specs", [])),
        betas=default_betas(),
        folds=int(report.get("fold_count", 5)),
        inner_folds=int(report.get("inner_fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "top_10_precision")),
        config_selection_method=str(report.get("config_selection_method", "qwdc")),
        router_selection_method=str(report.get("router_selection_method", "fused")),
        include_confidence_fallback=bool(report.get("include_confidence_fallback", False)),
        min_router_gain=float(report.get("min_router_gain", 0.001)),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
    )


def _reconstruct_bucket(rows: list[dict[str, Any]], report: dict[str, Any], base_eval: dict[str, Any]) -> dict[str, Any]:
    if not bool(report.get("bucket_guard_enabled", False)):
        return base_eval
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})}, key=_config_sort_key)
    return _heldout_bucket_consistent_router(
        rows,
        config_names=config_names,
        router_specs=list(report.get("router_specs", [])),
        betas=default_betas(),
        folds=int(report.get("fold_count", 5)),
        inner_folds=int(report.get("inner_fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "top_10_precision")),
        config_selection_method=str(report.get("config_selection_method", "qwdc")),
        router_selection_method=str(report.get("router_selection_method", "fused")),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
        min_bucket_val=int(report.get("min_bucket_val", 40)),
        min_bucket_val_gain=float(report.get("min_bucket_val_gain", 0.0)),
        max_bucket_val_metric=float(report.get("max_bucket_val_metric", 0.995)),
        max_bucket_val_auroc=float(report.get("max_bucket_val_auroc", 0.995)),
    )


def _heldout_residual(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    gammas: list[float],
    gate_fractions: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_ap_delta: float,
    min_train_metric_gain: float,
    guard_values: list[str] | None = None,
    max_guard_slice_metric_loss: float = 1.0,
    guard_slice_loss_penalty: float = 0.0,
    min_guard_slice_train: int = 100,
) -> dict[str, Any]:
    scores = list(base_scores)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        selected = _select_residual_params(
            labels=labels,
            base_scores=base_scores,
            bucket_scores=bucket_scores,
            indices=train_indices,
            gammas=gammas,
            gate_fractions=gate_fractions,
            selection_metric=selection_metric,
            min_train_ap_delta=min_train_ap_delta,
            min_train_metric_gain=min_train_metric_gain,
            guard_values=guard_values,
            max_guard_slice_metric_loss=max_guard_slice_metric_loss,
            guard_slice_loss_penalty=guard_slice_loss_penalty,
            min_guard_slice_train=min_guard_slice_train,
        )
        test_scores = _apply_residual(
            train_base=[base_scores[index] for index in train_indices],
            train_bucket=[bucket_scores[index] for index in train_indices],
            eval_base=[base_scores[index] for index in test_indices],
            eval_bucket=[bucket_scores[index] for index in test_indices],
            gamma=float(selected["gamma"]),
            gate_fraction=float(selected["gate_fraction"]),
        )
        for index, score in zip(test_indices, test_scores):
            scores[index] = float(score)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return {"labels": labels, "scores": scores, "folds": folds_out}


def _heldout_group_residual(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    gammas: list[float],
    gate_fractions: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_ap_delta: float,
    min_train_metric_gain: float,
    guard_values: list[str] | None = None,
    max_guard_slice_metric_loss: float = 1.0,
    guard_slice_loss_penalty: float = 0.0,
    min_guard_slice_train: int = 100,
    group_field: str,
    min_group_train: int,
) -> dict[str, Any]:
    scores = list(base_scores)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        train_groups: dict[str, list[int]] = {}
        test_groups: dict[str, list[int]] = {}
        for index in train_indices:
            train_groups.setdefault(_group_key(rows[index], group_field), []).append(index)
        for index in test_indices:
            test_groups.setdefault(_group_key(rows[index], group_field), []).append(index)

        global_selected = _select_residual_params(
            labels=labels,
            base_scores=base_scores,
            bucket_scores=bucket_scores,
            indices=train_indices,
            gammas=gammas,
            gate_fractions=gate_fractions,
            selection_metric=selection_metric,
            min_train_ap_delta=min_train_ap_delta,
            min_train_metric_gain=min_train_metric_gain,
            guard_values=guard_values,
            max_guard_slice_metric_loss=max_guard_slice_metric_loss,
            guard_slice_loss_penalty=guard_slice_loss_penalty,
            min_guard_slice_train=min_guard_slice_train,
        )
        group_rows = []
        for group, group_test_indices in sorted(test_groups.items()):
            group_train_indices = train_groups.get(group, [])
            if len(group_train_indices) >= int(min_group_train):
                selected = _select_residual_params(
                    labels=labels,
                    base_scores=base_scores,
                    bucket_scores=bucket_scores,
                    indices=group_train_indices,
                    gammas=gammas,
                    gate_fractions=gate_fractions,
                    selection_metric=selection_metric,
                    min_train_ap_delta=min_train_ap_delta,
                    min_train_metric_gain=min_train_metric_gain,
                    guard_values=guard_values,
                    max_guard_slice_metric_loss=max_guard_slice_metric_loss,
                    guard_slice_loss_penalty=guard_slice_loss_penalty,
                    min_guard_slice_train=min_guard_slice_train,
                )
                route_source = "group"
            else:
                selected = global_selected
                route_source = "global_fallback_small_group"
            test_scores = _apply_residual(
                train_base=[base_scores[index] for index in group_train_indices or train_indices],
                train_bucket=[bucket_scores[index] for index in group_train_indices or train_indices],
                eval_base=[base_scores[index] for index in group_test_indices],
                eval_bucket=[bucket_scores[index] for index in group_test_indices],
                gamma=float(selected["gamma"]),
                gate_fraction=float(selected["gate_fraction"]),
            )
            for index, score in zip(group_test_indices, test_scores):
                scores[index] = float(score)
            group_rows.append(
                {
                    "group": group,
                    "route_source": route_source,
                    "num_group_train": len(group_train_indices),
                    "num_group_test": len(group_test_indices),
                    **selected,
                }
            )
        folds_out.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "group_field": group_field,
                "global": global_selected,
                "groups": group_rows,
            }
        )
    return {"labels": labels, "scores": scores, "folds": folds_out}


def _select_residual_params(
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    indices: list[int],
    gammas: list[float],
    gate_fractions: list[float],
    selection_metric: str,
    min_train_ap_delta: float,
    min_train_metric_gain: float,
    guard_values: list[str] | None = None,
    max_guard_slice_metric_loss: float = 1.0,
    guard_slice_loss_penalty: float = 0.0,
    min_guard_slice_train: int = 100,
) -> dict[str, Any]:
    train_labels = [labels[index] for index in indices]
    train_base = [base_scores[index] for index in indices]
    train_bucket = [bucket_scores[index] for index in indices]
    base_ap = average_precision(train_labels, train_base)
    base_value = _selection_value({"error_average_precision": base_ap, "error_auroc": roc_auc(train_labels, train_base)}, train_labels, train_base, selection_metric)
    best = {
        "gamma": 0.0,
        "gate_fraction": 1.0,
        "train_metric": float(base_value),
        "train_ap": float(base_ap),
        "base_train_metric": float(base_value),
        "base_train_ap": float(base_ap),
        "train_objective": float(base_value),
        "max_guard_slice_metric_loss": 0.0,
        "forced_base_by_ap_floor": False,
    }
    for gate_fraction in gate_fractions:
        for gamma in gammas:
            candidate_scores = _apply_residual(
                train_base=train_base,
                train_bucket=train_bucket,
                eval_base=train_base,
                eval_bucket=train_bucket,
                gamma=float(gamma),
                gate_fraction=float(gate_fraction),
            )
            ap = average_precision(train_labels, candidate_scores)
            if ap - base_ap < float(min_train_ap_delta):
                continue
            metrics = {"error_average_precision": ap, "error_auroc": roc_auc(train_labels, candidate_scores)}
            value = _selection_value(metrics, train_labels, candidate_scores, selection_metric)
            if float(value) - float(base_value) < float(min_train_metric_gain):
                continue
            guard_loss = _max_guard_slice_loss(
                labels=labels,
                base_scores=base_scores,
                candidate_scores_by_index={index: score for index, score in zip(indices, candidate_scores)},
                indices=indices,
                guard_values=guard_values,
                selection_metric=selection_metric,
                min_guard_slice_train=min_guard_slice_train,
            )
            if guard_loss > float(max_guard_slice_metric_loss):
                continue
            objective = float(value) - float(guard_slice_loss_penalty) * float(guard_loss)
            candidate = {
                "gamma": float(gamma),
                "gate_fraction": float(gate_fraction),
                "train_metric": float(value),
                "train_objective": float(objective),
                "train_ap": float(ap),
                "base_train_metric": float(base_value),
                "base_train_ap": float(base_ap),
                "max_guard_slice_metric_loss": float(guard_loss),
                "forced_base_by_ap_floor": False,
            }
            if (candidate["train_objective"], candidate["train_metric"], candidate["train_ap"], -candidate["gate_fraction"], -candidate["gamma"]) > (
                best["train_objective"],
                best["train_metric"],
                best["train_ap"],
                -best["gate_fraction"],
                -best["gamma"],
            ):
                best = candidate
    return best


def _max_guard_slice_loss(
    *,
    labels: list[float],
    base_scores: list[float],
    candidate_scores_by_index: dict[int, float],
    indices: list[int],
    guard_values: list[str] | None,
    selection_metric: str,
    min_guard_slice_train: int,
) -> float:
    if not guard_values:
        return 0.0
    worst = 0.0
    for value in sorted({guard_values[index] for index in indices}):
        slice_indices = [index for index in indices if guard_values[index] == value]
        if len(slice_indices) < int(min_guard_slice_train):
            continue
        slice_labels = [labels[index] for index in slice_indices]
        if len({label > 0.5 for label in slice_labels}) < 2:
            continue
        slice_base = [base_scores[index] for index in slice_indices]
        slice_candidate = [candidate_scores_by_index[index] for index in slice_indices]
        base_metrics = {"error_average_precision": average_precision(slice_labels, slice_base), "error_auroc": roc_auc(slice_labels, slice_base)}
        candidate_metrics = {
            "error_average_precision": average_precision(slice_labels, slice_candidate),
            "error_auroc": roc_auc(slice_labels, slice_candidate),
        }
        base_value = _selection_value(base_metrics, slice_labels, slice_base, selection_metric)
        candidate_value = _selection_value(candidate_metrics, slice_labels, slice_candidate, selection_metric)
        worst = max(worst, float(base_value) - float(candidate_value))
    return worst


def _apply_residual(
    *,
    train_base: list[float],
    train_bucket: list[float],
    eval_base: list[float],
    eval_bucket: list[float],
    gamma: float,
    gate_fraction: float,
) -> list[float]:
    if abs(float(gamma)) < 1e-12:
        return list(eval_base)
    residual_train = [bucket - base for base, bucket in zip(train_base, train_bucket)]
    residual_eval = [bucket - base for base, bucket in zip(eval_base, eval_bucket)]
    center = mean(residual_train)
    std = _std(residual_train)
    threshold = _top_threshold(train_base, gate_fraction)
    out = []
    for base, residual in zip(eval_base, residual_eval):
        if float(base) >= threshold:
            bonus = max(0.0, (float(residual) - center) / std)
            out.append(float(base) + float(gamma) * bonus)
        else:
            out.append(float(base))
    return out


def _top_threshold(scores: list[float], fraction: float) -> float:
    if not scores:
        return math.inf
    count = max(1, min(len(scores), int(math.ceil(len(scores) * float(fraction)))))
    ordered = sorted(scores, reverse=True)
    return float(ordered[count - 1])


def _std(values: list[float]) -> float:
    center = mean(values)
    variance = mean([(float(value) - center) ** 2 for value in values])
    return variance**0.5 if variance > 1e-12 else 1.0


def _split_fold(rows: list[dict[str, Any]], *, fold: int, seed: int, folds: int) -> tuple[list[int], list[int]]:
    train = []
    test = []
    for index, row in enumerate(rows):
        bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
        (test if bucket == fold else train).append(index)
    return train, test


def _group_key(row: dict[str, Any], field: str) -> str:
    return str(row.get(field, "")).lower()


def _selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for fold in folds:
        if "groups" in fold:
            for group in fold.get("groups", []):
                key = f"gamma={float(group.get('gamma', 0.0))}:gate={float(group.get('gate_fraction', 0.0))}"
                counts[key] = counts.get(key, 0) + 1
        else:
            key = f"gamma={float(fold.get('gamma', 0.0))}:gate={float(fold.get('gate_fraction', 0.0))}"
            counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


def _group_selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    for fold in folds:
        for group in fold.get("groups", []):
            key = (
                str(group.get("group", "")),
                f"gamma={float(group.get('gamma', 0.0))}:gate={float(group.get('gate_fraction', 0.0))}",
            )
            counts[key] = counts.get(key, 0) + 1
    return [
        {"group": group, "value": value, "count": counts[(group, value)]}
        for group, value in sorted(counts, key=lambda item: (item[0], -counts[item], item[1]))
    ]


def _slice_breakdown(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    residual_scores: list[float],
    review_budgets: Sequence[float],
) -> list[dict[str, Any]]:
    out = []
    for field in ("group", "pred_answer", "target_answer"):
        for value in sorted({str(row.get(field, "")) for row in rows}):
            indices = [index for index, row in enumerate(rows) if str(row.get(field, "")) == value]
            if len(indices) >= 10:
                out.append(
                    _slice_row(
                        field,
                        value,
                        labels=[labels[index] for index in indices],
                        base=[base_scores[index] for index in indices],
                        bucket=[bucket_scores[index] for index in indices],
                        residual=[residual_scores[index] for index in indices],
                        review_budgets=review_budgets,
                    )
                )
    return out


def _dual_risk_breakdown(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    residual_scores: list[float],
    review_budgets: Sequence[float],
) -> list[dict[str, Any]]:
    specs = [
        ("omission_or_false_negative", "target_answer", "yes"),
        ("fabrication_or_false_positive", "target_answer", "no"),
        ("predicted_presence", "pred_answer", "yes"),
        ("predicted_absence", "pred_answer", "no"),
    ]
    out = []
    for risk_type, field, value in specs:
        indices = [index for index, row in enumerate(rows) if str(row.get(field, "")).lower() == value]
        if len(indices) < 10:
            continue
        row = _slice_row(
            field,
            value,
            labels=[labels[index] for index in indices],
            base=[base_scores[index] for index in indices],
            bucket=[bucket_scores[index] for index in indices],
            residual=[residual_scores[index] for index in indices],
            review_budgets=review_budgets,
        )
        out.append({"risk_type": risk_type, **row})
    return out


def _slice_row(
    slice_type: str,
    slice_value: str,
    *,
    labels: list[float],
    base: list[float],
    bucket: list[float],
    residual: list[float],
    review_budgets: Sequence[float],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "slice_type": slice_type,
        "slice_value": slice_value,
        "num_samples": len(labels),
        "error_rate": mean(labels),
        "base_ap": average_precision(labels, base),
        "bucket_ap": average_precision(labels, bucket),
        "residual_ap": average_precision(labels, residual),
        "base_auroc": roc_auc(labels, base),
        "bucket_auroc": roc_auc(labels, bucket),
        "residual_auroc": roc_auc(labels, residual),
    }
    row["bucket_ap_delta"] = row["bucket_ap"] - row["base_ap"]
    row["residual_ap_delta"] = row["residual_ap"] - row["base_ap"]
    for budget in review_budgets:
        key = _budget_key(float(budget))
        base_precision = _top_precision(labels, base, float(budget))
        bucket_precision = _top_precision(labels, bucket, float(budget))
        residual_precision = _top_precision(labels, residual, float(budget))
        row[f"base_p{key}"] = base_precision
        row[f"bucket_p{key}"] = bucket_precision
        row[f"residual_p{key}"] = residual_precision
        row[f"bucket_p{key}_delta"] = bucket_precision - base_precision
        row[f"residual_p{key}_delta"] = residual_precision - base_precision
    return row


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    return mean(selected)


def _budget_key(budget: float) -> str:
    return str(int(round(float(budget) * 100)))
