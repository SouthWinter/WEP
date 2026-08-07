"""Type-conditioned QWDC evidence portfolio.

This analysis is a stricter alternative to the global stability gate when a
dataset contains visibly different question types.  It chooses the witness
layer/sign inside each held-out slice, but enables the witness score only when
an inner validation split shows a gain over confidence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_global_fused_portfolio import _delta, _select_config_beta, _split_fold
from recap.qwdc_witness_route import (
    _combine_standardized,
    _config_sort_key,
    _fold_bucket,
    _full_risk_metrics,
    _risk_for_config,
    _selection_value,
    read_feature_rows,
    write_report,
)


def type_conditioned_portfolio_analysis(
    rows: list[dict[str, Any]],
    *,
    slice_field: str = "group",
    betas: Sequence[float] | None = None,
    folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    min_slice_train: int = 40,
    min_slice_val: int = 10,
    min_slice_val_errors: int = 2,
    min_val_gain: float = 0.0,
    score_calibration: str = "slice_z",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    include_scores: bool = False,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": [], "folds": []}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]

    confidence_slice_z = [0.0] * len(usable)
    type_scores = [0.0] * len(usable)
    selected_method = [""] * len(usable)
    selected_config = [""] * len(usable)
    selected_beta = [0.0] * len(usable)
    folds_out: list[dict[str, Any]] = []

    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(usable, fold=fold, seed=seed, folds=folds)
        slice_rows = []
        for slice_value in sorted({_slice_key(usable[index], slice_field) for index in test_indices}):
            slice_test = [index for index in test_indices if _slice_key(usable[index], slice_field) == slice_value]
            slice_train = [index for index in train_indices if _slice_key(usable[index], slice_field) == slice_value]
            calibration_train = slice_train or train_indices
            for index in slice_test:
                confidence_slice_z[index] = _zscore(
                    confidence[index],
                    [confidence[train_index] for train_index in calibration_train],
                    enabled=score_calibration == "slice_z",
                )

            plan = _slice_plan(
                usable,
                labels=labels,
                confidence=confidence,
                slice_train=slice_train,
                fold=fold,
                seed=seed,
                inner_folds=inner_folds,
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                min_slice_train=min_slice_train,
                min_slice_val=min_slice_val,
                min_slice_val_errors=min_slice_val_errors,
                min_val_gain=min_val_gain,
            )
            if plan["selected_method"] == "witness":
                full_fit = _select_config_beta(
                    usable,
                    slice_train,
                    config_names=config_names,
                    betas=betas,
                    selection_metric=selection_metric,
                )
                config = str(full_fit["selected_config"])
                beta = float(full_fit["selected_beta"])
                train_conf = [confidence[index] for index in slice_train]
                train_qwdc = [_risk_for_config(usable[index], config) for index in slice_train]
                train_fused = _combine_standardized(train_conf, train_qwdc, train_conf, train_qwdc, beta)
                test_conf = [confidence[index] for index in slice_test]
                test_qwdc = [_risk_for_config(usable[index], config) for index in slice_test]
                test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
                for index, score in zip(slice_test, test_fused):
                    type_scores[index] = _zscore(score, train_fused, enabled=score_calibration == "slice_z")
                    selected_method[index] = "witness"
                    selected_config[index] = config
                    selected_beta[index] = beta
                slice_rows.append(
                    {
                        **plan,
                        "slice": slice_value,
                        "num_test": len(slice_test),
                        "refit_config": config,
                        "refit_beta": beta,
                    }
                )
            else:
                for index in slice_test:
                    type_scores[index] = confidence_slice_z[index]
                    selected_method[index] = "confidence"
                    selected_config[index] = "confidence"
                    selected_beta[index] = 0.0
                slice_rows.append({**plan, "slice": slice_value, "num_test": len(slice_test)})
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "slices": slice_rows})

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    confidence_slice_report = {
        "name": "confidence_slice_z",
        **_full_risk_metrics(labels, confidence_slice_z, review_budgets=review_budgets),
    }
    type_report = {"name": "type_conditioned", **_full_risk_metrics(labels, type_scores, review_budgets=review_budgets)}
    confidence_slice_report["delta_vs_confidence"] = _delta(confidence_report, confidence_slice_report)
    type_report["delta_vs_confidence"] = _delta(confidence_report, type_report)
    type_report["delta_vs_confidence_slice_z"] = _delta(confidence_slice_report, type_report)

    report = {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels),
        "slice_field": slice_field,
        "fold_count": int(folds),
        "inner_fold_count": int(inner_folds),
        "selection_metric": selection_metric,
        "min_slice_train": int(min_slice_train),
        "min_slice_val": int(min_slice_val),
        "min_slice_val_errors": int(min_slice_val_errors),
        "min_val_gain": float(min_val_gain),
        "score_calibration": score_calibration,
        "num_configs": len(config_names),
        "methods": [confidence_report, confidence_slice_report, type_report],
        "method_counts": _counts(selected_method),
        "config_counts": _counts(selected_config),
        "beta_counts": _counts([str(beta) for beta in selected_beta]),
        "folds": folds_out,
        "by_slice": _by_slice(
            usable,
            labels=labels,
            confidence=confidence,
            confidence_slice_z=confidence_slice_z,
            type_scores=type_scores,
            selected_method=selected_method,
            slice_field=slice_field,
            review_budgets=review_budgets,
        ),
    }
    if include_scores:
        report["score_rows"] = [
            {
                "sample_id": str(row.get("sample_id", index)),
                "slice": _slice_key(row, slice_field),
                "error": labels[index],
                "confidence": confidence[index],
                "confidence_slice_z": confidence_slice_z[index],
                "type_conditioned": type_scores[index],
                "selected_method": selected_method[index],
                "selected_config": selected_config[index],
                "selected_beta": selected_beta[index],
            }
            for index, row in enumerate(usable)
        ]
    return report


def run_type_conditioned_portfolio(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = type_conditioned_portfolio_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_type_conditioned_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence", {})
        confidence_slice = methods.get("confidence_slice_z", {})
        typed = methods.get("type_conditioned", {})
        rows.append(
            {
                "name": name,
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "confidence_slice_ap": confidence_slice.get("error_average_precision", 0.0),
                "typed_ap": typed.get("error_average_precision", 0.0),
                "typed_ap_delta": typed.get("delta_vs_confidence", {}).get("error_average_precision", 0.0),
                "typed_vs_slice_delta": typed.get("delta_vs_confidence_slice_z", {}).get("error_average_precision", 0.0),
                "typed_auroc_delta": typed.get("delta_vs_confidence", {}).get("error_auroc", 0.0),
                "method_counts": report.get("method_counts", []),
                "config_counts": report.get("config_counts", []),
                "report": str(path),
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_summary_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def _slice_plan(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    slice_train: list[int],
    fold: int,
    seed: int,
    inner_folds: int,
    config_names: list[str],
    betas: Sequence[float],
    selection_metric: str,
    min_slice_train: int,
    min_slice_val: int,
    min_slice_val_errors: int,
    min_val_gain: float,
) -> dict[str, Any]:
    if len(slice_train) < int(min_slice_train):
        return _confidence_plan("fallback_small_train", len(slice_train), 0, 0)
    inner_train, inner_val = _inner_split(rows, slice_train, fold=fold, seed=seed, inner_folds=inner_folds)
    val_errors = sum(1 for index in inner_val if labels[index] > 0.5)
    if len(inner_val) < int(min_slice_val) or val_errors < int(min_slice_val_errors) or len(inner_train) < 2:
        return _confidence_plan("fallback_small_validation", len(slice_train), len(inner_val), int(val_errors))
    if len({labels[index] for index in inner_train}) < 2:
        return _confidence_plan("fallback_single_class_train", len(slice_train), len(inner_val), int(val_errors))

    selected = _select_config_beta(
        rows,
        inner_train,
        config_names=config_names,
        betas=betas,
        selection_metric=selection_metric,
    )
    config = str(selected["selected_config"])
    beta = float(selected["selected_beta"])
    train_conf = [confidence[index] for index in inner_train]
    train_qwdc = [_risk_for_config(rows[index], config) for index in inner_train]
    val_conf = [confidence[index] for index in inner_val]
    val_qwdc = [_risk_for_config(rows[index], config) for index in inner_val]
    val_fused = _combine_standardized(train_conf, train_qwdc, val_conf, val_qwdc, beta)
    val_labels = [labels[index] for index in inner_val]
    confidence_metric = _metric_value(val_labels, val_conf, selection_metric)
    fused_metric = _metric_value(val_labels, val_fused, selection_metric)
    gain = fused_metric - confidence_metric
    if gain < float(min_val_gain):
        return {
            "selected_method": "confidence",
            "reason": "confidence_guard",
            "num_slice_train": len(slice_train),
            "num_inner_train": len(inner_train),
            "num_inner_val": len(inner_val),
            "num_inner_val_errors": int(val_errors),
            "validation_confidence_metric": float(confidence_metric),
            "validation_fused_metric": float(fused_metric),
            "validation_gain": float(gain),
            "selected_config": config,
            "selected_beta": beta,
        }
    return {
        "selected_method": "witness",
        "reason": "validation_gain",
        "num_slice_train": len(slice_train),
        "num_inner_train": len(inner_train),
        "num_inner_val": len(inner_val),
        "num_inner_val_errors": int(val_errors),
        "validation_confidence_metric": float(confidence_metric),
        "validation_fused_metric": float(fused_metric),
        "validation_gain": float(gain),
        "selected_config": config,
        "selected_beta": beta,
    }


def _confidence_plan(reason: str, num_train: int, num_val: int, num_val_errors: int) -> dict[str, Any]:
    return {
        "selected_method": "confidence",
        "reason": reason,
        "num_slice_train": int(num_train),
        "num_inner_train": 0,
        "num_inner_val": int(num_val),
        "num_inner_val_errors": int(num_val_errors),
        "validation_confidence_metric": 0.0,
        "validation_fused_metric": 0.0,
        "validation_gain": 0.0,
        "selected_config": "confidence",
        "selected_beta": 0.0,
    }


def _inner_split(
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    fold: int,
    seed: int,
    inner_folds: int,
) -> tuple[list[int], list[int]]:
    train = []
    val = []
    val_bucket = int(fold) % max(2, int(inner_folds))
    for index in indices:
        key = f"{fold}:{rows[index].get('sample_id', index)}"
        bucket = _fold_bucket(key, seed=seed + 7919, folds=max(2, int(inner_folds)))
        (val if bucket == val_bucket else train).append(index)
    return train, val


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    metrics = {"error_average_precision": average_precision(labels, scores), "error_auroc": roc_auc(labels, scores)}
    return float(_selection_value(metrics, labels, scores, selection_metric))


def _zscore(value: float, train_values: Sequence[float], *, enabled: bool) -> float:
    if not enabled:
        return float(value)
    values = [float(item) for item in train_values]
    if not values:
        return float(value)
    avg = sum(values) / len(values)
    var = sum((item - avg) * (item - avg) for item in values) / len(values)
    std = math.sqrt(var)
    if std < 1e-8:
        std = 1.0
    return (float(value) - avg) / std


def _by_slice(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    confidence_slice_z: list[float],
    type_scores: list[float],
    selected_method: list[str],
    slice_field: str,
    review_budgets: Sequence[float],
) -> list[dict[str, Any]]:
    out = []
    for slice_value in sorted({_slice_key(row, slice_field) for row in rows}):
        indices = [index for index, row in enumerate(rows) if _slice_key(row, slice_field) == slice_value]
        slice_labels = [labels[index] for index in indices]
        if len(set(slice_labels)) < 2:
            continue
        conf = _full_risk_metrics(slice_labels, [confidence[index] for index in indices], review_budgets=review_budgets)
        conf_z = _full_risk_metrics(slice_labels, [confidence_slice_z[index] for index in indices], review_budgets=review_budgets)
        typed = _full_risk_metrics(slice_labels, [type_scores[index] for index in indices], review_budgets=review_budgets)
        out.append(
            {
                "slice": slice_value,
                "num_samples": len(indices),
                "error_rate": sum(slice_labels) / len(slice_labels),
                "confidence_ap": conf["error_average_precision"],
                "confidence_slice_z_ap": conf_z["error_average_precision"],
                "type_conditioned_ap": typed["error_average_precision"],
                "type_conditioned_ap_delta": typed["error_average_precision"] - conf["error_average_precision"],
                "type_conditioned_auroc_delta": typed["error_auroc"] - conf["error_auroc"],
                "method_counts": _counts([selected_method[index] for index in indices]),
            }
        )
    return out


def _slice_key(row: dict[str, Any], slice_field: str) -> str:
    value = row.get(slice_field, "")
    return str(value if value not in (None, "") else "__missing__")


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


def _summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Type-Conditioned QWDC Portfolio", ""]
    lines.append("| Dataset | n | Err | Confidence AP | Conf slice-z AP | Type AP | Type ΔAP | Type ΔAUROC | Witness used |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        method_counts = {item["value"]: int(item["count"]) for item in row.get("method_counts", [])}
        total = max(1, int(row["num_samples"]))
        witness_share = method_counts.get("witness", 0) / total
        lines.append(
            f"| {row['name']} | {int(row['num_samples'])} | {float(row['error_rate']):.4f} | "
            f"{float(row['confidence_ap']):.4f} | {float(row['confidence_slice_ap']):.4f} | "
            f"{float(row['typed_ap']):.4f} | {float(row['typed_ap_delta']):+.4f} | "
            f"{float(row['typed_auroc_delta']):+.4f} | {witness_share:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
