"""Artifact-aware layer/sign selection for QWDC witness features."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _by_group_reports,
    _combine_standardized,
    _config_sort_key,
    _fold_bucket,
    _high_confidence_reports,
    _risk_for_config,
    _route_report,
    read_feature_rows,
    write_report,
)


def artifact_aware_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    confidence_bins: int = 10,
    min_slice_size: int = 20,
    high_confidence_fraction: float = 0.1,
    selection_weights: dict[str, float] | None = None,
    near_perfect_threshold: float = 0.995,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global": {}, "config_sweep": []}
    betas = list(default_betas() if betas is None else betas)
    weights = _selection_weights(selection_weights)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)

    global_eval = _heldout_artifact_route(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        weights=weights,
        confidence_bins=confidence_bins,
        min_slice_size=min_slice_size,
        high_confidence_fraction=high_confidence_fraction,
        near_perfect_threshold=near_perfect_threshold,
    )
    leave_group_out = _leave_group_out_artifact(
        usable,
        config_names=config_names,
        betas=betas,
        weights=weights,
        confidence_bins=confidence_bins,
        min_slice_size=min_slice_size,
        high_confidence_fraction=high_confidence_fraction,
        near_perfect_threshold=near_perfect_threshold,
    )
    sweep = artifact_config_sweep(
        usable,
        config_names=config_names,
        confidence_bins=confidence_bins,
        min_slice_size=min_slice_size,
        high_confidence_fraction=high_confidence_fraction,
        weights=weights,
        near_perfect_threshold=near_perfect_threshold,
    )
    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "selection_metric": "artifact_aware_score",
        "selection_weights": weights,
        "confidence_bins": int(confidence_bins),
        "min_slice_size": int(min_slice_size),
        "high_confidence_fraction": float(high_confidence_fraction),
        "near_perfect_threshold": float(near_perfect_threshold),
        "num_configs": len(config_names),
        "configs": config_names,
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "group_aware": {"folds": [], "selection_counts": [], "beta_counts": [], "methods": []},
        "high_confidence": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        "by_group": _by_group_reports(global_eval, review_budgets=review_budgets),
        "leave_group_out": leave_group_out,
        "config_sweep": sweep,
    }


def artifact_config_sweep(
    rows: list[dict[str, Any]],
    *,
    config_names: Sequence[str] | None = None,
    confidence_bins: int = 10,
    min_slice_size: int = 20,
    high_confidence_fraction: float = 0.1,
    weights: dict[str, float] | None = None,
    near_perfect_threshold: float = 0.995,
) -> list[dict[str, Any]]:
    usable = [row for row in rows if row.get("layer_risks")]
    configs = list(config_names or sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key))
    weights = _selection_weights(weights)
    scored = [
        _config_artifact_metrics(
            usable,
            config,
            confidence_bins=confidence_bins,
            min_slice_size=min_slice_size,
            high_confidence_fraction=high_confidence_fraction,
            weights=weights,
            near_perfect_threshold=near_perfect_threshold,
        )
        for config in configs
    ]
    return sorted(scored, key=lambda row: (row["artifact_aware_score"], row["high_confidence_qwdc_auroc"], row["qwdc_ap"]), reverse=True)


def run_artifact_aware(
    *,
    features_path: str | Path,
    output_path: str | Path,
    sweep_csv_path: str | Path | None = None,
    leave_group_out_csv_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    report = artifact_aware_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    if leave_group_out_csv_path is not None:
        report.setdefault("artifacts", {})["leave_group_out_csv"] = str(leave_group_out_csv_path)
        _write_csv(Path(leave_group_out_csv_path), report.get("leave_group_out", {}).get("rows", []))
    write_report(output_path, report)
    if sweep_csv_path is not None:
        _write_csv(Path(sweep_csv_path), report.get("config_sweep", []))
    return report


def _heldout_artifact_route(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    weights: dict[str, float],
    confidence_bins: int,
    min_slice_size: int,
    high_confidence_fraction: float,
    near_perfect_threshold: float,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test_indices if bucket == fold else train_indices).append(index)
        if not train_indices or not test_indices:
            continue
        train_rows = [rows[index] for index in train_indices]
        selected = _select_artifact_config_and_beta(
            train_rows,
            config_names=config_names,
            betas=betas,
            weights=weights,
            confidence_bins=confidence_bins,
            min_slice_size=min_slice_size,
            high_confidence_fraction=high_confidence_fraction,
            near_perfect_threshold=near_perfect_threshold,
        )
        config = str(selected["selected_config"])
        beta = float(selected["selected_beta"])
        train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
        train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
        test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
        test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = config
            selected_beta[index] = beta
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return {
        "rows": rows,
        "labels": labels,
        "confidence": confidence,
        "qwdc": qwdc,
        "fused": fused,
        "selected_config": selected_config,
        "selected_beta": selected_beta,
        "folds": folds_out,
    }


def _select_artifact_config_and_beta(
    train_rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    weights: dict[str, float],
    confidence_bins: int,
    min_slice_size: int,
    high_confidence_fraction: float,
    near_perfect_threshold: float,
) -> dict[str, Any]:
    sweep = artifact_config_sweep(
        train_rows,
        config_names=config_names,
        confidence_bins=confidence_bins,
        min_slice_size=min_slice_size,
        high_confidence_fraction=high_confidence_fraction,
        weights=weights,
        near_perfect_threshold=near_perfect_threshold,
    )
    if not sweep:
        raise ValueError("No artifact-aware config was selected")
    selected = sweep[0]
    config = str(selected["config"])
    labels = [float(row["error"]) for row in train_rows]
    confidence = [float(row["confidence_risk"]) for row in train_rows]
    qwdc = [_risk_for_config(row, config) for row in train_rows]
    best_beta = None
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        metrics = {"error_auroc": roc_auc(labels, fused), "error_average_precision": average_precision(labels, fused)}
        candidate = {
            "selected_config": config,
            "selected_beta": float(beta),
            "selected_train_artifact_score": float(selected["artifact_aware_score"]),
            "selected_train_qwdc_auroc": float(selected["qwdc_auroc"]),
            "selected_train_qwdc_ap": float(selected["qwdc_ap"]),
            "selected_train_high_confidence_auroc": float(selected["high_confidence_qwdc_auroc"]),
            "selected_train_confidence_matched_delta": float(selected["confidence_matched_delta"]),
            "selected_train_polarity_gap": float(selected["polarity_gap"]),
            "selected_train_target_gap": float(selected["target_gap"]),
            "selected_train_extreme_group_count": int(selected["extreme_group_count"]),
            "selected_train_fused_auroc": metrics["error_auroc"],
            "selected_train_fused_ap": metrics["error_average_precision"],
        }
        if best_beta is None or (candidate["selected_train_fused_ap"], candidate["selected_train_fused_auroc"]) > (
            best_beta["selected_train_fused_ap"],
            best_beta["selected_train_fused_auroc"],
        ):
            best_beta = candidate
    if best_beta is None:
        raise ValueError("No artifact-aware beta was selected")
    return best_beta


def _leave_group_out_artifact(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    weights: dict[str, float],
    confidence_bins: int,
    min_slice_size: int,
    high_confidence_fraction: float,
    near_perfect_threshold: float,
) -> dict[str, Any]:
    all_labels = []
    all_confidence = []
    all_qwdc = []
    all_fused = []
    group_rows = []
    for group in sorted({str(row.get("group", "")) for row in rows}):
        train_rows = [row for row in rows if str(row.get("group", "")) != group]
        test_rows = [row for row in rows if str(row.get("group", "")) == group]
        if not train_rows or not test_rows:
            continue
        selected = _select_artifact_config_and_beta(
            train_rows,
            config_names=config_names,
            betas=betas,
            weights=weights,
            confidence_bins=confidence_bins,
            min_slice_size=min_slice_size,
            high_confidence_fraction=high_confidence_fraction,
            near_perfect_threshold=near_perfect_threshold,
        )
        config = str(selected["selected_config"])
        beta = float(selected["selected_beta"])
        train_conf = [float(row["confidence_risk"]) for row in train_rows]
        train_qwdc = [_risk_for_config(row, config) for row in train_rows]
        labels = [float(row["error"]) for row in test_rows]
        confidence = [float(row["confidence_risk"]) for row in test_rows]
        qwdc = [_risk_for_config(row, config) for row in test_rows]
        fused = _combine_standardized(train_conf, train_qwdc, confidence, qwdc, beta)
        confidence_auc = roc_auc(labels, confidence)
        qwdc_auc = roc_auc(labels, qwdc)
        fused_auc = roc_auc(labels, fused)
        confidence_ap = average_precision(labels, confidence)
        qwdc_ap = average_precision(labels, qwdc)
        fused_ap = average_precision(labels, fused)
        group_rows.append(
            {
                "group": group,
                "num_train": len(train_rows),
                "num_samples": len(test_rows),
                "error_rate": mean(labels),
                "selected_config": config,
                "selected_beta": beta,
                "selected_train_artifact_score": float(selected["selected_train_artifact_score"]),
                "confidence_auroc": confidence_auc,
                "qwdc_auroc": qwdc_auc,
                "fused_auroc": fused_auc,
                "qwdc_minus_confidence_auroc": qwdc_auc - confidence_auc,
                "fused_minus_confidence_auroc": fused_auc - confidence_auc,
                "confidence_ap": confidence_ap,
                "qwdc_ap": qwdc_ap,
                "fused_ap": fused_ap,
                "qwdc_minus_confidence_ap": qwdc_ap - confidence_ap,
                "fused_minus_confidence_ap": fused_ap - confidence_ap,
            }
        )
        all_labels.extend(labels)
        all_confidence.extend(confidence)
        all_qwdc.extend(qwdc)
        all_fused.extend(fused)
    return {
        "rows": group_rows,
        "summary": {
            "num_groups": len(group_rows),
            "confidence": {"error_auroc": roc_auc(all_labels, all_confidence), "error_average_precision": average_precision(all_labels, all_confidence)},
            "qwdc": {"error_auroc": roc_auc(all_labels, all_qwdc), "error_average_precision": average_precision(all_labels, all_qwdc)},
            "fused": {"error_auroc": roc_auc(all_labels, all_fused), "error_average_precision": average_precision(all_labels, all_fused)},
            "qwdc_minus_confidence_auroc": roc_auc(all_labels, all_qwdc) - roc_auc(all_labels, all_confidence),
            "fused_minus_confidence_auroc": roc_auc(all_labels, all_fused) - roc_auc(all_labels, all_confidence),
        },
    }


def _config_artifact_metrics(
    rows: list[dict[str, Any]],
    config: str,
    *,
    confidence_bins: int,
    min_slice_size: int,
    high_confidence_fraction: float,
    weights: dict[str, float],
    near_perfect_threshold: float,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    scores = [_risk_for_config(row, config) for row in rows]
    qwdc_auc = roc_auc(labels, scores)
    qwdc_ap = average_precision(labels, scores)
    high = _high_confidence_metrics(rows, labels, confidence, scores, fraction=high_confidence_fraction)
    matched = _confidence_matched_metrics(rows, confidence, scores, bins=confidence_bins, min_slice_size=min_slice_size)
    pred_metrics = _answer_stratified_metrics(rows, labels, scores, key="pred_answer", min_slice_size=min_slice_size)
    target_metrics = _answer_stratified_metrics(rows, labels, scores, key="target_answer", min_slice_size=min_slice_size)
    group_metrics = _group_extreme_metrics(rows, labels, scores, min_slice_size=min_slice_size, near_perfect_threshold=near_perfect_threshold)
    polarity_gap = _gap(pred_metrics)
    target_gap = _gap(target_metrics)
    score = (
        weights["high_confidence_auroc"] * high["qwdc_auroc"]
        + weights["high_confidence_ap"] * high["qwdc_ap"]
        + weights["confidence_matched_delta"] * matched["weighted_qwdc_minus_confidence_auroc"]
        + weights["top1_precision"] * high["qwdc_top1_precision"]
        - weights["polarity_gap"] * polarity_gap
        - weights["target_gap"] * target_gap
        - weights["extreme_group_count"] * group_metrics["extreme_group_count"]
    )
    return {
        "config": config,
        "artifact_aware_score": float(score),
        "qwdc_auroc": qwdc_auc,
        "qwdc_ap": qwdc_ap,
        "high_confidence_fraction": float(high_confidence_fraction),
        "high_confidence_error_rate": high["error_rate"],
        "high_confidence_confidence_auroc": high["confidence_auroc"],
        "high_confidence_qwdc_auroc": high["qwdc_auroc"],
        "high_confidence_qwdc_ap": high["qwdc_ap"],
        "high_confidence_qwdc_top1_precision": high["qwdc_top1_precision"],
        "confidence_matched_delta": matched["weighted_qwdc_minus_confidence_auroc"],
        "confidence_matched_qwdc_auroc": matched["weighted_qwdc_auroc"],
        "confidence_matched_confidence_auroc": matched["weighted_confidence_auroc"],
        "pred_yes_auroc": pred_metrics.get("yes", 0.5),
        "pred_no_auroc": pred_metrics.get("no", 0.5),
        "target_yes_auroc": target_metrics.get("yes", 0.5),
        "target_no_auroc": target_metrics.get("no", 0.5),
        "polarity_gap": polarity_gap,
        "target_gap": target_gap,
        "extreme_group_count": group_metrics["extreme_group_count"],
        "extreme_groups": ",".join(group_metrics["extreme_groups"]),
        "min_group_auroc": group_metrics["min_group_auroc"],
        "max_group_auroc": group_metrics["max_group_auroc"],
    }


def _high_confidence_metrics(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    scores: list[float],
    *,
    fraction: float,
) -> dict[str, float]:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get("confidence_margin", 0.0)), reverse=True)
    count = max(1, min(len(order), int(math.ceil(len(order) * float(fraction)))))
    indices = order[:count]
    sub_labels = [labels[index] for index in indices]
    sub_conf = [confidence[index] for index in indices]
    sub_scores = [scores[index] for index in indices]
    return {
        "error_rate": mean(sub_labels),
        "confidence_auroc": roc_auc(sub_labels, sub_conf),
        "qwdc_auroc": roc_auc(sub_labels, sub_scores),
        "qwdc_ap": average_precision(sub_labels, sub_scores),
        "qwdc_top1_precision": _top_precision(sub_labels, sub_scores, 0.01),
    }


def _confidence_matched_metrics(
    rows: list[dict[str, Any]],
    confidence: list[float],
    scores: list[float],
    *,
    bins: int,
    min_slice_size: int,
) -> dict[str, float]:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get("confidence_margin", 0.0)))
    weighted_delta = 0.0
    weighted_qwdc = 0.0
    weighted_conf = 0.0
    covered = 0
    for bin_index in range(max(1, int(bins))):
        start = int(math.floor(len(order) * bin_index / max(1, int(bins))))
        end = int(math.floor(len(order) * (bin_index + 1) / max(1, int(bins))))
        indices = order[start:end]
        if len(indices) < int(min_slice_size):
            continue
        labels = [float(rows[index].get("error", 0.0)) for index in indices]
        conf_auc = roc_auc(labels, [confidence[index] for index in indices])
        qwdc_auc = roc_auc(labels, [scores[index] for index in indices])
        weighted_delta += (qwdc_auc - conf_auc) * len(indices)
        weighted_qwdc += qwdc_auc * len(indices)
        weighted_conf += conf_auc * len(indices)
        covered += len(indices)
    return {
        "covered_samples": covered,
        "weighted_qwdc_minus_confidence_auroc": weighted_delta / covered if covered else 0.0,
        "weighted_qwdc_auroc": weighted_qwdc / covered if covered else 0.0,
        "weighted_confidence_auroc": weighted_conf / covered if covered else 0.0,
    }


def _answer_stratified_metrics(
    rows: list[dict[str, Any]],
    labels: list[float],
    scores: list[float],
    *,
    key: str,
    min_slice_size: int,
) -> dict[str, float]:
    out = {}
    for value in ("yes", "no"):
        indices = [index for index, row in enumerate(rows) if str(row.get(key, "")).lower() == value]
        if len(indices) < int(min_slice_size):
            continue
        out[value] = roc_auc([labels[index] for index in indices], [scores[index] for index in indices])
    return out


def _group_extreme_metrics(
    rows: list[dict[str, Any]],
    labels: list[float],
    scores: list[float],
    *,
    min_slice_size: int,
    near_perfect_threshold: float,
) -> dict[str, Any]:
    groups = sorted({str(row.get("group", "")) for row in rows})
    values = []
    extreme = []
    threshold = float(near_perfect_threshold)
    for group in groups:
        indices = [index for index, row in enumerate(rows) if str(row.get("group", "")) == group]
        if len(indices) < int(min_slice_size):
            continue
        auc = roc_auc([labels[index] for index in indices], [scores[index] for index in indices])
        values.append(auc)
        if auc >= threshold or auc <= 1.0 - threshold:
            extreme.append(group)
    return {
        "extreme_group_count": len(extreme),
        "extreme_groups": extreme,
        "min_group_auroc": min(values) if values else 0.5,
        "max_group_auroc": max(values) if values else 0.5,
    }


def _gap(metrics: dict[str, float]) -> float:
    if "yes" not in metrics or "no" not in metrics:
        return 0.0
    return abs(float(metrics["yes"]) - float(metrics["no"]))


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    return mean(selected)


def _selection_weights(weights: dict[str, float] | None) -> dict[str, float]:
    defaults = {
        "high_confidence_auroc": 2.0,
        "high_confidence_ap": 1.0,
        "confidence_matched_delta": 1.5,
        "top1_precision": 0.5,
        "polarity_gap": 0.75,
        "target_gap": 1.0,
        "extreme_group_count": 0.2,
    }
    if weights:
        defaults.update({key: float(value) for key, value in weights.items()})
    return defaults


def parse_weights(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    weights = {}
    for item in str(text).split(","):
        if not item.strip():
            continue
        key, value = item.split("=", 1)
        weights[key.strip()] = float(value.strip())
    return weights


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
