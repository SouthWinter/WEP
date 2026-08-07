"""Preset weight sweep for artifact-aware QWDC selection."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_artifact_aware import artifact_config_sweep
from recap.qwdc_witness_route import (
    _by_group_reports,
    _combine_standardized,
    _fold_bucket,
    _high_confidence_reports,
    _risk_for_config,
    _route_report,
    read_feature_rows,
    write_report,
)


def default_weight_presets() -> list[dict[str, Any]]:
    return [
        {"name": "default", "weights": {}},
        {"name": "highconf_heavy", "weights": {"high_confidence_auroc": 3.0, "confidence_matched_delta": 1.0}},
        {"name": "cm_heavy", "weights": {"confidence_matched_delta": 2.5}},
        {"name": "top1_heavy", "weights": {"top1_precision": 1.5}},
        {"name": "polarity_strict", "weights": {"polarity_gap": 1.5}},
        {"name": "target_relaxed", "weights": {"target_gap": 0.4}},
        {"name": "target_strict", "weights": {"target_gap": 1.8}},
        {"name": "extreme_strict", "weights": {"extreme_group_count": 0.6}},
        {
            "name": "conservative",
            "weights": {
                "high_confidence_auroc": 1.5,
                "high_confidence_ap": 0.75,
                "confidence_matched_delta": 2.0,
                "top1_precision": 0.25,
                "polarity_gap": 1.25,
                "target_gap": 1.5,
                "extreme_group_count": 0.5,
            },
        },
        {
            "name": "discovery",
            "weights": {
                "high_confidence_auroc": 3.0,
                "high_confidence_ap": 1.5,
                "confidence_matched_delta": 1.0,
                "top1_precision": 1.0,
                "polarity_gap": 0.5,
                "target_gap": 0.7,
                "extreme_group_count": 0.2,
            },
        },
    ]


def run_weight_sweep(
    *,
    features_path: str | Path,
    output_dir: str | Path,
    presets: Sequence[dict[str, Any]] | None = None,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    confidence_bins: int = 10,
    min_slice_size: int = 20,
    high_confidence_fraction: float = 0.1,
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    near_perfect_threshold: float = 0.995,
    write_reports: bool = True,
) -> dict[str, Any]:
    rows = read_feature_rows(features_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    betas = list(default_betas() if betas is None else betas)
    base_sweep = artifact_config_sweep(
        rows,
        confidence_bins=confidence_bins,
        min_slice_size=min_slice_size,
        high_confidence_fraction=high_confidence_fraction,
        near_perfect_threshold=near_perfect_threshold,
    )
    preset_rows = []
    reports = []
    for preset in list(default_weight_presets() if presets is None else presets):
        name = str(preset["name"])
        weights = dict(preset.get("weights", {}))
        scored_sweep = _score_cached_sweep(base_sweep, weights)
        selected_config = str(scored_sweep[0]["config"])
        report = _fixed_config_analysis(
            rows,
            config=selected_config,
            betas=betas,
            folds=folds,
            seed=seed,
            review_budgets=review_budgets,
            high_confidence_fractions=high_confidence_fractions,
        )
        report["features"] = str(features_path)
        report["preset_name"] = name
        report["selection_mode"] = "cached_full_sweep_fixed_config"
        report["config_sweep"] = scored_sweep
        reports.append(report)
        if write_reports:
            write_report(output / f"{name}.json", report)
        preset_rows.append(_summary_row(name, weights, report, near_perfect_threshold=near_perfect_threshold))
    _write_csv(output / "weight_sweep_summary.csv", preset_rows)
    summary = {
        "features": str(features_path),
        "num_presets": len(preset_rows),
        "summary_csv": str(output / "weight_sweep_summary.csv"),
        "presets": preset_rows,
    }
    (output / "weight_sweep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_presets(path: str | Path | None) -> list[dict[str, Any]] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _summary_row(name: str, weights: dict[str, float], report: dict[str, Any], *, near_perfect_threshold: float) -> dict[str, Any]:
    global_methods = {row["name"]: row for row in report.get("global", {}).get("methods", [])}
    high10 = _high_conf(report, 0.1)
    qwdc_high = high10.get("qwdc", {})
    fused_high = high10.get("fused", {})
    selected_counts = report.get("global", {}).get("selection_counts", [])
    selected = selected_counts[0]["value"] if selected_counts else ""
    logo = report.get("leave_group_out", {}).get("summary", {})
    logo_qwdc = logo.get("qwdc", {})
    logo_fused = logo.get("fused", {})
    logo_conf = logo.get("confidence", {})
    near_count = sum(
        1
        for row in report.get("by_group", [])
        if float(row.get("qwdc", {}).get("error_auroc", 0.0)) >= near_perfect_threshold
        or float(row.get("fused", {}).get("error_auroc", 0.0)) >= near_perfect_threshold
    )
    sweep_top = report.get("config_sweep", [{}])[0]
    return {
        "preset": name,
        "selected_config": selected,
        "selected_beta": _top_value(report.get("global", {}).get("beta_counts", [])),
        "global_confidence_auroc": float(global_methods.get("confidence", {}).get("error_auroc", 0.0)),
        "global_qwdc_auroc": float(global_methods.get("qwdc", {}).get("error_auroc", 0.0)),
        "global_fused_auroc": float(global_methods.get("fused", {}).get("error_auroc", 0.0)),
        "global_confidence_ap": float(global_methods.get("confidence", {}).get("error_average_precision", 0.0)),
        "global_qwdc_ap": float(global_methods.get("qwdc", {}).get("error_average_precision", 0.0)),
        "global_fused_ap": float(global_methods.get("fused", {}).get("error_average_precision", 0.0)),
        "high10_qwdc_auroc": float(qwdc_high.get("error_auroc", 0.0)),
        "high10_qwdc_ap": float(qwdc_high.get("error_average_precision", 0.0)),
        "high10_qwdc_top1": _top1(qwdc_high),
        "high10_fused_auroc": float(fused_high.get("error_auroc", 0.0)),
        "high10_fused_ap": float(fused_high.get("error_average_precision", 0.0)),
        "high10_fused_top1": _top1(fused_high),
        "logo_confidence_auroc": float(logo_conf.get("error_auroc", 0.0)),
        "logo_qwdc_auroc": float(logo_qwdc.get("error_auroc", 0.0)),
        "logo_fused_auroc": float(logo_fused.get("error_auroc", 0.0)),
        "near_perfect_group_count": near_count,
        "sweep_top_score": float(sweep_top.get("artifact_aware_score", 0.0)),
        "sweep_top_polarity_gap": float(sweep_top.get("polarity_gap", 0.0)),
        "sweep_top_target_gap": float(sweep_top.get("target_gap", 0.0)),
        "sweep_top_extreme_group_count": int(sweep_top.get("extreme_group_count", 0)),
        "weights": json.dumps(weights, sort_keys=True),
    }


def _score_cached_sweep(base_sweep: list[dict[str, Any]], weights: dict[str, float]) -> list[dict[str, Any]]:
    full = _weights(weights)
    rows = []
    for row in base_sweep:
        scored = dict(row)
        scored["artifact_aware_score"] = (
            full["high_confidence_auroc"] * float(row.get("high_confidence_qwdc_auroc", 0.0))
            + full["high_confidence_ap"] * float(row.get("high_confidence_qwdc_ap", 0.0))
            + full["confidence_matched_delta"] * float(row.get("confidence_matched_delta", 0.0))
            + full["top1_precision"] * float(row.get("high_confidence_qwdc_top1_precision", 0.0))
            - full["polarity_gap"] * float(row.get("polarity_gap", 0.0))
            - full["target_gap"] * float(row.get("target_gap", 0.0))
            - full["extreme_group_count"] * float(row.get("extreme_group_count", 0.0))
        )
        rows.append(scored)
    return sorted(rows, key=lambda item: (item["artifact_aware_score"], item.get("high_confidence_qwdc_auroc", 0.0)), reverse=True)


def _fixed_config_analysis(
    rows: list[dict[str, Any]],
    *,
    config: str,
    betas: Sequence[float],
    folds: int,
    seed: int,
    review_budgets: Sequence[float],
    high_confidence_fractions: Sequence[float],
) -> dict[str, Any]:
    eval_result = _heldout_fixed_config(rows, config=config, betas=betas, folds=folds, seed=seed)
    logo = _leave_group_out_fixed_config(rows, config=config, betas=betas)
    return {
        "num_samples": len(rows),
        "error_rate": mean([float(row["error"]) for row in rows]),
        "fold_count": int(folds),
        "selection_metric": "cached_artifact_weight_sweep",
        "fixed_config": config,
        "global": _route_report(eval_result, review_budgets=review_budgets),
        "group_aware": {"folds": [], "selection_counts": [], "beta_counts": [], "methods": []},
        "high_confidence": _high_confidence_reports(eval_result, fractions=high_confidence_fractions, review_budgets=review_budgets),
        "by_group": _by_group_reports(eval_result, review_budgets=review_budgets),
        "leave_group_out": logo,
    }


def _heldout_fixed_config(
    rows: list[dict[str, Any]],
    *,
    config: str,
    betas: Sequence[float],
    folds: int,
    seed: int,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    fold_rows = []
    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test_indices if bucket == fold else train_indices).append(index)
        if not train_indices or not test_indices:
            continue
        train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
        train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
        train_labels = [float(rows[index]["error"]) for index in train_indices]
        beta = _select_beta(train_labels, train_conf, train_qwdc, betas)
        test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
        test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = config
            selected_beta[index] = beta
        fold_rows.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "selected_config": config, "selected_beta": beta})
    return {
        "rows": rows,
        "labels": labels,
        "confidence": confidence,
        "qwdc": qwdc,
        "fused": fused,
        "selected_config": selected_config,
        "selected_beta": selected_beta,
        "folds": fold_rows,
    }


def _leave_group_out_fixed_config(rows: list[dict[str, Any]], *, config: str, betas: Sequence[float]) -> dict[str, Any]:
    all_labels = []
    all_conf = []
    all_qwdc = []
    all_fused = []
    group_rows = []
    for group in sorted({str(row.get("group", "")) for row in rows}):
        train = [row for row in rows if str(row.get("group", "")) != group]
        test = [row for row in rows if str(row.get("group", "")) == group]
        if not train or not test:
            continue
        train_conf = [float(row["confidence_risk"]) for row in train]
        train_qwdc = [_risk_for_config(row, config) for row in train]
        train_labels = [float(row["error"]) for row in train]
        beta = _select_beta(train_labels, train_conf, train_qwdc, betas)
        labels = [float(row["error"]) for row in test]
        confidence = [float(row["confidence_risk"]) for row in test]
        qwdc = [_risk_for_config(row, config) for row in test]
        fused = _combine_standardized(train_conf, train_qwdc, confidence, qwdc, beta)
        conf_auc = roc_auc(labels, confidence)
        qwdc_auc = roc_auc(labels, qwdc)
        fused_auc = roc_auc(labels, fused)
        conf_ap = average_precision(labels, confidence)
        qwdc_ap = average_precision(labels, qwdc)
        fused_ap = average_precision(labels, fused)
        group_rows.append(
            {
                "group": group,
                "num_train": len(train),
                "num_samples": len(test),
                "error_rate": mean(labels),
                "selected_config": config,
                "selected_beta": beta,
                "confidence_auroc": conf_auc,
                "qwdc_auroc": qwdc_auc,
                "fused_auroc": fused_auc,
                "qwdc_minus_confidence_auroc": qwdc_auc - conf_auc,
                "fused_minus_confidence_auroc": fused_auc - conf_auc,
                "confidence_ap": conf_ap,
                "qwdc_ap": qwdc_ap,
                "fused_ap": fused_ap,
                "qwdc_minus_confidence_ap": qwdc_ap - conf_ap,
                "fused_minus_confidence_ap": fused_ap - conf_ap,
            }
        )
        all_labels.extend(labels)
        all_conf.extend(confidence)
        all_qwdc.extend(qwdc)
        all_fused.extend(fused)
    return {
        "rows": group_rows,
        "summary": {
            "num_groups": len(group_rows),
            "confidence": {"error_auroc": roc_auc(all_labels, all_conf), "error_average_precision": average_precision(all_labels, all_conf)},
            "qwdc": {"error_auroc": roc_auc(all_labels, all_qwdc), "error_average_precision": average_precision(all_labels, all_qwdc)},
            "fused": {"error_auroc": roc_auc(all_labels, all_fused), "error_average_precision": average_precision(all_labels, all_fused)},
            "qwdc_minus_confidence_auroc": roc_auc(all_labels, all_qwdc) - roc_auc(all_labels, all_conf),
            "fused_minus_confidence_auroc": roc_auc(all_labels, all_fused) - roc_auc(all_labels, all_conf),
        },
    }


def _select_beta(labels: list[float], confidence: list[float], qwdc: list[float], betas: Sequence[float]) -> float:
    best = None
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        candidate = {
            "beta": float(beta),
            "ap": average_precision(labels, fused),
            "auroc": roc_auc(labels, fused),
        }
        if best is None or (candidate["ap"], candidate["auroc"]) > (best["ap"], best["auroc"]):
            best = candidate
    return float(best["beta"]) if best else 0.0


def _weights(weights: dict[str, float]) -> dict[str, float]:
    full = {
        "high_confidence_auroc": 2.0,
        "high_confidence_ap": 1.0,
        "confidence_matched_delta": 1.5,
        "top1_precision": 0.5,
        "polarity_gap": 0.75,
        "target_gap": 1.0,
        "extreme_group_count": 0.2,
    }
    full.update({key: float(value) for key, value in weights.items()})
    return full


def _high_conf(report: dict[str, Any], fraction: float) -> dict[str, dict[str, Any]]:
    for row in report.get("high_confidence", []):
        if abs(float(row.get("fraction", 0.0)) - fraction) < 1e-9:
            return {method["name"]: method for method in row.get("methods", [])}
    return {}


def _top1(method: dict[str, Any]) -> float:
    top = method.get("top_risk", [{}])
    return float(top[0].get("precision", 0.0)) if top else 0.0


def _top_value(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    return str(rows[0].get("value", ""))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
