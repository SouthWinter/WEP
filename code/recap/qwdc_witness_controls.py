"""Artifact-control analyses for witness-route QWDC signals."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _combine_standardized,
    _config_sort_key,
    _risk_for_config,
    _select_config_and_beta,
    read_feature_rows,
)


def build_witness_controls(
    *,
    features_path: str | Path,
    route_report_path: str | Path | None,
    output_dir: str | Path,
    bins: int = 10,
    min_slice_size: int = 20,
    betas: Sequence[float] | None = None,
    selection_metric: str = "error_average_precision",
) -> dict[str, Any]:
    rows = [row for row in read_feature_rows(features_path) if row.get("layer_risks")]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    route = _read_json(route_report_path) if route_report_path else {}
    global_config = _top_value(route.get("global", {}).get("selection_counts", [])) or _first_config(rows)
    qwdc = [_risk_for_config(row, global_config) for row in rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    labels = [float(row.get("error", 0.0)) for row in rows]

    direction_rows = _direction_stratified_rows(
        rows,
        confidence=confidence,
        qwdc=qwdc,
        min_slice_size=min_slice_size,
    )
    confidence_rows, confidence_summary = _confidence_matched_rows(
        rows,
        confidence=confidence,
        qwdc=qwdc,
        bins=bins,
        min_slice_size=min_slice_size,
    )
    logo_rows, logo_summary = _leave_one_group_out_rows(
        rows,
        betas=list(default_betas() if betas is None else betas),
        selection_metric=selection_metric,
    )

    _write_csv(output / "direction_stratified_control.csv", direction_rows)
    _write_csv(output / "confidence_matched_control.csv", confidence_rows)
    _write_csv(output / "group_leave_one_out_control.csv", logo_rows)

    summary = {
        "features": str(features_path),
        "route_report": str(route_report_path) if route_report_path else "",
        "num_samples": len(rows),
        "global_config": global_config,
        "global": _metric_row(labels, confidence, qwdc),
        "confidence_matched": confidence_summary,
        "group_leave_one_out": logo_summary,
        "artifacts": {
            "direction_stratified_csv": str(output / "direction_stratified_control.csv"),
            "confidence_matched_csv": str(output / "confidence_matched_control.csv"),
            "group_leave_one_out_csv": str(output / "group_leave_one_out_control.csv"),
        },
    }
    _write_json(output / "witness_control_summary.json", summary)
    return summary


def _direction_stratified_rows(
    rows: list[dict[str, Any]],
    *,
    confidence: list[float],
    qwdc: list[float],
    min_slice_size: int,
) -> list[dict[str, Any]]:
    scored = list(zip(rows, confidence, qwdc))
    scopes: list[tuple[str, str, list[tuple[dict[str, Any], float, float]]]] = [("overall", "ALL", scored)]
    groups = sorted({str(row.get("group", "")) for row in rows})
    for group in groups:
        bucket = [item for item in scored if str(item[0].get("group", "")) == group]
        if len(bucket) >= min_slice_size:
            scopes.append(("group", group, bucket))

    out = []
    controls = [
        ("pred_answer", "yes"),
        ("pred_answer", "no"),
        ("target_answer", "yes"),
        ("target_answer", "no"),
    ]
    for scope_type, group, bucket in scopes:
        for control_name, control_value in controls:
            subset = [item for item in bucket if _answer(item[0], control_name) == control_value]
            if len(subset) < min_slice_size:
                continue
            labels = [float(item[0].get("error", 0.0)) for item in subset]
            conf = [item[1] for item in subset]
            q_scores = [item[2] for item in subset]
            out.append(
                {
                    "scope": scope_type,
                    "group": group,
                    "control": control_name,
                    "value": control_value,
                    "num_samples": len(subset),
                    "error_rate": mean(labels),
                    "target_yes_rate": mean([1.0 if _target(item[0]) == "yes" else 0.0 for item in subset]),
                    "pred_yes_rate": mean([1.0 if _pred(item[0]) == "yes" else 0.0 for item in subset]),
                    **_metric_row(labels, conf, q_scores),
                }
            )
    return out


def _confidence_matched_rows(
    rows: list[dict[str, Any]],
    *,
    confidence: list[float],
    qwdc: list[float],
    bins: int,
    min_slice_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not rows:
        return [], {}
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get("confidence_margin", 0.0)))
    bin_count = max(1, int(bins))
    out = []
    weighted_delta = 0.0
    weighted_qwdc_auc = 0.0
    weighted_conf_auc = 0.0
    weighted_ap_delta = 0.0
    covered = 0
    residual_labels = []
    residual_conf = []
    residual_qwdc = []
    for bin_index in range(bin_count):
        start = int(math.floor(len(order) * bin_index / bin_count))
        end = int(math.floor(len(order) * (bin_index + 1) / bin_count))
        indices = order[start:end]
        if len(indices) < min_slice_size:
            continue
        labels = [float(rows[index].get("error", 0.0)) for index in indices]
        conf = [confidence[index] for index in indices]
        q_scores = [qwdc[index] for index in indices]
        margins = [float(rows[index].get("confidence_margin", 0.0)) for index in indices]
        metrics = _metric_row(labels, conf, q_scores)
        out.append(
            {
                "bin": bin_index,
                "num_samples": len(indices),
                "confidence_margin_min": min(margins),
                "confidence_margin_max": max(margins),
                "confidence_margin_mean": mean(margins),
                "error_rate": mean(labels),
                **metrics,
            }
        )
        weighted_delta += metrics["qwdc_minus_confidence_auroc"] * len(indices)
        weighted_qwdc_auc += metrics["qwdc_auroc"] * len(indices)
        weighted_conf_auc += metrics["confidence_auroc"] * len(indices)
        weighted_ap_delta += metrics["qwdc_minus_confidence_ap"] * len(indices)
        covered += len(indices)
        conf_center = mean(conf)
        qwdc_center = mean(q_scores)
        residual_labels.extend(labels)
        residual_conf.extend([value - conf_center for value in conf])
        residual_qwdc.extend([value - qwdc_center for value in q_scores])

    summary = {
        "bins": bin_count,
        "covered_samples": covered,
        "weighted_confidence_auroc": weighted_conf_auc / covered if covered else 0.0,
        "weighted_qwdc_auroc": weighted_qwdc_auc / covered if covered else 0.0,
        "weighted_qwdc_minus_confidence_auroc": weighted_delta / covered if covered else 0.0,
        "weighted_qwdc_minus_confidence_ap": weighted_ap_delta / covered if covered else 0.0,
        "residual": _metric_row(residual_labels, residual_conf, residual_qwdc),
    }
    return out, summary


def _leave_one_group_out_rows(
    rows: list[dict[str, Any]],
    *,
    betas: list[float],
    selection_metric: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})}, key=_config_sort_key)
    groups = sorted({str(row.get("group", "")) for row in rows})
    all_labels = []
    all_conf = []
    all_qwdc = []
    all_fused = []
    out = []
    for group in groups:
        train_indices = [index for index, row in enumerate(rows) if str(row.get("group", "")) != group]
        test_indices = [index for index, row in enumerate(rows) if str(row.get("group", "")) == group]
        if not train_indices or not test_indices:
            continue
        selected = _select_config_and_beta(
            rows,
            train_indices,
            config_names=config_names,
            betas=betas,
            selection_metric=selection_metric,
        )
        config = str(selected["selected_config"])
        beta = float(selected["selected_beta"])
        train_conf = [float(rows[index].get("confidence_risk", 0.0)) for index in train_indices]
        train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
        labels = [float(rows[index].get("error", 0.0)) for index in test_indices]
        conf = [float(rows[index].get("confidence_risk", 0.0)) for index in test_indices]
        q_scores = [_risk_for_config(rows[index], config) for index in test_indices]
        fused = _combine_standardized(train_conf, train_qwdc, conf, q_scores, beta)
        metrics = _metric_row(labels, conf, q_scores)
        fused_metrics = _risk_metrics(labels, fused)
        out.append(
            {
                "group": group,
                "num_train": len(train_indices),
                "num_samples": len(test_indices),
                "error_rate": mean(labels),
                "selected_config": config,
                "selected_beta": beta,
                "confidence_auroc": metrics["confidence_auroc"],
                "qwdc_auroc": metrics["qwdc_auroc"],
                "fused_auroc": fused_metrics["error_auroc"],
                "qwdc_minus_confidence_auroc": metrics["qwdc_minus_confidence_auroc"],
                "fused_minus_confidence_auroc": fused_metrics["error_auroc"] - metrics["confidence_auroc"],
                "confidence_ap": metrics["confidence_ap"],
                "qwdc_ap": metrics["qwdc_ap"],
                "fused_ap": fused_metrics["error_average_precision"],
                "qwdc_minus_confidence_ap": metrics["qwdc_minus_confidence_ap"],
                "fused_minus_confidence_ap": fused_metrics["error_average_precision"] - metrics["confidence_ap"],
            }
        )
        all_labels.extend(labels)
        all_conf.extend(conf)
        all_qwdc.extend(q_scores)
        all_fused.extend(fused)

    summary = {
        "num_groups": len(out),
        "selection_metric": selection_metric,
        "confidence": _risk_metrics(all_labels, all_conf),
        "qwdc": _risk_metrics(all_labels, all_qwdc),
        "fused": _risk_metrics(all_labels, all_fused),
        "qwdc_minus_confidence_auroc": roc_auc(all_labels, all_qwdc) - roc_auc(all_labels, all_conf),
        "fused_minus_confidence_auroc": roc_auc(all_labels, all_fused) - roc_auc(all_labels, all_conf),
    }
    return out, summary


def _metric_row(labels: list[float], confidence: list[float], qwdc: list[float]) -> dict[str, float]:
    confidence_metrics = _risk_metrics(labels, confidence)
    qwdc_metrics = _risk_metrics(labels, qwdc)
    return {
        "confidence_auroc": confidence_metrics["error_auroc"],
        "qwdc_auroc": qwdc_metrics["error_auroc"],
        "qwdc_minus_confidence_auroc": qwdc_metrics["error_auroc"] - confidence_metrics["error_auroc"],
        "confidence_ap": confidence_metrics["error_average_precision"],
        "qwdc_ap": qwdc_metrics["error_average_precision"],
        "qwdc_minus_confidence_ap": qwdc_metrics["error_average_precision"] - confidence_metrics["error_average_precision"],
        "mean_confidence_correct": mean([score for label, score in zip(labels, confidence) if label <= 0.5]),
        "mean_confidence_error": mean([score for label, score in zip(labels, confidence) if label > 0.5]),
        "mean_qwdc_correct": mean([score for label, score in zip(labels, qwdc) if label <= 0.5]),
        "mean_qwdc_error": mean([score for label, score in zip(labels, qwdc) if label > 0.5]),
    }


def _risk_metrics(labels: list[float], scores: list[float]) -> dict[str, float]:
    return {"error_auroc": roc_auc(labels, scores), "error_average_precision": average_precision(labels, scores)}


def _answer(row: dict[str, Any], name: str) -> str:
    if name == "pred_answer":
        return _pred(row)
    if name == "target_answer":
        return _target(row)
    return ""


def _pred(row: dict[str, Any]) -> str:
    return str(row.get("pred_answer", "")).strip().lower()


def _target(row: dict[str, Any]) -> str:
    return str(row.get("target_answer", "")).strip().lower()


def _top_value(counts: list[dict[str, Any]]) -> str:
    if not counts:
        return ""
    return str(max(counts, key=lambda row: (int(row.get("count", 0)), str(row.get("value", "")))).get("value", ""))


def _first_config(rows: list[dict[str, Any]]) -> str:
    configs = sorted({name for row in rows for name in row.get("layer_risks", {})}, key=_config_sort_key)
    return configs[0] if configs else "original"


def _read_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
