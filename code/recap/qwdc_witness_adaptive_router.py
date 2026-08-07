"""Adaptive group-conditioned routing for QWDC witness layers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _by_group_reports,
    _combine_standardized,
    _config_sort_key,
    _counts,
    _fold_bucket,
    _full_risk_metrics,
    _high_confidence_reports,
    _risk_for_config,
    _risk_metrics,
    _route_report,
    _selection_value,
    read_feature_rows,
    write_report,
)


def adaptive_router_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    min_group_train: int = 50,
    min_group_gain: float = 0.0,
    max_group_train_metric: float = 0.995,
    max_group_train_auroc: float = 0.995,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global": {}, "adaptive_group": {}, "in_sample_group_fit": {}}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    global_eval = _heldout_global(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
    )
    adaptive_eval = _heldout_group_router(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        min_group_train=min_group_train,
        min_group_gain=min_group_gain,
        max_group_train_metric=max_group_train_metric,
        max_group_train_auroc=max_group_train_auroc,
    )
    in_sample_eval = _oracle_group_router(
        usable,
        config_names=config_names,
        betas=betas,
        selection_metric=selection_metric,
        min_group_train=min_group_train,
    )
    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "num_configs": len(config_names),
        "configs": config_names,
        "min_group_train": int(min_group_train),
        "min_group_gain": float(min_group_gain),
        "max_group_train_metric": float(max_group_train_metric),
        "max_group_train_auroc": float(max_group_train_auroc),
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "adaptive_group": _route_report(adaptive_eval, review_budgets=review_budgets),
        "in_sample_group_fit": _route_report(in_sample_eval, review_budgets=review_budgets),
        "high_confidence": {
            "global": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "adaptive_group": _high_confidence_reports(adaptive_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "in_sample_group_fit": _high_confidence_reports(in_sample_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        },
        "by_group": {
            "global": _by_group_reports(global_eval, review_budgets=review_budgets),
            "adaptive_group": _by_group_reports(adaptive_eval, review_budgets=review_budgets),
            "in_sample_group_fit": _by_group_reports(in_sample_eval, review_budgets=review_budgets),
        },
        "router_audit": _router_audit(adaptive_eval),
    }


def run_adaptive_router(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = adaptive_router_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_adaptive_router_tables(report_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    method_rows = _method_rows(report)
    high_rows = _high_confidence_rows(report)
    audit_rows = report.get("router_audit", [])
    _write_csv(output / "adaptive_method_summary.csv", method_rows)
    _write_csv(output / "adaptive_high_confidence_summary.csv", high_rows)
    _write_csv(output / "adaptive_router_audit.csv", audit_rows)
    (output / "QWDC_ADAPTIVE_ROUTER.md").write_text(_markdown_summary(report, method_rows, high_rows), encoding="utf-8")
    return {
        "report": str(report_path),
        "output_dir": str(output),
        "method_summary_csv": str(output / "adaptive_method_summary.csv"),
        "high_confidence_csv": str(output / "adaptive_high_confidence_summary.csv"),
        "router_audit_csv": str(output / "adaptive_router_audit.csv"),
        "summary_md": str(output / "QWDC_ADAPTIVE_ROUTER.md"),
    }


def _heldout_global(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        if not train_indices or not test_indices:
            continue
        selected = _select_config(rows, train_indices, config_names=config_names, selection_metric=selection_metric)
        beta = _select_beta_for_routed_scores(rows, train_indices, selected["selected_config"], betas=betas)
        _apply_fixed_config(rows, train_indices, test_indices, config=selected["selected_config"], beta=beta, qwdc_out=qwdc, fused_out=fused, config_out=selected_config, beta_out=selected_beta)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected, "selected_beta": beta})
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, folds_out)


def _heldout_group_router(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_group_train: int,
    min_group_gain: float,
    max_group_train_metric: float,
    max_group_train_auroc: float,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        if not train_indices or not test_indices:
            continue
        global_selected = _select_config(rows, train_indices, config_names=config_names, selection_metric=selection_metric)
        groups = sorted({str(rows[index].get("group", "")) for index in train_indices + test_indices})
        group_plan = {}
        fold_groups = []
        for group in groups:
            train_group = [index for index in train_indices if str(rows[index].get("group", "")) == group]
            if len(train_group) < int(min_group_train):
                selected = {**global_selected, "route_source": "global_fallback_small_group", "num_group_train": len(train_group), "group_gain": 0.0}
            else:
                group_selected = _select_config(rows, train_group, config_names=config_names, selection_metric=selection_metric)
                global_on_group = _config_metric(rows, train_group, global_selected["selected_config"], selection_metric)
                gain = float(group_selected["selected_train_metric"]) - float(global_on_group)
                if (
                    gain >= float(min_group_gain)
                    and float(group_selected["selected_train_metric"]) < float(max_group_train_metric)
                    and float(group_selected["selected_train_qwdc_auroc"]) < float(max_group_train_auroc)
                ):
                    selected = {**group_selected, "route_source": "group", "num_group_train": len(train_group), "group_gain": gain}
                elif gain >= float(min_group_gain):
                    selected = {**global_selected, "route_source": "global_fallback_artifact_guard", "num_group_train": len(train_group), "group_gain": gain}
                else:
                    selected = {**global_selected, "route_source": "global_fallback_low_gain", "num_group_train": len(train_group), "group_gain": gain}
            group_plan[group] = selected
            fold_groups.append({"group": group, **selected})
        train_qwdc = [_risk_for_config(rows[index], str(group_plan[str(rows[index].get("group", ""))]["selected_config"])) for index in train_indices]
        train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
        train_labels = [float(rows[index]["error"]) for index in train_indices]
        beta = _select_beta(train_labels, train_conf, train_qwdc, betas=betas)
        test_qwdc = [_risk_for_config(rows[index], str(group_plan[str(rows[index].get("group", ""))]["selected_config"])) for index in test_indices]
        test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            config = str(group_plan[str(rows[index].get("group", ""))]["selected_config"])
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = config
            selected_beta[index] = beta
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "selected_beta": beta, "groups": fold_groups})
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, folds_out)


def _oracle_group_router(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    selection_metric: str,
    min_group_train: int,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    all_indices = list(range(len(rows)))
    global_selected = _select_config(rows, all_indices, config_names=config_names, selection_metric=selection_metric)
    groups = sorted({str(row.get("group", "")) for row in rows})
    group_plan = {}
    fold_groups = []
    for group in groups:
        indices = [index for index, row in enumerate(rows) if str(row.get("group", "")) == group]
        selected = _select_config(rows, indices, config_names=config_names, selection_metric=selection_metric) if len(indices) >= int(min_group_train) else global_selected
        group_plan[group] = selected
        fold_groups.append({"group": group, "num_group_train": len(indices), "route_source": "in_sample_group_fit" if len(indices) >= int(min_group_train) else "in_sample_global_fallback", **selected})
    for index, row in enumerate(rows):
        config = str(group_plan[str(row.get("group", ""))]["selected_config"])
        qwdc[index] = _risk_for_config(row, config)
        selected_config[index] = config
    beta = _select_beta(labels, confidence, qwdc, betas=betas)
    fused = _combine_standardized(confidence, qwdc, confidence, qwdc, beta)
    selected_beta = [beta] * len(rows)
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, [{"fold": "oracle", "num_train": len(rows), "num_test": len(rows), "selected_beta": beta, "groups": fold_groups}])


def _select_config(rows: list[dict[str, Any]], indices: list[int], *, config_names: list[str], selection_metric: str) -> dict[str, Any]:
    best = None
    for config in config_names:
        labels = [float(rows[index]["error"]) for index in indices]
        scores = [_risk_for_config(rows[index], config) for index in indices]
        metrics = _risk_metrics(labels, scores)
        value = _selection_value(metrics, labels, scores, selection_metric)
        candidate = {
            "selected_config": config,
            "selected_train_metric": float(value),
            "selected_train_qwdc_auroc": metrics["error_auroc"],
            "selected_train_qwdc_ap": metrics["error_average_precision"],
        }
        if best is None or (candidate["selected_train_metric"], candidate["selected_train_qwdc_ap"]) > (best["selected_train_metric"], best["selected_train_qwdc_ap"]):
            best = candidate
    if best is None:
        raise ValueError("No adaptive router config selected")
    return best


def _config_metric(rows: list[dict[str, Any]], indices: list[int], config: str, selection_metric: str) -> float:
    labels = [float(rows[index]["error"]) for index in indices]
    scores = [_risk_for_config(rows[index], config) for index in indices]
    return _selection_value(_risk_metrics(labels, scores), labels, scores, selection_metric)


def _select_beta_for_routed_scores(rows: list[dict[str, Any]], train_indices: list[int], config: str, *, betas: Sequence[float]) -> float:
    labels = [float(rows[index]["error"]) for index in train_indices]
    confidence = [float(rows[index]["confidence_risk"]) for index in train_indices]
    qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
    return _select_beta(labels, confidence, qwdc, betas=betas)


def _select_beta(labels: list[float], confidence: list[float], qwdc: list[float], *, betas: Sequence[float]) -> float:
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


def _apply_fixed_config(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    test_indices: list[int],
    *,
    config: str,
    beta: float,
    qwdc_out: list[float],
    fused_out: list[float],
    config_out: list[str],
    beta_out: list[float],
) -> None:
    train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
    train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
    test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
    test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
    test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
    for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
        qwdc_out[index] = float(q_score)
        fused_out[index] = float(f_score)
        config_out[index] = str(config)
        beta_out[index] = float(beta)


def _eval_result(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    selected_config: list[str],
    selected_beta: list[float],
    folds_out: list[dict[str, Any]],
) -> dict[str, Any]:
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


def _split_fold(rows: list[dict[str, Any]], *, fold: int, seed: int, folds: int) -> tuple[list[int], list[int]]:
    train_indices = []
    test_indices = []
    for index, row in enumerate(rows):
        bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
        (test_indices if bucket == fold else train_indices).append(index)
    return train_indices, test_indices


def _router_audit(eval_result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fold in eval_result.get("folds", []):
        for group in fold.get("groups", []):
            rows.append(
                {
                    "fold": fold.get("fold", ""),
                    "group": group.get("group", ""),
                    "selected_config": group.get("selected_config", ""),
                    "route_source": group.get("route_source", ""),
                    "num_group_train": int(group.get("num_group_train", 0)),
                    "group_gain": float(group.get("group_gain", 0.0)),
                    "selected_train_metric": float(group.get("selected_train_metric", 0.0)),
                    "selected_train_qwdc_auroc": float(group.get("selected_train_qwdc_auroc", 0.0)),
                    "selected_train_qwdc_ap": float(group.get("selected_train_qwdc_ap", 0.0)),
                }
            )
    return rows


def _method_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for route in ("global", "adaptive_group", "in_sample_group_fit"):
        for method in report.get(route, {}).get("methods", []):
            top = {row["budget"]: row for row in method.get("top_risk", [])}
            rows.append(
                {
                    "route": route,
                    "method": method.get("name", ""),
                    "error_auroc": float(method.get("error_auroc", 0.0)),
                    "error_average_precision": float(method.get("error_average_precision", 0.0)),
                    "precision_at_1pct": float(top.get(0.01, {}).get("precision", 0.0)),
                    "precision_at_5pct": float(top.get(0.05, {}).get("precision", 0.0)),
                    "precision_at_10pct": float(top.get(0.1, {}).get("precision", 0.0)),
                }
            )
    return rows


def _high_confidence_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for route, buckets in report.get("high_confidence", {}).items():
        for bucket in buckets:
            for method in bucket.get("methods", []):
                top = {row["budget"]: row for row in method.get("top_risk", [])}
                rows.append(
                    {
                        "route": route,
                        "fraction": float(bucket.get("fraction", 0.0)),
                        "num_samples": int(bucket.get("num_samples", 0)),
                        "error_rate": float(bucket.get("error_rate", 0.0)),
                        "method": method.get("name", ""),
                        "error_auroc": float(method.get("error_auroc", 0.0)),
                        "error_average_precision": float(method.get("error_average_precision", 0.0)),
                        "precision_at_1pct": float(top.get(0.01, {}).get("precision", 0.0)),
                        "precision_at_5pct": float(top.get(0.05, {}).get("precision", 0.0)),
                        "precision_at_10pct": float(top.get(0.1, {}).get("precision", 0.0)),
                    }
                )
    return rows


def _markdown_summary(report: dict[str, Any], method_rows: list[dict[str, Any]], high_rows: list[dict[str, Any]]) -> str:
    high10 = [row for row in high_rows if abs(float(row["fraction"]) - 0.1) < 1e-9]
    return "\n".join(
        [
            "# QWDC Adaptive Witness Router",
            "",
            f"- Samples: {int(report.get('num_samples', 0))}",
            f"- Error rate: {float(report.get('error_rate', 0.0)):.4f}",
            f"- Selection metric: {report.get('selection_metric', '')}",
            f"- Min group train: {int(report.get('min_group_train', 0))}",
            f"- Min group gain: {float(report.get('min_group_gain', 0.0)):.4f}",
            f"- Max group train metric: {float(report.get('max_group_train_metric', 0.0)):.4f}",
            f"- Max group train AUROC: {float(report.get('max_group_train_auroc', 0.0)):.4f}",
            "",
            "## Global Metrics",
            "",
            _markdown_table(method_rows, ["route", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## High-Confidence 10%",
            "",
            _markdown_table(high10, ["route", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## Router Counts",
            "",
            _markdown_table(_router_count_rows(report), ["route", "value", "count"]),
            "",
            "## Reading",
            "",
            "- `global` is the held-out single layer/sign baseline.",
            "- `adaptive_group` is the held-out category/group router with fallback regularization.",
            "- `in_sample_group_fit` uses labels from each evaluation group and is a diagnostic fit, not a valid test result or guaranteed global upper bound.",
            "",
        ]
    )


def _router_count_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for route in ("global", "adaptive_group", "in_sample_group_fit"):
        for item in report.get(route, {}).get("selection_counts", []):
            rows.append({"route": route, **item})
    return rows


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return ""
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_format_cell(row.get(column, "")) for column in columns) + " |")
    return "\n".join(out)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
