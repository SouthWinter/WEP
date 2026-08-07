"""Held-out global evidence portfolio selected by fused risk."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _apply_selection,
    _combine_standardized,
    _config_sort_key,
    _fold_bucket,
    _full_risk_metrics,
    _risk_for_config,
    _selection_value,
    _select_config_and_beta,
    read_feature_rows,
    write_report,
)


def global_fused_portfolio_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    include_scores: bool = False,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": [], "folds": []}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    labels = [float(row["error"]) for row in usable]
    confidence = [float(row["confidence_risk"]) for row in usable]
    qwdc = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    selected_config = [""] * len(usable)
    selected_beta = [0.0] * len(usable)
    folds_out = []

    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(usable, fold=fold, seed=seed, folds=folds)
        selected = _select_config_beta(
            usable,
            train_indices,
            config_names=config_names,
            betas=betas,
            selection_metric=selection_metric,
        )
        config = str(selected["selected_config"])
        beta = float(selected["selected_beta"])
        train_conf = [confidence[index] for index in train_indices]
        train_qwdc = [_risk_for_config(usable[index], config) for index in train_indices]
        test_conf = [confidence[index] for index in test_indices]
        test_qwdc = [_risk_for_config(usable[index], config) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = config
            selected_beta[index] = beta
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    qwdc_report = {"name": "qwdc", **_full_risk_metrics(labels, qwdc, review_budgets=review_budgets)}
    fused_report = {"name": "fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)}
    report = {
        "num_samples": len(usable),
        "portfolio": "fused_selected",
        "error_rate": sum(labels) / len(labels),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "num_configs": len(config_names),
        "configs": config_names,
        "folds": folds_out,
        "selection_counts": _counts(selected_config),
        "beta_counts": _counts([str(beta) for beta in selected_beta]),
        "methods": [confidence_report, qwdc_report, fused_report],
        "fusion_minus_confidence": _delta(confidence_report, fused_report),
    }
    if include_scores:
        report["score_rows"] = _score_rows(usable, labels, confidence, qwdc, fused)
    return report


def global_qwdc_portfolio_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    include_scores: bool = False,
) -> dict[str, Any]:
    """Held-out global portfolio that selects the evidence config by standalone QWDC risk.

    This is the conservative fallback for datasets where direct fused config selection
    is unstable across folds: first choose the witness layer/sign that independently
    predicts errors, then tune only the confidence-fusion beta on the same train fold.
    """

    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": [], "folds": []}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    labels = [float(row["error"]) for row in usable]
    confidence = [float(row["confidence_risk"]) for row in usable]
    qwdc = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    selected_config = [""] * len(usable)
    selected_beta = [0.0] * len(usable)
    folds_out = []

    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(usable, fold=fold, seed=seed, folds=folds)
        selected = _select_config_and_beta(
            usable,
            train_indices,
            config_names=config_names,
            betas=betas,
            selection_metric=selection_metric,
        )
        _apply_selection(usable, train_indices, test_indices, selected, qwdc, fused, selected_config, selected_beta)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    qwdc_report = {"name": "qwdc", **_full_risk_metrics(labels, qwdc, review_budgets=review_budgets)}
    fused_report = {"name": "fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)}
    report = {
        "num_samples": len(usable),
        "portfolio": "qwdc_selected",
        "error_rate": sum(labels) / len(labels),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "num_configs": len(config_names),
        "configs": config_names,
        "folds": folds_out,
        "selection_counts": _counts(selected_config),
        "beta_counts": _counts([str(beta) for beta in selected_beta]),
        "methods": [confidence_report, qwdc_report, fused_report],
        "fusion_minus_confidence": _delta(confidence_report, fused_report),
    }
    if include_scores:
        report["score_rows"] = _score_rows(usable, labels, confidence, qwdc, fused)
    return report


def stability_gated_portfolio_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    stability_min_top_share: float = 0.8,
    include_scores: bool = False,
) -> dict[str, Any]:
    """Use fused config selection only when its held-out fold choices are stable."""

    fused_report = global_fused_portfolio_analysis(
        rows,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        include_scores=include_scores,
    )
    top_share = _selection_top_share(fused_report)
    if top_share >= float(stability_min_top_share):
        report = dict(fused_report)
        selected = "fused_selected"
        qwdc_summary = None
    else:
        qwdc_report = global_qwdc_portfolio_analysis(
            rows,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            review_budgets=review_budgets,
            include_scores=include_scores,
        )
        report = dict(qwdc_report)
        selected = "qwdc_selected_fallback"
        qwdc_summary = _portfolio_summary(qwdc_report)

    report["portfolio"] = "stability_gated"
    report["stability_gate"] = {
        "selected_portfolio": selected,
        "stability_min_top_share": float(stability_min_top_share),
        "fused_selection_top_share": top_share,
        "fused_selection_counts": fused_report.get("selection_counts", []),
        "fused_summary": _portfolio_summary(fused_report),
        "qwdc_fallback_summary": qwdc_summary,
    }
    return report


def run_global_fused_portfolio(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = global_fused_portfolio_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def run_stability_gated_portfolio(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = stability_gated_portfolio_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def portfolio_ablation_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    stability_min_top_share: float = 0.8,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": []}

    labels = [float(row["error"]) for row in usable]
    confidence = [float(row["confidence_risk"]) for row in usable]
    original = [_risk_for_config(row, "original") for row in usable]
    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    original_report = {"name": "original_qwdc_scalar", **_full_risk_metrics(labels, original, review_budgets=review_budgets)}

    qwdc_selected = global_qwdc_portfolio_analysis(
        usable,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
    )
    fused_selected = global_fused_portfolio_analysis(
        usable,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
    )
    stability_gated = stability_gated_portfolio_analysis(
        usable,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        stability_min_top_share=stability_min_top_share,
    )

    qwdc_methods = {row["name"]: row for row in qwdc_selected.get("methods", [])}
    fused_methods = {row["name"]: row for row in fused_selected.get("methods", [])}
    gated_methods = {row["name"]: row for row in stability_gated.get("methods", [])}
    methods = [
        confidence_report,
        original_report,
        {**qwdc_methods["qwdc"], "name": "qwdc_selected_evidence"},
        {**qwdc_methods["fused"], "name": "qwdc_selected_fused"},
        {**fused_methods["qwdc"], "name": "fused_selected_evidence"},
        {**fused_methods["fused"], "name": "fused_selected_fused"},
        {**gated_methods["qwdc"], "name": "stability_gated_evidence"},
        {**gated_methods["fused"], "name": "stability_gated_fused"},
    ]
    for method in methods:
        method["delta_vs_confidence"] = _delta(confidence_report, method)

    return {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "stability_min_top_share": float(stability_min_top_share),
        "methods": methods,
        "qwdc_selected_summary": _portfolio_summary(qwdc_selected),
        "fused_selected_summary": _portfolio_summary(fused_selected),
        "stability_gated_summary": _portfolio_summary(stability_gated),
        "stability_gate": stability_gated.get("stability_gate", {}),
    }


def run_portfolio_ablation(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = portfolio_ablation_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def stability_gated_portfolio_bootstrap_ci(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    stability_min_top_share: float = 0.8,
    num_bootstrap: int = 500,
    metrics: Sequence[str] = ("ap", "auroc"),
) -> dict[str, Any]:
    report = stability_gated_portfolio_analysis(
        rows,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        stability_min_top_share=stability_min_top_share,
        include_scores=True,
    )
    score_rows = report.pop("score_rows", [])
    labels = [float(row["error"]) for row in score_rows]
    confidence = [float(row["confidence"]) for row in score_rows]
    fused = [float(row["fused"]) for row in score_rows]
    rng = random.Random(seed)
    samples = [[rng.randrange(len(labels)) for _ in labels] for _ in range(int(num_bootstrap))] if labels else []
    metric_rows = []
    for metric in metrics:
        base = _metric(metric, labels, confidence)
        method = _metric(metric, labels, fused)
        dist = [
            _metric_on_indices(metric, labels, fused, sample) - _metric_on_indices(metric, labels, confidence, sample)
            for sample in samples
        ]
        metric_rows.append(
            {
                "metric": metric,
                "confidence": base,
                "method": method,
                "delta": method - base,
                "delta_ci95": _percentile_ci(dist),
            }
        )
    return {
        "num_samples": report.get("num_samples", 0),
        "error_rate": report.get("error_rate", 0.0),
        "portfolio": report.get("portfolio", ""),
        "stability_gate": report.get("stability_gate", {}),
        "selection_counts": report.get("selection_counts", []),
        "beta_counts": report.get("beta_counts", []),
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
        "metrics": metric_rows,
    }


def run_stability_gated_portfolio_bootstrap(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = stability_gated_portfolio_bootstrap_ci(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_global_fused_portfolio_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence", {})
        fused = methods.get("fused", {})
        gate = report.get("stability_gate", {})
        rows.append(
            {
                "name": name,
                "portfolio": gate.get("selected_portfolio", report.get("portfolio", "")),
                "fused_top_share": gate.get("fused_selection_top_share", _selection_top_share(report)),
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "fused_ap": fused.get("error_average_precision", 0.0),
                "ap_delta": float(fused.get("error_average_precision", 0.0))
                - float(confidence.get("error_average_precision", 0.0)),
                "confidence_auroc": confidence.get("error_auroc", 0.0),
                "fused_auroc": fused.get("error_auroc", 0.0),
                "auroc_delta": float(fused.get("error_auroc", 0.0)) - float(confidence.get("error_auroc", 0.0)),
                "selection_counts": report.get("selection_counts", []),
                "beta_counts": report.get("beta_counts", []),
                "report": str(path),
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_summary_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def write_portfolio_ablation_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        methods = {row["name"]: row for row in report.get("methods", [])}
        row = {
            "name": name,
            "num_samples": report.get("num_samples", 0),
            "error_rate": report.get("error_rate", 0.0),
            "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", ""),
            "fused_top_share": report.get("stability_gate", {}).get("fused_selection_top_share", 0.0),
            "report": str(path),
        }
        for method_name in [
            "confidence",
            "original_qwdc_scalar",
            "qwdc_selected_evidence",
            "qwdc_selected_fused",
            "fused_selected_evidence",
            "fused_selected_fused",
            "stability_gated_fused",
        ]:
            method = methods.get(method_name, {})
            row[f"{method_name}_ap"] = method.get("error_average_precision", 0.0)
            row[f"{method_name}_auroc"] = method.get("error_auroc", 0.0)
            delta = method.get("delta_vs_confidence", {})
            row[f"{method_name}_ap_delta"] = delta.get("error_average_precision", 0.0)
            row[f"{method_name}_auroc_delta"] = delta.get("error_auroc", 0.0)
        rows.append(row)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_ablation_summary_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def _select_config_beta(
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    config_names: list[str],
    betas: Sequence[float],
    selection_metric: str,
) -> dict[str, Any]:
    labels = [float(rows[index]["error"]) for index in indices]
    confidence = [float(rows[index]["confidence_risk"]) for index in indices]
    best = None
    for config in config_names:
        qwdc = [_risk_for_config(rows[index], config) for index in indices]
        qwdc_ap = average_precision(labels, qwdc)
        qwdc_auroc = roc_auc(labels, qwdc)
        for beta in betas:
            fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
            metrics = {"error_average_precision": average_precision(labels, fused), "error_auroc": roc_auc(labels, fused)}
            value = _selection_value(metrics, labels, fused, selection_metric)
            candidate = {
                "selected_config": config,
                "selected_beta": float(beta),
                "selected_train_metric": float(value),
                "selected_train_fused_ap": metrics["error_average_precision"],
                "selected_train_fused_auroc": metrics["error_auroc"],
                "selected_train_qwdc_ap": qwdc_ap,
                "selected_train_qwdc_auroc": qwdc_auroc,
            }
            if best is None or (
                candidate["selected_train_metric"],
                candidate["selected_train_fused_ap"],
                candidate["selected_train_fused_auroc"],
                candidate["selected_config"],
                candidate["selected_beta"],
            ) > (
                best["selected_train_metric"],
                best["selected_train_fused_ap"],
                best["selected_train_fused_auroc"],
                best["selected_config"],
                best["selected_beta"],
            ):
                best = candidate
    if best is None:
        raise ValueError("No global fused config selected")
    return best


def _split_fold(
    rows: list[dict[str, Any]],
    *,
    fold: int,
    seed: int,
    folds: int,
    key_field: str = "sample_id",
) -> tuple[list[int], list[int]]:
    train = []
    test = []
    for index, row in enumerate(rows):
        key = row.get(key_field)
        if key is None or str(key) == "":
            raise ValueError(f"Row {index} is missing non-empty fold key {key_field!r}")
        bucket = _fold_bucket(str(key), seed=seed, folds=folds)
        (test if bucket == int(fold) else train).append(index)
    return train, test


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda key: (-counts[key], key))]


def _score_rows(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": str(row.get("sample_id", index)),
            "error": float(labels[index]),
            "confidence": float(confidence[index]),
            "qwdc": float(qwdc[index]),
            "fused": float(fused[index]),
        }
        for index, row in enumerate(rows)
    ]


def _selection_top_share(report: dict[str, Any]) -> float:
    counts = report.get("selection_counts") or []
    total = int(report.get("num_samples") or 0)
    if not counts or total <= 0:
        return 0.0
    return float(max(int(row.get("count", 0)) for row in counts)) / float(total)


def _portfolio_summary(report: dict[str, Any]) -> dict[str, Any]:
    methods = {row["name"]: row for row in report.get("methods", [])}
    confidence = methods.get("confidence", {})
    fused = methods.get("fused", {})
    return {
        "portfolio": report.get("portfolio", ""),
        "num_samples": report.get("num_samples", 0),
        "confidence_ap": confidence.get("error_average_precision", 0.0),
        "fused_ap": fused.get("error_average_precision", 0.0),
        "ap_delta": float(fused.get("error_average_precision", 0.0)) - float(confidence.get("error_average_precision", 0.0)),
        "confidence_auroc": confidence.get("error_auroc", 0.0),
        "fused_auroc": fused.get("error_auroc", 0.0),
        "auroc_delta": float(fused.get("error_auroc", 0.0)) - float(confidence.get("error_auroc", 0.0)),
        "selection_counts": report.get("selection_counts", []),
        "beta_counts": report.get("beta_counts", []),
    }


def _delta(base: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    return {
        "error_average_precision": float(method["error_average_precision"]) - float(base["error_average_precision"]),
        "error_auroc": float(method["error_auroc"]) - float(base["error_auroc"]),
    }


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
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    return sum(labels[index] for index in order[:count]) / count


def _percentile_ci(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0]
    values = sorted(values)
    return [values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]]


def _summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Global Fused Evidence Portfolio", ""]
    lines.append("| Dataset | Portfolio | Stable share | n | Err | Confidence AP | Fused AP | AP delta | AUROC delta |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['portfolio']} | {float(row['fused_top_share']):.3f} | "
            f"{int(row['num_samples'])} | {float(row['error_rate']):.4f} | "
            f"{float(row['confidence_ap']):.4f} | {float(row['fused_ap']):.4f} | "
            f"{float(row['ap_delta']):+.4f} | {float(row['auroc_delta']):+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _ablation_summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Stability-Gated Portfolio Ablation", ""]
    lines.append(
        "| Dataset | n | Portfolio | Conf AP | Original ΔAP | QWDC-only ΔAP | QWDC-fused ΔAP | "
        "Fused-route evidence ΔAP | Fused-selected ΔAP | Final ΔAP | Final ΔAUROC |"
    )
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['name']} | {int(row['num_samples'])} | {row['selected_portfolio']} | "
            f"{float(row['confidence_ap']):.4f} | "
            f"{float(row['original_qwdc_scalar_ap_delta']):+.4f} | "
            f"{float(row['qwdc_selected_evidence_ap_delta']):+.4f} | "
            f"{float(row['qwdc_selected_fused_ap_delta']):+.4f} | "
            f"{float(row['fused_selected_evidence_ap_delta']):+.4f} | "
            f"{float(row['fused_selected_fused_ap_delta']):+.4f} | "
            f"{float(row['stability_gated_fused_ap_delta']):+.4f} | "
            f"{float(row['stability_gated_fused_auroc_delta']):+.4f} |"
        )
    lines.append("")
    lines.append("Delta values are relative to confidence-only risk on the same samples.")
    lines.append("")
    return "\n".join(lines)
