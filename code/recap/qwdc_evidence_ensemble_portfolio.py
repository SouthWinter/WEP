"""Top-k evidence-ensemble portfolio for QWDC witness risks."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from recap.metrics import average_precision, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_global_fused_portfolio import _delta, _metric, _metric_on_indices, _percentile_ci, _split_fold
from recap.qwdc_witness_route import (
    _combine_standardized,
    _config_sort_key,
    _full_risk_metrics,
    _risk_for_config,
    _selection_value,
    read_feature_rows,
    write_report,
)


def evidence_ensemble_portfolio_analysis(
    rows: list[dict[str, Any]],
    *,
    top_k: int | None = None,
    top_k_rule: str = "sqrt",
    top_k_candidates: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 36),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    include_scores: bool = False,
    fold_key: str = "sample_id",
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "methods": [], "folds": []}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    k = _resolve_top_k(len(config_names), top_k=top_k, top_k_rule=top_k_rule)
    candidate_ks = _candidate_top_ks(len(config_names), top_k_candidates)
    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    ensemble = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    selected_beta = [0.0] * len(usable)
    selected_k = [0] * len(usable)
    selected_configs: list[list[str]] = [[] for _ in usable]
    folds_out = []

    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(
            usable,
            fold=fold,
            seed=seed,
            folds=folds,
            key_field=fold_key,
        )
        fold_k, chosen, beta, train_fused_metric, train_fused_ap, train_fused_auroc = _select_ensemble_fit(
            usable,
            labels,
            confidence,
            train_indices,
            config_names=config_names,
            top_k=k,
            candidate_ks=candidate_ks,
            betas=betas,
            selection_metric=selection_metric,
        )
        train_ensemble = _ensemble_scores(usable, train_indices, train_indices, chosen)
        test_ensemble = _ensemble_scores(usable, train_indices, test_indices, chosen)
        test_fused = _combine_standardized(
            [confidence[index] for index in train_indices],
            train_ensemble,
            [confidence[index] for index in test_indices],
            test_ensemble,
            beta,
        )
        for index, evidence_score, fused_score in zip(test_indices, test_ensemble, test_fused):
            ensemble[index] = float(evidence_score)
            fused[index] = float(fused_score)
            selected_beta[index] = float(beta)
            selected_k[index] = int(fold_k)
            selected_configs[index] = list(chosen)
        folds_out.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_test": len(test_indices),
                "top_k": int(fold_k),
                "selected_configs": list(chosen),
                "selected_beta": float(beta),
                "selected_train_metric": float(train_fused_metric),
                "selected_train_fused_ap": float(train_fused_ap),
                "selected_train_fused_auroc": float(train_fused_auroc),
            }
        )

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    evidence_report = {"name": "evidence_ensemble", **_full_risk_metrics(labels, ensemble, review_budgets=review_budgets)}
    fused_report = {"name": "ensemble_fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)}
    evidence_report["delta_vs_confidence"] = _delta(confidence_report, evidence_report)
    fused_report["delta_vs_confidence"] = _delta(confidence_report, fused_report)
    report = {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels),
        "portfolio": "topk_evidence_ensemble",
        "fold_count": int(folds),
        "fold_key": fold_key,
        "selection_metric": selection_metric,
        "top_k": k if k > 0 else None,
        "top_k_rule": top_k_rule if top_k is None else "fixed",
        "top_k_candidates": candidate_ks if k == 0 else [],
        "num_configs": len(config_names),
        "methods": [confidence_report, evidence_report, fused_report],
        "beta_counts": _counts([str(beta) for beta in selected_beta]),
        "top_k_counts": _counts([str(value) for value in selected_k]),
        "config_counts": _config_counts(selected_configs),
        "folds": folds_out,
        "fusion_minus_confidence": _delta(confidence_report, fused_report),
    }
    if include_scores:
        report["score_rows"] = [
            {
                "sample_id": str(row.get("sample_id", index)),
                "error": labels[index],
                "confidence": confidence[index],
                "evidence_ensemble": ensemble[index],
                "ensemble_fused": fused[index],
                "selected_beta": selected_beta[index],
                "selected_k": selected_k[index],
                "selected_configs": selected_configs[index],
            }
            for index, row in enumerate(usable)
        ]
    return report


def run_evidence_ensemble_portfolio(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = evidence_ensemble_portfolio_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def replay_evidence_ensemble_portfolio(
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Replay frozen fold route ids and fusion weights without model selection."""

    usable = [row for row in rows if row.get("layer_risks")]
    folds = int(report.get("fold_count", len(report.get("folds", [])) or 5))
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    labels = [float(row.get("error", 0.0)) for row in usable]
    ensemble = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    selected_beta = [0.0] * len(usable)
    selected_k = [0] * len(usable)
    selected_configs: list[list[str]] = [[] for _ in usable]
    fits = {int(item["fold"]): item for item in report.get("folds", [])}
    if set(fits) != set(range(folds)):
        raise ValueError(f"Frozen report must contain exactly folds 0..{folds - 1}")
    for fold in range(folds):
        train_indices, test_indices = _split_fold(
            usable,
            fold=fold,
            seed=seed,
            folds=folds,
            key_field=str(report.get("fold_key", "sample_id")),
        )
        fit = fits[fold]
        configs = [str(value) for value in fit.get("selected_configs", [])]
        missing = sorted(
            {
                config
                for config in configs
                if any(config not in usable[index].get("layer_risks", {}) for index in train_indices + test_indices)
            }
        )
        if missing:
            raise ValueError(f"Frozen fold {fold} references missing configs: {missing}")
        beta = float(fit.get("selected_beta", 0.0))
        train_ensemble = _ensemble_scores(usable, train_indices, train_indices, configs)
        test_ensemble = _ensemble_scores(usable, train_indices, test_indices, configs)
        test_fused = _combine_standardized(
            [confidence[index] for index in train_indices],
            train_ensemble,
            [confidence[index] for index in test_indices],
            test_ensemble,
            beta,
        )
        for index, evidence_score, fused_score in zip(test_indices, test_ensemble, test_fused):
            ensemble[index] = float(evidence_score)
            fused[index] = float(fused_score)
            selected_beta[index] = beta
            selected_k[index] = int(fit.get("top_k", len(configs)))
            selected_configs[index] = configs
    return [
        {
            "sample_id": str(row.get("sample_id", index)),
            "error": labels[index],
            "confidence": confidence[index],
            "evidence_ensemble": ensemble[index],
            "ensemble_fused": fused[index],
            "selected_beta": selected_beta[index],
            "selected_k": selected_k[index],
            "selected_configs": selected_configs[index],
        }
        for index, row in enumerate(usable)
    ]


def evidence_ensemble_portfolio_bootstrap_ci(
    rows: list[dict[str, Any]],
    *,
    top_k: int | None = None,
    top_k_rule: str = "sqrt",
    top_k_candidates: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 36),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    num_bootstrap: int = 500,
    metrics: Sequence[str] = ("ap", "auroc"),
    fold_key: str = "sample_id",
    bootstrap_key: str | None = None,
) -> dict[str, Any]:
    report = evidence_ensemble_portfolio_analysis(
        rows,
        top_k=top_k,
        top_k_rule=top_k_rule,
        top_k_candidates=top_k_candidates,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        include_scores=True,
        fold_key=fold_key,
    )
    score_rows = report.pop("score_rows", [])
    labels = [float(row["error"]) for row in score_rows]
    confidence = [float(row["confidence"]) for row in score_rows]
    fused = [float(row["ensemble_fused"]) for row in score_rows]
    usable = [row for row in rows if row.get("layer_risks")]
    samples, num_bootstrap_units = _bootstrap_samples(
        usable,
        num_bootstrap=num_bootstrap,
        seed=seed,
        key_field=bootstrap_key,
    )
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
        "top_k": report.get("top_k"),
        "top_k_rule": report.get("top_k_rule", ""),
        "top_k_counts": report.get("top_k_counts", []),
        "beta_counts": report.get("beta_counts", []),
        "config_counts": report.get("config_counts", []),
        "num_bootstrap": int(num_bootstrap),
        "bootstrap_key": bootstrap_key or "example",
        "num_bootstrap_units": num_bootstrap_units,
        "seed": int(seed),
        "metrics": metric_rows,
    }


def _bootstrap_samples(
    rows: Sequence[dict[str, Any]],
    *,
    num_bootstrap: int,
    seed: int,
    key_field: str | None,
) -> tuple[list[list[int]], int]:
    """Sample examples or whole clusters with replacement."""

    rng = random.Random(int(seed))
    if not rows:
        return [], 0
    if key_field is None:
        return (
            [[rng.randrange(len(rows)) for _ in rows] for _ in range(int(num_bootstrap))],
            len(rows),
        )
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        key = row.get(key_field)
        if key is None or str(key) == "":
            raise ValueError(f"Row {index} is missing non-empty bootstrap key {key_field!r}")
        groups[str(key)].append(index)
    keys = sorted(groups)
    samples = []
    for _ in range(int(num_bootstrap)):
        selected = [keys[rng.randrange(len(keys))] for _ in keys]
        samples.append([index for key in selected for index in groups[key]])
    return samples, len(keys)


def run_evidence_ensemble_portfolio_bootstrap(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = evidence_ensemble_portfolio_bootstrap_ci(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_evidence_ensemble_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence", {})
        evidence = methods.get("evidence_ensemble", {})
        fused = methods.get("ensemble_fused", {})
        rows.append(
            {
                "name": name,
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "top_k": report.get("top_k") or _top_k_counts_text(report.get("top_k_counts", [])),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "evidence_ap": evidence.get("error_average_precision", 0.0),
                "fused_ap": fused.get("error_average_precision", 0.0),
                "fused_ap_delta": fused.get("delta_vs_confidence", {}).get("error_average_precision", 0.0),
                "fused_auroc_delta": fused.get("delta_vs_confidence", {}).get("error_auroc", 0.0),
                "report": str(path),
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_summary_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def write_evidence_ensemble_bootstrap_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        metrics = {row["metric"]: row for row in report.get("metrics", [])}
        ap = metrics.get("ap", {})
        auroc = metrics.get("auroc", {})
        rows.append(
            {
                "name": name,
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "ap_delta": ap.get("delta", 0.0),
                "ap_delta_ci95": ap.get("delta_ci95", [0.0, 0.0]),
                "auroc_delta": auroc.get("delta", 0.0),
                "auroc_delta_ci95": auroc.get("delta_ci95", [0.0, 0.0]),
                "report": str(path),
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_bootstrap_summary_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def _resolve_top_k(num_configs: int, *, top_k: int | None, top_k_rule: str) -> int:
    if top_k is not None and int(top_k) > 0:
        return min(int(top_k), int(num_configs))
    if top_k_rule == "sqrt":
        return max(1, min(int(num_configs), int(round(math.sqrt(max(1, int(num_configs)))))))
    if top_k_rule == "log2":
        return max(1, min(int(num_configs), int(math.ceil(math.log2(max(2, int(num_configs)))))))
    if top_k_rule == "select":
        return 0
    raise ValueError(f"Unknown top_k_rule: {top_k_rule}")


def _candidate_top_ks(num_configs: int, candidates: Sequence[int]) -> list[int]:
    values = sorted({int(value) for value in candidates if int(value) > 0 and int(value) <= int(num_configs)})
    return values or [_resolve_top_k(num_configs, top_k=None, top_k_rule="sqrt")]


def _select_ensemble_fit(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    train_indices: list[int],
    *,
    config_names: list[str],
    top_k: int,
    candidate_ks: Sequence[int],
    betas: Sequence[float],
    selection_metric: str,
) -> tuple[int, list[str], float, float, float, float]:
    if top_k > 0:
        chosen = _select_top_configs(
            rows,
            train_indices,
            config_names=config_names,
            top_k=top_k,
            selection_metric=selection_metric,
        )
        train_ensemble = _ensemble_scores(rows, train_indices, train_indices, chosen)
        beta, train_fused_metric, train_fused_ap, train_fused_auroc = _select_beta(
            labels,
            confidence,
            train_indices,
            train_ensemble,
            betas=betas,
            selection_metric=selection_metric,
        )
        return int(top_k), chosen, beta, train_fused_metric, train_fused_ap, train_fused_auroc

    best: tuple[float, float, float, int, float, list[str]] | None = None
    ranked_configs = _rank_configs(
        rows,
        train_indices,
        config_names=config_names,
        selection_metric=selection_metric,
    )
    for candidate_k in candidate_ks:
        chosen = ranked_configs[: int(candidate_k)]
        train_ensemble = _ensemble_scores(rows, train_indices, train_indices, chosen)
        beta, train_fused_metric, train_fused_ap, train_fused_auroc = _select_beta(
            labels,
            confidence,
            train_indices,
            train_ensemble,
            betas=betas,
            selection_metric=selection_metric,
        )
        candidate = (float(train_fused_metric), float(train_fused_ap), float(train_fused_auroc), int(candidate_k), float(beta), chosen)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return 1, [], 0.0, 0.0, 0.0, 0.0
    train_fused_metric, train_fused_ap, train_fused_auroc, selected_k, beta, chosen = best
    return selected_k, chosen, beta, train_fused_metric, train_fused_ap, train_fused_auroc


def _select_top_configs(
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    config_names: list[str],
    top_k: int,
    selection_metric: str,
) -> list[str]:
    return _rank_configs(
        rows,
        indices,
        config_names=config_names,
        selection_metric=selection_metric,
    )[: int(top_k)]


def _rank_configs(
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    config_names: list[str],
    selection_metric: str,
) -> list[str]:
    labels = [float(rows[index].get("error", 0.0)) for index in indices]
    if selection_metric == "error_average_precision" and config_names:
        score_matrix = np.asarray(
            [
                [_risk_for_config(rows[index], config) for config in config_names]
                for index in indices
            ],
            dtype=np.float64,
        )
        label_array = np.asarray(labels, dtype=np.float64)
        positives = float(np.sum(label_array > 0.5))
        if positives <= 0.0:
            ap_values = np.zeros(len(config_names), dtype=np.float64)
        else:
            order = np.argsort(-score_matrix, axis=0, kind="stable")
            ordered_labels = label_array[order]
            cumulative = np.cumsum(ordered_labels > 0.5, axis=0)
            precision = cumulative / np.arange(1, len(indices) + 1, dtype=np.float64)[:, None]
            ap_values = np.sum(precision * (ordered_labels > 0.5), axis=0) / positives
        duplicate_counts: dict[float, int] = defaultdict(int)
        for value in ap_values.tolist():
            duplicate_counts[float(value)] += 1
        ranked = []
        for position, config in enumerate(config_names):
            ap = float(ap_values[position])
            auroc = (
                roc_auc(labels, score_matrix[:, position].tolist())
                if duplicate_counts[ap] > 1
                else 0.0
            )
            ranked.append((ap, ap, auroc, config))
        ranked.sort(reverse=True)
        return [config for _, __, ___, config in ranked]

    ranked = []
    for config in config_names:
        scores = [_risk_for_config(rows[index], config) for index in indices]
        metrics = {"error_average_precision": average_precision(labels, scores), "error_auroc": roc_auc(labels, scores)}
        value = _selection_value(metrics, labels, scores, selection_metric)
        ranked.append((float(value), metrics["error_average_precision"], metrics["error_auroc"], config))
    ranked.sort(reverse=True)
    return [config for _, __, ___, config in ranked]


def _ensemble_scores(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    eval_indices: list[int],
    configs: Sequence[str],
) -> list[float]:
    if not configs:
        return [0.0 for _ in eval_indices]
    per_config = []
    for config in configs:
        train_values = [_risk_for_config(rows[index], config) for index in train_indices]
        eval_values = [_risk_for_config(rows[index], config) for index in eval_indices]
        per_config.append(_standardize(train_values, eval_values))
    return [sum(values[pos] for values in per_config) / len(per_config) for pos in range(len(eval_indices))]


def _standardize(train_values: Sequence[float], values: Sequence[float]) -> list[float]:
    train = [float(value) for value in train_values]
    avg = sum(train) / len(train) if train else 0.0
    var = sum((value - avg) * (value - avg) for value in train) / len(train) if train else 0.0
    std = math.sqrt(var)
    if std < 1e-8:
        std = 1.0
    return [(float(value) - avg) / std for value in values]


def _select_beta(
    labels: list[float],
    confidence: list[float],
    train_indices: list[int],
    train_ensemble: list[float],
    *,
    betas: Sequence[float],
    selection_metric: str,
) -> tuple[float, float, float, float]:
    train_labels = [labels[index] for index in train_indices]
    train_conf = [confidence[index] for index in train_indices]
    best: tuple[float, float, float, float] | None = None
    for beta in betas:
        fused = _combine_standardized(train_conf, train_ensemble, train_conf, train_ensemble, float(beta))
        ap = average_precision(train_labels, fused)
        auroc = roc_auc(train_labels, fused)
        metric = _metric_value(train_labels, fused, selection_metric)
        candidate = (float(metric), float(beta), float(ap), float(auroc))
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return 0.0, 0.0, 0.0, 0.0
    return best[1], best[0], best[2], best[3]


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    if selection_metric == "error_average_precision":
        return average_precision(labels, scores)
    if selection_metric == "error_auroc":
        return roc_auc(labels, scores)
    if selection_metric.startswith("top_") and selection_metric.endswith("_precision"):
        try:
            pct = float(selection_metric[len("top_") : -len("_precision")]) / 100.0
        except ValueError:
            pct = 0.1
        return _top_precision(labels, scores, pct)
    return average_precision(labels, scores)


def _top_precision(labels: list[float], scores: list[float], fraction: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(fraction)))))
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    return sum(labels[index] for index in order[:count]) / count


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


def _config_counts(values: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for configs in values:
        for config in configs:
            counts[str(config)] = counts.get(str(config), 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


def _summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Top-k Evidence Ensemble Portfolio", ""]
    lines.append("| Dataset | n | Err | k | Confidence AP | Evidence AP | Fused AP | ΔAP | ΔAUROC |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['name']} | {int(row['num_samples'])} | {float(row['error_rate']):.4f} | {row['top_k']} | "
            f"{float(row['confidence_ap']):.4f} | {float(row['evidence_ap']):.4f} | {float(row['fused_ap']):.4f} | "
            f"{float(row['fused_ap_delta']):+.4f} | {float(row['fused_auroc_delta']):+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _bootstrap_summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Top-k Evidence Ensemble Bootstrap CI", ""]
    lines.append("| Dataset | n | Err | AP delta | AP delta CI95 | AUROC delta | AUROC delta CI95 |")
    lines.append("| --- | ---: | ---: | ---: | --- | ---: | --- |")
    for row in rows:
        ap_ci = row.get("ap_delta_ci95", [0.0, 0.0])
        auroc_ci = row.get("auroc_delta_ci95", [0.0, 0.0])
        lines.append(
            f"| {row['name']} | {int(row['num_samples'])} | {float(row['error_rate']):.4f} | "
            f"{float(row['ap_delta']):+.4f} | [{float(ap_ci[0]):+.4f}, {float(ap_ci[1]):+.4f}] | "
            f"{float(row['auroc_delta']):+.4f} | [{float(auroc_ci[0]):+.4f}, {float(auroc_ci[1]):+.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def _top_k_counts_text(counts: Sequence[dict[str, Any]]) -> str:
    if not counts:
        return ""
    return ",".join(f"{row.get('value')}:{row.get('count')}" for row in counts[:3])
