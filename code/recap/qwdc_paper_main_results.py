"""Paper-grade main-result tables for the QWDC hallucination detector."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_feature_router import _split_fold
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows
from recap.qwdc_witness_router_selection import _apply_fit, _fit_candidate


DEFAULT_GENERAL_RUNS = (
    ("AMBER-D", "core", "runs/qwdc_amber_d_qwen/witness_router_selection.json"),
    ("VSR", "core", "runs/qwdc_all_layer_scores_full/witness_router_selection.json"),
    ("Causal-HalBench", "core", "runs/qwdc_causal_halbench_qwen/witness_router_selection.json"),
    ("POPE", "boundary", "runs/qwdc_pope_qwen_balanced/witness_router_selection.json"),
    ("HallusionBench", "boundary", "runs/qwdc_hallusion_qwen/witness_router_selection.json"),
)

DEFAULT_BEST_VARIANTS = (
    (
        "AMBER-D",
        "validated_best",
        "Witness residual",
        "runs/qwdc_amber_d_qwen/witness_residual_global_ap.json",
        "methods",
        "witness_residual",
    ),
    (
        "AMBER-D",
        "ablation",
        "Typed slice router",
        "runs/qwdc_amber_d_qwen/typed_slice_router_ap_slicez_gain0.20.json",
        "methods",
        "typed_slice_router",
    ),
    (
        "VSR",
        "validated_best",
        "Selected evidence route",
        "runs/qwdc_all_layer_scores_full/witness_router_selection.json",
        "selected_router",
        "fused",
    ),
    (
        "Causal-HalBench",
        "validated_best",
        "Selected evidence route",
        "runs/qwdc_causal_halbench_qwen/witness_router_selection.json",
        "selected_router",
        "fused",
    ),
    (
        "POPE",
        "boundary_best",
        "Witness residual",
        "runs/qwdc_pope_qwen_balanced/witness_residual_global_top10_gain0.02.json",
        "methods",
        "witness_residual",
    ),
    (
        "HallusionBench",
        "boundary_best",
        "Witness residual",
        "runs/qwdc_hallusion_qwen/witness_residual.json",
        "methods",
        "witness_residual",
    ),
)

DEFAULT_CI_METRICS = ("ap", "auroc", "p10")


def build_paper_main_results(
    *,
    output_dir: str | Path,
    num_bootstrap: int = 500,
    seed: int = 0,
    ci_roles: Sequence[str] = ("core",),
    ci_metrics: Sequence[str] = DEFAULT_CI_METRICS,
    general_runs: Sequence[tuple[str, str, str | Path]] = DEFAULT_GENERAL_RUNS,
    best_variants: Sequence[tuple[str, str, str, str | Path, str, str]] = DEFAULT_BEST_VARIANTS,
) -> dict[str, Any]:
    """Build paper-facing main tables and paired bootstrap intervals."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    general_rows = [_general_point_row(dataset, role, path) for dataset, role, path in general_runs if Path(path).exists()]
    best_rows = [_best_variant_row(*spec) for spec in best_variants if Path(spec[3]).exists()]
    ci_rows = [
        row
        for dataset, role, path in general_runs
        if Path(path).exists() and int(num_bootstrap) > 0 and role in set(ci_roles)
        for row in [_general_ci_row(dataset, role, path, num_bootstrap=num_bootstrap, seed=seed, metrics=ci_metrics)]
    ]
    summary = {
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
        "ci_roles": list(ci_roles),
        "ci_metrics": list(ci_metrics),
        "general_protocol": general_rows,
        "general_protocol_ci": ci_rows,
        "best_validated_variants": best_rows,
    }
    _write_csv(output / "paper_general_protocol.csv", general_rows)
    _write_csv(output / "paper_general_protocol_ci.csv", ci_rows)
    _write_csv(output / "paper_best_validated_variants.csv", best_rows)
    (output / "paper_main_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "QWDC_PAPER_MAIN_RESULTS.md").write_text(_markdown(summary), encoding="utf-8")
    return {
        "output_dir": str(output),
        "summary_md": str(output / "QWDC_PAPER_MAIN_RESULTS.md"),
        "general_csv": str(output / "paper_general_protocol.csv"),
        "general_ci_csv": str(output / "paper_general_protocol_ci.csv"),
        "best_csv": str(output / "paper_best_validated_variants.csv"),
        "json": str(output / "paper_main_results.json"),
        "num_general_rows": len(general_rows),
        "num_best_rows": len(best_rows),
        "num_bootstrap": int(num_bootstrap),
        "ci_roles": list(ci_roles),
        "ci_metrics": list(ci_metrics),
    }


def _general_point_row(dataset: str, role: str, report_path: str | Path) -> dict[str, Any]:
    report = _read_json(report_path)
    selected = report.get("selected_router", {})
    confidence = _method(selected, "confidence")
    fused = _method(selected, "fused")
    return {
        "dataset": dataset,
        "role": role,
        "num_samples": report.get("num_samples", 0),
        "error_rate": report.get("error_rate", 0.0),
        "method": "selected_router/fused",
        "confidence_ap": confidence.get("error_average_precision", 0.0),
        "method_ap": fused.get("error_average_precision", 0.0),
        "ap_delta": fused.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0),
        "confidence_auroc": confidence.get("error_auroc", 0.0),
        "method_auroc": fused.get("error_auroc", 0.0),
        "auroc_delta": fused.get("error_auroc", 0.0) - confidence.get("error_auroc", 0.0),
        "confidence_p1": _precision_at(confidence, 0.01),
        "method_p1": _precision_at(fused, 0.01),
        "p1_delta": _precision_at(fused, 0.01) - _precision_at(confidence, 0.01),
        "confidence_p5": _precision_at(confidence, 0.05),
        "method_p5": _precision_at(fused, 0.05),
        "p5_delta": _precision_at(fused, 0.05) - _precision_at(confidence, 0.05),
        "confidence_p10": _precision_at(confidence, 0.10),
        "method_p10": _precision_at(fused, 0.10),
        "p10_delta": _precision_at(fused, 0.10) - _precision_at(confidence, 0.10),
        "router_choices": _router_choices(report),
        "report": str(report_path),
    }


def _best_variant_row(
    dataset: str,
    role: str,
    variant: str,
    report_path: str | Path,
    route: str,
    method_name: str,
) -> dict[str, Any]:
    report = _read_json(report_path)
    container = report if route == "methods" else report.get(route, {})
    confidence_container = container if _method(container, "confidence") else report.get("selected_router", report)
    confidence = _method(confidence_container, "confidence")
    method = _method(container, method_name)
    if not confidence:
        confidence = _method(report, "confidence")
    return {
        "dataset": dataset,
        "role": role,
        "variant": variant,
        "method_key": method_name,
        "num_samples": report.get("num_samples", 0),
        "error_rate": report.get("error_rate", 0.0),
        "confidence_ap": confidence.get("error_average_precision", 0.0),
        "method_ap": method.get("error_average_precision", 0.0),
        "ap_delta": method.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0),
        "confidence_auroc": confidence.get("error_auroc", 0.0),
        "method_auroc": method.get("error_auroc", 0.0),
        "auroc_delta": method.get("error_auroc", 0.0) - confidence.get("error_auroc", 0.0),
        "confidence_p10": _precision_at(confidence, 0.10),
        "method_p10": _precision_at(method, 0.10),
        "p10_delta": _precision_at(method, 0.10) - _precision_at(confidence, 0.10),
        "report": str(report_path),
    }


def _general_ci_row(
    dataset: str,
    role: str,
    report_path: str | Path,
    *,
    num_bootstrap: int,
    seed: int,
    metrics: Sequence[str],
) -> dict[str, Any]:
    labels, confidence, method = _general_scores(report_path)
    rng = random.Random(seed + _stable_offset(dataset))
    samples = [[rng.randrange(len(labels)) for _ in range(len(labels))] for _ in range(int(num_bootstrap))]
    row: dict[str, Any] = {"dataset": dataset, "role": role, "num_samples": len(labels), "method": "selected_router/fused"}
    for metric in metrics:
        conf_observed = _metric(metric, labels, confidence)
        method_observed = _metric(metric, labels, method)
        delta_observed = method_observed - conf_observed
        conf_dist = []
        method_dist = []
        delta_dist = []
        for indices in samples:
            conf_value = _metric_on_indices(metric, labels, confidence, indices)
            method_value = _metric_on_indices(metric, labels, method, indices)
            conf_dist.append(conf_value)
            method_dist.append(method_value)
            delta_dist.append(method_value - conf_value)
        row.update(_interval_columns(f"confidence_{metric}", conf_observed, conf_dist))
        row.update(_interval_columns(f"method_{metric}", method_observed, method_dist))
        row.update(_interval_columns(f"{metric}_delta", delta_observed, delta_dist))
    return row


def _general_scores(report_path: str | Path) -> tuple[list[float], list[float], list[float]]:
    report = _read_json(report_path)
    features_path = report.get("features")
    if not features_path:
        raise ValueError(f"Router report has no features field: {report_path}")
    rows = [row for row in read_feature_rows(features_path) if row.get("layer_risks")]
    labels = [float(row.get("error", 0.0)) for row in rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    method = _replay_selected_router_fused(rows, report)
    return labels, confidence, method


def _replay_selected_router_fused(rows: list[dict[str, Any]], report: dict[str, Any]) -> list[float]:
    """Replay saved selected-router fold choices without redoing model selection."""

    n = len(rows)
    qwdc = [0.0] * n
    fused = [0.0] * n
    selected_config = [""] * n
    selected_beta = [0.0] * n
    selected_router = [""] * n
    folds = int(report.get("fold_count", 5))
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})}, key=_config_sort_key)
    fold_rows = {int(row.get("fold", 0)): row for row in report.get("selected_router", {}).get("folds", [])}
    for fold in range(folds):
        if fold not in fold_rows:
            raise ValueError(f"Missing selected-router fold {fold}")
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=0, folds=folds)
        fit = _fit_from_saved_fold(rows, train_indices=train_indices, fold_row=fold_rows[fold], report=report, config_names=config_names)
        _apply_fit(
            rows,
            train_indices=train_indices,
            eval_indices=test_indices,
            fit=fit,
            qwdc_out=qwdc,
            fused_out=fused,
            config_out=selected_config,
            beta_out=selected_beta,
            router_out=selected_router,
        )
    return fused


def _fit_from_saved_fold(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    fold_row: dict[str, Any],
    report: dict[str, Any],
    config_names: list[str],
) -> dict[str, Any]:
    candidate = str(fold_row.get("selected_candidate", "global"))
    return _fit_candidate(
        rows,
        train_indices=train_indices,
        candidate=candidate,
        config_names=config_names,
        betas=list(default_betas()),
        selection_metric=str(report.get("selection_metric", "error_average_precision")),
        config_selection_method=str(report.get("config_selection_method", "qwdc")),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
    )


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
    count = max(1, min(len(labels), int(len(labels) * float(budget) + 0.999999)))
    return mean([label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]])


def _interval_columns(prefix: str, observed: float, distribution: list[float]) -> dict[str, float]:
    low, high = _percentile_interval(distribution)
    return {prefix: float(observed), f"{prefix}_ci_low": low, f"{prefix}_ci_high": high}


def _percentile_interval(values: list[float], low: float = 0.025, high: float = 0.975) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(float(value) for value in values)
    return _quantile(ordered, low), _quantile(ordered, high)


def _quantile(ordered: list[float], q: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    pos = float(q) * (len(ordered) - 1)
    lower = int(pos)
    upper = min(len(ordered) - 1, lower + 1)
    frac = pos - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _method(route: dict[str, Any], name: str) -> dict[str, Any]:
    for method in route.get("methods", []):
        if method.get("name") == name:
            return method
    return {}


def _precision_at(method: dict[str, Any], budget: float) -> float:
    for item in method.get("top_risk", []):
        if abs(float(item.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(item.get("precision", 0.0))
    for item in method.get("review", []):
        if abs(float(item.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(item.get("review_precision", item.get("precision", 0.0)))
    return 0.0


def _router_choices(report: dict[str, Any]) -> str:
    counts: dict[str, int] = {}
    for row in report.get("selected_router", {}).get("folds", []):
        value = str(row.get("selected_candidate", ""))
        counts[value] = counts.get(value, 0) + 1
    return "; ".join(f"{key}:{counts[key]}" for key in sorted(counts, key=lambda k: (-counts[k], k))) or "n/a"


def _stable_offset(text: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(text))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# QWDC Paper Main Results",
        "",
        f"Bootstrap samples: `{summary['num_bootstrap']}`",
        f"Seed: `{summary['seed']}`",
        "",
        "## General Protocol",
        "",
        _markdown_table(
            summary["general_protocol"],
            [
                ("dataset", "dataset"),
                ("role", "role"),
                ("num_samples", "n"),
                ("error_rate", "err"),
                ("confidence_ap", "conf AP"),
                ("method_ap", "method AP"),
                ("ap_delta", "AP delta"),
                ("p10_delta", "P@10 delta"),
            ],
        ),
        "",
        "## General Protocol Bootstrap CI",
        "",
        _markdown_table(
            summary["general_protocol_ci"],
            [
                ("dataset", "dataset"),
                ("role", "role"),
                ("ap_delta", "AP delta [95% CI]"),
                ("auroc_delta", "AUROC delta [95% CI]"),
                ("p10_delta", "P@10 delta [95% CI]"),
            ],
            ci_columns={"ap_delta", "auroc_delta", "p10_delta"},
        ),
        "",
        "## Best Validated Variants",
        "",
        _markdown_table(
            summary["best_validated_variants"],
            [
                ("dataset", "dataset"),
                ("role", "role"),
                ("variant", "variant"),
                ("confidence_ap", "conf AP"),
                ("method_ap", "method AP"),
                ("ap_delta", "AP delta"),
                ("p10_delta", "P@10 delta"),
            ],
        ),
        "",
        "## Reading",
        "",
        "- Use `General Protocol` as the main fair comparison table.",
        "- Use `Best Validated Variants` as secondary evidence of headroom and dataset-specific variants.",
        "- Treat POPE and HallusionBench as boundary datasets unless their confidence intervals become clearly positive under the same protocol.",
        "",
    ]
    return "\n".join(lines)


def _markdown_table(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    *,
    ci_columns: set[str] | None = None,
) -> str:
    if not rows:
        return "_No rows._"
    ci_columns = ci_columns or set()
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        cells = []
        for key, _ in columns:
            if key in ci_columns:
                cells.append(_ci_cell(row, key))
            else:
                cells.append(_format_cell(row.get(key, "")))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ci_cell(row: dict[str, Any], key: str) -> str:
    if key not in row:
        return "--"
    return f"{float(row[key]):+.4f} [{float(row[key + '_ci_low']):+.4f}, {float(row[key + '_ci_high']):+.4f}]"


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
