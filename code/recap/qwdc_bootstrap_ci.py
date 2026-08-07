"""Bootstrap confidence intervals for key QWDC method scores."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_answer_contrast_dual_queue import _heldout_dual_queue
from recap.qwdc_budget_residual import (
    _heldout_group_residual,
    _heldout_residual,
    _reconstruct_bucket,
    _reconstruct_consistent,
)
from recap.qwdc_dual_risk_router import _heldout_dual_risk_router, _load_or_reconstruct_scores
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import read_feature_rows


DATASETS = {
    "AMBER-D": {
        "features": "runs/qwdc_amber_d_qwen/witness_route_features.jsonl",
        "route_report": "runs/qwdc_amber_d_qwen/polarity_bucket_guard_top10.json",
        "contrast_features": "runs/qwdc_amber_d_qwen/answer_contrast_features.jsonl",
    },
    "VSR": {
        "features": "runs/qwdc_all_layer_scores_full/witness_route_features_all.jsonl",
        "route_report": "runs/qwdc_all_layer_scores_full/polarity_bucket_guard_top10.json",
        "contrast_features": "runs/qwdc_all_layer_scores_full/answer_contrast_features.jsonl",
    },
    "POPE": {
        "features": "runs/qwdc_pope_qwen_balanced/witness_route_features.jsonl",
        "route_report": "runs/qwdc_pope_qwen_balanced/polarity_bucket_guard_top10.json",
        "contrast_features": "runs/qwdc_pope_qwen_balanced/answer_contrast_features.jsonl",
    },
}


DEFAULT_METHODS = (
    ("AMBER-D", "confidence", "confidence", ""),
    ("AMBER-D", "strong_base", "strong_base", ""),
    ("VSR", "confidence", "confidence", ""),
    ("VSR", "strong_base", "strong_base", ""),
    ("POPE", "confidence", "confidence", ""),
    ("POPE", "strong_base", "strong_base", ""),
    ("POPE", "residual_aggressive", "budget_residual", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010.json"),
    ("POPE", "deploy_guard", "dual_risk_router", "runs/qwdc_pope_qwen_balanced/dual_risk_router_fabloss005.json"),
    ("POPE", "answer_contrast_specialist", "answer_contrast_dual_queue", "runs/qwdc_pope_qwen_balanced/answer_contrast_dual_queue_top10.json"),
)


METRICS = ("ap", "auroc", "p1", "p5", "p10")


def build_bootstrap_ci_report(
    *,
    output_dir: str | Path,
    num_bootstrap: int = 500,
    seed: int = 0,
    methods: list[tuple[str, str, str, str]] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}
    score_sets: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset, variant, kind, report_path in methods or list(DEFAULT_METHODS):
        score_sets[(dataset, variant)] = _score_method(dataset, variant, kind, report_path, cache)
    rows = _ci_rows(score_sets, num_bootstrap=int(num_bootstrap), seed=int(seed))
    csv_path = output / "bootstrap_ci.csv"
    md_path = output / "QWDC_BOOTSTRAP_CI.md"
    _write_csv(csv_path, rows)
    md_path.write_text(_markdown(rows, num_bootstrap=int(num_bootstrap), seed=int(seed)), encoding="utf-8")
    return {
        "csv": str(csv_path),
        "summary_md": str(md_path),
        "num_rows": len(rows),
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
    }


def _score_method(dataset: str, variant: str, kind: str, report_path: str, cache: dict[str, Any]) -> dict[str, Any]:
    info = DATASETS[dataset]
    rows = _read_rows_cached(info["features"], cache)
    labels = [float(row["error"]) for row in rows]
    if kind == "confidence":
        scores = [float(row.get("confidence_risk", 0.0)) for row in rows]
    elif kind == "strong_base":
        scores = _strong_base_scores(rows, info["route_report"], cache)
    elif kind == "budget_residual":
        scores = _budget_residual_scores(report_path, cache)
    elif kind == "dual_risk_router":
        scores = _dual_risk_router_scores(report_path, cache)
    elif kind == "answer_contrast_dual_queue":
        scores = _answer_contrast_scores(dataset, report_path, cache)
    else:
        raise ValueError(f"Unknown bootstrap score kind: {kind}")
    return {"dataset": dataset, "variant": variant, "kind": kind, "labels": labels, "scores": scores}


def _strong_base_scores(rows: list[dict[str, Any]], route_report_path: str, cache: dict[str, Any]) -> list[float]:
    key = ("strong_base", route_report_path)
    if key not in cache:
        report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
        cache[key] = [float(value) for value in _reconstruct_consistent(rows, report)["fused"]]
    return list(cache[key])


def _budget_residual_scores(report_path: str, cache: dict[str, Any]) -> list[float]:
    key = ("budget_residual", report_path)
    if key in cache:
        return list(cache[key])
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rows = _read_rows_cached(str(report["features"]), cache)
    labels = [float(row["error"]) for row in rows]
    route_report = json.loads(Path(report["source_report"]).read_text(encoding="utf-8"))
    base_eval = _reconstruct_consistent(rows, route_report)
    bucket_eval = _reconstruct_bucket(rows, route_report, base_eval)
    kwargs = {
        "rows": rows,
        "labels": labels,
        "base_scores": [float(value) for value in base_eval["fused"]],
        "bucket_scores": [float(value) for value in bucket_eval["fused"]],
        "gammas": [float(value) for value in report.get("gammas", [0.0])],
        "gate_fractions": [float(value) for value in report.get("gate_fractions", [1.0])],
        "folds": int(report.get("fold_count", 5)),
        "seed": 0,
        "selection_metric": str(report.get("selection_metric", "top_1_precision")),
        "min_train_ap_delta": float(report.get("min_train_ap_delta", -0.002)),
        "min_train_metric_gain": float(report.get("min_train_metric_gain", 0.0)),
        "guard_values": [_group_key(row, str(report.get("guard_slice_field", ""))) for row in rows] if report.get("guard_slice_field") else None,
        "max_guard_slice_metric_loss": float(report.get("max_guard_slice_metric_loss", 1.0)),
        "guard_slice_loss_penalty": float(report.get("guard_slice_loss_penalty", 0.0)),
        "min_guard_slice_train": int(report.get("min_guard_slice_train", 100)),
    }
    if report.get("residual_group_field"):
        result = _heldout_group_residual(
            **kwargs,
            group_field=str(report.get("residual_group_field", "")),
            min_group_train=int(report.get("min_group_train", 100)),
        )
    else:
        result = _heldout_residual(**kwargs)
    cache[key] = [float(value) for value in result["scores"]]
    return list(cache[key])


def _dual_risk_router_scores(report_path: str, cache: dict[str, Any]) -> list[float]:
    key = ("dual_risk_router", report_path)
    if key in cache:
        return list(cache[key])
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rows = _read_rows_cached(str(report["features"]), cache)
    labels = [float(row["error"]) for row in rows]
    route_report = json.loads(Path(report["source_report"]).read_text(encoding="utf-8"))
    base_eval, bucket_eval, _ = _load_or_reconstruct_scores(rows, route_report, report.get("score_cache") or None)
    result = _heldout_dual_risk_router(
        rows,
        labels=labels,
        base_scores=[float(value) for value in base_eval["fused"]],
        bucket_scores=[float(value) for value in bucket_eval["fused"]],
        gammas=[float(value) for value in report.get("gammas", [0.0])],
        gate_fractions=[float(value) for value in report.get("gate_fractions", [1.0])],
        pred_answers=[str(value).lower() for value in report.get("pred_answers", ["all"])],
        confidence_fractions=[float(value) for value in report.get("confidence_fractions", [1.0])],
        residual_fractions=[float(value) for value in report.get("residual_fractions", [1.0])],
        folds=int(report.get("fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "top_1_precision")),
        min_train_ap_delta=float(report.get("min_train_ap_delta", -0.002)),
        min_train_metric_gain=float(report.get("min_train_metric_gain", 0.0)),
        min_omission_metric_gain=float(report.get("min_omission_metric_gain", 0.0)),
        max_fabrication_metric_loss=float(report.get("max_fabrication_metric_loss", 0.0)),
        fabrication_loss_penalty=float(report.get("fabrication_loss_penalty", 1.0)),
        overall_gain_weight=float(report.get("overall_gain_weight", 0.25)),
        min_risk_slice_train=int(report.get("min_risk_slice_train", 100)),
        min_condition_train=int(report.get("min_condition_train", 20)),
    )
    cache[key] = [float(value) for value in result["scores"]]
    return list(cache[key])


def _answer_contrast_scores(dataset: str, report_path: str, cache: dict[str, Any]) -> list[float]:
    key = ("answer_contrast", report_path)
    if key in cache:
        return list(cache[key])
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rows = _read_rows_cached(str(report.get("features") or DATASETS[dataset]["contrast_features"]), cache)
    labels = [float(row["error"]) for row in rows]
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})})
    no_prefixes = tuple(report.get("no_prefixes", ["omission::", "dual::"]))
    yes_prefixes = tuple(report.get("yes_prefixes", ["fabrication::", "dual::"]))
    no_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in no_prefixes)]
    yes_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in yes_prefixes)]
    result = _heldout_dual_queue(
        rows,
        labels=labels,
        confidence=[float(row.get("confidence_risk", 0.0)) for row in rows],
        no_configs=no_configs,
        yes_configs=yes_configs,
        betas=list(default_betas()),
        folds=int(report.get("fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "top_10_precision")),
    )
    cache[key] = [float(value) for value in result["fused"]]
    return list(cache[key])


def _ci_rows(score_sets: dict[tuple[str, str], dict[str, Any]], *, num_bootstrap: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    baselines = {dataset: value for (dataset, variant), value in score_sets.items() if variant == "strong_base"}
    samples: dict[str, list[list[int]]] = {}
    for (dataset, _), value in score_sets.items():
        n = len(value["labels"])
        samples.setdefault(dataset, [[rng.randrange(n) for _ in range(n)] for _ in range(num_bootstrap)])
    for (dataset, variant), value in sorted(score_sets.items()):
        labels = value["labels"]
        scores = value["scores"]
        base = baselines.get(dataset)
        row: dict[str, Any] = {"dataset": dataset, "variant": variant, "kind": value["kind"], "num_samples": len(labels)}
        for metric in METRICS:
            observed = _metric(metric, labels, scores)
            distribution = [_metric_on_indices(metric, labels, scores, indices) for indices in samples[dataset]]
            row.update(_interval_columns(metric, observed, distribution))
            if base and variant != "strong_base":
                base_scores = base["scores"]
                delta_observed = observed - _metric(metric, labels, base_scores)
                delta_distribution = [
                    _metric_on_indices(metric, labels, scores, indices) - _metric_on_indices(metric, labels, base_scores, indices)
                    for indices in samples[dataset]
                ]
                row.update(_interval_columns(f"{metric}_delta_vs_strong_base", delta_observed, delta_distribution))
        out.append(row)
    return out


def _metric(metric: str, labels: list[float], scores: list[float]) -> float:
    if metric == "ap":
        return average_precision(labels, scores)
    if metric == "auroc":
        return roc_auc(labels, scores)
    if metric.startswith("p"):
        return _top_precision(labels, scores, float(metric[1:]) / 100.0)
    raise ValueError(f"Unknown metric: {metric}")


def _metric_on_indices(metric: str, labels: list[float], scores: list[float], indices: list[int]) -> float:
    return _metric(metric, [labels[index] for index in indices], [scores[index] for index in indices])


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(len(labels) * float(budget) + 0.999999)))
    return mean([label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]])


def _interval_columns(prefix: str, observed: float, distribution: list[float]) -> dict[str, float]:
    lo, hi = _percentile_interval(distribution)
    return {prefix: float(observed), f"{prefix}_ci_low": lo, f"{prefix}_ci_high": hi}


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


def _read_rows_cached(path: str, cache: dict[str, Any]) -> list[dict[str, Any]]:
    key = ("rows", path)
    if key not in cache:
        cache[key] = read_feature_rows(path)
    return cache[key]


def _group_key(row: dict[str, Any], field: str) -> str:
    return str(row.get(field, "")).lower()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict[str, Any]], *, num_bootstrap: int, seed: int) -> str:
    lines = [
        "# QWDC Bootstrap CI",
        "",
        f"Bootstrap samples: `{num_bootstrap}`",
        f"Seed: `{seed}`",
        "",
        "## Key Metrics",
        "",
        "| dataset | variant | AP [95% CI] | P@1 [95% CI] | P@5 [95% CI] | P@10 [95% CI] | AP delta vs base [95% CI] | P@1 delta vs base [95% CI] |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['variant']} | {_ci(row, 'ap')} | {_ci(row, 'p1')} | {_ci(row, 'p5')} | {_ci(row, 'p10')} | "
            f"{_ci(row, 'ap_delta_vs_strong_base')} | {_ci(row, 'p1_delta_vs_strong_base')} |"
        )
    return "\n".join(lines) + "\n"


def _ci(row: dict[str, Any], key: str) -> str:
    if key not in row:
        return "--"
    return f"{float(row[key]):+.4f} [{float(row[key + '_ci_low']):+.4f}, {float(row[key + '_ci_high']):+.4f}]"
