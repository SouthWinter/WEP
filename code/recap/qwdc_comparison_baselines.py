"""Comparison baselines for QWDC portfolio experiments."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from recap.metrics import average_precision, roc_auc
from recap.qwdc_global_fused_portfolio import portfolio_ablation_analysis
from recap.qwdc_witness_route import _config_sort_key, _fold_bucket, read_feature_rows


ABLATION_METHODS = (
    "qwdc_selected_fused",
    "fused_selected_fused",
    "stability_gated_fused",
)


def comparison_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    ablation_reports: dict[str, str | Path] | None = None,
    ensemble_reports: dict[str, str | Path] | None = None,
    folds: int = 5,
    seed: int = 0,
    logistic_c: float = 1.0,
) -> dict[str, Any]:
    """Evaluate confidence, witness aggregates, supervised stacking, and portfolio baselines."""

    rows = []
    ablation_reports = dict(ablation_reports or {})
    ensemble_reports = dict(ensemble_reports or {})
    for name, features_path in groups:
        feature_rows = read_feature_rows(features_path)
        ablation = _load_or_compute_ablation(name, feature_rows, ablation_reports.get(name), folds=folds, seed=seed)
        ensemble = _load_optional_report(ensemble_reports.get(name))
        rows.append(
            {
                "name": name,
                "features": str(features_path),
                "num_samples": len(feature_rows),
                "error_rate": _mean(float(row.get("error", 0.0)) for row in feature_rows),
                "methods": _method_rows(
                    feature_rows,
                    ablation=ablation,
                    ensemble=ensemble,
                    folds=folds,
                    seed=seed,
                    logistic_c=logistic_c,
                ),
            }
        )
    return {
        "folds": int(folds),
        "seed": int(seed),
        "logistic_c": float(logistic_c),
        "groups": rows,
        "summary": _summary_rows(rows),
    }


def write_comparison_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    output_path: str | Path,
    ablation_reports: dict[str, str | Path] | None = None,
    ensemble_reports: dict[str, str | Path] | None = None,
    folds: int = 5,
    seed: int = 0,
    logistic_c: float = 1.0,
) -> dict[str, Any]:
    report = comparison_report(
        groups,
        ablation_reports=ablation_reports,
        ensemble_reports=ensemble_reports,
        folds=folds,
        seed=seed,
        logistic_c=logistic_c,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_comparison_markdown(report), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary_path": str(output), "json_path": str(json_path), **report}


def _load_or_compute_ablation(
    name: str,
    rows: list[dict[str, Any]],
    path: str | Path | None,
    *,
    folds: int,
    seed: int,
) -> dict[str, Any]:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    report = portfolio_ablation_analysis(rows, folds=folds, seed=seed)
    report["computed_for"] = name
    return report


def _load_optional_report(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _method_rows(
    rows: list[dict[str, Any]],
    *,
    ablation: dict[str, Any],
    ensemble: dict[str, Any] | None,
    folds: int,
    seed: int,
    logistic_c: float,
) -> list[dict[str, Any]]:
    labels = [float(row.get("error", 0.0)) for row in rows]
    method_scores: list[tuple[str, str, list[float]]] = [
        ("confidence", "candidate-logit margin", [float(row.get("confidence_risk", 0.0)) for row in rows]),
        ("original_qwdc_scalar", "original scalar QWDC", _layer_score(rows, "original")),
        ("witness_max", "max risk over witness routes", _witness_max(rows)),
        ("late_positive_mean", "mean late positive witness risk", _late_positive_mean(rows)),
        (
            "linear_stack",
            "held-out logistic regression over confidence and witness features",
            _linear_stack_scores(rows, folds=folds, seed=seed, c=logistic_c),
        ),
    ]

    ablation_methods = {method.get("name"): method for method in ablation.get("methods", [])}
    for method_name in ABLATION_METHODS:
        method = ablation_methods.get(method_name)
        if not method:
            continue
        method_scores.append(
            (
                method_name,
                _ablation_description(method_name),
                _score_proxy_from_metrics(labels, method),
            )
        )
    ensemble_methods = {method.get("name"): method for method in (ensemble or {}).get("methods", [])}
    for report_name, method_name, description in [
        ("evidence_ensemble", "ensemble_evidence", "top-k witness route ensemble without confidence fusion"),
        ("ensemble_fused", "ensemble_fused", "top-k witness route ensemble fused with confidence"),
    ]:
        method = ensemble_methods.get(report_name)
        if not method:
            continue
        method_scores.append((method_name, description, _score_proxy_from_metrics(labels, method)))

    baseline_ap = average_precision(labels, method_scores[0][2])
    baseline_auroc = roc_auc(labels, method_scores[0][2])
    out = []
    for method_name, description, scores in method_scores:
        if method_name in ablation_methods:
            metrics = ablation_methods[method_name]
            ap = float(metrics.get("error_average_precision", 0.0))
            auroc = float(metrics.get("error_auroc", 0.0))
        elif method_name == "ensemble_evidence" and "evidence_ensemble" in ensemble_methods:
            metrics = ensemble_methods["evidence_ensemble"]
            ap = float(metrics.get("error_average_precision", 0.0))
            auroc = float(metrics.get("error_auroc", 0.0))
        elif method_name == "ensemble_fused" and "ensemble_fused" in ensemble_methods:
            metrics = ensemble_methods["ensemble_fused"]
            ap = float(metrics.get("error_average_precision", 0.0))
            auroc = float(metrics.get("error_auroc", 0.0))
        else:
            ap = average_precision(labels, scores)
            auroc = roc_auc(labels, scores)
        out.append(
            {
                "name": method_name,
                "description": description,
                "error_average_precision": ap,
                "error_auroc": auroc,
                "ap_delta_vs_confidence": ap - baseline_ap,
                "auroc_delta_vs_confidence": auroc - baseline_auroc,
            }
        )
    return out


def _score_proxy_from_metrics(labels: list[float], method: dict[str, Any]) -> list[float]:
    """Return a placeholder only when ablation metrics already contain AP/AUROC.

    The comparison report never uses these proxy scores for metric computation;
    keeping the shape avoids special cases in the method list.
    """

    return [0.0 for _ in labels]


def _layer_score(rows: list[dict[str, Any]], name: str) -> list[float]:
    return [float(row.get("layer_risks", {}).get(name, 0.0)) for row in rows]


def _witness_max(rows: list[dict[str, Any]]) -> list[float]:
    scores = []
    for row in rows:
        values = [float(value) for key, value in row.get("layer_risks", {}).items() if key != "original"]
        scores.append(max(values) if values else 0.0)
    return scores


def _late_positive_mean(rows: list[dict[str, Any]]) -> list[float]:
    configs = sorted({key for row in rows for key in row.get("layer_risks", {})}, key=_config_sort_key)
    positive = [key for key in configs if key.startswith("layer") and key.endswith("_positive")]
    if not positive:
        return [0.0 for _ in rows]
    late = positive[len(positive) // 2 :]
    out = []
    for row in rows:
        values = [float(row.get("layer_risks", {}).get(key, 0.0)) for key in late]
        out.append(sum(values) / len(values) if values else 0.0)
    return out


def _linear_stack_scores(rows: list[dict[str, Any]], *, folds: int, seed: int, c: float) -> list[float]:
    labels = np.asarray([float(row.get("error", 0.0)) for row in rows], dtype=np.float64)
    feature_names = ["confidence_risk"] + sorted(
        {key for row in rows for key in row.get("layer_risks", {})},
        key=_config_sort_key,
    )
    matrix = np.asarray([_feature_vector(row, feature_names) for row in rows], dtype=np.float64)
    scores = np.zeros(len(rows), dtype=np.float64)
    for fold in range(int(folds)):
        train = []
        test = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test if bucket == fold else train).append(index)
        if not train or not test or len(set(labels[train].tolist())) < 2:
            scores[test] = matrix[test, 0]
            continue
        train_x = matrix[train]
        test_x = matrix[test]
        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        std[std < 1e-8] = 1.0
        train_x = (train_x - mean) / std
        test_x = (test_x - mean) / std
        model = LogisticRegression(
            C=float(c),
            class_weight="balanced",
            max_iter=500,
            solver="liblinear",
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(train_x, labels[train].astype(int))
        scores[test] = model.predict_proba(test_x)[:, 1]
    return scores.tolist()


def _feature_vector(row: dict[str, Any], feature_names: list[str]) -> list[float]:
    layer_risks = row.get("layer_risks", {})
    values = []
    for name in feature_names:
        if name == "confidence_risk":
            values.append(float(row.get("confidence_risk", 0.0)))
        else:
            values.append(float(layer_risks.get(name, 0.0)))
    return values


def _summary_rows(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for group in groups:
        methods = {method["name"]: method for method in group["methods"]}
        confidence = methods.get("confidence", {})
        final = methods.get("ensemble_fused", methods.get("stability_gated_fused", {}))
        final_name = "ensemble_fused" if "ensemble_fused" in methods else "stability_gated_fused"
        best_non_final = max(
            (method for method in group["methods"] if method["name"] != final_name),
            key=lambda method: method.get("error_average_precision", -math.inf),
            default={},
        )
        rows.append(
            {
                "name": group["name"],
                "num_samples": group["num_samples"],
                "error_rate": group["error_rate"],
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "final_method": final_name,
                "final_ap": final.get("error_average_precision", 0.0),
                "final_ap_delta": final.get("ap_delta_vs_confidence", 0.0),
                "best_non_final": best_non_final.get("name", ""),
                "best_non_final_ap": best_non_final.get("error_average_precision", 0.0),
                "final_minus_best_non_final_ap": final.get("error_average_precision", 0.0)
                - best_non_final.get("error_average_precision", 0.0),
            }
        )
    return rows


def _comparison_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# QWDC Comparison Baselines",
        "",
        f"- Folds: {report.get('folds')}",
        f"- Seed: {report.get('seed')}",
        f"- Logistic C: {report.get('logistic_c')}",
        "",
        "## Summary",
        "",
        "| Run | n | Error rate | Confidence AP | Final | Final AP | Final ΔAP | Best non-final | Best non-final AP | Final - best |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in report.get("summary", []):
        lines.append(
            "| {name} | {num_samples} | {error_rate:.3f} | {confidence_ap:.3f} | `{final_method}` | {final_ap:.3f} | "
            "{final_ap_delta:+.3f} | {best_non_final} | {best_non_final_ap:.3f} | "
            "{final_minus_best_non_final_ap:+.3f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Full Comparison",
            "",
            "| Run | Method | AP | ΔAP | AUROC | ΔAUROC | Description |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for group in report.get("groups", []):
        for method in group.get("methods", []):
            lines.append(
                "| {run} | `{name}` | {ap:.3f} | {dap:+.3f} | {auroc:.3f} | {dauroc:+.3f} | {desc} |".format(
                    run=group["name"],
                    name=method["name"],
                    ap=method["error_average_precision"],
                    dap=method["ap_delta_vs_confidence"],
                    auroc=method["error_auroc"],
                    dauroc=method["auroc_delta_vs_confidence"],
                    desc=method["description"],
                )
            )
    lines.extend(
        [
            "",
            "## Method Notes",
            "",
            "- `confidence`: negative candidate logit margin.",
            "- `original_qwdc_scalar`: the initial scalar QWDC score before route selection.",
            "- `witness_max`: no-label baseline that flags a sample if any witness route has high risk.",
            "- `late_positive_mean`: no-label baseline that averages positive witness routes in later layers.",
            "- `linear_stack`: held-out logistic regression over confidence plus all witness route features.",
            "- `qwdc_selected_fused`: train-fold selected witness route, fused with confidence.",
            "- `fused_selected_fused`: train-fold route selected directly by fused risk, without stability gate.",
            "- `stability_gated_fused`: final method.",
            "- `ensemble_evidence`: top-k route ensemble before confidence fusion.",
            "- `ensemble_fused`: top-k route ensemble fused with confidence; used as final when ensemble reports are provided.",
            "",
        ]
    )
    return "\n".join(lines)


def _ablation_description(name: str) -> str:
    return {
        "qwdc_selected_fused": "held-out route selected by witness risk, fused with confidence",
        "fused_selected_fused": "held-out route selected by fused risk, no stability gate",
        "stability_gated_fused": "final stability-gated evidence portfolio",
    }.get(name, name)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
