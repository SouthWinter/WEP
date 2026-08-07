"""Sanity checks for stability-gated evidence portfolios."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_global_fused_portfolio import (
    _combine_standardized,
    _delta,
    _full_risk_metrics,
    _portfolio_summary,
    _risk_for_config,
    _split_fold,
    stability_gated_portfolio_analysis,
)
from recap.qwdc_witness_route import read_feature_rows, write_report


def stability_gated_portfolio_sanity(
    rows: list[dict[str, Any]],
    *,
    modes: Sequence[str] = ("evidence_shuffle", "label_shuffle", "confidence_shuffle"),
    repeats: int = 50,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    stability_min_top_share: float = 0.8,
    fixed_real_route: bool = True,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    real_report = stability_gated_portfolio_analysis(
        usable,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        stability_min_top_share=stability_min_top_share,
    )
    real_summary = _portfolio_summary(real_report)
    rng = random.Random(seed)
    mode_reports = []
    for mode in modes:
        trials = []
        for repeat in range(int(repeats)):
            trial_rng = random.Random(rng.randrange(2**63))
            shuffled = _shuffled_rows(usable, mode=str(mode), rng=trial_rng)
            if fixed_real_route:
                report = _score_fixed_real_routes(
                    shuffled,
                    real_report=real_report,
                    folds=folds,
                    seed=seed,
                    review_budgets=review_budgets,
                )
            else:
                report = stability_gated_portfolio_analysis(
                    shuffled,
                    betas=betas,
                    folds=folds,
                    seed=seed,
                    selection_metric=selection_metric,
                    review_budgets=review_budgets,
                    stability_min_top_share=stability_min_top_share,
                )
            summary = _portfolio_summary(report)
            trials.append(
                {
                    "repeat": repeat,
                    "confidence_ap": summary["confidence_ap"],
                    "fused_ap": summary["fused_ap"],
                    "ap_delta": summary["ap_delta"],
                    "confidence_auroc": summary["confidence_auroc"],
                    "fused_auroc": summary["fused_auroc"],
                    "auroc_delta": summary["auroc_delta"],
                    "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", report.get("portfolio", "")),
                    "fused_selection_top_share": report.get("stability_gate", {}).get("fused_selection_top_share", 0.0),
                }
            )
        mode_reports.append(_summarize_trials(str(mode), trials, real_summary))
    return {
        "num_samples": len(usable),
        "repeats": int(repeats),
        "seed": int(seed),
        "folds": int(folds),
        "selection_metric": selection_metric,
        "stability_min_top_share": float(stability_min_top_share),
        "fixed_real_route": bool(fixed_real_route),
        "real": {
            **real_summary,
            "selected_portfolio": real_report.get("stability_gate", {}).get("selected_portfolio", real_report.get("portfolio", "")),
            "fused_selection_top_share": real_report.get("stability_gate", {}).get("fused_selection_top_share", 0.0),
            "selection_counts": real_report.get("selection_counts", []),
            "beta_counts": real_report.get("beta_counts", []),
        },
        "sanity": mode_reports,
    }


def run_stability_gated_portfolio_sanity(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = stability_gated_portfolio_sanity(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_sanity_markdown(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        real = report.get("real", {})
        for sanity in report.get("sanity", []):
            rows.append(
                {
                    "name": name,
                    "mode": sanity.get("mode", ""),
                    "num_samples": report.get("num_samples", 0),
                    "real_ap_delta": real.get("ap_delta", 0.0),
                    "null_ap_delta_mean": sanity.get("ap_delta", {}).get("mean", 0.0),
                    "null_ap_delta_ci95": sanity.get("ap_delta", {}).get("ci95", [0.0, 0.0]),
                    "ap_p_ge_real": sanity.get("ap_delta", {}).get("p_ge_real", 1.0),
                    "real_auroc_delta": real.get("auroc_delta", 0.0),
                    "null_auroc_delta_mean": sanity.get("auroc_delta", {}).get("mean", 0.0),
                    "null_auroc_delta_ci95": sanity.get("auroc_delta", {}).get("ci95", [0.0, 0.0]),
                    "auroc_p_ge_real": sanity.get("auroc_delta", {}).get("p_ge_real", 1.0),
                    "report": str(path),
                }
            )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_sanity_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def _shuffled_rows(rows: list[dict[str, Any]], *, mode: str, rng: random.Random) -> list[dict[str, Any]]:
    copied = [_copy_feature_row(row) for row in rows]
    if mode == "evidence_shuffle":
        risks = [dict(row.get("layer_risks", {})) for row in copied]
        rng.shuffle(risks)
        for row, layer_risks in zip(copied, risks):
            row["layer_risks"] = layer_risks
        return copied
    if mode == "label_shuffle":
        errors = [float(row.get("error", 0.0)) for row in copied]
        rng.shuffle(errors)
        for row, error in zip(copied, errors):
            row["error"] = float(error)
            row["correct"] = bool(error <= 0.0)
        return copied
    if mode == "confidence_shuffle":
        confidence = [float(row.get("confidence_risk", 0.0)) for row in copied]
        rng.shuffle(confidence)
        for row, risk in zip(copied, confidence):
            row["confidence_risk"] = float(risk)
            row["confidence_margin"] = -float(risk)
        return copied
    raise ValueError(f"Unknown sanity mode: {mode}")


def _score_fixed_real_routes(
    rows: list[dict[str, Any]],
    *,
    real_report: dict[str, Any],
    folds: int,
    seed: int,
    review_budgets: Sequence[float],
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    route_by_fold = {int(row.get("fold", fold)): row for fold, row in enumerate(real_report.get("folds", []))}
    folds_out = []
    for fold in range(int(folds)):
        route = route_by_fold.get(fold)
        if route is None:
            continue
        config = str(route["selected_config"])
        beta = float(route["selected_beta"])
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        train_conf = [confidence[index] for index in train_indices]
        train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
        test_conf = [confidence[index] for index in test_indices]
        test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = config
            selected_beta[index] = beta
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **route})

    confidence_report = {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)}
    qwdc_report = {"name": "qwdc", **_full_risk_metrics(labels, qwdc, review_budgets=review_budgets)}
    fused_report = {"name": "fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)}
    return {
        "num_samples": len(rows),
        "portfolio": "fixed_real_route_sanity",
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "fold_count": int(folds),
        "folds": folds_out,
        "methods": [confidence_report, qwdc_report, fused_report],
        "fusion_minus_confidence": _delta(confidence_report, fused_report),
        "stability_gate": {
            "selected_portfolio": "fixed_real_route_sanity",
            "fused_selection_top_share": real_report.get("stability_gate", {}).get("fused_selection_top_share", 0.0),
        },
    }


def _copy_feature_row(row: dict[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    copied["layer_risks"] = dict(row.get("layer_risks", {}))
    return copied


def _summarize_trials(mode: str, trials: list[dict[str, Any]], real: dict[str, Any]) -> dict[str, Any]:
    selected_counts: dict[str, int] = {}
    for trial in trials:
        key = str(trial.get("selected_portfolio", ""))
        selected_counts[key] = selected_counts.get(key, 0) + 1
    return {
        "mode": mode,
        "num_trials": len(trials),
        "confidence_ap": _value_summary([float(trial["confidence_ap"]) for trial in trials], real.get("confidence_ap", 0.0)),
        "fused_ap": _value_summary([float(trial["fused_ap"]) for trial in trials], real.get("fused_ap", 0.0)),
        "ap_delta": _value_summary([float(trial["ap_delta"]) for trial in trials], real.get("ap_delta", 0.0)),
        "confidence_auroc": _value_summary([float(trial["confidence_auroc"]) for trial in trials], real.get("confidence_auroc", 0.0)),
        "fused_auroc": _value_summary([float(trial["fused_auroc"]) for trial in trials], real.get("fused_auroc", 0.0)),
        "auroc_delta": _value_summary([float(trial["auroc_delta"]) for trial in trials], real.get("auroc_delta", 0.0)),
        "selected_portfolio_counts": [
            {"value": key, "count": selected_counts[key]} for key in sorted(selected_counts, key=lambda item: (-selected_counts[item], item))
        ],
    }


def _value_summary(values: list[float], real_value: float) -> dict[str, Any]:
    if not values:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "min": 0.0, "max": 0.0, "p_ge_real": 1.0}
    ordered = sorted(values)
    ge_count = sum(value >= float(real_value) for value in values)
    return {
        "mean": sum(values) / len(values),
        "ci95": [ordered[int(0.025 * len(ordered))], ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]],
        "min": ordered[0],
        "max": ordered[-1],
        "p_ge_real": (ge_count + 1.0) / (len(values) + 1.0),
    }


def _sanity_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Stability-Gated Portfolio Sanity Checks", ""]
    lines.append(
        "| Dataset | Mode | n | Real AP delta | Null AP delta mean | Null AP delta CI95 | p(null>=real) | "
        "Real AUROC delta | Null AUROC delta mean | Null AUROC delta CI95 |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |")
    for row in rows:
        ap_ci = row["null_ap_delta_ci95"]
        auroc_ci = row["null_auroc_delta_ci95"]
        lines.append(
            f"| {row['name']} | {row['mode']} | {int(row['num_samples'])} | "
            f"{float(row['real_ap_delta']):+.4f} | {float(row['null_ap_delta_mean']):+.4f} | "
            f"[{float(ap_ci[0]):+.4f}, {float(ap_ci[1]):+.4f}] | {float(row['ap_p_ge_real']):.4f} | "
            f"{float(row['real_auroc_delta']):+.4f} | {float(row['null_auroc_delta_mean']):+.4f} | "
            f"[{float(auroc_ci[0]):+.4f}, {float(auroc_ci[1]):+.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)
