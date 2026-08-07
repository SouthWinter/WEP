"""Paper-facing frontier reports for QWDC method variants."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_SPECS = (
    # AMBER-D
    ("AMBER-D", "confidence", "general", "runs/qwdc_amber_d_qwen/polarity_bucket_guard_top10.json", "consistent", "confidence"),
    ("AMBER-D", "strong_base", "general", "runs/qwdc_amber_d_qwen/polarity_bucket_guard_top10.json", "consistent", "fused"),
    ("AMBER-D", "residual_aggressive", "residual", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010.json", "residual", ""),
    ("AMBER-D", "residual_pred_guard", "residual", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain005_pred.json", "residual", ""),
    ("AMBER-D", "answer_contrast_specialist", "answer_contrast", "runs/qwdc_amber_d_qwen/answer_contrast_dual_queue_top10.json", "methods", "fused"),
    ("AMBER-D", "answer_contrast_portfolio", "answer_contrast", "runs/qwdc_amber_d_qwen/answer_contrast_hybrid_top10.json", "portfolio", ""),
    # VSR
    ("VSR", "confidence", "general", "runs/qwdc_all_layer_scores_full/polarity_bucket_guard_top10.json", "consistent", "confidence"),
    ("VSR", "strong_base", "general", "runs/qwdc_all_layer_scores_full/polarity_bucket_guard_top10.json", "consistent", "fused"),
    ("VSR", "residual_aggressive", "residual", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010.json", "residual", ""),
    ("VSR", "residual_pred_guard", "residual", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain005_pred.json", "residual", ""),
    ("VSR", "answer_contrast_specialist", "answer_contrast", "runs/qwdc_all_layer_scores_full/answer_contrast_dual_queue_top10.json", "methods", "fused"),
    ("VSR", "answer_contrast_portfolio", "answer_contrast", "runs/qwdc_all_layer_scores_full/answer_contrast_hybrid_top10.json", "portfolio", ""),
    # POPE
    ("POPE", "confidence", "general", "runs/qwdc_pope_qwen_balanced/polarity_bucket_guard_top10.json", "consistent", "confidence"),
    ("POPE", "strong_base", "general", "runs/qwdc_pope_qwen_balanced/polarity_bucket_guard_top10.json", "consistent", "fused"),
    ("POPE", "residual_aggressive", "residual", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010.json", "residual", ""),
    ("POPE", "residual_pred_guard", "residual", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain005_pred.json", "residual", ""),
    ("POPE", "deploy_guard", "deployable", "runs/qwdc_pope_qwen_balanced/dual_risk_router_fabloss005.json", "router", ""),
    ("POPE", "answer_contrast_specialist", "answer_contrast", "runs/qwdc_pope_qwen_balanced/answer_contrast_dual_queue_top10.json", "methods", "fused"),
    ("POPE", "answer_contrast_portfolio", "answer_contrast", "runs/qwdc_pope_qwen_balanced/answer_contrast_hybrid_top10.json", "portfolio", ""),
    ("POPE", "candidate_layer_specialist", "answer_contrast", "runs/qwdc_pope_candidate_layer_full/candidate_contrast_hybrid_top10_qwdc.json", "specialist", ""),
    ("POPE", "candidate_layer_hybrid", "answer_contrast", "runs/qwdc_pope_candidate_layer_full/candidate_contrast_hybrid_top10_qwdc.json", "hybrid", ""),
)


def build_method_frontier_report(
    *,
    output_dir: str | Path,
    specs: list[tuple[str, str, str, str | Path, str, str]] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(specs or list(DEFAULT_SPECS))
    _add_strong_base_deltas(rows)
    frontier_rows = _frontier_rows(rows)
    method_csv = output / "method_frontier_methods.csv"
    frontier_csv = output / "method_frontier_selected.csv"
    markdown = output / "QWDC_METHOD_FRONTIER.md"
    _write_csv(method_csv, rows)
    _write_csv(frontier_csv, frontier_rows)
    markdown.write_text(_markdown(rows, frontier_rows), encoding="utf-8")
    return {
        "method_csv": str(method_csv),
        "frontier_csv": str(frontier_csv),
        "summary_md": str(markdown),
        "num_methods": len(rows),
        "num_frontier_rows": len(frontier_rows),
    }


def _load_rows(specs: list[tuple[str, str, str, str | Path, str, str]]) -> list[dict[str, Any]]:
    rows = []
    for dataset, variant, family, path, section, method_name in specs:
        source = Path(path)
        if not source.exists():
            continue
        report = json.loads(source.read_text(encoding="utf-8"))
        metrics = _extract_metrics(report, section=section, method_name=method_name)
        if not metrics:
            continue
        row = {
            "dataset": dataset,
            "variant": variant,
            "family": family,
            "section": section,
            "method": method_name,
            "source": str(path),
            "ap": _float(metrics.get("error_average_precision")),
            "auroc": _float(metrics.get("error_auroc")),
            "p1": _precision_at(metrics, 0.01),
            "p5": _precision_at(metrics, 0.05),
            "p10": _precision_at(metrics, 0.10),
            "p20": _precision_at(metrics, 0.20),
            "p30": _precision_at(metrics, 0.30),
        }
        row.update(_dual_risk_summary(report, section=section, method_name=method_name))
        rows.append(row)
    return rows


def _extract_metrics(report: dict[str, Any], *, section: str, method_name: str) -> dict[str, Any] | None:
    if section == "methods":
        return _method_from_list(report.get("methods", []), method_name)
    block = report.get(section)
    if not isinstance(block, dict):
        return None
    if "methods" in block:
        return _method_from_list(block.get("methods", []), method_name)
    return block


def _method_from_list(methods: list[dict[str, Any]], method_name: str) -> dict[str, Any] | None:
    for method in methods:
        if str(method.get("name", "")) == str(method_name):
            return method
    return None


def _precision_at(metrics: dict[str, Any], budget: float) -> float:
    for row in metrics.get("top_risk", []):
        if abs(float(row.get("budget", -1.0)) - float(budget)) < 1e-9:
            return _float(row.get("precision"))
    return 0.0


def _dual_risk_summary(report: dict[str, Any], *, section: str, method_name: str) -> dict[str, float]:
    out: dict[str, float] = {}
    mode = _dual_delta_mode(section, method_name)
    if not mode:
        return out
    prefix = "bucket" if mode == "bucket" else "residual"
    for row in report.get("dual_risk_breakdown", []):
        risk = str(row.get("risk_type", ""))
        short = "omission" if risk == "omission_or_false_negative" else "fabrication" if risk == "fabrication_or_false_positive" else ""
        if not short:
            continue
        out[f"{short}_ap_delta"] = _float(row.get(f"{prefix}_ap_delta"))
        out[f"{short}_p1_delta"] = _float(row.get(f"{prefix}_p1_delta"))
        out[f"{short}_p5_delta"] = _float(row.get(f"{prefix}_p5_delta"))
        out[f"{short}_p10_delta"] = _float(row.get(f"{prefix}_p10_delta"))
    return out


def _dual_delta_mode(section: str, method_name: str) -> str:
    if section == "methods":
        return "residual" if method_name == "fused" else "bucket" if method_name == "answer_contrast_dual_queue" else ""
    if section in {"residual", "router", "hybrid", "portfolio"}:
        return "residual"
    if section == "specialist":
        return "bucket"
    return ""


def _add_strong_base_deltas(rows: list[dict[str, Any]]) -> None:
    baselines = {row["dataset"]: row for row in rows if row["variant"] == "strong_base"}
    for row in rows:
        base = baselines.get(row["dataset"])
        for key in ("ap", "auroc", "p1", "p5", "p10", "p20", "p30"):
            row[f"{key}_vs_strong_base"] = _float(row.get(key)) - _float(base.get(key)) if base else 0.0


def _frontier_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    objectives = [
        ("best_ap", "ap"),
        ("best_p1", "p1"),
        ("best_p5", "p5"),
        ("best_p10", "p10"),
        ("best_p1_with_ap_loss_le_0.005", "p1"),
        ("best_p1_with_p5_loss_le_0.05", "p1"),
        ("best_p1_with_no_fabrication_p1_loss", "p1"),
        ("best_p1_with_fabrication_p1_loss_le_0.1", "p1"),
        ("best_ap_with_no_fabrication_p1_loss", "ap"),
    ]
    for dataset in sorted({row["dataset"] for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        base = next((row for row in dataset_rows if row["variant"] == "strong_base"), None)
        for objective, key in objectives:
            candidates = list(dataset_rows)
            if objective.endswith("ap_loss_le_0.005") and base:
                candidates = [row for row in candidates if _float(row["ap"]) >= _float(base["ap"]) - 0.005]
            if objective.endswith("p5_loss_le_0.05") and base:
                candidates = [row for row in candidates if _float(row["p5"]) >= _float(base["p5"]) - 0.05]
            if objective.endswith("no_fabrication_p1_loss"):
                candidates = [row for row in candidates if _float(row.get("fabrication_p1_delta")) >= 0.0]
            if objective.endswith("fabrication_p1_loss_le_0.1"):
                candidates = [row for row in candidates if _float(row.get("fabrication_p1_delta")) >= -0.1]
            if not candidates:
                continue
            selected = max(candidates, key=lambda row: (_float(row[key]), _float(row["ap"]), row["variant"]))
            out.append({"objective": objective, **selected})
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict[str, Any]], frontier_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# QWDC Method Frontier",
        "",
        "## Methods",
        "",
        "| dataset | variant | family | AP | AP vs base | P@1 | P@1 vs base | P@5 | P@10 | omission P@1 delta | fabrication P@1 delta |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: (item["dataset"], item["family"], item["variant"])):
        lines.append(
            f"| {row['dataset']} | {row['variant']} | {row['family']} | {_fmt(row['ap'])} | {_fmt(row['ap_vs_strong_base'])} | "
            f"{_fmt(row['p1'])} | {_fmt(row['p1_vs_strong_base'])} | {_fmt(row['p5'])} | {_fmt(row['p10'])} | "
            f"{_fmt(row.get('omission_p1_delta'))} | {_fmt(row.get('fabrication_p1_delta'))} |"
        )
    lines.extend(
        [
            "",
            "## Frontier Picks",
            "",
            "| dataset | objective | selected variant | family | AP vs base | P@1 vs base | P@5 vs base | P@10 vs base |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in frontier_rows:
        lines.append(
            f"| {row['dataset']} | {row['objective']} | {row['variant']} | {row['family']} | "
            f"{_fmt(row['ap_vs_strong_base'])} | {_fmt(row['p1_vs_strong_base'])} | "
            f"{_fmt(row['p5_vs_strong_base'])} | {_fmt(row['p10_vs_strong_base'])} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- `strong_base` is the consistency-guarded polarity route.",
            "- Positive `vs base` values mean improvement over that strong route, not over raw confidence.",
            "- Dual-risk deltas are available only for reports that expose held-out slice breakdowns.",
        ]
    )
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    return f"{_float(value):+.4f}" if value is not None else ""


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
