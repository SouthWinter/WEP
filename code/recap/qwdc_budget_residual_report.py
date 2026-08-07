"""Summary report for budget-aware residual reranking."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_REPORTS = (
    ("top1", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1.json"),
    ("top1", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1.json"),
    ("top1", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1.json"),
    ("top5", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top5_apfloor0.json"),
    ("top5", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top5_apfloor0.json"),
    ("top5", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top5_apfloor0.json"),
    ("top1_gain010", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010.json"),
    ("top1_gain010", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010.json"),
    ("top1_gain010", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010.json"),
    ("pred_gain005", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain005_pred.json"),
    ("pred_gain005", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain005_pred.json"),
    ("pred_gain005", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain005_pred.json"),
    ("pred_gain010", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010_pred.json"),
    ("pred_gain010", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010_pred.json"),
    ("pred_gain010", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_pred.json"),
    ("guardtarget005", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010_guardtarget005.json"),
    ("guardtarget005", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010_guardtarget005.json"),
    ("guardtarget005", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_guardtarget005.json"),
    ("guardtarget010", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010_guardtarget010.json"),
    ("guardtarget010", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010_guardtarget010.json"),
    ("guardtarget010", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_guardtarget010.json"),
    ("penalty025", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010_penalty025.json"),
    ("penalty025", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010_penalty025.json"),
    ("penalty025", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_penalty025.json"),
    ("penalty050", "AMBER-D", "runs/qwdc_amber_d_qwen/budget_residual_top1_gain010_penalty050.json"),
    ("penalty050", "VSR", "runs/qwdc_all_layer_scores_full/budget_residual_top1_gain010_penalty050.json"),
    ("penalty050", "POPE", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_penalty050.json"),
)


def build_budget_residual_report(
    *,
    output_dir: str | Path,
    reports: list[tuple[str, str, str | Path]] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    specs = reports or _existing_defaults()
    rows = [_row(variant, dataset, Path(path)) for variant, dataset, path in specs]
    slice_rows = _slice_rows(specs)
    dual_rows = _dual_rows(specs)
    csv_path = output / "budget_residual_summary.csv"
    md_path = output / "budget_residual_summary.md"
    slice_csv_path = output / "budget_residual_slice_summary.csv"
    slice_md_path = output / "budget_residual_slice_summary.md"
    dual_csv_path = output / "budget_residual_dual_risk_summary.csv"
    dual_md_path = output / "budget_residual_dual_risk_summary.md"
    _write_csv(csv_path, rows)
    _write_csv(slice_csv_path, slice_rows)
    _write_csv(dual_csv_path, dual_rows)
    md_path.write_text(_markdown(rows), encoding="utf-8")
    slice_md_path.write_text(_slice_markdown(slice_rows), encoding="utf-8")
    dual_md_path.write_text(_dual_markdown(dual_rows), encoding="utf-8")
    return {
        "summary_csv": str(csv_path),
        "summary_md": str(md_path),
        "slice_csv": str(slice_csv_path),
        "slice_md": str(slice_md_path),
        "dual_csv": str(dual_csv_path),
        "dual_md": str(dual_md_path),
        "num_rows": len(rows),
        "num_slice_rows": len(slice_rows),
        "num_dual_rows": len(dual_rows),
    }


def _existing_defaults() -> list[tuple[str, str, str]]:
    return [(variant, dataset, path) for variant, dataset, path in DEFAULT_REPORTS if Path(path).exists()]


def _row(variant: str, dataset: str, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    base = report["base"]
    residual = report["residual"]
    return {
        "variant": variant,
        "dataset": dataset,
        "path": str(path),
        "selection_metric": report.get("selection_metric", ""),
        "min_train_metric_gain": float(report.get("min_train_metric_gain", 0.0)),
        "residual_group_field": report.get("residual_group_field", ""),
        "guard_slice_field": report.get("guard_slice_field", ""),
        "max_guard_slice_metric_loss": float(report.get("max_guard_slice_metric_loss", 1.0)),
        "guard_slice_loss_penalty": float(report.get("guard_slice_loss_penalty", 0.0)),
        "selection_counts": ";".join(f"{row['value']}={row['count']}" for row in report.get("selection_counts", [])),
        "base_ap": base["error_average_precision"],
        "residual_ap": residual["error_average_precision"],
        "ap_delta": residual["error_average_precision"] - base["error_average_precision"],
        "base_p1": _precision_at(base, 0.01),
        "residual_p1": _precision_at(residual, 0.01),
        "p1_delta": _precision_at(residual, 0.01) - _precision_at(base, 0.01),
        "base_p5": _precision_at(base, 0.05),
        "residual_p5": _precision_at(residual, 0.05),
        "p5_delta": _precision_at(residual, 0.05) - _precision_at(base, 0.05),
        "base_p10": _precision_at(base, 0.10),
        "residual_p10": _precision_at(residual, 0.10),
        "p10_delta": _precision_at(residual, 0.10) - _precision_at(base, 0.10),
    }


def _slice_rows(specs: list[tuple[str, str, str | Path]]) -> list[dict[str, Any]]:
    rows = []
    for variant, dataset, path in specs:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in report.get("slice_breakdown", []):
            rows.append({"variant": variant, "dataset": dataset, "path": str(path), **row})
    return rows


def _dual_rows(specs: list[tuple[str, str, str | Path]]) -> list[dict[str, Any]]:
    rows = []
    for variant, dataset, path in specs:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in _report_dual_rows(report):
            rows.append({"variant": variant, "dataset": dataset, "path": str(path), **row})
    return rows


def _report_dual_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(report.get("dual_risk_breakdown", []))
    if rows:
        return rows
    out = []
    for row in report.get("slice_breakdown", []):
        if row.get("slice_type") != "target_answer":
            continue
        value = str(row.get("slice_value", "")).lower()
        if value == "yes":
            out.append({"risk_type": "omission_or_false_negative", **row})
        elif value == "no":
            out.append({"risk_type": "fabrication_or_false_positive", **row})
    return out


def _precision_at(method: dict[str, Any], budget: float) -> float:
    for item in method.get("top_risk", []):
        if abs(float(item.get("budget", -1.0)) - budget) < 1e-8:
            return float(item.get("precision", 0.0))
    return 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Budget-Aware Residual Reranking",
        "",
        "| variant | dataset | AP delta | P@1 delta | P@5 delta | P@10 delta | selected |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['dataset']} | {row['ap_delta']:+.4f} | {row['p1_delta']:+.4f} | "
            f"{row['p5_delta']:+.4f} | {row['p10_delta']:+.4f} | {row['selection_counts']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Deltas are residual minus consistency-guarded polarity.",
            "- `top1_gain010` uses a training-fold metric-gain gate of 0.1; it is the current guarded specialist.",
            "- `pred_gain005` is the current polarity-aware compromise: smaller POPE P@1 gain, much smaller target=no loss.",
            "- `guardtarget005` is too conservative; `guardtarget010` still leaves substantial target=no loss.",
            "- Soft penalties (`penalty025/050`) form intermediate points but do not remove the fabrication-side loss.",
            "- See `budget_residual_dual_risk_summary.md` for omission/fabrication risk split.",
        ]
    )
    return "\n".join(lines)


def _slice_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "# Budget Residual Slice Breakdown\n\n_No slice rows._"
    top = sorted(
        [row for row in rows if float(row.get("residual_p1_delta", 0.0)) > 0.0],
        key=lambda row: float(row.get("residual_p1_delta", 0.0)),
        reverse=True,
    )[:20]
    bottom = sorted(
        [row for row in rows if float(row.get("residual_p1_delta", 0.0)) < 0.0],
        key=lambda row: float(row.get("residual_p1_delta", 0.0)),
    )[:12]
    lines = [
        "# Budget Residual Slice Breakdown",
        "",
        "## Largest P@1 Gains",
        "",
        _slice_table(top),
        "",
        "## Largest P@1 Losses",
        "",
        _slice_table(bottom),
    ]
    return "\n".join(lines)


def _slice_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| variant | dataset | slice | n | err | AP delta | P@1 delta | P@5 delta | P@10 delta |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['dataset']} | {row['slice_type']}={row['slice_value']} | "
            f"{int(row['num_samples'])} | {float(row['error_rate']):.4f} | "
            f"{float(row.get('residual_ap_delta', 0.0)):+.4f} | {float(row.get('residual_p1_delta', 0.0)):+.4f} | "
            f"{float(row.get('residual_p5_delta', 0.0)):+.4f} | {float(row.get('residual_p10_delta', 0.0)):+.4f} |"
        )
    return "\n".join(lines)


def _dual_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "# Budget Residual Dual-Risk Breakdown\n\n_No dual-risk rows._"
    preferred = [
        row
        for row in rows
        if row.get("dataset") == "POPE"
        and row.get("risk_type") in {"omission_or_false_negative", "fabrication_or_false_positive"}
    ]
    rows = preferred or rows
    lines = [
        "# Budget Residual Dual-Risk Breakdown",
        "",
        "| variant | dataset | risk | n | err | AP delta | P@1 delta | P@5 delta | P@10 delta |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['dataset']} | {row['risk_type']} | "
            f"{int(row['num_samples'])} | {float(row['error_rate']):.4f} | "
            f"{float(row.get('residual_ap_delta', 0.0)):+.4f} | {float(row.get('residual_p1_delta', 0.0)):+.4f} | "
            f"{float(row.get('residual_p5_delta', 0.0)):+.4f} | {float(row.get('residual_p10_delta', 0.0)):+.4f} |"
        )
    return "\n".join(lines)
