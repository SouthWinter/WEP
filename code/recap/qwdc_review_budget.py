"""Review-budget summaries for portfolio risk reports."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Sequence


DEFAULT_FINAL_METHODS = ("stability_gated_fused", "fused")
DEFAULT_BUDGETS_FOR_TABLE = (0.01, 0.05, 0.10)


def build_review_budget_report(
    report_paths: Sequence[tuple[str, str | Path]],
    *,
    final_methods: Sequence[str] = DEFAULT_FINAL_METHODS,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence")
        final_name, final = _first_method(methods, final_methods)
        if confidence is None or final is None:
            raise ValueError(f"{path} must contain confidence and one of {list(final_methods)}")
        confidence_by_budget = _top_risk_by_budget(confidence)
        final_by_budget = _top_risk_by_budget(final)
        model, dataset = _split_name(name)
        error_rate = float(report.get("error_rate", 0.0))
        for budget in sorted(set(confidence_by_budget) & set(final_by_budget)):
            base = confidence_by_budget[budget]
            method = final_by_budget[budget]
            confidence_precision = float(base["precision"])
            final_precision = float(method["precision"])
            confidence_recall = float(base["recall"])
            final_recall = float(method["recall"])
            rows.append(
                {
                    "name": name,
                    "model": model,
                    "dataset": dataset,
                    "report": str(path),
                    "final_method": final_name,
                    "budget": float(budget),
                    "num_reviewed": int(method["num_reviewed"]),
                    "error_rate": error_rate,
                    "confidence_precision": confidence_precision,
                    "method_precision": final_precision,
                    "precision_delta": final_precision - confidence_precision,
                    "confidence_recall": confidence_recall,
                    "method_recall": final_recall,
                    "recall_delta": final_recall - confidence_recall,
                    "confidence_enrichment": confidence_precision / error_rate if error_rate > 0 else 0.0,
                    "method_enrichment": final_precision / error_rate if error_rate > 0 else 0.0,
                }
            )
    return {
        "rows": rows,
        "num_reports": len(report_paths),
        "budgets": sorted({float(row["budget"]) for row in rows}),
        "final_methods": list(final_methods),
    }


def write_review_budget_report(
    report_paths: Sequence[tuple[str, str | Path]],
    output_path: str | Path,
    *,
    final_methods: Sequence[str] = DEFAULT_FINAL_METHODS,
) -> dict[str, Any]:
    report = build_review_budget_report(report_paths, final_methods=final_methods)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix(".csv")
    json_path = output.with_suffix(".json")
    svg_path = output.with_suffix(".svg")
    output.write_text(_markdown(report["rows"]), encoding="utf-8")
    _write_csv(csv_path, report["rows"])
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    svg_path.write_text(_precision_delta_svg(report["rows"]), encoding="utf-8")
    return {"summary": str(output), "csv": str(csv_path), "json": str(json_path), "svg": str(svg_path), **report}


def _first_method(methods: dict[str, dict[str, Any]], names: Sequence[str]) -> tuple[str, dict[str, Any] | None]:
    for name in names:
        if name in methods:
            return name, methods[name]
    return "", None


def _top_risk_by_budget(method: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {round(float(row["budget"]), 8): row for row in method.get("top_risk", [])}


def _split_name(name: str) -> tuple[str, str]:
    if "-" not in name:
        return name, ""
    model, dataset = name.split("-", 1)
    return model, dataset


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "model",
        "dataset",
        "budget",
        "num_reviewed",
        "error_rate",
        "confidence_precision",
        "method_precision",
        "precision_delta",
        "confidence_recall",
        "method_recall",
        "recall_delta",
        "confidence_enrichment",
        "method_enrichment",
        "final_method",
        "report",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fields} for row in rows])


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Review-Budget Risk Curves", ""]
    lines.append("Precision/recall are measured among the highest-risk samples selected for review.")
    lines.append("")
    lines.append("| Dataset | Budget | Reviewed | Conf P | Method P | P delta | Conf R | Method R | R delta | Method enrichment |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        if not _is_summary_budget(float(row["budget"])):
            continue
        lines.append(
            f"| {row['name']} | {float(row['budget']):.0%} | {int(row['num_reviewed'])} | "
            f"{float(row['confidence_precision']):.3f} | {float(row['method_precision']):.3f} | "
            f"{float(row['precision_delta']):+.3f} | {float(row['confidence_recall']):.3f} | "
            f"{float(row['method_recall']):.3f} | {float(row['recall_delta']):+.3f} | "
            f"{float(row['method_enrichment']):.2f}x |"
        )
    lines.append("")
    lines.append("Full curve points are in the companion CSV file.")
    lines.append("")
    return "\n".join(lines)


def _is_summary_budget(budget: float) -> bool:
    return any(abs(float(budget) - value) < 1e-8 for value in DEFAULT_BUDGETS_FOR_TABLE)


def _precision_delta_svg(rows: list[dict[str, Any]]) -> str:
    datasets = _ordered_unique([str(row["dataset"]) for row in rows])
    models = _ordered_unique([str(row["model"]) for row in rows])
    budgets = sorted({float(row["budget"]) for row in rows})
    if not datasets or not models or not budgets:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="120"></svg>\n'

    width = 980
    panel_h = 245
    height = 52 + panel_h * len(datasets)
    left, right, top_pad, bottom_pad = 78, 34, 34, 58
    panel_w = width - left - right
    y_values = [float(row["precision_delta"]) for row in rows]
    y_min = min(-0.05, min(y_values) - 0.03)
    y_max = max(0.05, max(y_values) + 0.03)
    colors = {"Qwen": "#2563eb", "LLaVA": "#ea580c", "InternVL": "#16a34a"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700">Precision Gain at Review Budgets</text>',
    ]
    for panel_index, dataset in enumerate(datasets):
        y0 = 42 + panel_index * panel_h
        plot_top = y0 + top_pad
        plot_bottom = y0 + panel_h - bottom_pad
        plot_h = plot_bottom - plot_top

        def x_pos(budget: float) -> float:
            if len(budgets) == 1:
                return left + panel_w / 2
            return left + budgets.index(budget) / (len(budgets) - 1) * panel_w

        def y_pos(value: float) -> float:
            return plot_top + (y_max - value) / (y_max - y_min) * plot_h

        parts.append(f'<text x="{left}" y="{y0+18}" font-family="Arial" font-size="15" font-weight="700">{html.escape(dataset)}</text>')
        parts.append(f'<line x1="{left}" y1="{plot_bottom:.1f}" x2="{width-right}" y2="{plot_bottom:.1f}" stroke="#333"/>')
        parts.append(f'<line x1="{left}" y1="{plot_top:.1f}" x2="{left}" y2="{plot_bottom:.1f}" stroke="#333"/>')
        zero_y = y_pos(0.0)
        parts.append(f'<line x1="{left}" y1="{zero_y:.1f}" x2="{width-right}" y2="{zero_y:.1f}" stroke="#999" stroke-dasharray="4 4"/>')
        for tick in _y_ticks(y_min, y_max):
            y = y_pos(tick)
            parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#333"/>')
            parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:+.2f}</text>')
        for budget in budgets:
            x = x_pos(budget)
            parts.append(f'<line x1="{x:.1f}" y1="{plot_bottom}" x2="{x:.1f}" y2="{plot_bottom+5}" stroke="#333"/>')
            parts.append(f'<text x="{x:.1f}" y="{plot_bottom+22}" text-anchor="middle" font-family="Arial" font-size="11">{budget:.0%}</text>')
        for model in models:
            series = [row for row in rows if row["dataset"] == dataset and row["model"] == model]
            by_budget = {float(row["budget"]): float(row["precision_delta"]) for row in series}
            points = [(x_pos(budget), y_pos(by_budget[budget])) for budget in budgets if budget in by_budget]
            if not points:
                continue
            color = colors.get(model, "#525252")
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2.2"/>')
            for x, y in points:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
        legend_x = width - right - 220
        for model_index, model in enumerate(models):
            color = colors.get(model, "#525252")
            x = legend_x + model_index * 72
            y = y0 + 17
            parts.append(f'<line x1="{x}" y1="{y}" x2="{x+18}" y2="{y}" stroke="{color}" stroke-width="2.2"/>')
            parts.append(f'<text x="{x+23}" y="{y+4}" font-family="Arial" font-size="12">{html.escape(model)}</text>')
    parts.append(f'<text x="{width/2}" y="{height-14}" text-anchor="middle" font-family="Arial" font-size="13">Review budget</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _ordered_unique(values: list[str]) -> list[str]:
    preferred = ["Qwen", "LLaVA", "InternVL", "AMBER", "Causal", "VSR"]
    unique = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return sorted(unique, key=lambda value: preferred.index(value) if value in preferred else len(preferred) + unique.index(value))


def _y_ticks(y_min: float, y_max: float) -> list[float]:
    candidates = [-0.25, -0.15, -0.05, 0.0, 0.05, 0.15, 0.25, 0.35]
    return [value for value in candidates if y_min <= value <= y_max]
