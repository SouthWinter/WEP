"""Paper-ready tables and lightweight SVG assets for QWDC reports."""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any


MAIN_VARIANTS = ("confidence", "strong_base")
POPE_VARIANTS = (
    "strong_base",
    "residual_aggressive",
    "deploy_guard",
    "answer_contrast_specialist",
    "answer_contrast_portfolio",
)


def build_paper_assets(*, frontier_csv: str | Path, output_dir: str | Path, bootstrap_csv: str | Path | None = None) -> dict[str, Any]:
    rows = _read_rows(frontier_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    main_table = output / "main_general_route_table.tex"
    pope_table = output / "pope_specialist_frontier_table.tex"
    pope_svg = output / "pope_dual_risk_frontier.svg"
    ci_table = output / "bootstrap_ci_table.tex"
    summary = output / "QWDC_PAPER_ASSETS.md"
    main_table.write_text(_main_table(rows), encoding="utf-8")
    pope_table.write_text(_pope_table(rows), encoding="utf-8")
    pope_svg.write_text(_pope_svg(rows), encoding="utf-8")
    bootstrap_path = Path(bootstrap_csv) if bootstrap_csv else Path("runs/qwdc_bootstrap_ci/bootstrap_ci.csv")
    has_ci = bootstrap_path.exists()
    if has_ci:
        ci_table.write_text(_bootstrap_ci_table(_read_rows(bootstrap_path)), encoding="utf-8")
    summary.write_text(_summary(main_table, pope_table, pope_svg, ci_table if has_ci else None), encoding="utf-8")
    result = {
        "main_table": str(main_table),
        "pope_table": str(pope_table),
        "pope_svg": str(pope_svg),
        "summary": str(summary),
    }
    if has_ci:
        result["bootstrap_ci_table"] = str(ci_table)
    return result


def _read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _main_table(rows: list[dict[str, str]]) -> str:
    selected = [row for row in rows if row["variant"] in MAIN_VARIANTS]
    selected.sort(key=lambda row: (row["dataset"], 0 if row["variant"] == "confidence" else 1))
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Dataset & Method & AP & P@1 & P@5 & P@10 \\",
        r"\midrule",
    ]
    names = {"confidence": "Confidence", "strong_base": "Guarded witness route"}
    for row in selected:
        lines.append(
            f"{_tex(row['dataset'])} & {_tex(names.get(row['variant'], row['variant']))} & "
            f"{_num(row['ap'])} & {_num(row['p1'])} & {_num(row['p5'])} & {_num(row['p10'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _pope_table(rows: list[dict[str, str]]) -> str:
    selected = [row for row in rows if row["dataset"] == "POPE" and row["variant"] in POPE_VARIANTS]
    selected.sort(key=lambda row: POPE_VARIANTS.index(row["variant"]))
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Variant & $\Delta$AP & $\Delta$P@1 & $\Delta$P@5 & $\Delta$P@10 & Omission $\Delta$P@1 & Fabrication $\Delta$P@1 \\",
        r"\midrule",
    ]
    names = {
        "strong_base": "Guarded route",
        "residual_aggressive": "Residual aggressive",
        "deploy_guard": "Deployable guard",
        "answer_contrast_specialist": "Answer-contrast specialist",
        "answer_contrast_portfolio": "Answer-contrast portfolio",
    }
    for row in selected:
        lines.append(
            f"{_tex(names.get(row['variant'], row['variant']))} & "
            f"{_signed(row['ap_vs_strong_base'])} & {_signed(row['p1_vs_strong_base'])} & "
            f"{_signed(row['p5_vs_strong_base'])} & {_signed(row['p10_vs_strong_base'])} & "
            f"{_signed(row.get('omission_p1_delta', ''))} & {_signed(row.get('fabrication_p1_delta', ''))} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _pope_svg(rows: list[dict[str, str]]) -> str:
    selected = [
        row
        for row in rows
        if row["dataset"] == "POPE"
        and row["variant"] in POPE_VARIANTS
        and row.get("omission_p1_delta", "") != ""
        and row.get("fabrication_p1_delta", "") != ""
    ]
    width, height = 760, 520
    margin_left, margin_right, margin_top, margin_bottom = 92, 40, 46, 78
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    xs = [_f(row["fabrication_p1_delta"]) for row in selected] + [-0.5, 0.1]
    ys = [_f(row["omission_p1_delta"]) for row in selected] + [-0.35, 0.85]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    def x_pos(value: float) -> float:
        return margin_left + (value - x_min) / (x_max - x_min) * plot_w

    def y_pos(value: float) -> float:
        return margin_top + (y_max - value) / (y_max - y_min) * plot_h

    colors = {
        "residual_aggressive": "#d95f02",
        "deploy_guard": "#1b9e77",
        "answer_contrast_specialist": "#7570b3",
        "answer_contrast_portfolio": "#66a61e",
        "strong_base": "#444444",
    }
    labels = {
        "residual_aggressive": "Aggressive",
        "deploy_guard": "Deploy guard",
        "answer_contrast_specialist": "AC specialist",
        "answer_contrast_portfolio": "AC portfolio",
        "strong_base": "Base",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700">POPE Dual-Risk Frontier</text>',
        f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}" stroke="#333" stroke-width="1.2"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#333" stroke-width="1.2"/>',
        f'<line x1="{x_pos(0.0):.1f}" y1="{margin_top}" x2="{x_pos(0.0):.1f}" y2="{height-margin_bottom}" stroke="#999" stroke-dasharray="4 4"/>',
        f'<line x1="{margin_left}" y1="{y_pos(0.0):.1f}" x2="{width-margin_right}" y2="{y_pos(0.0):.1f}" stroke="#999" stroke-dasharray="4 4"/>',
    ]
    for tick in (-0.5, -0.3, -0.1, 0.0, 0.1):
        x = x_pos(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{height-margin_bottom}" x2="{x:.1f}" y2="{height-margin_bottom+6}" stroke="#333"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-margin_bottom+24}" text-anchor="middle" font-family="Arial" font-size="12">{tick:+.1f}</text>')
    for tick in (-0.3, 0.0, 0.3, 0.6, 0.8):
        y = y_pos(tick)
        parts.append(f'<line x1="{margin_left-6}" y1="{y:.1f}" x2="{margin_left}" y2="{y:.1f}" stroke="#333"/>')
        parts.append(f'<text x="{margin_left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:+.1f}</text>')
    parts.append(f'<text x="{width/2}" y="{height-22}" text-anchor="middle" font-family="Arial" font-size="14">Fabrication P@1 delta</text>')
    parts.append(f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle" font-family="Arial" font-size="14">Omission P@1 delta</text>')
    for row in selected:
        x = x_pos(_f(row["fabrication_p1_delta"]))
        y = y_pos(_f(row["omission_p1_delta"]))
        color = colors.get(row["variant"], "#333333")
        label = labels.get(row["variant"], row["variant"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#222" stroke-width="1"/>')
        dx = 10 if x < width - 190 else -10
        anchor = "start" if dx > 0 else "end"
        parts.append(f'<text x="{x+dx:.1f}" y="{y-10:.1f}" text-anchor="{anchor}" font-family="Arial" font-size="13">{html.escape(label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _bootstrap_ci_table(rows: list[dict[str, str]]) -> str:
    keep = {
        ("AMBER-D", "strong_base"),
        ("VSR", "strong_base"),
        ("POPE", "strong_base"),
        ("POPE", "residual_aggressive"),
        ("POPE", "deploy_guard"),
        ("POPE", "answer_contrast_specialist"),
    }
    selected = [row for row in rows if (row.get("dataset"), row.get("variant")) in keep]
    order = {
        ("AMBER-D", "strong_base"): 0,
        ("VSR", "strong_base"): 1,
        ("POPE", "strong_base"): 2,
        ("POPE", "residual_aggressive"): 3,
        ("POPE", "deploy_guard"): 4,
        ("POPE", "answer_contrast_specialist"): 5,
    }
    selected.sort(key=lambda row: order[(row["dataset"], row["variant"])])
    names = {
        "strong_base": "Guarded route",
        "residual_aggressive": "Residual aggressive",
        "deploy_guard": "Deployable guard",
        "answer_contrast_specialist": "Answer-contrast specialist",
    }
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Dataset & Variant & AP & P@1 & $\Delta$AP vs. base & $\Delta$P@1 vs. base \\",
        r"\midrule",
    ]
    for row in selected:
        lines.append(
            f"{_tex(row['dataset'])} & {_tex(names.get(row['variant'], row['variant']))} & "
            f"{_ci_cell(row, 'ap')} & {_ci_cell(row, 'p1')} & "
            f"{_ci_cell(row, 'ap_delta_vs_strong_base')} & {_ci_cell(row, 'p1_delta_vs_strong_base')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _summary(main_table: Path, pope_table: Path, pope_svg: Path, ci_table: Path | None) -> str:
    ci_line = f"- Bootstrap CI table: `{ci_table.name}`" if ci_table else "- Bootstrap CI table: not generated"
    return "\n".join(
        [
            "# QWDC Paper Assets",
            "",
            f"- Main table: `{main_table.name}`",
            f"- POPE specialist table: `{pope_table.name}`",
            f"- POPE dual-risk SVG: `{pope_svg.name}`",
            ci_line,
            "",
            "The SVG uses fabrication P@1 delta on the x-axis and omission P@1 delta on the y-axis.",
            "",
        ]
    )


def _tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _num(value: str) -> str:
    return f"{_f(value):.3f}"


def _signed(value: str | None) -> str:
    if value is None or value == "":
        return "--"
    return f"{_f(value):+.3f}"


def _ci_cell(row: dict[str, str], key: str) -> str:
    if key not in row or row.get(key, "") == "":
        return "--"
    return f"{_f(row[key]):+.3f} [{_f(row[key + '_ci_low']):+.3f}, {_f(row[key + '_ci_high']):+.3f}]"


def _f(value: str | float | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
