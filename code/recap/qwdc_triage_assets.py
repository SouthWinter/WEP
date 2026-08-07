"""Paper-facing assets for QWDC route triage experiments."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_budget_residual import _reconstruct_consistent
from recap.qwdc_route_triage import _coverage_row, _review_row
from recap.qwdc_witness_route import read_feature_rows


DEFAULT_TRIAGE_REPORTS = (
    ("VSR", "runs/qwdc_all_layer_scores_full/route_triage_report.json"),
    ("AMBER-D", "runs/qwdc_amber_d_qwen/route_triage_report.json"),
    ("POPE", "runs/qwdc_pope_qwen_balanced/route_triage_report.json"),
)


def default_triage_reports(root: str | Path = ".") -> list[tuple[str, Path]]:
    base = Path(root)
    return [(name, base / path) for name, path in DEFAULT_TRIAGE_REPORTS if (base / path).exists()]


def parse_report_specs(specs: Iterable[str], *, root: str | Path = ".") -> list[tuple[str, Path]]:
    base = Path(root)
    runs = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        elif ":" in spec:
            name, path = spec.split(":", 1)
        else:
            path_obj = Path(spec)
            name, path = path_obj.parent.name, spec
        path_obj = Path(path.strip())
        runs.append((name.strip(), path_obj if path_obj.is_absolute() else base / path_obj))
    return runs


def build_triage_assets(
    triage_reports: list[tuple[str, str | Path]],
    *,
    output_dir: str | Path,
    group_dataset: str = "AMBER-D",
    group_features_path: str | Path | None = None,
    group_route_report_path: str | Path | None = None,
    group_probes_path: str | Path | None = None,
    case_count: int = 40,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    datasets = [_load_triage_report(name, path) for name, path in triage_reports]

    summary_rows = _summary_rows(datasets)
    coverage_rows = _coverage_rows(datasets)
    review_rows = _review_rows(datasets)
    plot_reports = _plot_reports(datasets)

    _write_csv(output / "triage_summary.csv", summary_rows)
    _write_csv(output / "coverage_curve.csv", coverage_rows)
    _write_csv(output / "review_curve.csv", review_rows)
    _write_svg_line_plot(
        output / "coverage_auto_accuracy.svg",
        _coverage_series(plot_reports),
        title="Selective Triage: Auto Accuracy vs Coverage",
        x_label="Auto-answer coverage",
        y_label="Auto accuracy",
    )
    _write_svg_line_plot(
        output / "review_precision.svg",
        _review_series(plot_reports),
        title="Selective Triage: Error Precision vs Review Budget",
        x_label="Reviewed fraction",
        y_label="Error precision in reviewed queue",
    )

    group_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    if group_features_path and group_route_report_path:
        group_rows, case_rows = _group_and_case_rows(
            group_dataset=group_dataset,
            features_path=group_features_path,
            route_report_path=group_route_report_path,
            probes_path=group_probes_path,
            case_count=case_count,
        )
        _write_csv(output / "amber_group_triage.csv", group_rows)
        _write_csv(output / "amber_high_risk_cases.csv", case_rows)
        (output / "amber_high_risk_cases.md").write_text(_case_markdown(case_rows), encoding="utf-8")

    report = {
        "output_dir": str(output),
        "summary_csv": str(output / "triage_summary.csv"),
        "coverage_csv": str(output / "coverage_curve.csv"),
        "review_csv": str(output / "review_curve.csv"),
        "coverage_svg": str(output / "coverage_auto_accuracy.svg"),
        "review_svg": str(output / "review_precision.svg"),
        "group_csv": str(output / "amber_group_triage.csv") if group_rows else "",
        "case_csv": str(output / "amber_high_risk_cases.csv") if case_rows else "",
        "case_md": str(output / "amber_high_risk_cases.md") if case_rows else "",
        "num_datasets": len(datasets),
        "num_group_rows": len(group_rows),
        "num_case_rows": len(case_rows),
        "best_summary_rows": _best_summary_rows(summary_rows),
    }
    (output / "triage_assets_summary.md").write_text(_summary_markdown(report, summary_rows, group_rows), encoding="utf-8")
    (output / "triage_assets_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _load_triage_report(name: str, path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    return {"name": name, "path": str(report_path), "report": json.loads(report_path.read_text(encoding="utf-8"))}


def _summary_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        report = dataset["report"]
        base_accuracy = float(report.get("base_accuracy", 0.0))
        for method in report.get("methods", []):
            review10 = _find_fraction(method.get("review", []), "budget", 0.1)
            coverage90 = _find_fraction(method.get("coverage", []), "coverage", 0.9)
            rows.append(
                {
                    "dataset": dataset["name"],
                    "method": method.get("name", ""),
                    "num_samples": report.get("num_samples", 0),
                    "base_accuracy": base_accuracy,
                    "error_rate": report.get("error_rate", 0.0),
                    "error_auroc": method.get("error_auroc", 0.0),
                    "error_average_precision": method.get("error_average_precision", 0.0),
                    "top10_review_precision": review10.get("review_precision", 0.0),
                    "top10_error_recall": review10.get("error_recall", 0.0),
                    "auto90_accuracy": coverage90.get("auto_accuracy", 0.0),
                    "auto90_accuracy_gain": coverage90.get("auto_accuracy_gain", 0.0),
                    "deferred10_error_rate": coverage90.get("deferred_error_rate", 0.0),
                    "deferred10_error_recall": coverage90.get("deferred_error_recall", 0.0),
                }
            )
    return rows


def _coverage_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        for method in dataset["report"].get("methods", []):
            for item in method.get("coverage", []):
                rows.append({"dataset": dataset["name"], "method": method.get("name", ""), **item})
    return rows


def _review_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        for method in dataset["report"].get("methods", []):
            for item in method.get("review", []):
                rows.append({"dataset": dataset["name"], "method": method.get("name", ""), **item})
    return rows


def _plot_reports(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for dataset in datasets:
        methods = {method.get("name"): method for method in dataset["report"].get("methods", [])}
        for method_name, label_suffix in (
            ("confidence", "confidence"),
            ("consistent_witness", "witness"),
            ("bucket_consistent_witness", "bucket witness"),
            ("typed_slice_router", "typed router"),
            ("witness_residual", "residual"),
        ):
            method = methods.get(method_name)
            if method:
                out.append({"dataset": dataset["name"], "method": method_name, "label": f"{dataset['name']} {label_suffix}", "method_report": method})
    return out


def _coverage_series(plot_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": row["label"],
            "points": [(float(item["coverage"]), float(item["auto_accuracy"])) for item in row["method_report"].get("coverage", [])],
        }
        for row in plot_reports
    ]


def _review_series(plot_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": row["label"],
            "points": [(float(item["budget"]), float(item["review_precision"])) for item in row["method_report"].get("review", [])],
        }
        for row in plot_reports
    ]


def _group_and_case_rows(
    *,
    group_dataset: str,
    features_path: str | Path,
    route_report_path: str | Path,
    probes_path: str | Path | None,
    case_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_feature_rows(features_path)
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    consistent = _reconstruct_consistent(rows, route_report)
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    witness = [float(value) for value in consistent["fused"]]
    labels = [float(row.get("error", 0.0)) for row in rows]
    probe_by_id = _read_probe_map(probes_path)

    enriched = []
    witness_rank_pct = _rank_percentile(witness)
    confidence_rank_pct = _rank_percentile(confidence)
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", ""))
        probe = probe_by_id.get(sample_id, {})
        enriched.append(
            {
                "dataset": group_dataset,
                "sample_id": sample_id,
                "group": str(row.get("group", "")),
                "error": labels[index],
                "correct": labels[index] <= 0.5,
                "pred_answer": str(row.get("pred_answer", "")),
                "target_answer": str(row.get("target_answer", "")),
                "confidence_risk": confidence[index],
                "witness_risk": witness[index],
                "confidence_rank_pct": confidence_rank_pct[index],
                "witness_rank_pct": witness_rank_pct[index],
                "question": str(probe.get("question", "")),
                "image": str(probe.get("image", "")),
            }
        )

    group_rows = []
    for group in sorted({row["group"] for row in enriched}):
        indices = [index for index, row in enumerate(enriched) if row["group"] == group]
        group_labels = [labels[index] for index in indices]
        group_conf = [confidence[index] for index in indices]
        group_witness = [witness[index] for index in indices]
        group_rows.append(
            {
                "dataset": group_dataset,
                "group": group,
                "num_samples": len(indices),
                "error_rate": mean(group_labels),
                "base_accuracy": 1.0 - mean(group_labels),
                "confidence_ap": average_precision(group_labels, group_conf),
                "witness_ap": average_precision(group_labels, group_witness),
                "witness_ap_delta": average_precision(group_labels, group_witness)
                - average_precision(group_labels, group_conf),
                "confidence_auroc": roc_auc(group_labels, group_conf),
                "witness_auroc": roc_auc(group_labels, group_witness),
                "witness_auroc_delta": roc_auc(group_labels, group_witness) - roc_auc(group_labels, group_conf),
                "confidence_p10": _review_row(group_labels, group_conf, 0.1)["review_precision"],
                "witness_p10": _review_row(group_labels, group_witness, 0.1)["review_precision"],
                "witness_p10_delta": _review_row(group_labels, group_witness, 0.1)["review_precision"]
                - _review_row(group_labels, group_conf, 0.1)["review_precision"],
                "confidence_auto90": _coverage_row(group_labels, group_conf, 0.9)["auto_accuracy"],
                "witness_auto90": _coverage_row(group_labels, group_witness, 0.9)["auto_accuracy"],
                "witness_auto90_delta": _coverage_row(group_labels, group_witness, 0.9)["auto_accuracy"]
                - _coverage_row(group_labels, group_conf, 0.9)["auto_accuracy"],
            }
        )

    case_rows = _case_rows(enriched, case_count=case_count)
    return sorted(group_rows, key=lambda row: -float(row["witness_ap_delta"])), case_rows


def _case_rows(rows: list[dict[str, Any]], *, case_count: int) -> list[dict[str, Any]]:
    witness_errors = [
        {**row, "case_type": "witness_high_error"}
        for row in rows
        if row["error"] > 0.5
    ]
    witness_complement = [
        {**row, "case_type": "witness_over_confidence_error"}
        for row in rows
        if row["error"] > 0.5 and row["witness_rank_pct"] >= 0.9 and row["confidence_rank_pct"] < 0.8
    ]
    false_alarms = [
        {**row, "case_type": "witness_false_alarm"}
        for row in rows
        if row["error"] <= 0.5 and row["witness_rank_pct"] >= 0.95
    ]
    selected = (
        sorted(witness_complement, key=lambda row: (-row["witness_rank_pct"], row["confidence_rank_pct"]))[:case_count]
        + sorted(witness_errors, key=lambda row: row["witness_risk"], reverse=True)[:case_count]
        + sorted(false_alarms, key=lambda row: row["witness_risk"], reverse=True)[:case_count]
    )
    return selected


def _read_probe_map(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    out = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row.get("sample_id", ""))] = row
    return out


def _rank_percentile(values: list[float]) -> list[float]:
    if not values:
        return []
    if len(values) == 1:
        return [1.0]
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    for rank, (index, _) in enumerate(ordered):
        ranks[index] = rank / (len(values) - 1)
    return ranks


def _best_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = [row for row in rows if row["method"] in {"confidence", "consistent_witness", "typed_slice_router", "witness_residual"}]
    return sorted(keep, key=lambda row: (row["dataset"], row["method"]))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_svg_line_plot(
    path: Path,
    series: list[dict[str, Any]],
    *,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    width, height = 960, 560
    left, right, top, bottom = 86, 250, 54, 74
    plot_w, plot_h = width - left - right, height - top - bottom
    points = [(x, y) for row in series for x, y in row.get("points", [])]
    if not points:
        path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\" />\n", encoding="utf-8")
        return
    x_values = [x for x, _ in points]
    y_values = [y for _, y in points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    y_pad = max((y_max - y_min) * 0.12, 0.01)
    y_min, y_max = max(0.0, y_min - y_pad), min(1.0, y_max + y_pad)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#7f7f7f"]

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min or 1.0) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min or 1.0) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.axis{stroke:#333;stroke-width:1.2}.grid{stroke:#ddd;stroke-width:1}.legend{font-size:13px}.label{font-size:14px}.title{font-size:20px;font-weight:700}</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text class="title" x="{left}" y="30">{html.escape(title)}</text>',
    ]
    for tick in _ticks(y_min, y_max, 5):
        y = sy(tick)
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="12">{tick:.3f}</text>')
    for tick in _ticks(x_min, x_max, 5):
        x = sx(tick)
        lines.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}"/>')
        lines.append(f'<text x="{x:.2f}" y="{top + plot_h + 22}" text-anchor="middle" font-size="12">{tick:.2f}</text>')
    lines.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    lines.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    lines.append(f'<text class="label" x="{left + plot_w / 2}" y="{height - 24}" text-anchor="middle">{html.escape(x_label)}</text>')
    lines.append(f'<text class="label" transform="translate(24 {top + plot_h / 2}) rotate(-90)" text-anchor="middle">{html.escape(y_label)}</text>')

    for index, row in enumerate(series):
        color = colors[index % len(colors)]
        dash = " stroke-dasharray=\"5 4\"" if "confidence" in row["name"] else ""
        point_text = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in row.get("points", []))
        lines.append(f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
        for x, y in row.get("points", []):
            lines.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3.2" fill="{color}"/>')
        legend_y = top + 8 + index * 22
        legend_x = left + plot_w + 24
        lines.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 26}" y2="{legend_y}" stroke="{color}" stroke-width="2.4"{dash}/>')
        lines.append(f'<text class="legend" x="{legend_x + 34}" y="{legend_y + 4}">{html.escape(row["name"])}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ticks(v_min: float, v_max: float, count: int) -> list[float]:
    if count <= 1:
        return [v_min]
    return [v_min + (v_max - v_min) * i / (count - 1) for i in range(count)]


def _find_fraction(rows: Sequence[dict[str, Any]], field: str, value: float) -> dict[str, Any]:
    for row in rows:
        if abs(float(row.get(field, -1.0)) - float(value)) < 1e-9:
            return row
    return {}


def _summary_markdown(report: dict[str, Any], summary_rows: list[dict[str, Any]], group_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# QWDC Selective Triage Assets",
        "",
        "## Main Table",
        "",
        _markdown_table(
            _best_summary_rows(summary_rows),
            [
                ("dataset", "dataset"),
                ("method", "method"),
                ("base_accuracy", "base acc"),
                ("error_average_precision", "AP"),
                ("error_auroc", "AUROC"),
                ("top10_review_precision", "P@10%"),
                ("auto90_accuracy", "90% auto acc"),
                ("deferred10_error_rate", "deferred err"),
            ],
        ),
        "",
        "## Best AMBER-D Groups",
        "",
        _markdown_table(
            group_rows[:12],
            [
                ("group", "group"),
                ("num_samples", "n"),
                ("error_rate", "err"),
                ("confidence_ap", "conf AP"),
                ("witness_ap", "wit AP"),
                ("witness_ap_delta", "AP delta"),
                ("witness_auto90_delta", "auto90 delta"),
            ],
        ),
        "",
        "## Outputs",
        "",
        f"- Summary CSV: `{report['summary_csv']}`",
        f"- Coverage SVG: `{report['coverage_svg']}`",
        f"- Review SVG: `{report['review_svg']}`",
        f"- Case CSV: `{report.get('case_csv', '')}`",
        "",
    ]
    return "\n".join(lines)


def _case_markdown(rows: list[dict[str, Any]]) -> str:
    return "# AMBER-D High-Risk Cases\n\n" + _markdown_table(
        rows[:40],
        [
            ("case_type", "type"),
            ("group", "group"),
            ("sample_id", "id"),
            ("pred_answer", "pred"),
            ("target_answer", "target"),
            ("witness_rank_pct", "wit pct"),
            ("confidence_rank_pct", "conf pct"),
            ("question", "question"),
        ],
    )


def _markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "_No rows._"
    out = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(_format_cell(row.get(key, "")) for key, _ in columns) + " |")
    return "\n".join(out)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    text = str(value).replace("\n", " ").replace("|", "/")
    return text[:180]
