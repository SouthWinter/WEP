"""Summaries for polarity-guard selection metric sweeps."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def summarize_metric_sweep(*, input_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source = Path(input_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(source.glob("*.json")):
        row = _row_from_report(path)
        if row:
            rows.append(row)
    rows = sorted(rows, key=lambda row: (row["dataset"], row["selection_metric"]))
    _write_csv(output / "polarity_metric_sweep.csv", rows)
    (output / "polarity_metric_sweep.md").write_text(_markdown(rows), encoding="utf-8")
    (output / "polarity_metric_sweep.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "input_dir": str(source),
        "output_dir": str(output),
        "summary_md": str(output / "polarity_metric_sweep.md"),
        "summary_csv": str(output / "polarity_metric_sweep.csv"),
        "num_reports": len(rows),
    }


def _row_from_report(path: Path) -> dict[str, Any] | None:
    report = json.loads(path.read_text(encoding="utf-8"))
    if "consistent" not in report:
        return None
    dataset = path.stem.split("_", 1)[0]
    consistent = _methods(report["consistent"])
    polarity = _methods(report["polarity"])
    global_route = _methods(report["global"])
    fused = consistent["fused"]
    global_fused = global_route["fused"]
    polarity_fused = polarity["fused"]
    return {
        "dataset": dataset,
        "selection_metric": report.get("selection_metric", ""),
        "enabled": bool(report.get("consistent_enabled", False)),
        "non_global_folds": int(report.get("non_global_fold_count", 0)),
        "selected_candidates": ";".join(report.get("selected_candidates", [])),
        "consistent_ap": fused.get("error_average_precision", 0.0),
        "global_ap": global_fused.get("error_average_precision", 0.0),
        "polarity_ap": polarity_fused.get("error_average_precision", 0.0),
        "ap_delta_vs_global": fused.get("error_average_precision", 0.0) - global_fused.get("error_average_precision", 0.0),
        "consistent_auroc": fused.get("error_auroc", 0.0),
        "global_auroc": global_fused.get("error_auroc", 0.0),
        "p1": _precision_at(fused, 0.01),
        "global_p1": _precision_at(global_fused, 0.01),
        "p1_delta_vs_global": _precision_at(fused, 0.01) - _precision_at(global_fused, 0.01),
        "p5": _precision_at(fused, 0.05),
        "global_p5": _precision_at(global_fused, 0.05),
        "p5_delta_vs_global": _precision_at(fused, 0.05) - _precision_at(global_fused, 0.05),
        "p10": _precision_at(fused, 0.10),
        "global_p10": _precision_at(global_fused, 0.10),
        "p10_delta_vs_global": _precision_at(fused, 0.10) - _precision_at(global_fused, 0.10),
        "path": str(path),
    }


def _methods(route: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(method.get("name", "")): method for method in route.get("methods", [])}


def _precision_at(method: dict[str, Any], budget: float) -> float:
    for row in method.get("top_risk", []):
        if abs(float(row.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(row.get("precision", 0.0))
    return 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Polarity Guard Metric Sweep",
        "",
        "| dataset | metric | enabled | folds | AP | AP Δ | P@1 | P@1 Δ | P@5 | P@5 Δ | P@10 | P@10 Δ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {metric} | {enabled} | {folds} | {ap:.4f} | {ap_delta:.4f} | {p1:.4f} | {p1_delta:.4f} | {p5:.4f} | {p5_delta:.4f} | {p10:.4f} | {p10_delta:.4f} |".format(
                dataset=row["dataset"],
                metric=row["selection_metric"],
                enabled=row["enabled"],
                folds=row["non_global_folds"],
                ap=row["consistent_ap"],
                ap_delta=row["ap_delta_vs_global"],
                p1=row["p1"],
                p1_delta=row["p1_delta_vs_global"],
                p5=row["p5"],
                p5_delta=row["p5_delta_vs_global"],
                p10=row["p10"],
                p10_delta=row["p10_delta_vs_global"],
            )
        )
    lines.extend(
        [
            "",
            "Deltas are against global witness fusion within the same report.",
            "Use this table to decide whether polarity selection should optimize AP or a review-budget precision objective.",
            "",
        ]
    )
    return "\n".join(lines)
