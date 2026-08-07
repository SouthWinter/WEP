"""Reports for bucket-level polarity guard variants."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_REPORTS = (
    ("gain000", "AMBER-D", "runs/qwdc_amber_d_qwen/polarity_bucket_guard_top10.json"),
    ("gain000", "VSR", "runs/qwdc_all_layer_scores_full/polarity_bucket_guard_top10.json"),
    ("gain000", "POPE", "runs/qwdc_pope_qwen_balanced/polarity_bucket_guard_top10.json"),
    ("gain005", "AMBER-D", "runs/qwdc_amber_d_qwen/polarity_bucket_guard_top10_gain005.json"),
    ("gain005", "VSR", "runs/qwdc_all_layer_scores_full/polarity_bucket_guard_top10_gain005.json"),
    ("gain005", "POPE", "runs/qwdc_pope_qwen_balanced/polarity_bucket_guard_top10_gain005.json"),
)


def build_bucket_polarity_report(
    *,
    output_dir: str | Path,
    reports: list[tuple[str, str, str | Path]] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, dataset, path in reports or [(v, d, p) for v, d, p in DEFAULT_REPORTS if Path(p).exists()]:
        rows.append(_summary_row(variant, dataset, Path(path)))
    csv_path = output / "bucket_polarity_summary.csv"
    md_path = output / "bucket_polarity_summary.md"
    _write_csv(csv_path, rows)
    md_path.write_text(_markdown(rows), encoding="utf-8")
    return {"summary_csv": str(csv_path), "summary_md": str(md_path), "num_rows": len(rows)}


def _summary_row(variant: str, dataset: str, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    consistent = _method(report["consistent"], "fused")
    bucket = _method(report["bucket_consistent"], "fused")
    return {
        "variant": variant,
        "dataset": dataset,
        "path": str(path),
        "bucket_guard_enabled": bool(report.get("bucket_guard_enabled", False)),
        "bucket_activations": len(report.get("bucket_guard_audit", [])),
        "consistent_ap": consistent["error_average_precision"],
        "bucket_ap": bucket["error_average_precision"],
        "bucket_ap_delta": bucket["error_average_precision"] - consistent["error_average_precision"],
        "consistent_p1": _precision_at(consistent, 0.01),
        "bucket_p1": _precision_at(bucket, 0.01),
        "bucket_p1_delta": _precision_at(bucket, 0.01) - _precision_at(consistent, 0.01),
        "consistent_p5": _precision_at(consistent, 0.05),
        "bucket_p5": _precision_at(bucket, 0.05),
        "bucket_p5_delta": _precision_at(bucket, 0.05) - _precision_at(consistent, 0.05),
        "consistent_p10": _precision_at(consistent, 0.10),
        "bucket_p10": _precision_at(bucket, 0.10),
        "bucket_p10_delta": _precision_at(bucket, 0.10) - _precision_at(consistent, 0.10),
    }


def _method(route: dict[str, Any], name: str) -> dict[str, Any]:
    for method in route.get("methods", []):
        if method.get("name") == name:
            return method
    raise KeyError(f"Missing method {name}")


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
        "# Bucket-Level Polarity Guard",
        "",
        "| variant | dataset | enabled | activations | AP delta | P@1 delta | P@5 delta | P@10 delta |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['dataset']} | {row['bucket_guard_enabled']} | {row['bucket_activations']} | "
            f"{row['bucket_ap_delta']:+.4f} | {row['bucket_p1_delta']:+.4f} | {row['bucket_p5_delta']:+.4f} | {row['bucket_p10_delta']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Deltas are bucket_consistent minus consistency-guarded polarity.",
            "- Positive P@k with negative AP means the bucket route is useful only as a narrow review-budget specialist.",
        ]
    )
    return "\n".join(lines)
