"""2D confidence-vs-witness risk-plane analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from recap.io import write_json
from recap.metrics import mean, rank_norm
from recap.qwdc_budget_residual import _reconstruct_bucket, _reconstruct_consistent
from recap.qwdc_witness_route import read_feature_rows


DEFAULT_BUDGETS = (0.05, 0.1, 0.2)


def risk_plane_report(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    witness_source: str = "consistent",
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    case_count: int = 30,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "planes": []}
    labels = [float(row.get("error", 0.0)) for row in usable]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in usable]
    witness = [float(value) for value in _witness_eval(usable, route_report=route_report, witness_source=witness_source)["fused"]]
    confidence_rank = rank_norm(confidence)
    witness_rank = rank_norm(witness)
    planes = [
        _plane_for_budget(
            usable,
            labels=labels,
            confidence=confidence,
            witness=witness,
            confidence_rank=confidence_rank,
            witness_rank=witness_rank,
            budget=float(budget),
            case_count=case_count,
        )
        for budget in budgets
    ]
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "witness_source": witness_source,
        "budgets": [float(value) for value in budgets],
        "planes": planes,
    }


def run_risk_plane(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    output_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    report = risk_plane_report(read_feature_rows(features_path), route_report=route_report, **kwargs)
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path)
    write_json(output_path, report)
    if output_dir:
        write_risk_plane_tables(report, output_dir)
    return report


def write_risk_plane_tables(report: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    region_rows = []
    case_rows = []
    for plane in report.get("planes", []):
        for row in plane.get("regions", []):
            region_rows.append({"budget": plane.get("budget", 0.0), **row})
        for row in plane.get("cases", []):
            case_rows.append({"budget": plane.get("budget", 0.0), **row})
    _write_csv(output / "risk_plane_regions.csv", region_rows)
    _write_csv(output / "risk_plane_cases.csv", case_rows)
    (output / "risk_plane_summary.md").write_text(_markdown(region_rows), encoding="utf-8")
    return {
        "regions_csv": str(output / "risk_plane_regions.csv"),
        "cases_csv": str(output / "risk_plane_cases.csv"),
        "summary_md": str(output / "risk_plane_summary.md"),
    }


def _witness_eval(rows: list[dict[str, Any]], *, route_report: dict[str, Any], witness_source: str) -> dict[str, Any]:
    consistent = _reconstruct_consistent(rows, route_report)
    if witness_source == "consistent":
        return consistent
    if witness_source == "bucket_consistent":
        return _reconstruct_bucket(rows, route_report, consistent)
    raise ValueError(f"Unknown witness_source: {witness_source}")


def _plane_for_budget(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    confidence_rank: list[float],
    witness_rank: list[float],
    budget: float,
    case_count: int,
) -> dict[str, Any]:
    threshold = 1.0 - float(budget)
    region_by_index = {}
    for index in range(len(rows)):
        confidence_high = confidence_rank[index] >= threshold
        witness_high = witness_rank[index] >= threshold
        if confidence_high and witness_high:
            region = "shared_high"
        elif confidence_high:
            region = "confidence_only"
        elif witness_high:
            region = "witness_only"
        else:
            region = "low_both"
        region_by_index[index] = region
    regions = [
        _region_row(
            rows,
            labels=labels,
            confidence=confidence,
            witness=witness,
            confidence_rank=confidence_rank,
            witness_rank=witness_rank,
            indices=[index for index, region in region_by_index.items() if region == name],
            name=name,
        )
        for name in ("shared_high", "confidence_only", "witness_only", "low_both")
    ]
    cases = _case_rows(
        rows,
        labels=labels,
        confidence=confidence,
        witness=witness,
        confidence_rank=confidence_rank,
        witness_rank=witness_rank,
        region_by_index=region_by_index,
        case_count=case_count,
    )
    return {"budget": float(budget), "threshold": threshold, "regions": regions, "cases": cases}


def _region_row(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    confidence_rank: list[float],
    witness_rank: list[float],
    indices: list[int],
    name: str,
) -> dict[str, Any]:
    region_labels = [labels[index] for index in indices]
    total_errors = sum(1.0 for label in labels if label > 0.5)
    return {
        "region": name,
        "num_samples": len(indices),
        "sample_fraction": len(indices) / len(rows) if rows else 0.0,
        "num_errors": int(sum(1 for label in region_labels if label > 0.5)),
        "error_rate": mean(region_labels),
        "error_recall": sum(1 for label in region_labels if label > 0.5) / total_errors if total_errors else 0.0,
        "mean_confidence_rank": mean([confidence_rank[index] for index in indices]),
        "mean_witness_rank": mean([witness_rank[index] for index in indices]),
        "mean_confidence_risk": mean([confidence[index] for index in indices]),
        "mean_witness_risk": mean([witness[index] for index in indices]),
    }


def _case_rows(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    confidence: list[float],
    witness: list[float],
    confidence_rank: list[float],
    witness_rank: list[float],
    region_by_index: dict[int, str],
    case_count: int,
) -> list[dict[str, Any]]:
    out = []
    for region in ("witness_only", "confidence_only", "shared_high"):
        indices = [
            index for index, name in region_by_index.items()
            if name == region and labels[index] > 0.5
        ]
        indices = sorted(indices, key=lambda index: (witness_rank[index] - confidence_rank[index], witness_rank[index]), reverse=True)
        for index in indices[: int(case_count)]:
            row = rows[index]
            out.append(
                {
                    "region": region,
                    "sample_id": str(row.get("sample_id", "")),
                    "group": str(row.get("group", "")),
                    "pred_answer": str(row.get("pred_answer", "")),
                    "target_answer": str(row.get("target_answer", "")),
                    "confidence_rank": confidence_rank[index],
                    "witness_rank": witness_rank[index],
                    "rank_gap": witness_rank[index] - confidence_rank[index],
                    "confidence_risk": confidence[index],
                    "witness_risk": witness[index],
                }
            )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# QWDC Risk Plane",
        "",
        "| budget | region | n | error rate | error recall | mean conf rank | mean wit rank |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {float(row.get('budget', 0.0)):.2f} | {row.get('region', '')} | {int(row.get('num_samples', 0))} | "
            f"{float(row.get('error_rate', 0.0)):.4f} | {float(row.get('error_recall', 0.0)):.4f} | "
            f"{float(row.get('mean_confidence_rank', 0.0)):.4f} | {float(row.get('mean_witness_rank', 0.0)):.4f} |"
        )
    return "\n".join(lines) + "\n"
