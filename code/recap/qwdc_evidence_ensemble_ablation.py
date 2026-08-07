"""Summary tables for single-route vs top-k evidence ensemble ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_ensemble_ablation_summary(
    *,
    single_summary: str | Path,
    sqrt_summary: str | Path,
    select_summary: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    single = _row_map(single_summary)
    sqrt = _row_map(sqrt_summary)
    select = _row_map(select_summary)
    names = sorted(set(single) | set(sqrt) | set(select))
    rows = []
    for name in names:
        single_row = single.get(name, {})
        sqrt_row = sqrt.get(name, {})
        select_row = select.get(name, {})
        confidence_ap = _first_number(single_row, sqrt_row, select_row, key="confidence_ap")
        single_delta = float(single_row.get("ap_delta", 0.0))
        sqrt_evidence_delta = float(sqrt_row.get("evidence_ap", 0.0)) - confidence_ap if sqrt_row else 0.0
        sqrt_delta = float(sqrt_row.get("fused_ap_delta", 0.0))
        select_evidence_delta = float(select_row.get("evidence_ap", 0.0)) - confidence_ap if select_row else 0.0
        select_delta = float(select_row.get("fused_ap_delta", 0.0))
        rows.append(
            {
                "name": name,
                "confidence_ap": confidence_ap,
                "single_route_delta": single_delta,
                "sqrt_evidence_delta": sqrt_evidence_delta,
                "sqrt_fused_delta": sqrt_delta,
                "select_evidence_delta": select_evidence_delta,
                "select_fused_delta": select_delta,
                "select_minus_sqrt": select_delta - sqrt_delta,
                "select_minus_single": select_delta - single_delta,
                "best_variant": _best_variant(
                    {
                        "single_route": single_delta,
                        "sqrt_fused": sqrt_delta,
                        "select_fused": select_delta,
                    }
                ),
            }
        )
    summary = _aggregate(rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_markdown(rows, summary), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary_path": str(output), "json_path": str(json_path), "summary": summary, "rows": rows}


def _row_map(path: str | Path) -> dict[str, dict[str, Any]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = obj.get("rows", obj) if isinstance(obj, dict) else obj
    return {str(row.get("name")): row for row in rows}


def _first_number(*rows: dict[str, Any], key: str) -> float:
    for row in rows:
        if key in row:
            return float(row.get(key, 0.0))
    return 0.0


def _best_variant(values: dict[str, float]) -> str:
    return max(values.items(), key=lambda item: (item[1], item[0]))[0]


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "single_route_delta",
        "sqrt_evidence_delta",
        "sqrt_fused_delta",
        "select_evidence_delta",
        "select_fused_delta",
        "select_minus_sqrt",
        "select_minus_single",
    ]
    out: dict[str, Any] = {"num_rows": len(rows)}
    for key in keys:
        values = [float(row[key]) for row in rows]
        out[f"mean_{key}"] = sum(values) / len(values) if values else 0.0
        out[f"positive_{key}_count"] = sum(1 for value in values if value > 0.0)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["best_variant"]] = counts.get(row["best_variant"], 0) + 1
    out["best_variant_counts"] = [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
    return out


def _markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# Evidence Portfolio Ablation",
        "",
        "## Aggregate",
        "",
        "| Variant | Mean ΔAP | Positive count |",
        "| --- | ---: | ---: |",
        f"| single-route fused | {summary['mean_single_route_delta']:+.4f} | {summary['positive_single_route_delta_count']} |",
        f"| sqrt ensemble evidence-only | {summary['mean_sqrt_evidence_delta']:+.4f} | {summary['positive_sqrt_evidence_delta_count']} |",
        f"| sqrt ensemble fused | {summary['mean_sqrt_fused_delta']:+.4f} | {summary['positive_sqrt_fused_delta_count']} |",
        f"| select-k ensemble evidence-only | {summary['mean_select_evidence_delta']:+.4f} | {summary['positive_select_evidence_delta_count']} |",
        f"| select-k ensemble fused | {summary['mean_select_fused_delta']:+.4f} | {summary['positive_select_fused_delta_count']} |",
        "",
        "## Per Dataset",
        "",
        "| Dataset | Confidence AP | Single ΔAP | Sqrt evidence ΔAP | Sqrt fused ΔAP | Select evidence ΔAP | Select fused ΔAP | Select - sqrt | Select - single | Best |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {name} | {confidence_ap:.4f} | {single_route_delta:+.4f} | {sqrt_evidence_delta:+.4f} | {sqrt_fused_delta:+.4f} | {select_evidence_delta:+.4f} | {select_fused_delta:+.4f} | {select_minus_sqrt:+.4f} | {select_minus_single:+.4f} | `{best_variant}` |".format(
                **row
            )
        )
    lines.append("")
    return "\n".join(lines)
