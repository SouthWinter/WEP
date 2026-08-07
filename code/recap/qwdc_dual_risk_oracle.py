"""Oracle upper bounds for dual-risk QWDC residual queues."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence


DEFAULT_REPORTS = (
    ("base", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010.json"),
    ("aggressive", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010.json"),
    ("pred_gain005", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain005_pred.json"),
    ("pred_gain010", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_pred.json"),
    ("guardtarget005", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_guardtarget005.json"),
    ("guardtarget010", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_guardtarget010.json"),
    ("penalty025", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_penalty025.json"),
    ("penalty050", "runs/qwdc_pope_qwen_balanced/budget_residual_top1_gain010_penalty050.json"),
)

DEFAULT_RISK_TYPES = ("omission_or_false_negative", "fabrication_or_false_positive")


def build_dual_risk_oracle_report(
    *,
    output_dir: str | Path,
    reports: list[tuple[str, str | Path]] | None = None,
    objective: str = "p1_delta",
    risk_types: Sequence[str] | None = DEFAULT_RISK_TYPES,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    specs = reports or [(name, path) for name, path in DEFAULT_REPORTS if Path(path).exists()]
    rows = _variant_rows(specs, risk_types=risk_types)
    oracle_rows = _oracle_rows(rows, objective=objective)
    csv_path = output / "dual_risk_oracle.csv"
    oracle_csv_path = output / "dual_risk_oracle_selected.csv"
    md_path = output / "dual_risk_oracle.md"
    _write_csv(csv_path, rows)
    _write_csv(oracle_csv_path, oracle_rows)
    md_path.write_text(_markdown(rows, oracle_rows, objective=objective), encoding="utf-8")
    return {
        "summary_csv": str(csv_path),
        "oracle_csv": str(oracle_csv_path),
        "summary_md": str(md_path),
        "num_rows": len(rows),
        "num_oracle_rows": len(oracle_rows),
    }


def _variant_rows(specs: list[tuple[str, str | Path]], *, risk_types: Sequence[str] | None = DEFAULT_RISK_TYPES) -> list[dict[str, Any]]:
    allowed_risks = set(risk_types) if risk_types else None
    rows = []
    for variant, path in specs:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        dual_rows = _dual_rows(report)
        for risk_row in dual_rows:
            if allowed_risks is not None and risk_row["risk_type"] not in allowed_risks:
                continue
            if variant == "base":
                rows.append(
                    {
                        "variant": variant,
                        "risk_type": risk_row["risk_type"],
                        "num_samples": risk_row["num_samples"],
                        "error_rate": risk_row["error_rate"],
                        "ap_delta": 0.0,
                        "p1_delta": 0.0,
                        "p5_delta": 0.0,
                        "p10_delta": 0.0,
                    }
                )
                continue
            rows.append(
                {
                    "variant": variant,
                    "risk_type": risk_row["risk_type"],
                    "num_samples": risk_row["num_samples"],
                    "error_rate": risk_row["error_rate"],
                    "ap_delta": risk_row.get("residual_ap_delta", 0.0),
                    "p1_delta": risk_row.get("residual_p1_delta", 0.0),
                    "p5_delta": risk_row.get("residual_p5_delta", 0.0),
                    "p10_delta": risk_row.get("residual_p10_delta", 0.0),
                }
            )
    return rows


def _dual_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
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


def _oracle_rows(rows: list[dict[str, Any]], *, objective: str) -> list[dict[str, Any]]:
    out = []
    for risk_type in sorted({row["risk_type"] for row in rows}):
        candidates = [row for row in rows if row["risk_type"] == risk_type]
        selected = max(candidates, key=lambda row: (float(row.get(objective, 0.0)), float(row.get("ap_delta", 0.0)), row["variant"]))
        out.append({"objective": objective, **selected})
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict[str, Any]], oracle_rows: list[dict[str, Any]], *, objective: str) -> str:
    lines = [
        "# Dual-Risk Oracle",
        "",
        f"Objective: `{objective}`",
        "",
        "## Oracle Selection",
        "",
        "| risk | selected variant | AP delta | P@1 delta | P@5 delta | P@10 delta |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in oracle_rows:
        lines.append(
            f"| {row['risk_type']} | {row['variant']} | {float(row['ap_delta']):+.4f} | "
            f"{float(row['p1_delta']):+.4f} | {float(row['p5_delta']):+.4f} | {float(row['p10_delta']):+.4f} |"
        )
    lines.extend(["", "## All Variants", "", "| variant | risk | AP delta | P@1 delta | P@5 delta | P@10 delta |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['risk_type']} | {float(row['ap_delta']):+.4f} | "
            f"{float(row['p1_delta']):+.4f} | {float(row['p5_delta']):+.4f} | {float(row['p10_delta']):+.4f} |"
        )
    return "\n".join(lines)
