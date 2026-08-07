"""Paper-oriented report tables and plots for QWDC/Witness Layer runs."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


def build_qwdc_report(
    *,
    layer_sweep_path: str | Path,
    selective_report_path: str | Path,
    fusion_report_path: str | Path,
    output_dir: str | Path,
    top_n_layers: int = 10,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Create compact tables and plots from existing QWDC reports."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    layer_sweep = _read_json(layer_sweep_path)
    selective = _read_json(selective_report_path)
    fusion = _read_json(fusion_report_path)

    layer_rows = [_layer_row(row) for row in layer_sweep.get("results", [])]
    layer_rows = [row for row in layer_rows if row is not None]
    ranked_layers = [row for row in layer_rows if row["layer"] is not None]
    ranked_layers = sorted(ranked_layers, key=lambda row: row["qwdc_error_auroc"], reverse=True)
    original = next((row for row in layer_rows if row["name"] == "original"), None)

    method_rows = _method_rows(selective)
    top_risk_rows = _top_risk_rows(selective)
    coverage_rows = _coverage_rows(selective)
    fusion_rows = _fusion_rows(fusion)

    _write_csv(output / "layer_sweep_summary.csv", layer_rows)
    _write_csv(output / "method_summary.csv", method_rows)
    _write_csv(output / "top_risk_precision.csv", top_risk_rows)
    _write_csv(output / "risk_coverage_summary.csv", coverage_rows)
    _write_csv(output / "fusion_summary.csv", fusion_rows)

    summary = {
        "layer_sweep_source": str(layer_sweep_path),
        "selective_report_source": str(selective_report_path),
        "fusion_report_source": str(fusion_report_path),
        "num_samples": selective.get("num_samples", fusion.get("num_samples", 0)),
        "error_rate": selective.get("error_rate"),
        "original_layer_row": original,
        "top_layers": ranked_layers[: int(top_n_layers)],
        "method_summary": method_rows,
        "fusion_heldout_pooled": fusion.get("heldout_pooled", {}),
        "selective_deltas_vs_confidence": selective.get("deltas_vs_confidence", []),
        "artifacts": {
            "layer_sweep_csv": str(output / "layer_sweep_summary.csv"),
            "method_summary_csv": str(output / "method_summary.csv"),
            "top_risk_precision_csv": str(output / "top_risk_precision.csv"),
            "risk_coverage_summary_csv": str(output / "risk_coverage_summary.csv"),
            "fusion_summary_csv": str(output / "fusion_summary.csv"),
        },
    }
    if make_plots:
        summary["artifacts"].update(_write_plots(output, layer_rows, top_risk_rows, coverage_rows, original))
    _write_json(output / "report_tables.json", summary)
    return summary


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _layer_row(row: dict[str, Any]) -> dict[str, Any] | None:
    name = str(row.get("name", ""))
    layer = None
    sign = ""
    match = re.fullmatch(r"layer(\d+)_(positive|negative)", name)
    if match:
        layer = int(match.group(1))
        sign = match.group(2)
    elif name == "original":
        sign = "original"
    elif name in {"manual", "manual_only", "all_positive"}:
        sign = name
    else:
        return None
    return {
        "name": name,
        "layer": layer,
        "sign": sign,
        "qwdc_error_auroc": float(row.get("qwdc_error_auroc", 0.0)),
        "qwdc_error_average_precision": float(row.get("qwdc_error_average_precision", 0.0)),
        "confidence_error_auroc": float(row.get("confidence_error_auroc", 0.0)),
        "raw_accuracy": float(row.get("raw_accuracy", 0.0)),
        "best_calibrated_accuracy": float(row.get("best_calibrated_accuracy", 0.0)),
        "mean_witness_alignment_gap": float(row.get("mean_witness_alignment_gap", 0.0)),
    }


def _method_rows(selective: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for method in selective.get("methods", []):
        rows.append(
            {
                "method": method.get("name", ""),
                "error_auroc": float(method.get("error_auroc", 0.0)),
                "error_average_precision": float(method.get("error_average_precision", 0.0)),
                "aurc": float(method.get("aurc", 0.0)),
                "eaurc": float(method.get("eaurc", 0.0)),
            }
        )
    return rows


def _top_risk_rows(selective: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for method in selective.get("methods", []):
        for item in method.get("top_risk", []):
            rows.append(
                {
                    "method": method.get("name", ""),
                    "budget": float(item.get("budget", 0.0)),
                    "num_reviewed": int(item.get("num_reviewed", 0)),
                    "precision": float(item.get("precision", 0.0)),
                    "recall": float(item.get("recall", 0.0)),
                    "lift": float(item.get("lift", 0.0)),
                }
            )
    return rows


def _coverage_rows(selective: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for method in selective.get("methods", []):
        for item in method.get("risk_coverage", []):
            rows.append(
                {
                    "method": method.get("name", ""),
                    "coverage": float(item.get("coverage", 0.0)),
                    "num_accepted": int(item.get("num_accepted", 0)),
                    "risk": float(item.get("risk", 0.0)),
                    "accuracy": float(item.get("accuracy", 0.0)),
                }
            )
    return rows


def _fusion_rows(fusion: dict[str, Any]) -> list[dict[str, Any]]:
    pooled = fusion.get("heldout_pooled", {})
    rows = [{"metric": key, "value": value} for key, value in sorted(pooled.items()) if not isinstance(value, list)]
    for key, value in sorted(pooled.items()):
        if isinstance(value, list) and len(value) == 2:
            rows.append({"metric": key, "value": "", "ci_low": value[0], "ci_high": value[1]})
    return rows


def _write_plots(
    output: Path,
    layer_rows: list[dict[str, Any]],
    top_risk_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    original: dict[str, Any] | None,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = {}
    positive = sorted([row for row in layer_rows if row["sign"] == "positive"], key=lambda row: row["layer"])
    negative = sorted([row for row in layer_rows if row["sign"] == "negative"], key=lambda row: row["layer"])
    plt.figure(figsize=(8, 4.8))
    if positive:
        plt.plot([row["layer"] for row in positive], [row["qwdc_error_auroc"] for row in positive], marker="o", label="positive")
    if negative:
        plt.plot([row["layer"] for row in negative], [row["qwdc_error_auroc"] for row in negative], marker="o", label="negative")
    if original:
        plt.axhline(original["qwdc_error_auroc"], color="gray", linestyle="--", label="all-layer original")
    plt.xlabel("Layer")
    plt.ylabel("Error AUROC")
    plt.title("Layer-wise Witness Risk")
    plt.legend()
    plt.tight_layout()
    path = output / "layer_sweep.png"
    plt.savefig(path, dpi=200)
    plt.close()
    artifacts["layer_sweep_png"] = str(path)

    plt.figure(figsize=(7, 4.5))
    for method in sorted({row["method"] for row in top_risk_rows}):
        rows = sorted([row for row in top_risk_rows if row["method"] == method], key=lambda row: row["budget"])
        plt.plot([100 * row["budget"] for row in rows], [row["precision"] for row in rows], marker="o", label=method)
    plt.xlabel("Review budget (%)")
    plt.ylabel("Error precision in top-risk queue")
    plt.title("Top-risk Error Precision")
    plt.legend()
    plt.tight_layout()
    path = output / "top_risk_precision.png"
    plt.savefig(path, dpi=200)
    plt.close()
    artifacts["top_risk_precision_png"] = str(path)

    plt.figure(figsize=(7, 4.5))
    for method in sorted({row["method"] for row in coverage_rows}):
        rows = sorted([row for row in coverage_rows if row["method"] == method], key=lambda row: row["coverage"])
        plt.plot([100 * row["coverage"] for row in rows], [row["accuracy"] for row in rows], marker="o", label=method)
    plt.xlabel("Coverage accepted (%)")
    plt.ylabel("Accuracy on accepted samples")
    plt.title("Risk-Coverage Accuracy")
    plt.legend()
    plt.tight_layout()
    path = output / "risk_coverage.png"
    plt.savefig(path, dpi=200)
    plt.close()
    artifacts["risk_coverage_png"] = str(path)
    return artifacts
