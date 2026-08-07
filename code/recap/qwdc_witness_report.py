"""Report tables and plots for witness-route analyses."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def build_witness_route_report(
    *,
    route_report_path: str | Path,
    output_dir: str | Path,
    make_plots: bool = True,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = _read_json(route_report_path)

    high_confidence_rows = _high_confidence_rows(report)
    group_audit_rows = _group_audit_rows(report)
    group_selection_rows = _group_selection_rows(report)
    method_rows = _method_rows(report)

    _write_csv(output / "high_confidence_summary.csv", high_confidence_rows)
    _write_csv(output / "group_audit_summary.csv", group_audit_rows)
    _write_csv(output / "group_selection_stability.csv", group_selection_rows)
    _write_csv(output / "route_method_summary.csv", method_rows)

    summary = {
        "route_report_source": str(route_report_path),
        "num_samples": report.get("num_samples", 0),
        "error_rate": report.get("error_rate", 0.0),
        "method_summary": method_rows,
        "high_confidence_summary": high_confidence_rows,
        "group_audit_summary": group_audit_rows,
        "group_selection_stability": group_selection_rows,
        "artifacts": {
            "high_confidence_csv": str(output / "high_confidence_summary.csv"),
            "group_audit_csv": str(output / "group_audit_summary.csv"),
            "group_selection_csv": str(output / "group_selection_stability.csv"),
            "route_method_csv": str(output / "route_method_summary.csv"),
        },
    }
    if make_plots:
        summary["artifacts"].update(_write_plots(output, high_confidence_rows, group_audit_rows))
    _write_json(output / "witness_route_tables.json", summary)
    return summary


def _high_confidence_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in report.get("high_confidence", []):
        fraction = float(item.get("fraction", 0.0))
        for method in item.get("methods", []):
            top = method.get("top_risk", [{}])[0]
            rows.append(
                {
                    "fraction": fraction,
                    "num_samples": int(item.get("num_samples", 0)),
                    "error_rate": float(item.get("error_rate", 0.0)),
                    "method": method.get("name", ""),
                    "error_auroc": float(method.get("error_auroc", 0.0)),
                    "error_average_precision": float(method.get("error_average_precision", 0.0)),
                    "top1_precision": float(top.get("precision", 0.0)),
                    "top1_recall": float(top.get("recall", 0.0)),
                }
            )
    return rows


def _group_audit_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in report.get("by_group", []):
        confidence = item.get("confidence", {})
        qwdc = item.get("qwdc", {})
        fused = item.get("fused", {})
        rows.append(
            {
                "group": item.get("group", ""),
                "num_samples": int(item.get("num_samples", 0)),
                "error_rate": float(item.get("error_rate", 0.0)),
                "confidence_auroc": float(confidence.get("error_auroc", 0.0)),
                "qwdc_auroc": float(qwdc.get("error_auroc", 0.0)),
                "fused_auroc": float(fused.get("error_auroc", 0.0)),
                "fused_minus_confidence_auroc": float(item.get("fused_minus_confidence_auroc", 0.0)),
                "confidence_ap": float(confidence.get("error_average_precision", 0.0)),
                "qwdc_ap": float(qwdc.get("error_average_precision", 0.0)),
                "fused_ap": float(fused.get("error_average_precision", 0.0)),
                "near_perfect_qwdc": bool(float(qwdc.get("error_auroc", 0.0)) >= 0.995),
                "near_perfect_fused": bool(float(fused.get("error_auroc", 0.0)) >= 0.995),
            }
        )
    return rows


def _group_selection_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for fold in report.get("group_aware", {}).get("folds", []):
        for row in fold.get("groups", []):
            group = str(row.get("group", ""))
            bucket = buckets.setdefault(group, {"configs": {}, "betas": {}, "folds": 0, "num_test": 0})
            bucket["configs"][str(row.get("selected_config", ""))] = bucket["configs"].get(str(row.get("selected_config", "")), 0) + 1
            beta = str(row.get("selected_beta", ""))
            bucket["betas"][beta] = bucket["betas"].get(beta, 0) + 1
            bucket["folds"] += 1
            bucket["num_test"] += int(row.get("num_test", 0))
    rows = []
    for group, bucket in sorted(buckets.items()):
        top_config, top_config_count = _top_count(bucket["configs"])
        top_beta, top_beta_count = _top_count(bucket["betas"])
        folds = int(bucket["folds"])
        rows.append(
            {
                "group": group,
                "folds": folds,
                "num_test": int(bucket["num_test"]),
                "top_config": top_config,
                "top_config_count": top_config_count,
                "top_config_fraction": top_config_count / folds if folds else 0.0,
                "config_counts": json.dumps(bucket["configs"], sort_keys=True),
                "top_beta": top_beta,
                "top_beta_count": top_beta_count,
                "top_beta_fraction": top_beta_count / folds if folds else 0.0,
                "beta_counts": json.dumps(bucket["betas"], sort_keys=True),
                "stable_config": bool(folds > 0 and top_config_count == folds),
            }
        )
    return rows


def _method_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for section in ("global", "group_aware"):
        for method in report.get(section, {}).get("methods", []):
            top = method.get("top_risk", [{}])[0]
            rows.append(
                {
                    "route": section,
                    "method": method.get("name", ""),
                    "error_auroc": float(method.get("error_auroc", 0.0)),
                    "error_average_precision": float(method.get("error_average_precision", 0.0)),
                    "top1_precision": float(top.get("precision", 0.0)),
                    "top1_recall": float(top.get("recall", 0.0)),
                }
            )
    return rows


def _write_plots(output: Path, high_confidence_rows: list[dict[str, Any]], group_rows: list[dict[str, Any]]) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = {}
    for metric, filename, ylabel in (
        ("error_auroc", "high_confidence_auroc.png", "Error AUROC"),
        ("error_average_precision", "high_confidence_ap.png", "Error AP"),
        ("top1_precision", "high_confidence_top1.png", "Top 1% Error Precision"),
    ):
        plt.figure(figsize=(7, 4.5))
        for method in sorted({row["method"] for row in high_confidence_rows}):
            rows = sorted([row for row in high_confidence_rows if row["method"] == method], key=lambda row: row["fraction"])
            plt.plot([100 * row["fraction"] for row in rows], [row[metric] for row in rows], marker="o", label=method)
        plt.xlabel("Most-confident subset (%)")
        plt.ylabel(ylabel)
        plt.title(ylabel + " under high-confidence filtering")
        plt.legend()
        plt.tight_layout()
        path = output / filename
        plt.savefig(path, dpi=200)
        plt.close()
        artifacts[filename[:-4] + "_png"] = str(path)

    rows = sorted(group_rows, key=lambda row: row["fused_minus_confidence_auroc"], reverse=True)
    if rows:
        plt.figure(figsize=(8, 4.8))
        labels = [row["group"] for row in rows]
        values = [row["fused_minus_confidence_auroc"] for row in rows]
        plt.bar(range(len(rows)), values)
        plt.axhline(0.0, color="black", linewidth=0.8)
        plt.xticks(range(len(rows)), labels, rotation=35, ha="right")
        plt.ylabel("Fused - Confidence AUROC")
        plt.title("Group-aware routing gain by group")
        plt.tight_layout()
        path = output / "group_aware_gain.png"
        plt.savefig(path, dpi=200)
        plt.close()
        artifacts["group_aware_gain_png"] = str(path)
    return artifacts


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


def _top_count(counts: dict[str, int]) -> tuple[str, int]:
    if not counts:
        return "", 0
    key = max(counts, key=lambda item: (counts[item], item))
    return key, int(counts[key])
