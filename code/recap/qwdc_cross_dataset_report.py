"""Cross-dataset reporting for QWDC witness-risk experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RUNS = (
    ("AMBER-D", "runs/qwdc_amber_d_qwen/witness_router_selection.json"),
    ("VSR", "runs/qwdc_all_layer_scores_full/witness_router_selection.json"),
    ("POPE", "runs/qwdc_pope_qwen_balanced/witness_router_selection.json"),
    ("HallusionBench", "runs/qwdc_hallusion_qwen/witness_router_selection.json"),
    ("Causal-HalBench", "runs/qwdc_causal_halbench_qwen/witness_router_selection.json"),
)


def default_runs(root: str | Path = ".") -> list[tuple[str, Path]]:
    base = Path(root)
    runs = []
    for name, relative in DEFAULT_RUNS:
        path = base / relative
        if path.exists():
            runs.append((name, path))
    return runs


def parse_run_specs(specs: Iterable[str], *, root: str | Path = ".") -> list[tuple[str, Path]]:
    runs = []
    base = Path(root)
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        elif ":" in spec:
            name, path = spec.split(":", 1)
        else:
            candidate = Path(spec)
            name, path = candidate.parent.name or candidate.stem, spec
        runs.append((name.strip(), (base / path.strip()).resolve() if not Path(path.strip()).is_absolute() else Path(path.strip())))
    return runs


def build_cross_dataset_report(
    runs: list[tuple[str, str | Path]],
    *,
    output_dir: str | Path,
    route: str = "selected_router",
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    loaded = [_load_dataset(name, path) for name, path in runs]
    report = {
        "datasets": loaded,
        "route": route,
        "main_rows": _main_rows(loaded, route=route),
        "method_rows": _method_rows(loaded),
        "review_budget_rows": _review_budget_rows(loaded),
        "high_confidence_rows": _high_confidence_rows(loaded),
        "group_rows": _group_rows(loaded, route=route),
    }
    _write_csv(output / "cross_dataset_main.csv", report["main_rows"])
    _write_csv(output / "cross_dataset_methods.csv", report["method_rows"])
    _write_csv(output / "review_budget_table.csv", report["review_budget_rows"])
    _write_csv(output / "high_confidence_slices.csv", report["high_confidence_rows"])
    _write_csv(output / "group_breakdown.csv", report["group_rows"])
    (output / "cross_dataset_summary.md").write_text(_markdown(report), encoding="utf-8")
    (output / "cross_dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "output_dir": str(output),
        "summary_md": str(output / "cross_dataset_summary.md"),
        "main_csv": str(output / "cross_dataset_main.csv"),
        "methods_csv": str(output / "cross_dataset_methods.csv"),
        "review_budget_csv": str(output / "review_budget_table.csv"),
        "high_confidence_csv": str(output / "high_confidence_slices.csv"),
        "group_csv": str(output / "group_breakdown.csv"),
        "json": str(output / "cross_dataset_report.json"),
        "num_datasets": len(loaded),
    }


def _load_dataset(name: str, path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    general_path = report_path.with_name("general_detector.json")
    general = json.loads(general_path.read_text(encoding="utf-8")) if general_path.exists() else {}
    return {
        "name": name,
        "report_path": str(report_path),
        "report": report,
        "general_detector_path": str(general_path) if general else "",
        "general_detector": general,
    }


def _main_rows(datasets: list[dict[str, Any]], *, route: str) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        report = dataset["report"]
        selected = _route(report, route)
        global_route = _route(report, "global")
        confidence = _method(selected, "confidence")
        qwdc = _method(selected, "qwdc")
        fused = _method(selected, "fused")
        global_fused = _method(global_route, "fused")
        portfolio = _method(dataset.get("general_detector", {}), "validation_gated_portfolio")
        rows.append(
            {
                "dataset": dataset["name"],
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "confidence_auroc": confidence.get("error_auroc", 0.0),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "qwdc_auroc": qwdc.get("error_auroc", 0.0),
                "qwdc_ap": qwdc.get("error_average_precision", 0.0),
                "global_fused_auroc": global_fused.get("error_auroc", 0.0),
                "global_fused_ap": global_fused.get("error_average_precision", 0.0),
                "guarded_fused_auroc": fused.get("error_auroc", 0.0),
                "guarded_fused_ap": fused.get("error_average_precision", 0.0),
                "guarded_fused_ap_delta": fused.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0),
                "guarded_fused_auroc_delta": fused.get("error_auroc", 0.0) - confidence.get("error_auroc", 0.0),
                "selected_fused_auroc": fused.get("error_auroc", 0.0),
                "selected_fused_ap": fused.get("error_average_precision", 0.0),
                "selected_fused_ap_delta": fused.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0),
                "selected_fused_auroc_delta": fused.get("error_auroc", 0.0) - confidence.get("error_auroc", 0.0),
                "portfolio_auroc": portfolio.get("error_auroc", 0.0),
                "portfolio_ap": portfolio.get("error_average_precision", 0.0),
                "portfolio_ap_delta": portfolio.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0)
                if portfolio
                else 0.0,
                "portfolio_p@10": _precision_at(portfolio, 0.10),
                "portfolio_p@10_delta": _precision_at(portfolio, 0.10) - _precision_at(confidence, 0.10) if portfolio else 0.0,
                "confidence_p@5": _precision_at(confidence, 0.05),
                "guarded_fused_p@5": _precision_at(fused, 0.05),
                "guarded_fused_p@5_delta": _precision_at(fused, 0.05) - _precision_at(confidence, 0.05),
                "selected_fused_p@5": _precision_at(fused, 0.05),
                "selected_fused_p@5_delta": _precision_at(fused, 0.05) - _precision_at(confidence, 0.05),
                "confidence_p@10": _precision_at(confidence, 0.10),
                "guarded_fused_p@10": _precision_at(fused, 0.10),
                "guarded_fused_p@10_delta": _precision_at(fused, 0.10) - _precision_at(confidence, 0.10),
                "selected_fused_p@10": _precision_at(fused, 0.10),
                "selected_fused_p@10_delta": _precision_at(fused, 0.10) - _precision_at(confidence, 0.10),
                "router_choices": _router_choices(report),
                "selected_configs": _counts_to_text(selected.get("selection_counts", [])),
                "selected_betas": _counts_to_text(selected.get("beta_counts", [])),
            }
        )
    return rows


def _method_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        report = dataset["report"]
        for route_name in ("global", "selected_router"):
            route = _route(report, route_name)
            for method in route.get("methods", []):
                rows.append(
                    {
                        "dataset": dataset["name"],
                        "route": route_name,
                        "method": method.get("name", ""),
                        "error_auroc": method.get("error_auroc", 0.0),
                        "error_average_precision": method.get("error_average_precision", 0.0),
                        "precision_at_1pct": _precision_at(method, 0.01),
                        "precision_at_5pct": _precision_at(method, 0.05),
                        "precision_at_10pct": _precision_at(method, 0.10),
                    }
                )
        general = dataset.get("general_detector", {})
        for method in general.get("methods", []):
            rows.append(
                {
                    "dataset": dataset["name"],
                    "route": "general_detector",
                    "method": method.get("name", ""),
                    "error_auroc": method.get("error_auroc", 0.0),
                    "error_average_precision": method.get("error_average_precision", 0.0),
                    "precision_at_1pct": _precision_at(method, 0.01),
                    "precision_at_5pct": _precision_at(method, 0.05),
                    "precision_at_10pct": _precision_at(method, 0.10),
                }
            )
    return rows


def _review_budget_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        report = dataset["report"]
        for route_name in ("global", "selected_router"):
            route = _route(report, route_name)
            for method in route.get("methods", []):
                for item in method.get("top_risk", []):
                    rows.append(
                        {
                            "dataset": dataset["name"],
                            "route": route_name,
                            "method": method.get("name", ""),
                            "budget": item.get("budget", 0.0),
                            "num_reviewed": item.get("num_reviewed", 0),
                            "precision": item.get("precision", 0.0),
                            "recall": item.get("recall", 0.0),
                        }
                    )
    return rows


def _high_confidence_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        report = dataset["report"]
        for route_name, slices in report.get("high_confidence", {}).items():
            for slice_row in slices:
                methods = {method.get("name"): method for method in slice_row.get("methods", [])}
                conf = methods.get("confidence", {})
                fused = methods.get("fused", {})
                for method in slice_row.get("methods", []):
                    rows.append(
                        {
                            "dataset": dataset["name"],
                            "route": route_name,
                            "fraction": slice_row.get("fraction", 0.0),
                            "num_samples": slice_row.get("num_samples", 0),
                            "error_rate": slice_row.get("error_rate", 0.0),
                            "method": method.get("name", ""),
                            "error_auroc": method.get("error_auroc", 0.0),
                            "error_average_precision": method.get("error_average_precision", 0.0),
                            "ap_delta_vs_confidence": method.get("error_average_precision", 0.0)
                            - conf.get("error_average_precision", 0.0),
                            "fused_ap_delta_vs_confidence": fused.get("error_average_precision", 0.0)
                            - conf.get("error_average_precision", 0.0),
                            "precision_at_1pct": _precision_at(method, 0.01),
                            "precision_at_5pct": _precision_at(method, 0.05),
                            "precision_at_10pct": _precision_at(method, 0.10),
                        }
                    )
    return rows


def _group_rows(datasets: list[dict[str, Any]], *, route: str) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        for group in dataset["report"].get("by_group", {}).get(route, []):
            confidence = group.get("confidence", {})
            qwdc = group.get("qwdc", {})
            fused = group.get("fused", {})
            rows.append(
                {
                    "dataset": dataset["name"],
                    "route": route,
                    "group": group.get("group", ""),
                    "num_samples": group.get("num_samples", 0),
                    "error_rate": group.get("error_rate", 0.0),
                    "confidence_auroc": confidence.get("error_auroc", 0.0),
                    "confidence_ap": confidence.get("error_average_precision", 0.0),
                    "qwdc_auroc": qwdc.get("error_auroc", 0.0),
                    "qwdc_ap": qwdc.get("error_average_precision", 0.0),
                    "fused_auroc": fused.get("error_auroc", 0.0),
                    "fused_ap": fused.get("error_average_precision", 0.0),
                    "fused_auroc_delta": fused.get("error_auroc", 0.0) - confidence.get("error_auroc", 0.0),
                    "fused_ap_delta": fused.get("error_average_precision", 0.0) - confidence.get("error_average_precision", 0.0),
                    "confidence_p@5": _group_precision_at(group, "confidence", 0.05),
                    "fused_p@5": _group_precision_at(group, "fused", 0.05),
                    "fused_p@5_delta": _group_precision_at(group, "fused", 0.05)
                    - _group_precision_at(group, "confidence", 0.05),
                }
            )
    return sorted(rows, key=lambda row: (row["dataset"], -float(row["fused_ap_delta"])))


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# QWDC Cross-Dataset Witness Risk Report",
        "",
        "## Main Result",
        "",
        _markdown_table(
            report["main_rows"],
            [
                ("dataset", "dataset"),
                ("num_samples", "n"),
                ("error_rate", "err"),
                ("confidence_ap", "conf AP"),
                ("selected_fused_ap", "selected fused AP"),
                ("selected_fused_ap_delta", "AP delta"),
                ("selected_fused_p@10_delta", "P@10 delta"),
                ("portfolio_ap", "portfolio AP"),
                ("portfolio_ap_delta", "portfolio delta"),
                ("router_choices", "router"),
            ],
        ),
        "",
        "## Detector Takeaway",
        "",
        _detector_takeaway(report["main_rows"]),
        "",
        "## High-Confidence Slices",
        "",
        _markdown_table(_best_high_confidence_rows(report["high_confidence_rows"]), [
            ("dataset", "dataset"),
            ("route", "route"),
            ("fraction", "conf slice"),
            ("error_rate", "err"),
            ("method", "method"),
            ("error_average_precision", "AP"),
            ("ap_delta_vs_confidence", "AP delta"),
            ("precision_at_5pct", "P@5"),
        ]),
        "",
        "## Best Group Gains",
        "",
        _markdown_table(_best_group_rows(report["group_rows"]), [
            ("dataset", "dataset"),
            ("group", "group"),
            ("num_samples", "n"),
            ("error_rate", "err"),
            ("confidence_ap", "conf AP"),
            ("fused_ap", "fused AP"),
            ("fused_ap_delta", "AP delta"),
            ("fused_p@5_delta", "P@5 delta"),
        ]),
        "",
        "## Reading",
        "",
        "- Treat `selected_router` as the guarded method: it can choose a router only when validation evidence is strong, otherwise it falls back to global.",
        "- A positive `AP delta` means witness risk helps rank errors above confidence alone.",
        "- The clearest paper claim should come from slices/groups where confidence is weak but witness fusion is positive, not from forcing average gains on every dataset.",
        "",
    ]
    return "\n".join(lines)


def _best_high_confidence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fused = [row for row in rows if row.get("method") == "fused" and row.get("route") == "selected_router"]
    positive = [row for row in fused if float(row.get("ap_delta_vs_confidence", 0.0)) > 0.0 and float(row.get("error_rate", 0.0)) > 0.0]
    return sorted(positive or fused, key=lambda row: (row["dataset"], -float(row.get("ap_delta_vs_confidence", 0.0))))[:18]


def _best_group_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positive = [row for row in rows if float(row.get("fused_ap_delta", 0.0)) > 0.0]
    return sorted(positive or rows, key=lambda row: (row["dataset"], -float(row.get("fused_ap_delta", 0.0))))[:18]


def _route(report: dict[str, Any], name: str) -> dict[str, Any]:
    if name in report:
        return report[name]
    return report.get("global", {})


def _method(route: dict[str, Any], name: str) -> dict[str, Any]:
    for method in route.get("methods", []):
        if method.get("name") == name:
            return method
    return {}


def _detector_takeaway(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No datasets._"
    wins = [row for row in rows if float(row.get("selected_fused_ap_delta", 0.0)) > 0.0]
    strong = [row for row in rows if float(row.get("selected_fused_ap_delta", 0.0)) >= 0.03]
    losses = [row for row in rows if float(row.get("selected_fused_ap_delta", 0.0)) < 0.0]
    return (
        f"- `selected_router/fused` improves AP over confidence on {len(wins)}/{len(rows)} datasets.\n"
        f"- Gains are >= 0.03 AP on {len(strong)}/{len(rows)} datasets: "
        f"{', '.join(str(row['dataset']) for row in strong) or 'none'}.\n"
        f"- Negative-transfer datasets: {', '.join(str(row['dataset']) for row in losses) or 'none'}."
    )


def _precision_at(method: dict[str, Any], budget: float) -> float:
    for item in method.get("top_risk", []):
        if abs(float(item.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(item.get("precision", 0.0))
    return 0.0


def _group_precision_at(group: dict[str, Any], method: str, budget: float) -> float:
    for item in group.get("top_risk", {}).get(method, []):
        if abs(float(item.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(item.get("precision", 0.0))
    return 0.0


def _router_choices(report: dict[str, Any]) -> str:
    folds = report.get("selected_router", {}).get("folds", [])
    choices = [{"value": row.get("selected_candidate", ""), "count": 1} for row in folds]
    counts: dict[str, int] = {}
    for item in choices:
        value = str(item["value"])
        counts[value] = counts.get(value, 0) + 1
    return "; ".join(f"{key}:{counts[key]}" for key in sorted(counts, key=lambda k: (-counts[k], k))) or "n/a"


def _counts_to_text(rows: list[dict[str, Any]]) -> str:
    return "; ".join(f"{row.get('value')}:{row.get('count')}" for row in rows[:4])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(row.get(key, "")) for key, _ in columns) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
