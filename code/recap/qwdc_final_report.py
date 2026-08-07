"""Final report for consistency-guarded polarity QWDC."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows
from recap.qwdc_witness_router_selection import _heldout_global, _heldout_selected_router


DEFAULT_DATASETS = (
    (
        "AMBER-D",
        "runs/qwdc_amber_d_qwen/witness_router_selection.json",
        "runs/qwdc_amber_d_qwen/polarity_guard_top10_folds3.json",
    ),
    (
        "VSR",
        "runs/qwdc_all_layer_scores_full/witness_router_selection.json",
        "runs/qwdc_all_layer_scores_full/polarity_guard_top10_folds3.json",
    ),
    (
        "POPE",
        "runs/qwdc_pope_qwen_balanced/witness_router_selection.json",
        "runs/qwdc_pope_qwen_balanced/polarity_guard_top10_folds3.json",
    ),
)


def build_final_report(
    *,
    output_dir: str | Path,
    datasets: list[tuple[str, str | Path, str | Path]] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    specs = datasets or [(name, old, new) for name, old, new in DEFAULT_DATASETS if Path(old).exists() and Path(new).exists()]
    main_rows = []
    method_rows = []
    breakdown_rows = []
    for name, old_path, final_path in specs:
        print(f"[final-report] Loading {name}", flush=True)
        old_report = _read_json(old_path)
        final_report = _read_json(final_path)
        main_rows.append(_main_row(name, old_report, final_report))
        method_rows.extend(_method_rows(name, old_report, final_report))
        print(f"[final-report] Reconstructing slice breakdowns for {name}", flush=True)
        breakdown_rows.extend(_breakdown_rows(name, old_report, final_report))

    _write_csv(output / "final_cross_dataset_summary.csv", main_rows)
    _write_csv(output / "final_method_summary.csv", method_rows)
    _write_csv(output / "polarity_breakdown.csv", breakdown_rows)
    (output / "final_cross_dataset_summary.md").write_text(_markdown_main(main_rows, breakdown_rows), encoding="utf-8")
    (output / "polarity_breakdown.md").write_text(_markdown_breakdown(breakdown_rows), encoding="utf-8")
    return {
        "output_dir": str(output),
        "summary_md": str(output / "final_cross_dataset_summary.md"),
        "summary_csv": str(output / "final_cross_dataset_summary.csv"),
        "method_csv": str(output / "final_method_summary.csv"),
        "breakdown_md": str(output / "polarity_breakdown.md"),
        "breakdown_csv": str(output / "polarity_breakdown.csv"),
        "num_datasets": len(main_rows),
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _main_row(name: str, old: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    confidence = _method(old["selected_router"], "confidence")
    old_fused = _method(old["selected_router"], "fused")
    final_fused = _method(final["consistent"], "fused")
    return {
        "dataset": name,
        "num_samples": final.get("num_samples", old.get("num_samples", 0)),
        "error_rate": final.get("error_rate", old.get("error_rate", 0.0)),
        "polarity_enabled": bool(final.get("consistent_enabled", False)),
        "non_global_folds": int(final.get("non_global_fold_count", 0)),
        "selection_metric": final.get("selection_metric", ""),
        "confidence_ap": confidence.get("error_average_precision", 0.0),
        "old_fused_ap": old_fused.get("error_average_precision", 0.0),
        "final_fused_ap": final_fused.get("error_average_precision", 0.0),
        "final_ap_delta_vs_old": final_fused.get("error_average_precision", 0.0) - old_fused.get("error_average_precision", 0.0),
        "old_p1": _precision_at(old_fused, 0.01),
        "final_p1": _precision_at(final_fused, 0.01),
        "final_p1_delta_vs_old": _precision_at(final_fused, 0.01) - _precision_at(old_fused, 0.01),
        "old_p5": _precision_at(old_fused, 0.05),
        "final_p5": _precision_at(final_fused, 0.05),
        "final_p5_delta_vs_old": _precision_at(final_fused, 0.05) - _precision_at(old_fused, 0.05),
        "old_p10": _precision_at(old_fused, 0.10),
        "final_p10": _precision_at(final_fused, 0.10),
        "final_p10_delta_vs_old": _precision_at(final_fused, 0.10) - _precision_at(old_fused, 0.10),
        "selected_candidates": ";".join(final.get("selected_candidates", [])),
    }


def _method_rows(name: str, old: dict[str, Any], final: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    routes = [
        ("old_guarded", old["selected_router"]),
        ("final_global", final["global"]),
        ("final_polarity", final["polarity"]),
        ("final_consistent", final["consistent"]),
    ]
    for route_name, route in routes:
        for method in route.get("methods", []):
            rows.append(
                {
                    "dataset": name,
                    "route": route_name,
                    "method": method.get("name", ""),
                    "error_auroc": method.get("error_auroc", 0.0),
                    "error_average_precision": method.get("error_average_precision", 0.0),
                    "precision_at_1pct": _precision_at(method, 0.01),
                    "precision_at_5pct": _precision_at(method, 0.05),
                    "precision_at_10pct": _precision_at(method, 0.10),
                }
            )
    return rows


def _breakdown_rows(name: str, old_report: dict[str, Any], final_report: dict[str, Any]) -> list[dict[str, Any]]:
    features_path = final_report.get("features") or old_report.get("features")
    if not features_path:
        return []
    rows = read_feature_rows(features_path)
    old_eval = _reconstruct_old(rows, old_report)
    final_eval = _reconstruct_final(rows, final_report)
    enriched = []
    for index, row in enumerate(final_eval["rows"]):
        enriched.append(
            {
                **row,
                "error": float(final_eval["labels"][index]),
                "confidence": float(final_eval["confidence"][index]),
                "old_fused": float(old_eval["fused"][index]),
                "final_fused": float(final_eval["fused"][index]),
            }
        )
    out = []
    for key, label in _slice_specs(enriched):
        subset = [row for row in enriched if key(row)]
        if len(subset) >= 10:
            out.append(_breakdown_row(name, label, subset))
    return sorted(out, key=lambda row: (row["dataset"], row["slice_type"], row["slice_value"]))


def _reconstruct_old(rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    return _heldout_selected_router(
        usable,
        config_names=config_names,
        router_specs=list(report.get("router_specs", [])),
        betas=default_betas(),
        folds=int(report.get("fold_count", 5)),
        inner_folds=int(report.get("inner_fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "error_average_precision")),
        config_selection_method=str(report.get("config_selection_method", "qwdc")),
        router_selection_method=str(report.get("router_selection_method", "fused")),
        include_confidence_fallback=bool(report.get("include_confidence_fallback", False)),
        min_router_gain=float(report.get("min_router_gain", 0.05)),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
    )


def _reconstruct_final(rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    if not bool(report.get("consistent_enabled", False)):
        return _heldout_global(
            usable,
            config_names=config_names,
            betas=default_betas(),
            folds=int(report.get("fold_count", 5)),
            seed=0,
            selection_metric=str(report.get("selection_metric", "error_average_precision")),
            config_selection_method=str(report.get("config_selection_method", "qwdc")),
        )
    return _heldout_selected_router(
        usable,
        config_names=config_names,
        router_specs=list(report.get("router_specs", [])),
        betas=default_betas(),
        folds=int(report.get("fold_count", 5)),
        inner_folds=int(report.get("inner_fold_count", 5)),
        seed=0,
        selection_metric=str(report.get("selection_metric", "top_10_precision")),
        config_selection_method=str(report.get("config_selection_method", "qwdc")),
        router_selection_method=str(report.get("router_selection_method", "fused")),
        include_confidence_fallback=bool(report.get("include_confidence_fallback", False)),
        min_router_gain=float(report.get("min_router_gain", 0.001)),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
    )


def _slice_specs(rows: list[dict[str, Any]]):
    values = []
    for field in ("pred_answer", "target_answer", "group"):
        for value in sorted({str(row.get(field, "")) for row in rows}):
            values.append((lambda row, field=field, value=value: str(row.get(field, "")) == value, f"{field}={value}"))
    for pred in sorted({str(row.get("pred_answer", "")) for row in rows}):
        for target in sorted({str(row.get("target_answer", "")) for row in rows}):
            values.append(
                (
                    lambda row, pred=pred, target=target: str(row.get("pred_answer", "")) == pred
                    and str(row.get("target_answer", "")) == target,
                    f"transition={pred}->{target}",
                )
            )
    return values


def _breakdown_row(dataset: str, label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    slice_type, slice_value = label.split("=", 1)
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence"]) for row in rows]
    old = [float(row["old_fused"]) for row in rows]
    final = [float(row["final_fused"]) for row in rows]
    return {
        "dataset": dataset,
        "slice_type": slice_type,
        "slice_value": slice_value,
        "num_samples": len(rows),
        "error_rate": mean(labels),
        "confidence_ap": average_precision(labels, confidence),
        "old_ap": average_precision(labels, old),
        "final_ap": average_precision(labels, final),
        "final_ap_delta_vs_old": average_precision(labels, final) - average_precision(labels, old),
        "confidence_auroc": roc_auc(labels, confidence),
        "old_auroc": roc_auc(labels, old),
        "final_auroc": roc_auc(labels, final),
        "old_p5": _top_precision(labels, old, 0.05),
        "final_p5": _top_precision(labels, final, 0.05),
        "final_p5_delta_vs_old": _top_precision(labels, final, 0.05) - _top_precision(labels, old, 0.05),
        "old_p10": _top_precision(labels, old, 0.10),
        "final_p10": _top_precision(labels, final, 0.10),
        "final_p10_delta_vs_old": _top_precision(labels, final, 0.10) - _top_precision(labels, old, 0.10),
    }


def _method(route: dict[str, Any], name: str) -> dict[str, Any]:
    for method in route.get("methods", []):
        if method.get("name") == name:
            return method
    return {}


def _precision_at(method: dict[str, Any], budget: float) -> float:
    for item in method.get("top_risk", []):
        if abs(float(item.get("budget", -1.0)) - float(budget)) < 1e-8:
            return float(item.get("precision", 0.0))
    return 0.0


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(len(labels) * budget + 0.999999)))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    return mean(selected)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_main(rows: list[dict[str, Any]], breakdown_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Final QWDC Polarity Report",
        "",
        "| dataset | n | enabled | old AP | final AP | AP delta | old P@1 | final P@1 | P@1 delta | old P@10 | final P@10 | P@10 delta |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['num_samples']} | {row['polarity_enabled']} | {row['old_fused_ap']:.4f} | {row['final_fused_ap']:.4f} | {row['final_ap_delta_vs_old']:.4f} | {row['old_p1']:.4f} | {row['final_p1']:.4f} | {row['final_p1_delta_vs_old']:.4f} | {row['old_p10']:.4f} | {row['final_p10']:.4f} | {row['final_p10_delta_vs_old']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Largest Non-Degenerate Gains",
            "",
            _markdown_breakdown_table(_top_breakdowns(breakdown_rows)),
            "",
            "## Largest Non-Degenerate Losses",
            "",
            _markdown_breakdown_table(_bottom_breakdowns(breakdown_rows)),
        ]
    )
    return "\n".join(lines)


def _markdown_breakdown(rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            "# Polarity Breakdown",
            "",
            "## Largest Non-Degenerate Gains",
            "",
            _markdown_breakdown_table(_top_breakdowns(rows, limit=40)),
            "",
            "## Largest Non-Degenerate Losses",
            "",
            _markdown_breakdown_table(_bottom_breakdowns(rows, limit=40)),
        ]
    )


def _top_breakdowns(rows: list[dict[str, Any]], *, limit: int = 18) -> list[dict[str, Any]]:
    candidates = [row for row in _non_degenerate(rows) if float(row.get("final_ap_delta_vs_old", 0.0)) > 0.0]
    return sorted(candidates, key=lambda row: float(row.get("final_ap_delta_vs_old", 0.0)), reverse=True)[:limit]


def _bottom_breakdowns(rows: list[dict[str, Any]], *, limit: int = 18) -> list[dict[str, Any]]:
    candidates = [row for row in _non_degenerate(rows) if float(row.get("final_ap_delta_vs_old", 0.0)) < 0.0]
    return sorted(candidates, key=lambda row: float(row.get("final_ap_delta_vs_old", 0.0)))[:limit]


def _non_degenerate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if 0.0 < float(row.get("error_rate", 0.0)) < 1.0]


def _markdown_breakdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| dataset | slice | n | err | old AP | final AP | AP delta | old P@10 | final P@10 | P@10 delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        label = f"{row['slice_type']}={row['slice_value']}"
        lines.append(
            f"| {row['dataset']} | {label} | {row['num_samples']} | {row['error_rate']:.4f} | {row['old_ap']:.4f} | {row['final_ap']:.4f} | {row['final_ap_delta_vs_old']:.4f} | {row['old_p10']:.4f} | {row['final_p10']:.4f} | {row['final_p10_delta_vs_old']:.4f} |"
        )
    return "\n".join(lines)
