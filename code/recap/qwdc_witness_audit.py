"""Sanity audits for witness-route results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_selective import parse_fractions


def build_witness_audit(
    *,
    features_path: str | Path,
    route_report_path: str | Path,
    output_dir: str | Path,
    fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    near_perfect_threshold: float = 0.995,
    min_slice_size: int = 20,
    make_plots: bool = True,
) -> dict[str, Any]:
    rows = _read_jsonl(features_path)
    route = _read_json(route_report_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    global_config = _top_value(route.get("global", {}).get("selection_counts", [])) or "original"
    group_configs = _group_top_configs(route)
    high_rows = _high_confidence_group_label_rows(
        rows,
        fractions=fractions,
        global_config=global_config,
        min_slice_size=min_slice_size,
    )
    near_groups = _near_perfect_groups(route, threshold=near_perfect_threshold)
    near_rows, direction_rows = _near_perfect_audit_rows(
        rows,
        route,
        near_groups=near_groups,
        group_configs=group_configs,
    )

    _write_csv(output / "high_confidence_group_label_audit.csv", high_rows)
    _write_csv(output / "near_perfect_group_audit.csv", near_rows)
    _write_csv(output / "near_perfect_direction_audit.csv", direction_rows)

    summary = {
        "features": str(features_path),
        "route_report": str(route_report_path),
        "num_samples": len(rows),
        "global_config": global_config,
        "near_perfect_threshold": float(near_perfect_threshold),
        "near_perfect_groups": near_groups,
        "artifacts": {
            "high_confidence_group_label_csv": str(output / "high_confidence_group_label_audit.csv"),
            "near_perfect_group_csv": str(output / "near_perfect_group_audit.csv"),
            "near_perfect_direction_csv": str(output / "near_perfect_direction_audit.csv"),
        },
        "headline": _headline(high_rows, near_rows),
    }
    if make_plots:
        summary["artifacts"].update(_write_plots(output, high_rows, near_rows))
    _write_json(output / "witness_audit_summary.json", summary)
    return summary


def _high_confidence_group_label_rows(
    rows: list[dict[str, Any]],
    *,
    fractions: Sequence[float],
    global_config: str,
    min_slice_size: int,
) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: float(row.get("confidence_margin", 0.0)), reverse=True)
    out = []
    for fraction in fractions:
        count = max(1, min(len(ordered), int(round(len(ordered) * float(fraction)))))
        subset = ordered[:count]
        for group_key in ("__overall__", "group", "target_answer", "pred_answer", "group_target_pred"):
            buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for row in subset:
                if group_key == "__overall__":
                    key = ("ALL", "ALL", "ALL")
                elif group_key == "group":
                    key = (str(row.get("group", "")), "ALL", "ALL")
                elif group_key == "target_answer":
                    key = ("ALL", str(row.get("target_answer", "")), "ALL")
                elif group_key == "pred_answer":
                    key = ("ALL", "ALL", str(row.get("pred_answer", "")))
                else:
                    key = (str(row.get("group", "")), str(row.get("target_answer", "")), str(row.get("pred_answer", "")))
                buckets.setdefault(key, []).append(row)
            for (group, target, pred), bucket in sorted(buckets.items()):
                if len(bucket) < int(min_slice_size) and group_key != "__overall__":
                    continue
                labels = [float(row.get("error", 0.0)) for row in bucket]
                confidence = [float(row.get("confidence_risk", 0.0)) for row in bucket]
                qwdc = [_risk_for_config(row, global_config) for row in bucket]
                out.append(
                    {
                        "fraction": float(fraction),
                        "slice_type": group_key,
                        "group": group,
                        "target_answer": target,
                        "pred_answer": pred,
                        "num_samples": len(bucket),
                        "error_rate": mean(labels),
                        "target_yes_rate": mean([1.0 if str(row.get("target_answer", "")).lower() == "yes" else 0.0 for row in bucket]),
                        "pred_yes_rate": mean([1.0 if str(row.get("pred_answer", "")).lower() == "yes" else 0.0 for row in bucket]),
                        "confidence_auroc": roc_auc(labels, confidence),
                        "qwdc_auroc": roc_auc(labels, qwdc),
                        "qwdc_minus_confidence_auroc": roc_auc(labels, qwdc) - roc_auc(labels, confidence),
                        "confidence_ap": average_precision(labels, confidence),
                        "qwdc_ap": average_precision(labels, qwdc),
                        "qwdc_top1_precision": _top_precision(labels, qwdc, 0.01),
                    }
                )
    return out


def _near_perfect_audit_rows(
    rows: list[dict[str, Any]],
    route: dict[str, Any],
    *,
    near_groups: list[str],
    group_configs: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_group_metrics = {str(row.get("group", "")): row for row in route.get("by_group", [])}
    summary_rows = []
    direction_rows = []
    for group in near_groups:
        group_rows = [row for row in rows if str(row.get("group", "")) == group]
        if not group_rows:
            continue
        config = group_configs.get(group, "original")
        labels = [float(row.get("error", 0.0)) for row in group_rows]
        risks = [_risk_for_config(row, config) for row in group_rows]
        errors = [row for row in group_rows if float(row.get("error", 0.0)) > 0.5]
        pred_yes_gold_no = [row for row in errors if _pred(row) == "yes" and _target(row) == "no"]
        pred_no_gold_yes = [row for row in errors if _pred(row) == "no" and _target(row) == "yes"]
        metrics = by_group_metrics.get(group, {})
        qwdc_metrics = metrics.get("qwdc", {}) if isinstance(metrics, dict) else {}
        fused_metrics = metrics.get("fused", {}) if isinstance(metrics, dict) else {}
        summary_rows.append(
            {
                "group": group,
                "selected_config": config,
                "num_samples": len(group_rows),
                "error_rate": mean(labels),
                "target_yes_rate": mean([1.0 if _target(row) == "yes" else 0.0 for row in group_rows]),
                "pred_yes_rate": mean([1.0 if _pred(row) == "yes" else 0.0 for row in group_rows]),
                "error_pred_yes_gold_no_fraction": len(pred_yes_gold_no) / len(errors) if errors else 0.0,
                "error_pred_no_gold_yes_fraction": len(pred_no_gold_yes) / len(errors) if errors else 0.0,
                "selected_risk_auroc": roc_auc(labels, risks),
                "selected_risk_ap": average_precision(labels, risks),
                "reported_qwdc_auroc": float(qwdc_metrics.get("error_auroc", 0.0)),
                "reported_fused_auroc": float(fused_metrics.get("error_auroc", 0.0)),
                "risk_unique_6dp": len({round(value, 6) for value in risks}),
                "risk_min": min(risks) if risks else 0.0,
                "risk_q25": _quantile(risks, 0.25),
                "risk_median": _quantile(risks, 0.5),
                "risk_q75": _quantile(risks, 0.75),
                "risk_max": max(risks) if risks else 0.0,
                "risk_mean_correct": mean([risk for row, risk in zip(group_rows, risks) if float(row.get("error", 0.0)) <= 0.5]),
                "risk_mean_error": mean([risk for row, risk in zip(group_rows, risks) if float(row.get("error", 0.0)) > 0.5]),
                "direction_dominant": bool(errors and max(len(pred_yes_gold_no), len(pred_no_gold_yes)) / len(errors) >= 0.9),
                "risk_binary_like": bool(len({round(value, 4) for value in risks}) <= 4),
            }
        )

        buckets: dict[tuple[str, str], list[tuple[dict[str, Any], float]]] = {}
        for row, risk in zip(group_rows, risks):
            buckets.setdefault((_target(row), _pred(row)), []).append((row, risk))
        for (target, pred), bucket in sorted(buckets.items()):
            bucket_labels = [float(row.get("error", 0.0)) for row, _ in bucket]
            bucket_risks = [risk for _, risk in bucket]
            direction_rows.append(
                {
                    "group": group,
                    "target_answer": target,
                    "pred_answer": pred,
                    "num_samples": len(bucket),
                    "error_count": sum(1 for label in bucket_labels if label > 0.5),
                    "error_rate": mean(bucket_labels),
                    "mean_confidence_margin": mean([float(row.get("confidence_margin", 0.0)) for row, _ in bucket]),
                    "mean_selected_risk": mean(bucket_risks),
                    "risk_min": min(bucket_risks) if bucket_risks else 0.0,
                    "risk_median": _quantile(bucket_risks, 0.5),
                    "risk_max": max(bucket_risks) if bucket_risks else 0.0,
                }
            )
    return summary_rows, direction_rows


def _near_perfect_groups(route: dict[str, Any], *, threshold: float) -> list[str]:
    groups = []
    for row in route.get("by_group", []):
        qwdc = row.get("qwdc", {})
        fused = row.get("fused", {})
        if float(qwdc.get("error_auroc", 0.0)) >= threshold or float(fused.get("error_auroc", 0.0)) >= threshold:
            groups.append(str(row.get("group", "")))
    return groups


def _group_top_configs(route: dict[str, Any]) -> dict[str, str]:
    counts: dict[str, dict[str, int]] = {}
    for fold in route.get("group_aware", {}).get("folds", []):
        for row in fold.get("groups", []):
            group = str(row.get("group", ""))
            config = str(row.get("selected_config", ""))
            counts.setdefault(group, {})[config] = counts.setdefault(group, {}).get(config, 0) + 1
    return {group: max(configs, key=lambda config: (configs[config], config)) for group, configs in counts.items() if configs}


def _headline(high_rows: list[dict[str, Any]], near_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def find_overall(fraction: float, method: str) -> dict[str, Any]:
        for row in high_rows:
            if row.get("slice_type") == "__overall__" and abs(float(row.get("fraction", 0.0)) - fraction) < 1e-9 and row.get("group") == "ALL":
                if method == "confidence":
                    return {"auroc": row["confidence_auroc"], "ap": row["confidence_ap"]}
                if method == "qwdc":
                    return {"auroc": row["qwdc_auroc"], "ap": row["qwdc_ap"], "top1": row["qwdc_top1_precision"]}
        return {}

    return {
        "high_confidence_10_confidence": find_overall(0.1, "confidence"),
        "high_confidence_10_qwdc": find_overall(0.1, "qwdc"),
        "near_perfect_groups": [row["group"] for row in near_rows],
        "direction_dominant_groups": [row["group"] for row in near_rows if row.get("direction_dominant")],
        "risk_binary_like_groups": [row["group"] for row in near_rows if row.get("risk_binary_like")],
    }


def _write_plots(output: Path, high_rows: list[dict[str, Any]], near_rows: list[dict[str, Any]]) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = {}
    overall = [row for row in high_rows if row.get("slice_type") == "__overall__"]
    if overall:
        fractions = sorted({float(row["fraction"]) for row in overall})
        conf = [next(row for row in overall if float(row["fraction"]) == frac)["confidence_auroc"] for frac in fractions]
        qwdc = [next(row for row in overall if float(row["fraction"]) == frac)["qwdc_auroc"] for frac in fractions]
        plt.figure(figsize=(7, 4.5))
        plt.plot([100 * frac for frac in fractions], conf, marker="o", label="confidence")
        plt.plot([100 * frac for frac in fractions], qwdc, marker="o", label="qwdc")
        plt.xlabel("Most-confident subset (%)")
        plt.ylabel("Error AUROC")
        plt.title("High-confidence group/label audit")
        plt.legend()
        plt.tight_layout()
        path = output / "audit_high_confidence_overall.png"
        plt.savefig(path, dpi=200)
        plt.close()
        artifacts["high_confidence_overall_png"] = str(path)

    if near_rows:
        plt.figure(figsize=(8, 4.8))
        labels = [row["group"] for row in near_rows]
        yes_no = [row["error_pred_yes_gold_no_fraction"] for row in near_rows]
        no_yes = [row["error_pred_no_gold_yes_fraction"] for row in near_rows]
        x = list(range(len(near_rows)))
        plt.bar([i - 0.18 for i in x], yes_no, width=0.36, label="pred=yes gold=no")
        plt.bar([i + 0.18 for i in x], no_yes, width=0.36, label="pred=no gold=yes")
        plt.xticks(x, labels, rotation=35, ha="right")
        plt.ylabel("Fraction of errors")
        plt.title("Near-perfect group error directions")
        plt.legend()
        plt.tight_layout()
        path = output / "audit_near_perfect_error_direction.png"
        plt.savefig(path, dpi=200)
        plt.close()
        artifacts["near_perfect_error_direction_png"] = str(path)
    return artifacts


def _risk_for_config(row: dict[str, Any], config: str) -> float:
    risks = row.get("layer_risks", {})
    if config in risks:
        return float(risks[config])
    if "original" in risks:
        return float(risks["original"])
    return 0.0


def _top_precision(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(round(len(labels) * float(budget)))))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    return mean(selected)


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * float(q)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    weight = pos - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _target(row: dict[str, Any]) -> str:
    return str(row.get("target_answer", "")).lower()


def _pred(row: dict[str, Any]) -> str:
    return str(row.get("pred_answer", "")).lower()


def _top_value(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    return str(max(rows, key=lambda row: int(row.get("count", 0))).get("value", ""))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
