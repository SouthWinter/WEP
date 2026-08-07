"""Feature-conditioned QWDC witness routing without dataset group labels."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _by_group_reports,
    _combine_standardized,
    _config_sort_key,
    _fold_bucket,
    _full_risk_metrics,
    _high_confidence_reports,
    _risk_for_config,
    _risk_metrics,
    _route_report,
    _selection_value,
    read_feature_rows,
    write_report,
)


CONFIG_RE = re.compile(r"^layer(?P<layer>\d+)_(?P<sign>positive|negative)$")


def feature_router_analysis(
    rows: list[dict[str, Any]],
    *,
    router_specs: Sequence[str] = ("confidence:5", "pred_answer", "confidence:5+pred_answer", "peak_layer_band:6+peak_sign"),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    min_bucket_train: int = 100,
    min_bucket_gain: float = 0.0,
    max_bucket_train_metric: float = 0.995,
    max_bucket_train_auroc: float = 0.995,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global": {}, "routers": []}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    global_eval = _heldout_global(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
    )
    router_reports = []
    for spec in router_specs:
        eval_result = _heldout_feature_router(
            usable,
            spec=str(spec),
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            min_bucket_train=min_bucket_train,
            min_bucket_gain=min_bucket_gain,
            max_bucket_train_metric=max_bucket_train_metric,
            max_bucket_train_auroc=max_bucket_train_auroc,
        )
        router_reports.append(
            {
                "spec": str(spec),
                "route": _route_report(eval_result, review_budgets=review_budgets),
                "high_confidence": _high_confidence_reports(eval_result, fractions=high_confidence_fractions, review_budgets=review_budgets),
                "by_group": _by_group_reports(eval_result, review_budgets=review_budgets),
                "router_audit": _router_audit(eval_result),
            }
        )
    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "num_configs": len(config_names),
        "configs": config_names,
        "router_specs": list(router_specs),
        "min_bucket_train": int(min_bucket_train),
        "min_bucket_gain": float(min_bucket_gain),
        "max_bucket_train_metric": float(max_bucket_train_metric),
        "max_bucket_train_auroc": float(max_bucket_train_auroc),
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "global_high_confidence": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        "global_by_group": _by_group_reports(global_eval, review_budgets=review_budgets),
        "routers": router_reports,
    }


def run_feature_router(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = feature_router_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_feature_router_tables(report_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    method_rows = _method_rows(report)
    high_rows = _high_confidence_rows(report)
    audit_rows = _audit_rows(report)
    _write_csv(output / "feature_router_method_summary.csv", method_rows)
    _write_csv(output / "feature_router_high_confidence_summary.csv", high_rows)
    _write_csv(output / "feature_router_audit.csv", audit_rows)
    (output / "QWDC_FEATURE_ROUTER.md").write_text(_markdown_summary(report, method_rows, high_rows), encoding="utf-8")
    return {
        "report": str(report_path),
        "output_dir": str(output),
        "method_summary_csv": str(output / "feature_router_method_summary.csv"),
        "high_confidence_csv": str(output / "feature_router_high_confidence_summary.csv"),
        "audit_csv": str(output / "feature_router_audit.csv"),
        "summary_md": str(output / "QWDC_FEATURE_ROUTER.md"),
    }


def parse_router_specs(text: str | None) -> list[str]:
    specs = [item.strip() for item in str(text or "").split(",") if item.strip()]
    return specs or ["confidence:5", "pred_answer", "confidence:5+pred_answer", "peak_layer_band:6+peak_sign"]


def _heldout_global(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        selected = _select_config(rows, train_indices, config_names=config_names, selection_metric=selection_metric)
        beta = _select_beta_for_scores(rows, train_indices, [_risk_for_config(rows[index], selected["selected_config"]) for index in train_indices], betas)
        _apply_fixed(rows, train_indices, test_indices, config=selected["selected_config"], beta=beta, qwdc_out=qwdc, fused_out=fused, config_out=selected_config, beta_out=selected_beta)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected, "selected_beta": beta})
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, folds_out)


def _heldout_feature_router(
    rows: list[dict[str, Any]],
    *,
    spec: str,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_bucket_train: int,
    min_bucket_gain: float,
    max_bucket_train_metric: float,
    max_bucket_train_auroc: float,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        if not train_indices or not test_indices:
            continue
        global_selected = _select_config(rows, train_indices, config_names=config_names, selection_metric=selection_metric)
        state = _fit_router_state(rows, train_indices, spec)
        train_keys = {index: _route_key(rows[index], spec, state) for index in train_indices}
        test_keys = {index: _route_key(rows[index], spec, state) for index in test_indices}
        bucket_plan: dict[str, dict[str, Any]] = {}
        bucket_rows = []
        for key in sorted(set(train_keys.values()) | set(test_keys.values())):
            bucket_train = [index for index in train_indices if train_keys[index] == key]
            if len(bucket_train) < int(min_bucket_train):
                selected = {**global_selected, "route_source": "global_fallback_small_bucket", "num_bucket_train": len(bucket_train), "bucket_gain": 0.0}
            else:
                bucket_selected = _select_config(rows, bucket_train, config_names=config_names, selection_metric=selection_metric)
                global_on_bucket = _config_metric(rows, bucket_train, global_selected["selected_config"], selection_metric)
                gain = float(bucket_selected["selected_train_metric"]) - float(global_on_bucket)
                if (
                    gain >= float(min_bucket_gain)
                    and float(bucket_selected["selected_train_metric"]) < float(max_bucket_train_metric)
                    and float(bucket_selected["selected_train_qwdc_auroc"]) < float(max_bucket_train_auroc)
                ):
                    selected = {**bucket_selected, "route_source": "bucket", "num_bucket_train": len(bucket_train), "bucket_gain": gain}
                elif gain >= float(min_bucket_gain):
                    selected = {**global_selected, "route_source": "global_fallback_artifact_guard", "num_bucket_train": len(bucket_train), "bucket_gain": gain}
                else:
                    selected = {**global_selected, "route_source": "global_fallback_low_gain", "num_bucket_train": len(bucket_train), "bucket_gain": gain}
            bucket_plan[key] = selected
            bucket_rows.append({"bucket": key, **selected})
        train_qwdc = [_risk_for_config(rows[index], str(bucket_plan[train_keys[index]]["selected_config"])) for index in train_indices]
        beta = _select_beta_for_scores(rows, train_indices, train_qwdc, betas)
        train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
        test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
        test_qwdc = [_risk_for_config(rows[index], str(bucket_plan[test_keys[index]]["selected_config"])) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            selected = bucket_plan[test_keys[index]]
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
            selected_config[index] = str(selected["selected_config"])
            selected_beta[index] = beta
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "spec": spec, "selected_beta": beta, "buckets": bucket_rows})
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, folds_out)


def _fit_router_state(rows: list[dict[str, Any]], train_indices: list[int], spec: str) -> dict[str, Any]:
    parts = _spec_parts(spec)
    state: dict[str, Any] = {}
    for part in parts:
        name, value = _part_name_value(part)
        if name == "confidence":
            bins = max(1, int(value or 5))
            margins = sorted(float(rows[index].get("confidence_margin", 0.0)) for index in train_indices)
            thresholds = []
            for bin_index in range(1, bins):
                pos = min(len(margins) - 1, max(0, int(math.floor(len(margins) * bin_index / bins))))
                thresholds.append(margins[pos])
            state[part] = thresholds
    return state


def _route_key(row: dict[str, Any], spec: str, state: dict[str, Any]) -> str:
    values = []
    for part in _spec_parts(spec):
        name, value = _part_name_value(part)
        if name == "confidence":
            thresholds = state.get(part, [])
            margin = float(row.get("confidence_margin", 0.0))
            bucket = sum(1 for threshold in thresholds if margin > float(threshold))
            values.append(f"conf{bucket}")
        elif name == "pred_answer":
            values.append("pred=" + str(row.get("pred_answer", "")).lower())
        elif name == "peak_layer_band":
            bands = max(1, int(value or 6))
            layer, _sign = _peak_layer_sign(row)
            band = min(bands - 1, max(0, int(math.floor(layer * bands / 36.0)))) if layer >= 0 else -1
            values.append(f"peak_band{band}")
        elif name == "peak_sign":
            _layer, sign = _peak_layer_sign(row)
            values.append("peak_sign=" + sign)
        else:
            raise ValueError(f"Unknown router feature: {part}")
    return "|".join(values)


def _peak_layer_sign(row: dict[str, Any]) -> tuple[int, str]:
    best_name = ""
    best_value = None
    for name, value in row.get("layer_risks", {}).items():
        match = CONFIG_RE.match(str(name))
        if not match:
            continue
        score = float(value)
        if best_value is None or score > best_value:
            best_name = str(name)
            best_value = score
    match = CONFIG_RE.match(best_name)
    if not match:
        return -1, "none"
    return int(match.group("layer")), match.group("sign")


def _spec_parts(spec: str) -> list[str]:
    return [part.strip() for part in str(spec).split("+") if part.strip()]


def _part_name_value(part: str) -> tuple[str, str]:
    if ":" not in part:
        return part, ""
    name, value = part.split(":", 1)
    return name, value


def _select_config(rows: list[dict[str, Any]], indices: list[int], *, config_names: list[str], selection_metric: str) -> dict[str, Any]:
    best = None
    for config in config_names:
        labels = [float(rows[index]["error"]) for index in indices]
        scores = [_risk_for_config(rows[index], config) for index in indices]
        metrics = _risk_metrics(labels, scores)
        value = _selection_value(metrics, labels, scores, selection_metric)
        candidate = {
            "selected_config": config,
            "selected_train_metric": float(value),
            "selected_train_qwdc_auroc": metrics["error_auroc"],
            "selected_train_qwdc_ap": metrics["error_average_precision"],
        }
        if best is None or (candidate["selected_train_metric"], candidate["selected_train_qwdc_ap"]) > (best["selected_train_metric"], best["selected_train_qwdc_ap"]):
            best = candidate
    if best is None:
        raise ValueError("No feature router config selected")
    return best


def _config_metric(rows: list[dict[str, Any]], indices: list[int], config: str, selection_metric: str) -> float:
    labels = [float(rows[index]["error"]) for index in indices]
    scores = [_risk_for_config(rows[index], config) for index in indices]
    return _selection_value(_risk_metrics(labels, scores), labels, scores, selection_metric)


def _select_beta_for_scores(rows: list[dict[str, Any]], train_indices: list[int], qwdc: list[float], betas: Sequence[float]) -> float:
    labels = [float(rows[index]["error"]) for index in train_indices]
    confidence = [float(rows[index]["confidence_risk"]) for index in train_indices]
    best = None
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        candidate = {"beta": float(beta), "ap": average_precision(labels, fused), "auroc": roc_auc(labels, fused)}
        if best is None or (candidate["ap"], candidate["auroc"]) > (best["ap"], best["auroc"]):
            best = candidate
    return float(best["beta"]) if best else 0.0


def _apply_fixed(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    test_indices: list[int],
    *,
    config: str,
    beta: float,
    qwdc_out: list[float],
    fused_out: list[float],
    config_out: list[str],
    beta_out: list[float],
) -> None:
    train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
    train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
    test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
    test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
    test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
    for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
        qwdc_out[index] = float(q_score)
        fused_out[index] = float(f_score)
        config_out[index] = str(config)
        beta_out[index] = float(beta)


def _eval_result(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    selected_config: list[str],
    selected_beta: list[float],
    folds_out: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "rows": rows,
        "labels": labels,
        "confidence": confidence,
        "qwdc": qwdc,
        "fused": fused,
        "selected_config": selected_config,
        "selected_beta": selected_beta,
        "folds": folds_out,
    }


def _split_fold(rows: list[dict[str, Any]], *, fold: int, seed: int, folds: int) -> tuple[list[int], list[int]]:
    train_indices = []
    test_indices = []
    for index, row in enumerate(rows):
        bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
        (test_indices if bucket == fold else train_indices).append(index)
    return train_indices, test_indices


def _router_audit(eval_result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fold in eval_result.get("folds", []):
        for bucket in fold.get("buckets", []):
            rows.append(
                {
                    "fold": fold.get("fold", ""),
                    "spec": fold.get("spec", ""),
                    "bucket": bucket.get("bucket", ""),
                    "selected_config": bucket.get("selected_config", ""),
                    "route_source": bucket.get("route_source", ""),
                    "num_bucket_train": int(bucket.get("num_bucket_train", 0)),
                    "bucket_gain": float(bucket.get("bucket_gain", 0.0)),
                    "selected_train_metric": float(bucket.get("selected_train_metric", 0.0)),
                    "selected_train_qwdc_auroc": float(bucket.get("selected_train_qwdc_auroc", 0.0)),
                    "selected_train_qwdc_ap": float(bucket.get("selected_train_qwdc_ap", 0.0)),
                }
            )
    return rows


def _method_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for method in report.get("global", {}).get("methods", []):
        rows.append({"router": "global", **_method_row(method)})
    for router in report.get("routers", []):
        for method in router.get("route", {}).get("methods", []):
            rows.append({"router": router.get("spec", ""), **_method_row(method)})
    return rows


def _high_confidence_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for bucket in report.get("global_high_confidence", []):
        for method in bucket.get("methods", []):
            rows.append({"router": "global", "fraction": float(bucket.get("fraction", 0.0)), "num_samples": int(bucket.get("num_samples", 0)), "error_rate": float(bucket.get("error_rate", 0.0)), **_method_row(method)})
    for router in report.get("routers", []):
        for bucket in router.get("high_confidence", []):
            for method in bucket.get("methods", []):
                rows.append({"router": router.get("spec", ""), "fraction": float(bucket.get("fraction", 0.0)), "num_samples": int(bucket.get("num_samples", 0)), "error_rate": float(bucket.get("error_rate", 0.0)), **_method_row(method)})
    return rows


def _method_row(method: dict[str, Any]) -> dict[str, Any]:
    top = {float(row["budget"]): row for row in method.get("top_risk", [])}
    return {
        "method": method.get("name", ""),
        "error_auroc": float(method.get("error_auroc", 0.0)),
        "error_average_precision": float(method.get("error_average_precision", 0.0)),
        "precision_at_1pct": float(top.get(0.01, {}).get("precision", 0.0)),
        "precision_at_5pct": float(top.get(0.05, {}).get("precision", 0.0)),
        "precision_at_10pct": float(top.get(0.1, {}).get("precision", 0.0)),
    }


def _audit_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for router in report.get("routers", []):
        for row in router.get("router_audit", []):
            rows.append(dict(row))
    return rows


def _markdown_summary(report: dict[str, Any], method_rows: list[dict[str, Any]], high_rows: list[dict[str, Any]]) -> str:
    high10 = [row for row in high_rows if abs(float(row.get("fraction", 0.0)) - 0.1) < 1e-9]
    return "\n".join(
        [
            "# QWDC Feature-Conditioned Router",
            "",
            f"- Samples: {int(report.get('num_samples', 0))}",
            f"- Error rate: {float(report.get('error_rate', 0.0)):.4f}",
            f"- Selection metric: {report.get('selection_metric', '')}",
            f"- Min bucket train: {int(report.get('min_bucket_train', 0))}",
            f"- Min bucket gain: {float(report.get('min_bucket_gain', 0.0)):.4f}",
            f"- Max bucket train metric: {float(report.get('max_bucket_train_metric', 0.0)):.4f}",
            f"- Max bucket train AUROC: {float(report.get('max_bucket_train_auroc', 0.0)):.4f}",
            "",
            "## Global Metrics",
            "",
            _markdown_table(method_rows, ["router", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## High-Confidence 10%",
            "",
            _markdown_table(high10, ["router", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## Reading",
            "",
            "- Routers use only per-sample features available from a single forward pass.",
            "- No dataset group/category label is used for bucket assignment.",
            "- Bucket-level layer choices are held out by fold and guarded against near-perfect train artifacts.",
            "",
        ]
    )


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return ""
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_format_cell(row.get(column, "")) for column in columns) + " |")
    return "\n".join(out)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
