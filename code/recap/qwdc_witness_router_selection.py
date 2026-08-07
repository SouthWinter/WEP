"""Validation-selected QWDC witness router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_feature_router import (
    _fit_router_state,
    _route_key,
    _select_beta_for_scores,
    _select_config,
    _split_fold,
    parse_router_specs,
)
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
from recap.metrics import mean


def validation_selected_router_analysis(
    rows: list[dict[str, Any]],
    *,
    router_specs: Sequence[str] = ("confidence:5", "pred_answer", "confidence:5+pred_answer", "peak_layer_band:6+peak_sign"),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    config_selection_method: str = "qwdc",
    router_selection_method: str = "fused",
    include_confidence_fallback: bool = False,
    min_router_gain: float = 0.0,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    min_bucket_train: int = 100,
    min_bucket_gain: float = 0.0,
    max_bucket_train_metric: float = 0.995,
    max_bucket_train_auroc: float = 0.995,
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global": {}, "selected_router": {}}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    global_eval = _heldout_global(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        config_selection_method=config_selection_method,
    )
    selected_eval = _heldout_selected_router(
        usable,
        config_names=config_names,
        router_specs=list(router_specs),
        betas=betas,
        folds=folds,
        inner_folds=inner_folds,
        seed=seed,
        selection_metric=selection_metric,
        config_selection_method=config_selection_method,
        router_selection_method=router_selection_method,
        include_confidence_fallback=include_confidence_fallback,
        min_router_gain=min_router_gain,
        min_bucket_train=min_bucket_train,
        min_bucket_gain=min_bucket_gain,
        max_bucket_train_metric=max_bucket_train_metric,
        max_bucket_train_auroc=max_bucket_train_auroc,
    )
    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "inner_fold_count": int(inner_folds),
        "selection_metric": selection_metric,
        "config_selection_method": config_selection_method,
        "router_selection_method": router_selection_method,
        "include_confidence_fallback": bool(include_confidence_fallback),
        "min_router_gain": float(min_router_gain),
        "router_specs": list(router_specs),
        "num_configs": len(config_names),
        "configs": config_names,
        "min_bucket_train": int(min_bucket_train),
        "min_bucket_gain": float(min_bucket_gain),
        "max_bucket_train_metric": float(max_bucket_train_metric),
        "max_bucket_train_auroc": float(max_bucket_train_auroc),
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "selected_router": _route_report(selected_eval, review_budgets=review_budgets),
        "high_confidence": {
            "global": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "selected_router": _high_confidence_reports(selected_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        },
        "by_group": {
            "global": _by_group_reports(global_eval, review_budgets=review_budgets),
            "selected_router": _by_group_reports(selected_eval, review_budgets=review_budgets),
        },
        "router_selection_audit": _selection_audit(selected_eval),
    }


def run_validation_selected_router(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = validation_selected_router_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def write_validation_selected_router_tables(report_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    method_rows = _method_rows(report)
    high_rows = _high_confidence_rows(report)
    audit_rows = report.get("router_selection_audit", [])
    _write_csv(output / "router_selection_method_summary.csv", method_rows)
    _write_csv(output / "router_selection_high_confidence_summary.csv", high_rows)
    _write_csv(output / "router_selection_audit.csv", audit_rows)
    (output / "QWDC_ROUTER_SELECTION.md").write_text(_markdown_summary(report, method_rows, high_rows), encoding="utf-8")
    return {
        "report": str(report_path),
        "output_dir": str(output),
        "method_summary_csv": str(output / "router_selection_method_summary.csv"),
        "high_confidence_csv": str(output / "router_selection_high_confidence_summary.csv"),
        "audit_csv": str(output / "router_selection_audit.csv"),
        "summary_md": str(output / "QWDC_ROUTER_SELECTION.md"),
    }


def _heldout_global(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    config_selection_method: str,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    selected_router = ["global"] * len(rows)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        fit = _fit_candidate(
            rows,
            train_indices=train_indices,
            candidate="global",
            config_names=config_names,
            betas=betas,
            selection_metric=selection_metric,
            config_selection_method=config_selection_method,
            min_bucket_train=0,
            min_bucket_gain=0.0,
            max_bucket_train_metric=2.0,
            max_bucket_train_auroc=2.0,
        )
        _apply_fit(rows, train_indices=train_indices, eval_indices=test_indices, fit=fit, qwdc_out=qwdc, fused_out=fused, config_out=selected_config, beta_out=selected_beta, router_out=selected_router)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **fit["summary"]})
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, selected_router, folds_out)


def _heldout_selected_router(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    router_specs: list[str],
    betas: list[float],
    folds: int,
    inner_folds: int,
    seed: int,
    selection_metric: str,
    config_selection_method: str,
    router_selection_method: str,
    include_confidence_fallback: bool,
    min_router_gain: float,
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
    selected_router = [""] * len(rows)
    folds_out = []
    candidates = ["global", *router_specs]
    if include_confidence_fallback:
        candidates = ["confidence", *candidates]
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        inner_train, inner_val = _inner_split(rows, train_indices, outer_fold=fold, seed=seed, inner_folds=inner_folds)
        candidate_rows = []
        for candidate in candidates:
            fit = _fit_candidate(
                rows,
                train_indices=inner_train,
                candidate=candidate,
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                config_selection_method=config_selection_method,
                min_bucket_train=min_bucket_train,
                min_bucket_gain=min_bucket_gain,
                max_bucket_train_metric=max_bucket_train_metric,
                max_bucket_train_auroc=max_bucket_train_auroc,
            )
            scores = _score_fit(rows, train_indices=inner_train, eval_indices=inner_val, fit=fit)
            val_labels = [float(rows[index]["error"]) for index in inner_val]
            method_scores = scores[router_selection_method]
            metrics = _risk_metrics(val_labels, method_scores)
            value = _selection_value(metrics, val_labels, method_scores, selection_metric)
            candidate_rows.append(
                {
                    "candidate": candidate,
                    "validation_metric": float(value),
                    "validation_auroc": metrics["error_auroc"],
                    "validation_ap": metrics["error_average_precision"],
                    **fit["summary"],
                }
            )
        selected_candidate = max(candidate_rows, key=lambda row: (row["validation_metric"], row["validation_ap"], row["candidate"]))
        global_candidate = next(row for row in candidate_rows if row["candidate"] == "global")
        if (
            selected_candidate["candidate"] not in {"global", "confidence"}
            and float(selected_candidate["validation_metric"]) - float(global_candidate["validation_metric"]) < float(min_router_gain)
        ):
            selected_candidate = {**global_candidate, "forced_global_by_min_router_gain": True}
        fit = _fit_candidate(
            rows,
            train_indices=train_indices,
            candidate=str(selected_candidate["candidate"]),
            config_names=config_names,
            betas=betas,
            selection_metric=selection_metric,
            config_selection_method=config_selection_method,
            min_bucket_train=min_bucket_train,
            min_bucket_gain=min_bucket_gain,
            max_bucket_train_metric=max_bucket_train_metric,
            max_bucket_train_auroc=max_bucket_train_auroc,
        )
        _apply_fit(rows, train_indices=train_indices, eval_indices=test_indices, fit=fit, qwdc_out=qwdc, fused_out=fused, config_out=selected_config, beta_out=selected_beta, router_out=selected_router)
        folds_out.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_inner_train": len(inner_train),
                "num_inner_val": len(inner_val),
                "num_test": len(test_indices),
                "selected_candidate": selected_candidate["candidate"],
                "candidate_validations": candidate_rows,
                **fit["summary"],
            }
        )
    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, selected_router, folds_out)


def _fit_candidate(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    candidate: str,
    config_names: list[str],
    betas: list[float],
    selection_metric: str,
    config_selection_method: str,
    min_bucket_train: int,
    min_bucket_gain: float,
    max_bucket_train_metric: float,
    max_bucket_train_auroc: float,
) -> dict[str, Any]:
    global_selected = _select_config_for_method(
        rows,
        train_indices,
        config_names=config_names,
        betas=betas,
        selection_metric=selection_metric,
        config_selection_method=config_selection_method,
    )
    if candidate == "confidence":
        config = "original" if "original" in config_names else config_names[0]
        selected = {
            "selected_config": config,
            "selected_train_metric": 0.0,
            "selected_train_qwdc_auroc": 0.5,
            "selected_train_qwdc_ap": mean([float(rows[index]["error"]) for index in train_indices]) if train_indices else 0.0,
            "route_source": "confidence_fallback",
            "num_bucket_train": len(train_indices),
            "bucket_gain": 0.0,
        }
        return {
            "candidate": "confidence",
            "state": {},
            "bucket_plan": {"global": selected},
            "beta": 0.0,
            "summary": {"selected_router": "confidence", "selected_beta": 0.0, **selected, "buckets": []},
        }
    if candidate == "global":
        train_qwdc = [_risk_for_config(rows[index], global_selected["selected_config"]) for index in train_indices]
        beta = _select_beta_for_scores(rows, train_indices, train_qwdc, betas)
        return {
            "candidate": "global",
            "state": {},
            "bucket_plan": {"global": {**global_selected, "route_source": "global", "num_bucket_train": len(train_indices), "bucket_gain": 0.0}},
            "beta": beta,
            "summary": {"selected_router": "global", "selected_beta": beta, **global_selected, "buckets": []},
        }

    state = _fit_router_state(rows, train_indices, candidate)
    train_keys = {index: _route_key(rows[index], candidate, state) for index in train_indices}
    bucket_plan = {}
    bucket_rows = []
    for key in sorted(set(train_keys.values())):
        bucket_train = [index for index in train_indices if train_keys[index] == key]
        if len(bucket_train) < int(min_bucket_train):
            selected = {**global_selected, "route_source": "global_fallback_small_bucket", "num_bucket_train": len(bucket_train), "bucket_gain": 0.0}
        else:
            bucket_selected = _select_config_for_method(
                rows,
                bucket_train,
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                config_selection_method=config_selection_method,
            )
            global_on_bucket = _config_metric(
                rows,
                bucket_train,
                global_selected["selected_config"],
                selection_metric,
                config_selection_method=config_selection_method,
                betas=betas,
            )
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
    return {
        "candidate": candidate,
        "state": state,
        "bucket_plan": bucket_plan,
        "global_selected": global_selected,
        "beta": beta,
        "summary": {"selected_router": candidate, "selected_beta": beta, "buckets": bucket_rows},
    }


def _score_fit(rows: list[dict[str, Any]], *, train_indices: list[int], eval_indices: list[int], fit: dict[str, Any]) -> dict[str, list[float]]:
    train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
    train_qwdc = [_fit_risk(rows[index], fit) for index in train_indices]
    eval_conf = [float(rows[index]["confidence_risk"]) for index in eval_indices]
    eval_qwdc = [_fit_risk(rows[index], fit) for index in eval_indices]
    return {
        "qwdc": eval_qwdc,
        "fused": _combine_standardized(train_conf, train_qwdc, eval_conf, eval_qwdc, float(fit["beta"])),
    }


def _apply_fit(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    eval_indices: list[int],
    fit: dict[str, Any],
    qwdc_out: list[float],
    fused_out: list[float],
    config_out: list[str],
    beta_out: list[float],
    router_out: list[str],
) -> None:
    scores = _score_fit(rows, train_indices=train_indices, eval_indices=eval_indices, fit=fit)
    for index, q_score, f_score in zip(eval_indices, scores["qwdc"], scores["fused"]):
        qwdc_out[index] = float(q_score)
        fused_out[index] = float(f_score)
        config_out[index] = _fit_config(rows[index], fit)
        beta_out[index] = float(fit["beta"])
        router_out[index] = str(fit["candidate"])


def _fit_risk(row: dict[str, Any], fit: dict[str, Any]) -> float:
    return _risk_for_config(row, _fit_config(row, fit))


def _fit_config(row: dict[str, Any], fit: dict[str, Any]) -> str:
    if fit["candidate"] == "global":
        return str(fit["bucket_plan"]["global"]["selected_config"])
    key = _route_key(row, str(fit["candidate"]), fit["state"])
    plan = fit["bucket_plan"].get(key)
    if plan is None:
        plan = fit.get("global_selected") or next(iter(fit["bucket_plan"].values()))
    return str(plan["selected_config"])


def _select_config_for_method(
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    config_names: list[str],
    betas: Sequence[float],
    selection_metric: str,
    config_selection_method: str,
) -> dict[str, Any]:
    if config_selection_method == "qwdc":
        return _select_config(rows, indices, config_names=config_names, selection_metric=selection_metric)
    if config_selection_method != "fused":
        raise ValueError(f"Unknown config_selection_method: {config_selection_method}")
    best = None
    for config in config_names:
        candidate = _config_selection_report(
            rows,
            indices,
            config,
            selection_metric,
            config_selection_method="fused",
            betas=betas,
        )
        if best is None or (
            candidate["selected_train_metric"],
            candidate["selected_train_fused_ap"],
            candidate["selected_train_qwdc_ap"],
            candidate["selected_config"],
        ) > (
            best["selected_train_metric"],
            best["selected_train_fused_ap"],
            best["selected_train_qwdc_ap"],
            best["selected_config"],
        ):
            best = candidate
    if best is None:
        raise ValueError("No fused config selected")
    return best


def _config_selection_report(
    rows: list[dict[str, Any]],
    indices: list[int],
    config: str,
    selection_metric: str,
    *,
    config_selection_method: str,
    betas: Sequence[float],
) -> dict[str, Any]:
    labels = [float(rows[index]["error"]) for index in indices]
    qwdc = [_risk_for_config(rows[index], config) for index in indices]
    qwdc_metrics = _risk_metrics(labels, qwdc)
    if config_selection_method == "qwdc":
        value = _selection_value(qwdc_metrics, labels, qwdc, selection_metric)
        return {
            "selected_config": config,
            "selected_train_metric": float(value),
            "selected_train_qwdc_auroc": qwdc_metrics["error_auroc"],
            "selected_train_qwdc_ap": qwdc_metrics["error_average_precision"],
        }
    confidence = [float(rows[index]["confidence_risk"]) for index in indices]
    best_beta = None
    for beta in betas:
        fused = _combine_standardized(confidence, qwdc, confidence, qwdc, float(beta))
        fused_metrics = _risk_metrics(labels, fused)
        value = _selection_value(fused_metrics, labels, fused, selection_metric)
        candidate = {
            "selected_beta_for_config": float(beta),
            "selected_train_metric": float(value),
            "selected_train_fused_auroc": fused_metrics["error_auroc"],
            "selected_train_fused_ap": fused_metrics["error_average_precision"],
        }
        if best_beta is None or (
            candidate["selected_train_metric"],
            candidate["selected_train_fused_ap"],
            candidate["selected_train_fused_auroc"],
        ) > (
            best_beta["selected_train_metric"],
            best_beta["selected_train_fused_ap"],
            best_beta["selected_train_fused_auroc"],
        ):
            best_beta = candidate
    best_beta = best_beta or {
        "selected_beta_for_config": 0.0,
        "selected_train_metric": 0.0,
        "selected_train_fused_auroc": 0.5,
        "selected_train_fused_ap": mean(labels) if labels else 0.0,
    }
    return {
        "selected_config": config,
        "selected_train_qwdc_auroc": qwdc_metrics["error_auroc"],
        "selected_train_qwdc_ap": qwdc_metrics["error_average_precision"],
        **best_beta,
    }


def _config_metric(
    rows: list[dict[str, Any]],
    indices: list[int],
    config: str,
    selection_metric: str,
    *,
    config_selection_method: str = "qwdc",
    betas: Sequence[float] = (0.0,),
) -> float:
    return float(
        _config_selection_report(
            rows,
            indices,
            config,
            selection_metric,
            config_selection_method=config_selection_method,
            betas=betas,
        )["selected_train_metric"]
    )


def _inner_split(rows: list[dict[str, Any]], indices: list[int], *, outer_fold: int, seed: int, inner_folds: int) -> tuple[list[int], list[int]]:
    inner_folds = max(2, int(inner_folds))
    train = []
    val = []
    for index in indices:
        key = str(rows[index].get("sample_id", index))
        bucket = _fold_bucket(f"inner:{outer_fold}:{key}", seed=seed + 7919, folds=inner_folds)
        (val if bucket == 0 else train).append(index)
    if not train or not val:
        cut = max(1, int(len(indices) * 0.8))
        return indices[:cut], indices[cut:]
    return train, val


def _eval_result(
    rows: list[dict[str, Any]],
    labels: list[float],
    confidence: list[float],
    qwdc: list[float],
    fused: list[float],
    selected_config: list[str],
    selected_beta: list[float],
    selected_router: list[str],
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
        "selected_router": selected_router,
        "folds": folds_out,
    }


def _selection_audit(eval_result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fold in eval_result.get("folds", []):
        for candidate in fold.get("candidate_validations", []):
            rows.append(
                {
                    "fold": fold.get("fold", ""),
                    "selected_candidate": fold.get("selected_candidate", ""),
                    "candidate": candidate.get("candidate", ""),
                    "validation_metric": float(candidate.get("validation_metric", 0.0)),
                    "validation_auroc": float(candidate.get("validation_auroc", 0.0)),
                    "validation_ap": float(candidate.get("validation_ap", 0.0)),
                    "selected_beta": float(candidate.get("selected_beta", 0.0)),
                }
            )
    return rows


def _method_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for route in ("global", "selected_router"):
        for method in report.get(route, {}).get("methods", []):
            rows.append({"route": route, **_method_row(method)})
    return rows


def _high_confidence_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for route, buckets in report.get("high_confidence", {}).items():
        for bucket in buckets:
            for method in bucket.get("methods", []):
                rows.append({"route": route, "fraction": float(bucket.get("fraction", 0.0)), "num_samples": int(bucket.get("num_samples", 0)), "error_rate": float(bucket.get("error_rate", 0.0)), **_method_row(method)})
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


def _markdown_summary(report: dict[str, Any], method_rows: list[dict[str, Any]], high_rows: list[dict[str, Any]]) -> str:
    high10 = [row for row in high_rows if abs(float(row.get("fraction", 0.0)) - 0.1) < 1e-9]
    return "\n".join(
        [
            "# QWDC Validation-Selected Router",
            "",
            f"- Samples: {int(report.get('num_samples', 0))}",
            f"- Error rate: {float(report.get('error_rate', 0.0)):.4f}",
            f"- Router selection method: {report.get('router_selection_method', '')}",
            f"- Selection metric: {report.get('selection_metric', '')}",
            f"- Config selection method: {report.get('config_selection_method', '')}",
            f"- Confidence fallback: {bool(report.get('include_confidence_fallback', False))}",
            f"- Min router gain: {float(report.get('min_router_gain', 0.0)):.4f}",
            f"- Inner folds: {int(report.get('inner_fold_count', 0))}",
            "",
            "## Metrics",
            "",
            _markdown_table(method_rows, ["route", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## High-Confidence 10%",
            "",
            _markdown_table(high10, ["route", "method", "error_auroc", "error_average_precision", "precision_at_1pct", "precision_at_10pct"]),
            "",
            "## Router Selection Counts",
            "",
            _markdown_table(_router_counts(report), ["value", "count"]),
            "",
            "## Reading",
            "",
            "- Router type is selected inside each outer train fold using an inner validation split.",
            "- Test folds never choose between router specs.",
            "- This is the guarded fallback mechanism needed before feature routing can be claimed as a method.",
            "",
        ]
    )


def _router_counts(report: dict[str, Any]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for row in report.get("router_selection_audit", []):
        if row.get("selected_candidate") == row.get("candidate"):
            key = str(row.get("candidate", ""))
            counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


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
