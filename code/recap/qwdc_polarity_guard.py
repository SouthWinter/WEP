"""Consistency-guarded polarity routing for QWDC witness risk."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from recap.metrics import mean
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _by_group_reports,
    _config_sort_key,
    _high_confidence_reports,
    _risk_metrics,
    _route_report,
    _selection_value,
    read_feature_rows,
    write_report,
)
from recap.qwdc_witness_feature_router import _route_key
from recap.qwdc_witness_router_selection import (
    _eval_result,
    _fit_candidate,
    _fit_config,
    _heldout_global,
    _heldout_selected_router,
    _inner_split,
    _score_fit,
)


def polarity_consistency_guard_analysis(
    rows: list[dict[str, Any]],
    *,
    router_specs: Sequence[str] = ("pred_answer", "confidence:5+pred_answer"),
    betas: Sequence[float] | None = None,
    folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    config_selection_method: str = "qwdc",
    router_selection_method: str = "fused",
    include_confidence_fallback: bool = False,
    min_router_gain: float = 0.0,
    min_non_global_folds: int = 2,
    min_bucket_train: int = 100,
    min_bucket_gain: float = 0.0,
    max_bucket_train_metric: float = 0.995,
    max_bucket_train_auroc: float = 0.995,
    bucket_level_guard: bool = False,
    min_bucket_val: int = 40,
    min_bucket_val_gain: float = 0.0,
    max_bucket_val_metric: float = 0.995,
    max_bucket_val_auroc: float = 0.995,
    bucket_guard_requires_consistency: bool = True,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global": {}, "polarity": {}, "consistent": {}}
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
    polarity_eval = _heldout_selected_router(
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
    selected_candidates = [str(fold.get("selected_candidate", "")) for fold in polarity_eval.get("folds", [])]
    non_global_folds = sum(1 for candidate in selected_candidates if candidate and candidate != "global")
    enabled = non_global_folds >= int(min_non_global_folds)
    consistent_eval = polarity_eval if enabled else global_eval
    run_bucket_guard = bool(bucket_level_guard) and (enabled or not bool(bucket_guard_requires_consistency))
    bucket_consistent_eval = (
        _heldout_bucket_consistent_router(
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
            min_bucket_train=min_bucket_train,
            min_bucket_gain=min_bucket_gain,
            max_bucket_train_metric=max_bucket_train_metric,
            max_bucket_train_auroc=max_bucket_train_auroc,
            min_bucket_val=min_bucket_val,
            min_bucket_val_gain=min_bucket_val_gain,
            max_bucket_val_metric=max_bucket_val_metric,
            max_bucket_val_auroc=max_bucket_val_auroc,
        )
        if run_bucket_guard
        else global_eval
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
        "router_specs": list(router_specs),
        "min_router_gain": float(min_router_gain),
        "min_non_global_folds": int(min_non_global_folds),
        "min_bucket_train": int(min_bucket_train),
        "min_bucket_gain": float(min_bucket_gain),
        "max_bucket_train_metric": float(max_bucket_train_metric),
        "max_bucket_train_auroc": float(max_bucket_train_auroc),
        "non_global_fold_count": int(non_global_folds),
        "consistent_enabled": bool(enabled),
        "bucket_level_guard": bool(bucket_level_guard),
        "min_bucket_val": int(min_bucket_val),
        "min_bucket_val_gain": float(min_bucket_val_gain),
        "max_bucket_val_metric": float(max_bucket_val_metric),
        "max_bucket_val_auroc": float(max_bucket_val_auroc),
        "bucket_guard_requires_consistency": bool(bucket_guard_requires_consistency),
        "bucket_guard_enabled": bool(run_bucket_guard),
        "selected_candidates": selected_candidates,
        "num_configs": len(config_names),
        "configs": config_names,
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "polarity": _route_report(polarity_eval, review_budgets=review_budgets),
        "consistent": _route_report(consistent_eval, review_budgets=review_budgets),
        "bucket_consistent": _route_report(bucket_consistent_eval, review_budgets=review_budgets),
        "high_confidence": {
            "global": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "polarity": _high_confidence_reports(polarity_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "consistent": _high_confidence_reports(consistent_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
            "bucket_consistent": _high_confidence_reports(bucket_consistent_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        },
        "by_group": {
            "global": _by_group_reports(global_eval, review_budgets=review_budgets),
            "polarity": _by_group_reports(polarity_eval, review_budgets=review_budgets),
            "consistent": _by_group_reports(consistent_eval, review_budgets=review_budgets),
            "bucket_consistent": _by_group_reports(bucket_consistent_eval, review_budgets=review_budgets),
        },
        "bucket_guard_audit": _bucket_guard_audit(bucket_consistent_eval) if run_bucket_guard else [],
    }


def run_polarity_consistency_guard(*, features_path: str | Path, output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    report = polarity_consistency_guard_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def _heldout_bucket_consistent_router(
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
    min_bucket_train: int,
    min_bucket_gain: float,
    max_bucket_train_metric: float,
    max_bucket_train_auroc: float,
    min_bucket_val: int,
    min_bucket_val_gain: float,
    max_bucket_val_metric: float,
    max_bucket_val_auroc: float,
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
        train_indices, test_indices = _split_fold_for_guard(rows, fold=fold, seed=seed, folds=folds)
        inner_train, inner_val = _inner_split(rows, train_indices, outer_fold=fold, seed=seed, inner_folds=inner_folds)
        inner_fits = {
            "global": _fit_candidate(
                rows,
                train_indices=inner_train,
                candidate="global",
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                config_selection_method=config_selection_method,
                min_bucket_train=min_bucket_train,
                min_bucket_gain=min_bucket_gain,
                max_bucket_train_metric=max_bucket_train_metric,
                max_bucket_train_auroc=max_bucket_train_auroc,
            )
        }
        inner_scores = {"global": _score_fit(rows, train_indices=inner_train, eval_indices=inner_val, fit=inner_fits["global"])}
        activations: list[dict[str, Any]] = []
        for candidate in router_specs:
            fit = _fit_candidate(
                rows,
                train_indices=inner_train,
                candidate=str(candidate),
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                config_selection_method=config_selection_method,
                min_bucket_train=min_bucket_train,
                min_bucket_gain=min_bucket_gain,
                max_bucket_train_metric=max_bucket_train_metric,
                max_bucket_train_auroc=max_bucket_train_auroc,
            )
            inner_fits[str(candidate)] = fit
            inner_scores[str(candidate)] = _score_fit(rows, train_indices=inner_train, eval_indices=inner_val, fit=fit)
            activations.extend(
                _candidate_bucket_activations(
                    rows,
                    eval_indices=inner_val,
                    candidate=str(candidate),
                    fit=fit,
                    candidate_scores=inner_scores[str(candidate)][router_selection_method],
                    global_scores=inner_scores["global"][router_selection_method],
                    selection_metric=selection_metric,
                    min_bucket_val=min_bucket_val,
                    min_bucket_val_gain=min_bucket_val_gain,
                    max_bucket_val_metric=max_bucket_val_metric,
                    max_bucket_val_auroc=max_bucket_val_auroc,
                )
            )

        full_fits = {
            "global": _fit_candidate(
                rows,
                train_indices=train_indices,
                candidate="global",
                config_names=config_names,
                betas=betas,
                selection_metric=selection_metric,
                config_selection_method=config_selection_method,
                min_bucket_train=min_bucket_train,
                min_bucket_gain=min_bucket_gain,
                max_bucket_train_metric=max_bucket_train_metric,
                max_bucket_train_auroc=max_bucket_train_auroc,
            )
        }
        for candidate in sorted({str(row["candidate"]) for row in activations}):
            full_fits[candidate] = _fit_candidate(
                rows,
                train_indices=train_indices,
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
        full_scores = {candidate: _score_fit(rows, train_indices=train_indices, eval_indices=test_indices, fit=fit) for candidate, fit in full_fits.items()}
        best_activation = _best_activation_map(activations)
        for position, index in enumerate(test_indices):
            activation = _select_activation(rows[index], full_fits, best_activation)
            candidate = str(activation["candidate"]) if activation else "global"
            fit = full_fits.get(candidate, full_fits["global"])
            source_scores = full_scores.get(candidate, full_scores["global"])
            qwdc[index] = float(source_scores["qwdc"][position])
            fused[index] = float(source_scores["fused"][position])
            selected_config[index] = _fit_config(rows[index], fit)
            selected_beta[index] = float(fit["beta"])
            selected_router[index] = candidate if activation else "global"
        folds_out.append(
            {
                "fold": fold,
                "num_train": len(train_indices),
                "num_inner_train": len(inner_train),
                "num_inner_val": len(inner_val),
                "num_test": len(test_indices),
                "num_bucket_activations": len(activations),
                "bucket_activations": activations,
            }
        )

    return _eval_result(rows, labels, confidence, qwdc, fused, selected_config, selected_beta, selected_router, folds_out)


def _candidate_bucket_activations(
    rows: list[dict[str, Any]],
    *,
    eval_indices: list[int],
    candidate: str,
    fit: dict[str, Any],
    candidate_scores: list[float],
    global_scores: list[float],
    selection_metric: str,
    min_bucket_val: int,
    min_bucket_val_gain: float,
    max_bucket_val_metric: float,
    max_bucket_val_auroc: float,
) -> list[dict[str, Any]]:
    by_bucket: dict[str, list[int]] = {}
    for position, index in enumerate(eval_indices):
        key = _route_key(rows[index], candidate, fit["state"])
        by_bucket.setdefault(key, []).append(position)
    activations = []
    for bucket, positions in sorted(by_bucket.items()):
        labels = [float(rows[eval_indices[position]]["error"]) for position in positions]
        if len(positions) < int(min_bucket_val) or len({label > 0.5 for label in labels}) < 2:
            continue
        candidate_subset = [float(candidate_scores[position]) for position in positions]
        global_subset = [float(global_scores[position]) for position in positions]
        candidate_metrics = _risk_metrics(labels, candidate_subset)
        global_metrics = _risk_metrics(labels, global_subset)
        candidate_value = _selection_value(candidate_metrics, labels, candidate_subset, selection_metric)
        global_value = _selection_value(global_metrics, labels, global_subset, selection_metric)
        gain = float(candidate_value) - float(global_value)
        if (
            gain >= float(min_bucket_val_gain)
            and float(candidate_value) < float(max_bucket_val_metric)
            and float(candidate_metrics["error_auroc"]) < float(max_bucket_val_auroc)
        ):
            activations.append(
                {
                    "candidate": candidate,
                    "bucket": bucket,
                    "num_val": len(positions),
                    "val_error_rate": mean(labels),
                    "validation_metric": float(candidate_value),
                    "global_validation_metric": float(global_value),
                    "validation_gain": gain,
                    "validation_ap": float(candidate_metrics["error_average_precision"]),
                    "global_validation_ap": float(global_metrics["error_average_precision"]),
                    "validation_auroc": float(candidate_metrics["error_auroc"]),
                    "global_validation_auroc": float(global_metrics["error_auroc"]),
                }
            )
    return activations


def _best_activation_map(activations: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for activation in activations:
        key = (str(activation["candidate"]), str(activation["bucket"]))
        previous = best.get(key)
        if previous is None or (
            float(activation["validation_gain"]),
            float(activation["validation_metric"]),
        ) > (
            float(previous["validation_gain"]),
            float(previous["validation_metric"]),
        ):
            best[key] = activation
    return best


def _select_activation(row: dict[str, Any], fits: dict[str, dict[str, Any]], activations: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any] | None:
    matches = []
    for candidate, fit in fits.items():
        if candidate == "global":
            continue
        key = _route_key(row, candidate, fit["state"])
        activation = activations.get((candidate, key))
        if activation is not None:
            matches.append(activation)
    if not matches:
        return None
    return max(matches, key=lambda row: (float(row["validation_gain"]), float(row["validation_metric"]), str(row["candidate"])))


def _bucket_guard_audit(eval_result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fold in eval_result.get("folds", []):
        for activation in fold.get("bucket_activations", []):
            rows.append({"fold": int(fold.get("fold", 0)), **activation})
    return rows


def _split_fold_for_guard(rows: list[dict[str, Any]], *, fold: int, seed: int, folds: int) -> tuple[list[int], list[int]]:
    from recap.qwdc_witness_route import _fold_bucket

    train_indices = []
    test_indices = []
    for index, row in enumerate(rows):
        bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
        (test_indices if bucket == fold else train_indices).append(index)
    return train_indices, test_indices
