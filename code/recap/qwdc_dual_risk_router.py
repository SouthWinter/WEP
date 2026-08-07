"""Deployable dual-risk routing for budget-aware QWDC residuals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_budget_residual import (
    _dual_risk_breakdown,
    _reconstruct_bucket,
    _reconstruct_consistent,
    _slice_breakdown,
    _split_fold,
    _std,
    _top_threshold,
)
from recap.qwdc_witness_route import _full_risk_metrics, _selection_value, read_feature_rows, write_report


def dual_risk_router_analysis(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    score_cache_path: str | Path | None = None,
    gammas: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0),
    gate_fractions: Sequence[float] = (0.01, 0.02, 0.05, 0.1),
    pred_answers: Sequence[str] = ("all", "yes", "no"),
    confidence_fractions: Sequence[float] = (1.0, 0.5, 0.3),
    residual_fractions: Sequence[float] = (1.0,),
    folds: int | None = None,
    seed: int = 0,
    selection_metric: str = "top_1_precision",
    min_train_ap_delta: float = -0.002,
    min_train_metric_gain: float = 0.0,
    min_omission_metric_gain: float = 0.0,
    max_fabrication_metric_loss: float = 0.0,
    fabrication_loss_penalty: float = 1.0,
    overall_gain_weight: float = 0.25,
    min_risk_slice_train: int = 100,
    min_condition_train: int = 20,
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "base": {}, "bucket": {}, "router": {}}
    folds = int(folds or route_report.get("fold_count", 5))
    base_eval, bucket_eval, cache_status = _load_or_reconstruct_scores(usable, route_report, score_cache_path)
    labels = [float(row["error"]) for row in usable]
    router_eval = _heldout_dual_risk_router(
        usable,
        labels=labels,
        base_scores=[float(value) for value in base_eval["fused"]],
        bucket_scores=[float(value) for value in bucket_eval["fused"]],
        gammas=[float(value) for value in gammas],
        gate_fractions=[float(value) for value in gate_fractions],
        pred_answers=[str(value).lower() for value in pred_answers],
        confidence_fractions=[float(value) for value in confidence_fractions],
        residual_fractions=[float(value) for value in residual_fractions],
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        min_train_ap_delta=float(min_train_ap_delta),
        min_train_metric_gain=float(min_train_metric_gain),
        min_omission_metric_gain=float(min_omission_metric_gain),
        max_fabrication_metric_loss=float(max_fabrication_metric_loss),
        fabrication_loss_penalty=float(fabrication_loss_penalty),
        overall_gain_weight=float(overall_gain_weight),
        min_risk_slice_train=int(min_risk_slice_train),
        min_condition_train=int(min_condition_train),
    )
    return {
        "num_samples": len(usable),
        "error_rate": mean(labels),
        "fold_count": folds,
        "selection_metric": selection_metric,
        "min_train_ap_delta": float(min_train_ap_delta),
        "min_train_metric_gain": float(min_train_metric_gain),
        "min_omission_metric_gain": float(min_omission_metric_gain),
        "max_fabrication_metric_loss": float(max_fabrication_metric_loss),
        "fabrication_loss_penalty": float(fabrication_loss_penalty),
        "overall_gain_weight": float(overall_gain_weight),
        "min_risk_slice_train": int(min_risk_slice_train),
        "min_condition_train": int(min_condition_train),
        "gammas": [float(value) for value in gammas],
        "gate_fractions": [float(value) for value in gate_fractions],
        "pred_answers": [str(value).lower() for value in pred_answers],
        "confidence_fractions": [float(value) for value in confidence_fractions],
        "residual_fractions": [float(value) for value in residual_fractions],
        "source_report": route_report.get("source_report", ""),
        "features": route_report.get("features", ""),
        "score_cache": "" if score_cache_path is None else str(score_cache_path),
        "score_cache_status": cache_status,
        "base": {"name": "consistent", **_full_risk_metrics(labels, base_eval["fused"], review_budgets=review_budgets)},
        "bucket": {"name": "bucket_consistent", **_full_risk_metrics(labels, bucket_eval["fused"], review_budgets=review_budgets)},
        "router": {"name": "dual_risk_router", **_full_risk_metrics(labels, router_eval["scores"], review_budgets=review_budgets)},
        "slice_breakdown": _slice_breakdown(
            usable,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=bucket_eval["fused"],
            residual_scores=router_eval["scores"],
            review_budgets=review_budgets,
        ),
        "dual_risk_breakdown": _dual_risk_breakdown(
            usable,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=bucket_eval["fused"],
            residual_scores=router_eval["scores"],
            review_budgets=review_budgets,
        ),
        "folds": router_eval["folds"],
        "selection_counts": _policy_selection_counts(router_eval["folds"]),
    }


def run_dual_risk_router(
    *,
    route_report_path: str | Path,
    output_path: str | Path,
    features_path: str | Path | None = None,
    score_cache_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    route_report["source_report"] = str(route_report_path)
    features = str(features_path or route_report.get("features", ""))
    if not features:
        raise ValueError("Dual-risk router needs --features or a report with a features field")
    route_report["features"] = features
    report = dual_risk_router_analysis(read_feature_rows(features), route_report=route_report, score_cache_path=score_cache_path, **kwargs)
    write_report(output_path, report)
    return report


def _load_or_reconstruct_scores(
    rows: list[dict[str, Any]],
    route_report: dict[str, Any],
    score_cache_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    sample_ids = [str(row.get("sample_id", index)) for index, row in enumerate(rows)]
    if score_cache_path:
        path = Path(score_cache_path)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("sample_ids") == sample_ids:
                return {"fused": cached["base_fused"]}, {"fused": cached["bucket_fused"]}, "hit"
    base_eval = _reconstruct_consistent(rows, route_report)
    bucket_eval = _reconstruct_bucket(rows, route_report, base_eval)
    if score_cache_path:
        path = Path(score_cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "sample_ids": sample_ids,
                    "source_report": route_report.get("source_report", ""),
                    "features": route_report.get("features", ""),
                    "base_fused": [float(value) for value in base_eval["fused"]],
                    "bucket_fused": [float(value) for value in bucket_eval["fused"]],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return base_eval, bucket_eval, "miss"


def _heldout_dual_risk_router(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    gammas: list[float],
    gate_fractions: list[float],
    pred_answers: list[str],
    confidence_fractions: list[float],
    residual_fractions: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_ap_delta: float,
    min_train_metric_gain: float,
    min_omission_metric_gain: float,
    max_fabrication_metric_loss: float,
    fabrication_loss_penalty: float,
    overall_gain_weight: float,
    min_risk_slice_train: int,
    min_condition_train: int,
) -> dict[str, Any]:
    scores = list(base_scores)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        selected = _select_policy(
            rows,
            labels=labels,
            base_scores=base_scores,
            bucket_scores=bucket_scores,
            indices=train_indices,
            gammas=gammas,
            gate_fractions=gate_fractions,
            pred_answers=pred_answers,
            confidence_fractions=confidence_fractions,
            residual_fractions=residual_fractions,
            selection_metric=selection_metric,
            min_train_ap_delta=min_train_ap_delta,
            min_train_metric_gain=min_train_metric_gain,
            min_omission_metric_gain=min_omission_metric_gain,
            max_fabrication_metric_loss=max_fabrication_metric_loss,
            fabrication_loss_penalty=fabrication_loss_penalty,
            overall_gain_weight=overall_gain_weight,
            min_risk_slice_train=min_risk_slice_train,
            min_condition_train=min_condition_train,
        )
        test_scores = _apply_policy(
            rows,
            train_indices=train_indices,
            eval_indices=test_indices,
            base_scores=base_scores,
            bucket_scores=bucket_scores,
            policy=selected,
            min_condition_train=min_condition_train,
        )
        for index, score in zip(test_indices, test_scores):
            scores[index] = float(score)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return {"labels": labels, "scores": scores, "folds": folds_out}


def _select_policy(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    bucket_scores: list[float],
    indices: list[int],
    gammas: list[float],
    gate_fractions: list[float],
    pred_answers: list[str],
    confidence_fractions: list[float],
    residual_fractions: list[float],
    selection_metric: str,
    min_train_ap_delta: float,
    min_train_metric_gain: float,
    min_omission_metric_gain: float,
    max_fabrication_metric_loss: float,
    fabrication_loss_penalty: float,
    overall_gain_weight: float,
    min_risk_slice_train: int,
    min_condition_train: int,
) -> dict[str, Any]:
    train_labels = [labels[index] for index in indices]
    train_base = [base_scores[index] for index in indices]
    base_ap = average_precision(train_labels, train_base)
    base_metric = _metric_value(train_labels, train_base, selection_metric)
    base_omission = _slice_metric(rows, labels, base_scores, indices, "target_answer", "yes", selection_metric, min_risk_slice_train)
    base_fabrication = _slice_metric(rows, labels, base_scores, indices, "target_answer", "no", selection_metric, min_risk_slice_train)
    best = _base_policy(base_metric=base_metric, base_ap=base_ap, base_omission=base_omission, base_fabrication=base_fabrication)
    for pred_answer in pred_answers:
        for confidence_fraction in confidence_fractions:
            for residual_fraction in residual_fractions:
                for gate_fraction in gate_fractions:
                    for gamma in gammas:
                        policy = {
                            "pred_answer": str(pred_answer).lower(),
                            "confidence_fraction": float(confidence_fraction),
                            "residual_fraction": float(residual_fraction),
                            "gate_fraction": float(gate_fraction),
                            "gamma": float(gamma),
                        }
                        candidate_scores = _apply_policy(
                            rows,
                            train_indices=indices,
                            eval_indices=indices,
                            base_scores=base_scores,
                            bucket_scores=bucket_scores,
                            policy=policy,
                            min_condition_train=min_condition_train,
                        )
                        ap = average_precision(train_labels, candidate_scores)
                        if ap - base_ap < float(min_train_ap_delta):
                            continue
                        metric = _metric_value(train_labels, candidate_scores, selection_metric)
                        overall_gain = float(metric) - float(base_metric)
                        if overall_gain < float(min_train_metric_gain):
                            continue
                        candidate_by_index = {index: score for index, score in zip(indices, candidate_scores)}
                        omission = _slice_metric_from_map(
                            rows,
                            labels,
                            candidate_by_index,
                            indices,
                            "target_answer",
                            "yes",
                            selection_metric,
                            min_risk_slice_train,
                        )
                        fabrication = _slice_metric_from_map(
                            rows,
                            labels,
                            candidate_by_index,
                            indices,
                            "target_answer",
                            "no",
                            selection_metric,
                            min_risk_slice_train,
                        )
                        omission_gain = 0.0 if omission is None or base_omission is None else float(omission) - float(base_omission)
                        fabrication_loss = 0.0 if fabrication is None or base_fabrication is None else max(0.0, float(base_fabrication) - float(fabrication))
                        if omission_gain < float(min_omission_metric_gain):
                            continue
                        if fabrication_loss > float(max_fabrication_metric_loss):
                            continue
                        objective = float(omission_gain) + float(overall_gain_weight) * float(overall_gain) - float(fabrication_loss_penalty) * float(fabrication_loss)
                        condition_count = len(_active_condition_indices(rows, indices, base_scores, bucket_scores, policy))
                        candidate = {
                            **policy,
                            "train_metric": float(metric),
                            "train_ap": float(ap),
                            "base_train_metric": float(base_metric),
                            "base_train_ap": float(base_ap),
                            "train_objective": float(objective),
                            "overall_metric_gain": float(overall_gain),
                            "omission_metric_gain": float(omission_gain),
                            "fabrication_metric_loss": float(fabrication_loss),
                            "num_condition_train": int(condition_count),
                        }
                        if _policy_key(candidate) > _policy_key(best):
                            best = candidate
    return best


def _apply_policy(
    rows: list[dict[str, Any]],
    *,
    train_indices: list[int],
    eval_indices: list[int],
    base_scores: list[float],
    bucket_scores: list[float],
    policy: dict[str, Any],
    min_condition_train: int,
) -> list[float]:
    if abs(float(policy.get("gamma", 0.0))) < 1e-12:
        return [float(base_scores[index]) for index in eval_indices]
    train_condition = _condition_indices(rows, train_indices, policy)
    if len(train_condition) < int(min_condition_train):
        return [float(base_scores[index]) for index in eval_indices]
    train_base = [float(base_scores[index]) for index in train_condition]
    residual_train = [float(bucket_scores[index]) - float(base_scores[index]) for index in train_condition]
    center = mean(residual_train)
    std = _std(residual_train)
    threshold = _top_threshold(train_base, float(policy.get("gate_fraction", 1.0)))
    residual_threshold = _top_threshold(residual_train, float(policy.get("residual_fraction", 1.0)))
    eval_condition = set(_condition_indices(rows, eval_indices, policy))
    out = []
    for index in eval_indices:
        base = float(base_scores[index])
        residual = float(bucket_scores[index]) - base
        if index in eval_condition and base >= threshold and residual >= residual_threshold:
            bonus = max(0.0, (residual - center) / std)
            out.append(base + float(policy.get("gamma", 0.0)) * bonus)
        else:
            out.append(base)
    return out


def _condition_indices(rows: list[dict[str, Any]], indices: list[int], policy: dict[str, Any]) -> list[int]:
    pred_answer = str(policy.get("pred_answer", "all")).lower()
    confidence_fraction = float(policy.get("confidence_fraction", 1.0))
    confidence_threshold = _confidence_threshold(rows, indices, confidence_fraction)
    out = []
    for index in indices:
        if pred_answer != "all" and str(rows[index].get("pred_answer", "")).lower() != pred_answer:
            continue
        if float(rows[index].get("confidence_risk", 0.0)) < confidence_threshold:
            continue
        out.append(index)
    return out


def _confidence_threshold(rows: list[dict[str, Any]], indices: list[int], fraction: float) -> float:
    if float(fraction) >= 1.0:
        return -float("inf")
    scores = [float(rows[index].get("confidence_risk", 0.0)) for index in indices]
    return _top_threshold(scores, float(fraction))


def _active_condition_indices(
    rows: list[dict[str, Any]],
    indices: list[int],
    base_scores: list[float],
    bucket_scores: list[float],
    policy: dict[str, Any],
) -> list[int]:
    conditioned = _condition_indices(rows, indices, policy)
    if not conditioned:
        return []
    residuals = [float(bucket_scores[index]) - float(base_scores[index]) for index in conditioned]
    threshold = _top_threshold(residuals, float(policy.get("residual_fraction", 1.0)))
    return [index for index in conditioned if float(bucket_scores[index]) - float(base_scores[index]) >= threshold]


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    if selection_metric == "error_average_precision":
        return average_precision(labels, scores)
    if selection_metric == "error_auroc":
        return roc_auc(labels, scores)
    return _selection_value({}, labels, scores, selection_metric)


def _slice_metric(
    rows: list[dict[str, Any]],
    labels: list[float],
    scores: list[float],
    indices: list[int],
    field: str,
    value: str,
    selection_metric: str,
    min_count: int,
) -> float | None:
    selected = [index for index in indices if str(rows[index].get(field, "")).lower() == str(value).lower()]
    if len(selected) < int(min_count):
        return None
    return _metric_value([labels[index] for index in selected], [scores[index] for index in selected], selection_metric)


def _slice_metric_from_map(
    rows: list[dict[str, Any]],
    labels: list[float],
    scores_by_index: dict[int, float],
    indices: list[int],
    field: str,
    value: str,
    selection_metric: str,
    min_count: int,
) -> float | None:
    selected = [index for index in indices if str(rows[index].get(field, "")).lower() == str(value).lower()]
    if len(selected) < int(min_count):
        return None
    return _metric_value([labels[index] for index in selected], [scores_by_index[index] for index in selected], selection_metric)


def _base_policy(*, base_metric: float, base_ap: float, base_omission: float | None, base_fabrication: float | None) -> dict[str, Any]:
    return {
        "pred_answer": "all",
        "confidence_fraction": 1.0,
        "residual_fraction": 1.0,
        "gate_fraction": 1.0,
        "gamma": 0.0,
        "train_metric": float(base_metric),
        "train_ap": float(base_ap),
        "base_train_metric": float(base_metric),
        "base_train_ap": float(base_ap),
        "train_objective": 0.0,
        "overall_metric_gain": 0.0,
        "omission_metric_gain": 0.0,
        "fabrication_metric_loss": 0.0,
        "base_omission_metric": None if base_omission is None else float(base_omission),
        "base_fabrication_metric": None if base_fabrication is None else float(base_fabrication),
        "num_condition_train": 0,
    }


def _policy_key(policy: dict[str, Any]) -> tuple[float, float, float, float, float, float, str]:
    return (
        float(policy.get("train_objective", 0.0)),
        float(policy.get("omission_metric_gain", 0.0)),
        float(policy.get("overall_metric_gain", 0.0)),
        float(policy.get("train_ap", 0.0)),
        -float(policy.get("fabrication_metric_loss", 0.0)),
        -float(policy.get("gate_fraction", 1.0)),
        -float(policy.get("residual_fraction", 1.0)),
        str(policy.get("pred_answer", "")),
    )


def _policy_selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for fold in folds:
        key = (
            f"pred={fold.get('pred_answer')}:conf={float(fold.get('confidence_fraction', 1.0))}:"
            f"res={float(fold.get('residual_fraction', 1.0))}:"
            f"gamma={float(fold.get('gamma', 0.0))}:gate={float(fold.get('gate_fraction', 1.0))}"
        )
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
