"""Hybrid of strong QWDC route scores and answer-contrast specialist scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_answer_contrast_dual_queue import _heldout_dual_queue
from recap.qwdc_budget_residual import _dual_risk_breakdown, _reconstruct_consistent, _slice_breakdown, _split_fold
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import _full_risk_metrics, _selection_value, read_feature_rows, write_report


def answer_contrast_hybrid_analysis(
    base_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any],
    no_prefixes: Sequence[str] = ("omission::", "dual::"),
    yes_prefixes: Sequence[str] = ("fabrication::", "dual::"),
    gammas: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0),
    folds: int | None = None,
    seed: int = 0,
    selection_metric: str = "top_10_precision",
    specialist_metric: str = "top_10_precision",
    min_train_metric_gain: float = 0.0,
    max_omission_metric_loss: float = 1.0,
    max_fabrication_metric_loss: float = 1.0,
    min_risk_slice_train: int = 100,
    specialist_score_name: str = "fused",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    usable_base, usable_contrast = _aligned_rows(base_rows, contrast_rows)
    if not usable_base:
        return {"num_samples": 0, "base": {}, "specialist": {}, "hybrid": {}}
    folds = int(folds or route_report.get("fold_count", 5))
    labels = [float(row["error"]) for row in usable_base]
    base_eval = _reconstruct_consistent(usable_base, route_report)
    config_names = sorted({name for row in usable_contrast for name in row.get("layer_risks", {})})
    no_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in no_prefixes)]
    yes_configs = [name for name in config_names if any(name.startswith(prefix) for prefix in yes_prefixes)]
    specialist_eval = _heldout_dual_queue(
        usable_contrast,
        labels=labels,
        confidence=[float(row.get("confidence_risk", 0.0)) for row in usable_contrast],
        no_configs=no_configs,
        yes_configs=yes_configs,
        betas=list(default_betas()),
        folds=folds,
        seed=seed,
        selection_metric=specialist_metric,
    )
    specialist_scores = specialist_eval["fused" if specialist_score_name == "fused" else "qwdc"]
    hybrid_eval = _heldout_hybrid(
        usable_base,
        labels=labels,
        base_scores=[float(value) for value in base_eval["fused"]],
        specialist_scores=[float(value) for value in specialist_scores],
        gammas=[float(value) for value in gammas],
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        min_train_metric_gain=float(min_train_metric_gain),
        max_omission_metric_loss=float(max_omission_metric_loss),
        max_fabrication_metric_loss=float(max_fabrication_metric_loss),
        min_risk_slice_train=int(min_risk_slice_train),
    )
    portfolio_eval = _heldout_portfolio(
        usable_base,
        labels=labels,
        candidates={
            "base": [float(value) for value in base_eval["fused"]],
            "specialist": [float(value) for value in specialist_scores],
            "hybrid": [float(value) for value in hybrid_eval["scores"]],
        },
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        min_train_metric_gain=float(min_train_metric_gain),
    )
    return {
        "num_samples": len(usable_base),
        "error_rate": mean(labels),
        "fold_count": folds,
        "selection_metric": selection_metric,
        "specialist_metric": specialist_metric,
        "specialist_score_name": specialist_score_name,
        "min_train_metric_gain": float(min_train_metric_gain),
        "max_omission_metric_loss": float(max_omission_metric_loss),
        "max_fabrication_metric_loss": float(max_fabrication_metric_loss),
        "gammas": [float(value) for value in gammas],
        "source_report": route_report.get("source_report", ""),
        "base": {"name": "route_base", **_full_risk_metrics(labels, base_eval["fused"], review_budgets=review_budgets)},
        "specialist": {"name": "answer_contrast_specialist", **_full_risk_metrics(labels, specialist_scores, review_budgets=review_budgets)},
        "hybrid": {"name": "answer_contrast_hybrid", **_full_risk_metrics(labels, hybrid_eval["scores"], review_budgets=review_budgets)},
        "portfolio": {"name": "answer_contrast_portfolio", **_full_risk_metrics(labels, portfolio_eval["scores"], review_budgets=review_budgets)},
        "slice_breakdown": _slice_breakdown(
            usable_base,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=specialist_scores,
            residual_scores=portfolio_eval["scores"],
            review_budgets=review_budgets,
        ),
        "dual_risk_breakdown": _dual_risk_breakdown(
            usable_base,
            labels=labels,
            base_scores=base_eval["fused"],
            bucket_scores=specialist_scores,
            residual_scores=portfolio_eval["scores"],
            review_budgets=review_budgets,
        ),
        "specialist_folds": specialist_eval["folds"],
        "folds": hybrid_eval["folds"],
        "portfolio_folds": portfolio_eval["folds"],
        "selection_counts": _selection_counts(hybrid_eval["folds"]),
        "portfolio_selection_counts": _portfolio_selection_counts(portfolio_eval["folds"]),
    }


def run_answer_contrast_hybrid(
    *,
    base_features_path: str | Path,
    contrast_features_path: str | Path,
    route_report_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = json.loads(Path(route_report_path).read_text(encoding="utf-8"))
    route_report["source_report"] = str(route_report_path)
    report = answer_contrast_hybrid_analysis(
        read_feature_rows(base_features_path),
        read_feature_rows(contrast_features_path),
        route_report=route_report,
        **kwargs,
    )
    report["base_features"] = str(base_features_path)
    report["contrast_features"] = str(contrast_features_path)
    write_report(output_path, report)
    return report


def _heldout_hybrid(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    specialist_scores: list[float],
    gammas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_metric_gain: float,
    max_omission_metric_loss: float,
    max_fabrication_metric_loss: float,
    min_risk_slice_train: int,
) -> dict[str, Any]:
    out = list(base_scores)
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        selected = _select_gamma(
            rows,
            labels=labels,
            base_scores=base_scores,
            specialist_scores=specialist_scores,
            indices=train_indices,
            gammas=gammas,
            selection_metric=selection_metric,
            min_train_metric_gain=min_train_metric_gain,
            max_omission_metric_loss=max_omission_metric_loss,
            max_fabrication_metric_loss=max_fabrication_metric_loss,
            min_risk_slice_train=min_risk_slice_train,
        )
        test_scores = _combine_scores(
            train_base=[base_scores[index] for index in train_indices],
            train_specialist=[specialist_scores[index] for index in train_indices],
            eval_base=[base_scores[index] for index in test_indices],
            eval_specialist=[specialist_scores[index] for index in test_indices],
            gamma=float(selected["gamma"]),
        )
        for index, score in zip(test_indices, test_scores):
            out[index] = float(score)
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return {"scores": out, "folds": folds_out}


def _heldout_portfolio(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    candidates: dict[str, list[float]],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_metric_gain: float,
) -> dict[str, Any]:
    out = list(candidates["base"])
    folds_out = []
    for fold in range(int(folds)):
        train_indices, test_indices = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        selected = _select_portfolio_candidate(
            labels=labels,
            candidates=candidates,
            indices=train_indices,
            selection_metric=selection_metric,
            min_train_metric_gain=min_train_metric_gain,
        )
        scores = candidates[selected["selected_candidate"]]
        for index in test_indices:
            out[index] = float(scores[index])
        folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
    return {"scores": out, "folds": folds_out}


def _select_portfolio_candidate(
    *,
    labels: list[float],
    candidates: dict[str, list[float]],
    indices: list[int],
    selection_metric: str,
    min_train_metric_gain: float,
) -> dict[str, Any]:
    train_labels = [labels[index] for index in indices]
    base_scores = [candidates["base"][index] for index in indices]
    base_metric = _metric_value(train_labels, base_scores, selection_metric)
    best = {"selected_candidate": "base", "train_metric": float(base_metric), "base_train_metric": float(base_metric), "train_metric_gain": 0.0}
    for name, scores in sorted(candidates.items()):
        train_scores = [scores[index] for index in indices]
        metric = _metric_value(train_labels, train_scores, selection_metric)
        gain = float(metric) - float(base_metric)
        if gain < float(min_train_metric_gain):
            continue
        candidate = {
            "selected_candidate": name,
            "train_metric": float(metric),
            "base_train_metric": float(base_metric),
            "train_metric_gain": float(gain),
        }
        if (candidate["train_metric"], candidate["selected_candidate"]) > (best["train_metric"], best["selected_candidate"]):
            best = candidate
    return best


def _select_gamma(
    rows: list[dict[str, Any]],
    *,
    labels: list[float],
    base_scores: list[float],
    specialist_scores: list[float],
    indices: list[int],
    gammas: list[float],
    selection_metric: str,
    min_train_metric_gain: float,
    max_omission_metric_loss: float,
    max_fabrication_metric_loss: float,
    min_risk_slice_train: int,
) -> dict[str, Any]:
    train_labels = [labels[index] for index in indices]
    train_base = [base_scores[index] for index in indices]
    base_metric = _metric_value(train_labels, train_base, selection_metric)
    base_omission = _slice_metric(rows, labels, base_scores, indices, "target_answer", "yes", selection_metric, min_risk_slice_train)
    base_fabrication = _slice_metric(rows, labels, base_scores, indices, "target_answer", "no", selection_metric, min_risk_slice_train)
    best = {
        "gamma": 0.0,
        "train_metric": float(base_metric),
        "base_train_metric": float(base_metric),
        "train_metric_gain": 0.0,
        "omission_metric_loss": 0.0,
        "fabrication_metric_loss": 0.0,
    }
    for gamma in gammas:
        candidate_scores = _combine_scores(
            train_base=train_base,
            train_specialist=[specialist_scores[index] for index in indices],
            eval_base=train_base,
            eval_specialist=[specialist_scores[index] for index in indices],
            gamma=float(gamma),
        )
        metric = _metric_value(train_labels, candidate_scores, selection_metric)
        gain = float(metric) - float(base_metric)
        if gain < float(min_train_metric_gain):
            continue
        score_map = {index: score for index, score in zip(indices, candidate_scores)}
        omission = _slice_metric_from_map(rows, labels, score_map, indices, "target_answer", "yes", selection_metric, min_risk_slice_train)
        fabrication = _slice_metric_from_map(rows, labels, score_map, indices, "target_answer", "no", selection_metric, min_risk_slice_train)
        omission_loss = 0.0 if omission is None or base_omission is None else max(0.0, float(base_omission) - float(omission))
        fabrication_loss = 0.0 if fabrication is None or base_fabrication is None else max(0.0, float(base_fabrication) - float(fabrication))
        if omission_loss > float(max_omission_metric_loss) or fabrication_loss > float(max_fabrication_metric_loss):
            continue
        candidate = {
            "gamma": float(gamma),
            "train_metric": float(metric),
            "base_train_metric": float(base_metric),
            "train_metric_gain": float(gain),
            "omission_metric_loss": float(omission_loss),
            "fabrication_metric_loss": float(fabrication_loss),
        }
        if (candidate["train_metric"], -candidate["omission_metric_loss"], -candidate["fabrication_metric_loss"], -candidate["gamma"]) > (
            best["train_metric"],
            -best["omission_metric_loss"],
            -best["fabrication_metric_loss"],
            -best["gamma"],
        ):
            best = candidate
    return best


def _combine_scores(
    *,
    train_base: list[float],
    train_specialist: list[float],
    eval_base: list[float],
    eval_specialist: list[float],
    gamma: float,
) -> list[float]:
    if abs(float(gamma)) < 1e-12:
        return list(eval_base)
    base_center, base_std = _mean_std(train_base)
    spec_center, spec_std = _mean_std(train_specialist)
    return [
        (float(base) - base_center) / base_std + float(gamma) * ((float(spec) - spec_center) / spec_std)
        for base, spec in zip(eval_base, eval_specialist)
    ]


def _metric_value(labels: list[float], scores: list[float], selection_metric: str) -> float:
    metrics = {"error_average_precision": average_precision(labels, scores), "error_auroc": roc_auc(labels, scores)}
    return _selection_value(metrics, labels, scores, selection_metric)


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


def _aligned_rows(base_rows: list[dict[str, Any]], contrast_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(base_rows) != len(contrast_rows):
        raise ValueError(f"Feature row count mismatch: {len(base_rows)} != {len(contrast_rows)}")
    for index, (base, contrast) in enumerate(zip(base_rows, contrast_rows)):
        if str(base.get("sample_id", "")) != str(contrast.get("sample_id", "")):
            raise ValueError(f"sample_id mismatch at row {index}: {base.get('sample_id')} != {contrast.get('sample_id')}")
    return base_rows, contrast_rows


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = mean(values)
    var = mean([(float(value) - center) ** 2 for value in values])
    std = var**0.5
    return center, std if std > 1e-8 else 1.0


def _selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for fold in folds:
        key = f"gamma={float(fold.get('gamma', 0.0))}"
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]


def _portfolio_selection_counts(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for fold in folds:
        key = str(fold.get("selected_candidate", ""))
        counts[key] = counts.get(key, 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
