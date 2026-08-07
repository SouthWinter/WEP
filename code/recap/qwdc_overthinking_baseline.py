"""Closed-candidate adaptation of layer-wise Overthinking Score baselines."""

from __future__ import annotations

from typing import Any

import numpy as np

from recap.qwdc_matched_budget_baselines import _align_rows, _budgeted, _fit_logistic, _split
from recap.qwdc_matched_budget_baselines import _metric_row


TRAJECTORY_FEATURE_NAMES = (
    "overthinking_score",
    "unique_candidate_fraction",
    "mean_entropy",
    "entropy_std",
    "flip_rate",
    "final_disagreement_rate",
    "normalized_total_variation",
    "late_change_fraction",
    "minimum_absolute_margin",
)


def candidate_overthinking_features(candidate_margins: list[list[float]]) -> dict[str, float]:
    """Summarize intermediate closed-candidate hypotheses without WEP features."""

    margins = np.asarray(candidate_margins, dtype=np.float64)
    if margins.ndim != 2 or margins.shape[0] < 2 or margins.shape[1] < 2:
        raise ValueError("candidate_margins must have shape [layers,candidates] with at least 2x2 entries")
    layers, candidates = margins.shape
    centered_logits = margins * ((candidates - 1.0) / candidates)
    centered_logits -= centered_logits.max(axis=1, keepdims=True)
    probabilities = np.exp(np.clip(centered_logits, -50.0, 0.0))
    probabilities /= probabilities.sum(axis=1, keepdims=True).clip(min=1e-12)
    entropies = -(probabilities * np.log(probabilities.clip(min=1e-12))).sum(axis=1)
    top = margins.argmax(axis=1)
    unique_fraction = len(set(top.tolist())) / layers
    flip_rate = float(np.mean(top[1:] != top[:-1]))
    final_disagreement = float(np.mean(top[:-1] != top[-1]))

    winning_margin = margins[np.arange(layers), top]
    changes = np.abs(np.diff(winning_margin))
    scale = max(float(np.mean(np.abs(winning_margin))), 1e-8)
    total_variation = float(changes.sum() / ((layers - 1) * scale))
    split = max(1, len(changes) // 2)
    late_change_fraction = float(changes[split:].sum() / max(changes.sum(), 1e-8))
    minimum_absolute_margin = float(np.min(np.abs(winning_margin)) / scale)
    mean_entropy = float(entropies.mean())
    return {
        "overthinking_score": float(unique_fraction * mean_entropy),
        "unique_candidate_fraction": float(unique_fraction),
        "mean_entropy": mean_entropy,
        "entropy_std": float(entropies.std()),
        "flip_rate": flip_rate,
        "final_disagreement_rate": final_disagreement,
        "normalized_total_variation": total_variation,
        "late_change_fraction": late_change_fraction,
        "minimum_absolute_margin": minimum_absolute_margin,
    }


def overthinking_baseline_analysis(
    rows: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
    *,
    folds: int = 5,
    seed: int = 0,
    label_budget: int | None = None,
    fold_key: str = "sample_id",
) -> dict[str, Any]:
    aligned = _align_rows(rows, score_rows)
    labels = np.asarray([int(score.get("error", 0)) for _, score in aligned], dtype=np.int64)
    confidence = np.asarray([float(score["confidence"]) for _, score in aligned], dtype=np.float64)
    feature_dicts = [
        candidate_overthinking_features(row.get("hidden_probe_candidate_margins", []))
        for row, _ in aligned
    ]
    trajectory = np.asarray(
        [[features[name] for name in TRAJECTORY_FEATURE_NAMES] for features in feature_dicts],
        dtype=np.float64,
    )
    overthinking = trajectory[:, 0]
    methods = {
        "confidence": confidence.tolist(),
        "candidate_overthinking": overthinking.tolist(),
        "overthinking_conf_logistic": _oof_logistic(
            aligned,
            labels,
            np.column_stack([confidence, overthinking]),
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            fold_key=fold_key,
        ),
        "trajectory_conf_logistic": _oof_logistic(
            aligned,
            labels,
            np.column_stack([confidence, trajectory]),
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            fold_key=fold_key,
        ),
    }
    return {
        "num_samples": len(aligned),
        "folds": int(folds),
        "seed": int(seed),
        "fold_key": fold_key,
        "feature_names": list(TRAJECTORY_FEATURE_NAMES),
        "methods": [_metric_row(name, labels.tolist(), scores) for name, scores in methods.items()],
    }


def _oof_logistic(
    aligned,
    labels,
    features,
    *,
    folds: int,
    seed: int,
    label_budget: int | None,
    fold_key: str,
):
    scores = np.zeros(len(aligned), dtype=np.float64)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        scores[test] = _fit_logistic(
            features[train],
            labels[train],
            features[test],
            seed=seed + fold,
            balanced=True,
        )
    return scores.tolist()
