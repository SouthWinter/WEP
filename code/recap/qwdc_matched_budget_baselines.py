"""Fair single-prefill risk baselines matched to WEP folds and feature budget."""

from __future__ import annotations

import math
import warnings
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_witness_route import _fold_bucket


def matched_budget_baseline_analysis(
    rows: list[dict[str, Any]],
    wep_score_rows: list[dict[str, Any]],
    *,
    folds: int = 5,
    seed: int = 0,
    label_budget: int | None = None,
    fold_key: str = "sample_id",
) -> dict[str, Any]:
    """Evaluate calibration and generic hidden probes on WEP's held-out folds."""

    aligned = _align_rows(rows, wep_score_rows)
    # The hidden signature is candidate-agnostic and is extracted before answer
    # tokens are scored.  The frozen WEP replay therefore owns the evaluation
    # label when an auxiliary extraction tokenization predicts a different tie.
    labels = np.asarray([float(item[1].get("error", 0.0)) for item in aligned], dtype=np.int64)
    confidence = np.asarray([float(item[1]["confidence"]) for item in aligned], dtype=np.float64)
    wep = np.asarray([float(item[1]["ensemble_fused"]) for item in aligned], dtype=np.float64)
    methods: dict[str, list[float]] = {
        "confidence": confidence.tolist(),
        "temperature": _temperature_scores(
            aligned, labels, folds=folds, seed=seed, label_budget=label_budget, fold_key=fold_key
        ),
        "platt": _platt_scores(
            aligned, labels, folds=folds, seed=seed, label_budget=label_budget, fold_key=fold_key
        ),
        "isotonic": _isotonic_scores(
            aligned, labels, folds=folds, seed=seed, label_budget=label_budget, fold_key=fold_key
        ),
        "wep": wep.tolist(),
    }
    hidden_size = _hidden_size([item[0] for item in aligned])
    if hidden_size:
        methods["hidden_matched"] = _hidden_probe_scores(
            aligned,
            labels,
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            include_confidence=False,
            matched=True,
            fold_key=fold_key,
        )
        methods["hidden_matched_conf"] = _hidden_probe_scores(
            aligned,
            labels,
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            include_confidence=True,
            matched=True,
            fold_key=fold_key,
        )
        methods["hidden_full_conf"] = _hidden_probe_scores(
            aligned,
            labels,
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            include_confidence=True,
            matched=False,
            fold_key=fold_key,
        )
        methods["hidden_mlp_conf"] = _hidden_mlp_scores(
            aligned,
            labels,
            folds=folds,
            seed=seed,
            label_budget=label_budget,
            include_confidence=True,
            fold_key=fold_key,
        )
    return {
        "num_samples": len(aligned),
        "error_rate": float(labels.mean()) if len(labels) else 0.0,
        "folds": int(folds),
        "seed": int(seed),
        "label_budget": label_budget,
        "fold_key": fold_key,
        "hidden_feature_dim": hidden_size,
        "hidden_mlp_architecture": [64, 16, 1] if hidden_size else [],
        "hidden_mlp_parameter_count": _mlp_parameter_count(hidden_size + 1) if hidden_size else 0,
        "auxiliary_label_mismatches": sum(
            float(row.get("error", 0.0)) != float(score.get("error", 0.0))
            for row, score in aligned
        ),
        "methods": [_metric_row(name, labels.tolist(), scores) for name, scores in methods.items()],
    }


def _align_rows(rows: list[dict[str, Any]], wep_rows: list[dict[str, Any]]):
    by_id = {str(row.get("sample_id", "")): row for row in rows}
    aligned = []
    for score in wep_rows:
        sample_id = str(score.get("sample_id", ""))
        row = by_id.get(sample_id)
        if row is None:
            raise ValueError(f"Hidden/baseline features are missing sample_id={sample_id!r}")
        aligned.append((row, score))
    if len(aligned) != len(rows):
        extras = len(rows) - len(aligned)
        raise ValueError(f"Feature alignment left {extras} unmatched rows")
    return aligned


def _split(aligned, *, fold: int, folds: int, seed: int, fold_key: str = "sample_id"):
    train, test = [], []
    for index, (row, _score) in enumerate(aligned):
        key = row.get(fold_key)
        if key is None or str(key) == "":
            raise ValueError(f"Row {index} is missing non-empty fold key {fold_key!r}")
        bucket = _fold_bucket(str(key), seed=seed, folds=folds)
        (test if bucket == fold else train).append(index)
    return train, test


def _budgeted(indices: list[int], aligned, labels: np.ndarray, *, budget: int | None, seed: int, fold: int):
    if budget is None or budget <= 0 or len(indices) <= budget:
        return list(indices)
    positive = [index for index in indices if labels[index] == 1]
    negative = [index for index in indices if labels[index] == 0]

    def rank(index: int):
        sample_id = str(aligned[index][0].get("sample_id", index))
        return _stable_rank(sample_id, seed=seed + 104729 * (fold + 1))

    positive.sort(key=rank)
    negative.sort(key=rank)
    positive_count = max(1, min(len(positive), int(round(budget * len(positive) / len(indices)))))
    negative_count = min(len(negative), budget - positive_count)
    if positive_count + negative_count < budget:
        positive_count = min(len(positive), budget - negative_count)
    return positive[:positive_count] + negative[:negative_count]


def _stable_rank(sample_id: str, *, seed: int) -> int:
    import hashlib

    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _temperature_scores(
    aligned, labels, *, folds: int, seed: int, label_budget: int | None, fold_key: str
):
    scores = np.zeros(len(aligned), dtype=np.float64)
    grid = np.logspace(-2, 2, 81)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        risks = np.asarray([float(aligned[index][1]["confidence"]) for index in train])
        y = labels[train]
        best_t = min(grid, key=lambda value: _binary_nll(y, _sigmoid(risks / value)))
        test_risk = np.asarray([float(aligned[index][1]["confidence"]) for index in test])
        scores[test] = _sigmoid(test_risk / best_t)
    return scores.tolist()


def _platt_scores(aligned, labels, *, folds: int, seed: int, label_budget: int | None, fold_key: str):
    scores = np.zeros(len(aligned), dtype=np.float64)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        x_train = np.asarray([[float(aligned[index][1]["confidence"])] for index in train])
        x_test = np.asarray([[float(aligned[index][1]["confidence"])] for index in test])
        scores[test] = _fit_logistic(x_train, labels[train], x_test, seed=seed + fold, balanced=False)
    return scores.tolist()


def _isotonic_scores(aligned, labels, *, folds: int, seed: int, label_budget: int | None, fold_key: str):
    scores = np.zeros(len(aligned), dtype=np.float64)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        x_train = np.asarray([float(aligned[index][1]["confidence"]) for index in train])
        x_test = np.asarray([float(aligned[index][1]["confidence"]) for index in test])
        if len(set(labels[train].tolist())) < 2:
            scores[test] = _sigmoid(x_test)
            continue
        model = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(x_train, labels[train])
        scores[test] = model.predict(x_test)
    return scores.tolist()


def _hidden_probe_scores(
    aligned,
    labels,
    *,
    folds: int,
    seed: int,
    label_budget: int | None,
    include_confidence: bool,
    matched: bool,
    fold_key: str,
):
    hidden = np.asarray([_interleaved_hidden(row) for row, _ in aligned], dtype=np.float64)
    scores = np.zeros(len(aligned), dtype=np.float64)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        if matched:
            selected_ks = {int(aligned[index][1].get("selected_k", 1)) for index in test}
            if len(selected_ks) != 1:
                raise ValueError(f"Fold {fold} has inconsistent WEP selected_k values: {selected_ks}")
            width = min(hidden.shape[1], max(1, selected_ks.pop()))
            columns = _select_hidden_columns(hidden[train], labels[train], width)
        else:
            width = hidden.shape[1]
            columns = np.arange(width, dtype=np.int64)
        x_train = hidden[train][:, columns]
        x_test = hidden[test][:, columns]
        if include_confidence:
            train_conf = np.asarray([[float(aligned[index][1]["confidence"])] for index in train])
            test_conf = np.asarray([[float(aligned[index][1]["confidence"])] for index in test])
            x_train = np.concatenate([train_conf, x_train], axis=1)
            x_test = np.concatenate([test_conf, x_test], axis=1)
        scores[test] = _fit_logistic(x_train, labels[train], x_test, seed=seed + fold, balanced=True)
    return scores.tolist()


def _hidden_mlp_scores(
    aligned,
    labels,
    *,
    folds: int,
    seed: int,
    label_budget: int | None,
    include_confidence: bool,
    fold_key: str,
):
    """Fit a nonlinear generic hidden-state probe on the same held-out folds."""

    hidden = np.asarray([_interleaved_hidden(row) for row, _ in aligned], dtype=np.float64)
    scores = np.zeros(len(aligned), dtype=np.float64)
    for fold in range(folds):
        train, test = _split(aligned, fold=fold, folds=folds, seed=seed, fold_key=fold_key)
        train = _budgeted(train, aligned, labels, budget=label_budget, seed=seed, fold=fold)
        x_train = hidden[train]
        x_test = hidden[test]
        if include_confidence:
            train_conf = np.asarray([[float(aligned[index][1]["confidence"])] for index in train])
            test_conf = np.asarray([[float(aligned[index][1]["confidence"])] for index in test])
            x_train = np.concatenate([train_conf, x_train], axis=1)
            x_test = np.concatenate([test_conf, x_test], axis=1)
        scores[test] = _fit_mlp(
            x_train,
            labels[train],
            x_test,
            seed=seed + fold,
        )
    return scores.tolist()


def _select_hidden_columns(train_x: np.ndarray, train_y: np.ndarray, width: int) -> np.ndarray:
    """Select a matched feature budget using training labels only."""

    width = max(1, min(int(width), train_x.shape[1]))
    centered_y = train_y.astype(np.float64) - float(train_y.mean())
    centered_x = train_x - train_x.mean(axis=0, keepdims=True)
    numerator = np.abs(centered_x.T @ centered_y)
    denominator = np.sqrt((centered_x**2).sum(axis=0) * (centered_y**2).sum()).clip(min=1e-12)
    association = numerator / denominator
    # Stable sorting makes the protocol deterministic when coordinates tie.
    return np.argsort(-association, kind="stable")[:width]


def _interleaved_hidden(row: dict[str, Any]) -> list[float]:
    values = [float(value) for value in row.get("hidden_probe_features", [])]
    per_layer = int(row.get("hidden_probe_dim_per_layer", 0))
    layers = list(row.get("hidden_probe_layers", []))
    if per_layer <= 0 or not layers or len(values) != per_layer * len(layers):
        raise ValueError("Malformed hidden-probe feature row")
    matrix = np.asarray(values, dtype=np.float64).reshape(len(layers), per_layer)
    return matrix.T.reshape(-1).tolist()


def _hidden_size(rows: Sequence[dict[str, Any]]) -> int:
    sizes = {len(row.get("hidden_probe_features", [])) for row in rows}
    if sizes == {0}:
        return 0
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"Inconsistent hidden feature sizes: {sorted(sizes)}")
    return sizes.pop()


def _fit_logistic(train_x, train_y, test_x, *, seed: int, balanced: bool):
    if len(train_y) == 0 or len(set(train_y.tolist())) < 2:
        return _sigmoid(test_x[:, 0] if test_x.shape[1] else np.zeros(len(test_x)))
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced" if balanced else None,
        max_iter=1000,
        solver="liblinear",
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1]


def _fit_mlp(train_x, train_y, test_x, *, seed: int):
    if len(train_y) == 0 or len(set(train_y.tolist())) < 2:
        return _sigmoid(test_x[:, 0] if test_x.shape[1] else np.zeros(len(test_x)))
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    balanced_x, balanced_y = _balanced_training_rows(train_x, train_y, seed=seed)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 16),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(balanced_x, balanced_y)
    return model.predict_proba(test_x)[:, 1]


def _balanced_training_rows(train_x: np.ndarray, train_y: np.ndarray, *, seed: int):
    """Deterministically oversample the minority class inside the training fold."""

    class_rows = [np.flatnonzero(train_y == label) for label in (0, 1)]
    if not all(len(rows) for rows in class_rows):
        return train_x, train_y
    target = max(len(rows) for rows in class_rows)
    rng = np.random.default_rng(seed)
    selected = []
    for rows in class_rows:
        if len(rows) < target:
            rows = np.concatenate([rows, rng.choice(rows, size=target - len(rows), replace=True)])
        selected.append(rows)
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return train_x[indices], train_y[indices]


def _mlp_parameter_count(input_dim: int) -> int:
    widths = [int(input_dim), 64, 16, 1]
    return sum((left + 1) * right for left, right in zip(widths, widths[1:]))


def _metric_row(name: str, labels: list[float], scores: list[float]) -> dict[str, Any]:
    curve = aurc(labels, scores)
    oracle = aurc(labels, labels)
    return {
        "name": name,
        "error_average_precision": average_precision(labels, scores),
        "error_auroc": roc_auc(labels, scores),
        "aurc": curve,
        "eaurc": curve - oracle,
        "accuracy_at_90_coverage": _accuracy_at_coverage(labels, scores, 0.9),
        "coverage_at_10_error": _coverage_at_error_rate(labels, scores, 0.1),
    }


def _accuracy_at_coverage(labels, scores, coverage: float):
    count = max(1, min(len(labels), int(round(len(labels) * coverage))))
    accepted = [label for _, label in sorted(zip(scores, labels))[:count]]
    return 1.0 - sum(accepted) / len(accepted)


def _coverage_at_error_rate(labels, scores, target: float):
    ordered = [label for _, label in sorted(zip(scores, labels))]
    errors = 0.0
    best = 0
    for index, label in enumerate(ordered, start=1):
        errors += float(label)
        if errors / index <= target:
            best = index
    return best / len(labels) if labels else 0.0


def _sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    values = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-values))


def _binary_nll(labels, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64).clip(1e-9, 1.0 - 1e-9)
    labels = np.asarray(labels, dtype=np.float64)
    return float(-(labels * np.log(probabilities) + (1.0 - labels) * np.log(1.0 - probabilities)).mean())
