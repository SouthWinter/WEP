"""Sparse supervised baselines over cached WEP route features.

The outer folds estimate generalization. Regularization and stability
selection use only the corresponding outer-training partition.
"""

from __future__ import annotations

import hashlib
import warnings
from collections import Counter
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_global_fused_portfolio import _split_fold
from recap.qwdc_witness_route import _combine_standardized


DEFAULT_C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
DEFAULT_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def sparse_route_baseline_analysis(
    rows: list[dict[str, Any]],
    *,
    folds: int = 5,
    seed: int = 0,
    fold_key: str = "image_group",
    label_budget: int | None = None,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    betas: Sequence[float] = DEFAULT_BETAS,
    stability_repeats: int = 12,
    stability_fraction: float = 0.75,
    stability_threshold: float = 0.6,
    stability_max_routes: int = 36,
) -> dict[str, Any]:
    """Evaluate nested-CV L1 and stability-selected route classifiers."""

    usable = [row for row in rows if row.get("layer_risks")]
    route_names = _route_names(usable)
    x, labels = _matrix(usable, route_names)
    confidence = x[:, 0].copy()
    l1_scores = np.zeros(len(usable), dtype=np.float64)
    stable_scores = np.zeros(len(usable), dtype=np.float64)
    fold_rows = []

    for fold in range(int(folds)):
        train, test = _split_fold(
            usable, fold=fold, seed=seed, folds=folds, key_field=fold_key
        )
        train = _budgeted_indices(
            train,
            usable,
            labels,
            budget=label_budget,
            seed=seed,
            fold=fold,
        )
        selected_c, selected_beta, inner_scores = _select_c_beta(
            x,
            labels,
            usable,
            train,
            c_grid=c_grid,
            betas=betas,
            seed=seed + 1009 * (fold + 1),
            fold_key=fold_key,
        )
        l1_evidence, l1_coef, train_l1_evidence = _fit_logistic(
            x[train, 1:],
            labels[train],
            x[test, 1:],
            c=selected_c,
            penalty="l1",
            seed=seed + fold,
        )
        l1_pred = _combine_standardized(
            confidence[train].tolist(),
            train_l1_evidence.tolist(),
            confidence[test].tolist(),
            l1_evidence.tolist(),
            selected_beta,
        )
        if selected_beta <= 0.0:
            stable_pred = confidence[test].tolist()
            stable_coef = np.zeros(0, dtype=np.float64)
            stable_columns, frequencies = [], {}
        else:
            stable_columns, frequencies = _stability_select(
                x[:, 1:],
                labels,
                usable,
                train,
                c=selected_c,
                repeats=stability_repeats,
                fraction=stability_fraction,
                threshold=stability_threshold,
                max_routes=stability_max_routes,
                seed=seed + 7919 * (fold + 1),
                fold_key=fold_key,
            )
            refit_columns = np.asarray(stable_columns, dtype=np.int64)
            stable_evidence, stable_coef, train_stable_evidence = _fit_logistic(
                x[train][:, 1:][:, refit_columns],
                labels[train],
                x[test][:, 1:][:, refit_columns],
                c=1.0,
                penalty="l2",
                seed=seed + 1543 + fold,
            )
            stable_pred = _combine_standardized(
                confidence[train].tolist(),
                train_stable_evidence.tolist(),
                confidence[test].tolist(),
                stable_evidence.tolist(),
                selected_beta,
            )
        l1_scores[test] = l1_pred
        stable_scores[test] = stable_pred
        fold_rows.append(
            {
                "fold": fold,
                "num_train": len(train),
                "num_test": len(test),
                "selected_c": selected_c,
                "selected_beta": selected_beta,
                "inner_c_ap": inner_scores,
                "l1_nonzero_total": int(np.count_nonzero(np.abs(l1_coef) > 1e-10)),
                "l1_nonzero_routes": int(np.count_nonzero(np.abs(l1_coef) > 1e-10)),
                "stable_route_count": len(stable_columns),
                "stable_routes": [route_names[column] for column in stable_columns],
                "stable_route_frequencies": {
                    route_names[column]: frequencies[column] for column in stable_columns
                },
                "stable_refit_nonzero": int(np.count_nonzero(np.abs(stable_coef) > 1e-10)),
            }
        )

    methods = [
        _metric_row("confidence", labels, confidence),
        _metric_row("l1_route_logistic", labels, l1_scores),
        _metric_row("stability_l1_route_logistic", labels, stable_scores),
    ]
    return {
        "num_samples": len(usable),
        "num_routes": len(route_names),
        "folds": int(folds),
        "seed": int(seed),
        "fold_key": fold_key,
        "label_budget": label_budget,
        "c_grid": [float(value) for value in c_grid],
        "betas": [float(value) for value in betas],
        "stability_repeats": int(stability_repeats),
        "stability_fraction": float(stability_fraction),
        "stability_threshold": float(stability_threshold),
        "stability_max_routes": int(stability_max_routes),
        "fold_details": fold_rows,
        "methods": methods,
    }


def sparse_route_transfer_analysis(
    source_groups: Sequence[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    *,
    seed: int = 0,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    betas: Sequence[float] = DEFAULT_BETAS,
    stability_repeats: int = 12,
    stability_fraction: float = 0.75,
    stability_threshold: float = 0.6,
    stability_max_routes: int = 36,
) -> dict[str, Any]:
    """Fit on source datasets and evaluate a target without target labels."""

    source_rows = [row for group in source_groups for row in group["rows"]]
    route_names = _route_names([*source_rows, *target_rows])
    train_x, train_y = _matrix(source_rows, route_names)
    test_x, test_y = _matrix(target_rows, route_names)
    selected_c, selected_beta, source_validation = _select_c_beta_leave_dataset_out(
        source_groups, route_names, c_grid=c_grid, betas=betas, seed=seed
    )
    transfer_rows = []
    for dataset_index, group in enumerate(source_groups):
        for row in group["rows"]:
            item = dict(row)
            item["transfer_group"] = (
                f"{dataset_index}:{row.get('image_group', row.get('sample_id', ''))}"
            )
            transfer_rows.append(item)
    l1_evidence, l1_coef, train_l1_evidence = _fit_logistic(
        train_x[:, 1:], train_y, test_x[:, 1:], c=selected_c, penalty="l1", seed=seed
    )
    l1_scores = _combine_standardized(
        train_x[:, 0].tolist(),
        train_l1_evidence.tolist(),
        test_x[:, 0].tolist(),
        l1_evidence.tolist(),
        selected_beta,
    )
    if selected_beta <= 0.0:
        stable_scores = test_x[:, 0]
        stable_coef = np.zeros(0, dtype=np.float64)
        stable_columns, frequencies = [], {}
    else:
        stable_columns, frequencies = _stability_select(
            train_x[:, 1:],
            train_y,
            transfer_rows,
            list(range(len(transfer_rows))),
            c=selected_c,
            repeats=stability_repeats,
            fraction=stability_fraction,
            threshold=stability_threshold,
            max_routes=stability_max_routes,
            seed=seed + 7919,
            fold_key="transfer_group",
        )
        refit_columns = np.asarray(stable_columns, dtype=np.int64)
        stable_evidence, stable_coef, train_stable_evidence = _fit_logistic(
            train_x[:, 1:][:, refit_columns],
            train_y,
            test_x[:, 1:][:, refit_columns],
            c=1.0,
            penalty="l2",
            seed=seed + 1543,
        )
        stable_scores = _combine_standardized(
            train_x[:, 0].tolist(),
            train_stable_evidence.tolist(),
            test_x[:, 0].tolist(),
            stable_evidence.tolist(),
            selected_beta,
        )
    return {
        "num_train": len(source_rows),
        "num_test": len(target_rows),
        "num_routes": len(route_names),
        "selected_c": selected_c,
        "selected_beta": selected_beta,
        "source_validation": source_validation,
        "l1_nonzero_total": int(np.count_nonzero(np.abs(l1_coef) > 1e-10)),
        "l1_nonzero_routes": int(np.count_nonzero(np.abs(l1_coef) > 1e-10)),
        "stable_route_count": len(stable_columns),
        "stable_routes": [route_names[column] for column in stable_columns],
        "stable_route_frequencies": {
            route_names[column]: frequencies[column] for column in stable_columns
        },
        "stable_refit_nonzero": int(np.count_nonzero(np.abs(stable_coef) > 1e-10)),
        "methods": [
            _metric_row("confidence", test_y, test_x[:, 0]),
            _metric_row("l1_route_logistic", test_y, l1_scores),
            _metric_row("stability_l1_route_logistic", test_y, stable_scores),
        ],
    }


def _route_names(rows: Sequence[dict[str, Any]]) -> list[str]:
    return sorted({str(name) for row in rows for name in row.get("layer_risks", {})})


def _matrix(rows: Sequence[dict[str, Any]], route_names: Sequence[str]):
    x = np.asarray(
        [
            [float(row.get("confidence_risk", 0.0))]
            + [float(row.get("layer_risks", {}).get(name, 0.0)) for name in route_names]
            for row in rows
        ],
        dtype=np.float64,
    )
    y = np.asarray([int(float(row.get("error", 0.0)) > 0.5) for row in rows], dtype=np.int64)
    return x, y


def _fit_logistic(train_x, train_y, test_x, *, c: float, penalty: str, seed: int):
    if not len(train_y) or len(np.unique(train_y)) < 2:
        test_fallback = np.zeros(len(test_x), dtype=np.float64)
        train_fallback = np.zeros(len(train_x), dtype=np.float64)
        return test_fallback, np.zeros(train_x.shape[1], dtype=np.float64), train_fallback
    avg = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    train_z = (train_x - avg) / std
    test_z = (test_x - avg) / std
    model = LogisticRegression(
        C=float(c),
        penalty=penalty,
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        tol=1e-3,
        random_state=int(seed),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(train_z, train_y)
    return (
        model.decision_function(test_z),
        model.coef_[0].copy(),
        model.decision_function(train_z),
    )


def _select_c_beta(x, y, rows, indices, *, c_grid, betas, seed: int, fold_key: str):
    scores = {(float(c), float(beta)): [] for c in c_grid for beta in betas}
    subset = [rows[index] for index in indices]
    for inner_fold in range(3):
        train_local, valid_local = _split_fold(
            subset, fold=inner_fold, seed=seed, folds=3, key_field=fold_key
        )
        train = [indices[index] for index in train_local]
        valid = [indices[index] for index in valid_local]
        if not train or not valid or len(np.unique(y[train])) < 2:
            continue
        for c in c_grid:
            evidence, _, train_evidence = _fit_logistic(
                x[train, 1:],
                y[train],
                x[valid, 1:],
                c=float(c),
                penalty="l1",
                seed=seed + inner_fold,
            )
            for beta in betas:
                fused = _combine_standardized(
                    x[train, 0].tolist(),
                    train_evidence.tolist(),
                    x[valid, 0].tolist(),
                    evidence.tolist(),
                    float(beta),
                )
                scores[(float(c), float(beta))].append(
                    average_precision(y[valid].tolist(), fused)
                )
    means = {
        key: (sum(values) / len(values) if values else -1.0)
        for key, values in scores.items()
    }
    selected_c, selected_beta = max(
        sorted(means), key=lambda key: (means[key], -key[1], -key[0])
    )
    details = {
        f"c={c:g},beta={beta:g}": float(means[(c, beta)])
        for c, beta in sorted(means)
    }
    return float(selected_c), float(selected_beta), details


def _select_c_beta_leave_dataset_out(source_groups, route_names, *, c_grid, betas, seed: int):
    scores = {(float(c), float(beta)): [] for c in c_grid for beta in betas}
    for target_index, target in enumerate(source_groups):
        train_rows = [
            row for index, group in enumerate(source_groups) if index != target_index for row in group["rows"]
        ]
        train_x, train_y = _matrix(train_rows, route_names)
        valid_x, valid_y = _matrix(target["rows"], route_names)
        for c in c_grid:
            evidence, _, train_evidence = _fit_logistic(
                train_x[:, 1:],
                train_y,
                valid_x[:, 1:],
                c=float(c),
                penalty="l1",
                seed=seed + target_index,
            )
            for beta in betas:
                fused = _combine_standardized(
                    train_x[:, 0].tolist(),
                    train_evidence.tolist(),
                    valid_x[:, 0].tolist(),
                    evidence.tolist(),
                    float(beta),
                )
                scores[(float(c), float(beta))].append(
                    average_precision(valid_y.tolist(), fused)
                )
    means = {
        key: (sum(values) / len(values) if values else -1.0)
        for key, values in scores.items()
    }
    selected_c, selected_beta = max(
        sorted(means), key=lambda key: (means[key], -key[1], -key[0])
    )
    details = {
        f"c={c:g},beta={beta:g}": float(means[(c, beta)])
        for c, beta in sorted(means)
    }
    return float(selected_c), float(selected_beta), details


def _stability_select(
    x,
    y,
    rows,
    indices,
    *,
    c: float,
    repeats: int,
    fraction: float,
    threshold: float,
    max_routes: int,
    seed: int,
    fold_key: str,
):
    groups: dict[str, list[int]] = {}
    for index in indices:
        key = str(rows[index].get(fold_key, ""))
        if not key:
            raise ValueError(f"Missing stability-selection key {fold_key!r}")
        groups.setdefault(key, []).append(index)
    group_names = sorted(groups)
    counts: Counter[int] = Counter()
    sample_size = max(2, min(len(group_names), int(round(len(group_names) * float(fraction)))))
    for repeat in range(int(repeats)):
        ranked = sorted(
            group_names,
            key=lambda key: _stable_hash(f"{seed + repeat}:{key}"),
        )[:sample_size]
        sample = [index for key in ranked for index in groups[key]]
        if len(np.unique(y[sample])) < 2:
            continue
        _, coef, _ = _fit_logistic(
            x[sample], y[sample], x[sample[:1]], c=c, penalty="l1", seed=seed + repeat
        )
        for column in np.flatnonzero(np.abs(coef) > 1e-10):
            counts[int(column)] += 1
    denominator = max(1, int(repeats))
    frequencies = {column: count / denominator for column, count in counts.items()}
    selected = [column for column, freq in frequencies.items() if freq >= float(threshold)]
    if not selected and frequencies:
        selected = [max(frequencies, key=lambda column: (frequencies[column], -column))]
    selected.sort(key=lambda column: (-frequencies.get(column, 0.0), column))
    return selected[: max(1, int(max_routes))], frequencies


def _budgeted_indices(indices, rows, labels, *, budget, seed: int, fold: int):
    if budget is None or int(budget) <= 0 or len(indices) <= int(budget):
        return list(indices)
    positives = [index for index in indices if labels[index] == 1]
    negatives = [index for index in indices if labels[index] == 0]
    positive_count = max(1, min(len(positives), int(round(int(budget) * len(positives) / len(indices)))))
    negative_count = min(len(negatives), int(budget) - positive_count)
    if positive_count + negative_count < int(budget):
        positive_count = min(len(positives), int(budget) - negative_count)
    rank = lambda index: _stable_hash(
        f"{seed + 104729 * (fold + 1)}:{rows[index].get('sample_id', index)}"
    )
    return sorted(positives, key=rank)[:positive_count] + sorted(negatives, key=rank)[:negative_count]


def _metric_row(name: str, labels, scores):
    y = [float(value) for value in labels]
    s = [float(value) for value in scores]
    return {
        "name": name,
        "error_average_precision": average_precision(y, s),
        "error_auroc": roc_auc(y, s),
        "aurc": aurc(y, s),
    }


def _sigmoid(values):
    values = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def _stable_hash(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


__all__ = [
    "DEFAULT_C_GRID",
    "sparse_route_baseline_analysis",
    "sparse_route_transfer_analysis",
]
