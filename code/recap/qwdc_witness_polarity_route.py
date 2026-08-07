"""Held-out route analysis with polarity-bucket normalization for PB-QWDC."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import mean
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import (
    _apply_selection,
    _by_group_reports,
    _config_sort_key,
    _fold_bucket,
    _heldout_route,
    _high_confidence_reports,
    _route_report,
    _select_config_and_beta,
    read_feature_rows,
    write_report,
)


def polarity_route_analysis(
    rows: list[dict[str, Any]],
    *,
    normalization: str = "pred_confidence_bin",
    bins: int = 10,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.3, 0.5),
) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "folds": [], "global": {}, "group_aware": {}}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    if normalization == "none":
        global_eval = _heldout_route(
            usable,
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            group_aware=False,
        )
        group_eval = _heldout_route(
            usable,
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            group_aware=True,
        )
    else:
        global_eval = _heldout_normalized_route(
            usable,
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            normalization=normalization,
            bins=bins,
            group_aware=False,
        )
        group_eval = _heldout_normalized_route(
            usable,
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            normalization=normalization,
            bins=bins,
            group_aware=True,
        )
    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "normalization": normalization,
        "normalization_bins": int(bins),
        "num_configs": len(config_names),
        "configs": config_names,
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "group_aware": _route_report(group_eval, review_budgets=review_budgets),
        "high_confidence": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        "by_group": _by_group_reports(group_eval, review_budgets=review_budgets),
    }


def read_polarity_feature_rows(path: str | Path) -> list[dict[str, Any]]:
    return read_feature_rows(path)


def write_polarity_report(path: str | Path, report: dict[str, Any]) -> None:
    write_report(path, report)


def _heldout_normalized_route(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    normalization: str,
    bins: int,
    group_aware: bool,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []

    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test_indices if bucket == fold else train_indices).append(index)
        if not train_indices or not test_indices:
            continue
        if group_aware:
            groups = sorted({str(rows[index].get("group", "")) for index in train_indices + test_indices})
            fold_groups = []
            for group in groups:
                train_group = [index for index in train_indices if str(rows[index].get("group", "")) == group]
                test_group = [index for index in test_indices if str(rows[index].get("group", "")) == group]
                if not test_group:
                    continue
                selector_train = train_group or train_indices
                norm_rows = _normalized_row_view(rows, selector_train, test_group, config_names=config_names, normalization=normalization, bins=bins)
                selected = _select_config_and_beta(norm_rows, selector_train, config_names=config_names, betas=betas, selection_metric=selection_metric)
                _apply_selection(norm_rows, selector_train, test_group, selected, qwdc, fused, selected_config, selected_beta)
                fold_groups.append({"group": group, "num_train": len(selector_train), "num_test": len(test_group), **selected})
            folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "groups": fold_groups})
        else:
            norm_rows = _normalized_row_view(rows, train_indices, test_indices, config_names=config_names, normalization=normalization, bins=bins)
            selected = _select_config_and_beta(norm_rows, train_indices, config_names=config_names, betas=betas, selection_metric=selection_metric)
            _apply_selection(norm_rows, train_indices, test_indices, selected, qwdc, fused, selected_config, selected_beta)
            folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})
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


def _normalized_row_view(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    test_indices: list[int],
    *,
    config_names: list[str],
    normalization: str,
    bins: int,
) -> list[dict[str, Any]]:
    edges = _confidence_edges([float(rows[index].get("confidence_margin", 0.0)) for index in train_indices], bins=bins)
    train_set = set(train_indices)
    test_set = set(test_indices)
    all_indices = train_indices + test_indices
    stats: dict[tuple[str, str], tuple[float, float]] = {}
    global_stats: dict[str, tuple[float, float]] = {}
    for config in config_names:
        train_values = [_risk(rows[index], config) for index in train_indices]
        global_stats[config] = _mean_std(train_values)
        by_bucket: dict[str, list[float]] = {}
        for index, value in zip(train_indices, train_values):
            by_bucket.setdefault(_bucket_key(rows[index], normalization=normalization, edges=edges), []).append(value)
        for bucket, values in by_bucket.items():
            stats[(config, bucket)] = _mean_std(values) if len(values) >= 2 else global_stats[config]

    out = list(rows)
    for index in all_indices:
        source = rows[index]
        bucket = _bucket_key(source, normalization=normalization, edges=edges)
        layer_risks = {}
        for config in config_names:
            center, scale = stats.get((config, bucket), global_stats[config])
            layer_risks[config] = (_risk(source, config) - center) / scale
        cloned = dict(source)
        cloned["layer_risks"] = layer_risks
        out[index] = cloned
    return out


def _bucket_key(row: dict[str, Any], *, normalization: str, edges: list[float]) -> str:
    pred = str(row.get("pred_answer", "")).lower()
    if normalization == "pred_answer":
        return pred
    if normalization == "pred_confidence_bin":
        margin = float(row.get("confidence_margin", 0.0))
        bin_index = 0
        while bin_index < len(edges) and margin > edges[bin_index]:
            bin_index += 1
        return f"{pred}:bin{bin_index}"
    raise ValueError(f"Unknown normalization: {normalization}")


def _confidence_edges(values: list[float], *, bins: int) -> list[float]:
    if not values or int(bins) <= 1:
        return []
    ordered = sorted(values)
    edges = []
    for part in range(1, int(bins)):
        pos = min(len(ordered) - 1, max(0, int(math.floor(len(ordered) * part / int(bins)))))
        edges.append(float(ordered[pos]))
    return edges


def _risk(row: dict[str, Any], config: str) -> float:
    risks = row.get("layer_risks", {})
    if config in risks:
        return float(risks[config])
    if "original" in risks:
        return float(risks["original"])
    return 0.0


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = mean(values)
    variance = mean([(value - center) ** 2 for value in values])
    scale = variance ** 0.5
    return center, scale if scale > 1e-8 else 1.0
