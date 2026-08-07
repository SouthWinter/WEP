"""Question-dependence diagnostics for frozen WEP portfolios."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

import numpy as np

from recap.metrics import average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import (
    _ensemble_scores,
    _standardize,
    evidence_ensemble_portfolio_analysis,
)
from recap.qwdc_global_fused_portfolio import _split_fold
from recap.qwdc_witness_route import _combine_standardized, _risk_for_config, read_feature_rows


MODELS = ("qwen", "llava", "internvl")
DATASETS = ("amber", "causal", "vsr", "hallusion")
MODEL_LABELS = {
    "qwen": "Qwen3-VL-8B",
    "llava": "LLaVA-1.5-7B",
    "internvl": "InternVL3.5-8B",
}
DATASET_LABELS = {
    "amber": "AMBER-D",
    "causal": "Causal-HalBench",
    "vsr": "VSR",
    "hallusion": "HallusionBench",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def read_metadata(path: str | Path) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("sample_id", ""))
            if not sample_id:
                continue
            metadata[sample_id] = {
                "image": str(record.get("image_id") or record.get("image") or ""),
                "question": str(record.get("question") or ""),
                "relation": str(record.get("relation") or record.get("base_relation") or ""),
            }
    return metadata


def question_tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(str(text).lower()))


def token_jaccard(left: str, right: str) -> float:
    a = question_tokens(left)
    b = question_tokens(right)
    union = a | b
    return float(len(a & b) / len(union)) if union else 1.0


def nearest_same_image_similarity(
    rows: Sequence[dict[str, Any]],
    metadata: dict[str, dict[str, str]],
) -> list[float]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        meta = metadata[str(row.get("sample_id", index))]
        groups[meta["image"]].append(index)
    output = [0.0] * len(rows)
    for indices in groups.values():
        token_sets = {
            index: question_tokens(metadata[str(rows[index].get("sample_id", index))]["question"])
            for index in indices
        }
        for index in indices:
            current = token_sets[index]
            best = 0.0
            for other in indices:
                if other == index:
                    continue
                union = current | token_sets[other]
                similarity = float(len(current & token_sets[other]) / len(union)) if union else 1.0
                best = max(best, similarity)
            output[index] = best
    return output


def eligible_question_swap_choices(
    rows: Sequence[dict[str, Any]],
    metadata: dict[str, dict[str, str]],
    *,
    match_correctness: bool = False,
) -> dict[int, tuple[int, ...]]:
    """Return same-image, same-prediction donors with a different question.

    ``match_correctness`` is an analysis-only control. It prevents a swap from
    importing the generic risk profile of an example with the opposite error
    label, isolating question mismatch within the same correctness stratum.
    """

    groups: dict[tuple[str, str, int | None], list[int]] = defaultdict(list)
    questions: list[str] = []
    for index, row in enumerate(rows):
        meta = metadata[str(row.get("sample_id", index))]
        question = " ".join(str(meta["question"]).lower().split())
        questions.append(question)
        correctness = int(float(row.get("error", 0.0)) <= 0.5) if match_correctness else None
        groups[(meta["image"], str(row.get("pred_answer", "")), correctness)].append(index)
    choices: dict[int, tuple[int, ...]] = {}
    for indices in groups.values():
        for index in indices:
            donors = tuple(other for other in indices if questions[other] != questions[index])
            if donors:
                choices[index] = donors
    return choices


def sample_question_swap(
    choices: dict[int, tuple[int, ...]],
    *,
    seed: int,
    rows: Sequence[dict[str, Any]] | None = None,
    strategy: str = "random",
) -> dict[int, int]:
    rng = random.Random(int(seed))
    if strategy == "random":
        return {index: donors[rng.randrange(len(donors))] for index, donors in choices.items()}
    if strategy != "nearest_confidence":
        raise ValueError(f"Unknown question-swap donor strategy: {strategy}")
    if rows is None:
        raise ValueError("nearest_confidence donor selection requires rows")
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    output: dict[int, int] = {}
    for index, donors in choices.items():
        distances = [abs(confidence[donor] - confidence[index]) for donor in donors]
        minimum = min(distances)
        nearest = [donor for donor, distance in zip(donors, distances) if abs(distance - minimum) <= 1e-12]
        output[index] = nearest[rng.randrange(len(nearest))]
    return output


def filter_routes(rows: Sequence[dict[str, Any]], prefixes: Sequence[str]) -> list[dict[str, Any]]:
    prefix_tuple = tuple(str(value) for value in prefixes)
    output = []
    for row in rows:
        item = dict(row)
        item["layer_risks"] = {
            str(name): float(value)
            for name, value in row.get("layer_risks", {}).items()
            if str(name).startswith(prefix_tuple)
        }
        output.append(item)
    return output


def aligned_report_scores(rows: Sequence[dict[str, Any]], report: dict[str, Any]) -> list[float]:
    by_id = {str(row["sample_id"]): float(row["ensemble_fused"]) for row in report.get("score_rows", [])}
    sample_ids = [str(row.get("sample_id", index)) for index, row in enumerate(rows)]
    missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
    if missing:
        raise ValueError(f"Report is missing {len(missing)} sample ids; examples: {missing[:3]}")
    return [by_id[sample_id] for sample_id in sample_ids]


def frozen_route_replay(
    rows: Sequence[dict[str, Any]],
    report: dict[str, Any],
    *,
    donor_by_index: dict[int, int] | None = None,
    swap_prefixes: Sequence[str] = (),
    seed: int = 0,
) -> list[float]:
    """Replay frozen fold fits while swapping only test-route values.

    Route normalization and evidence-fusion normalization are fitted on the
    original training rows. Donor values are used only for selected test routes.
    """

    donor_by_index = donor_by_index or {}
    swap_prefixes = tuple(str(value) for value in swap_prefixes)
    folds = int(report.get("fold_count", len(report.get("folds", [])) or 5))
    fits = {int(item["fold"]): item for item in report.get("folds", [])}
    if set(fits) != set(range(folds)):
        raise ValueError(f"Frozen report must contain exactly folds 0..{folds - 1}")
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    scores = [0.0] * len(rows)

    for fold in range(folds):
        train, test = _split_fold(
            list(rows),
            fold=fold,
            seed=seed,
            folds=folds,
            key_field=str(report.get("fold_key", "sample_id")),
        )
        fit = fits[fold]
        configs = [str(value) for value in fit.get("selected_configs", [])]
        beta = float(fit.get("selected_beta", 0.0))
        train_evidence = _ensemble_scores(list(rows), train, train, configs)
        per_config: list[list[float]] = []
        for config in configs:
            train_values = [_risk_for_config(rows[index], config) for index in train]
            eval_values = []
            for index in test:
                source = index
                if swap_prefixes and config.startswith(swap_prefixes):
                    source = donor_by_index.get(index, index)
                eval_values.append(_risk_for_config(rows[source], config))
            per_config.append(_standardize(train_values, eval_values))
        if per_config:
            test_evidence = [
                sum(values[position] for values in per_config) / len(per_config)
                for position in range(len(test))
            ]
        else:
            test_evidence = [0.0] * len(test)
        test_fused = _combine_standardized(
            [confidence[index] for index in train],
            train_evidence,
            [confidence[index] for index in test],
            test_evidence,
            beta,
        )
        for index, score in zip(test, test_fused):
            scores[index] = float(score)
    return scores


def build_frozen_replay_plan(
    rows: Sequence[dict[str, Any]],
    report: dict[str, Any],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Precompute all training-fold statistics needed for frozen replay."""

    folds = int(report.get("fold_count", len(report.get("folds", [])) or 5))
    fits = {int(item["fold"]): item for item in report.get("folds", [])}
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    plans = []
    for fold in range(folds):
        train, test = _split_fold(
            list(rows),
            fold=fold,
            seed=seed,
            folds=folds,
            key_field=str(report.get("fold_key", "sample_id")),
        )
        fit = fits[fold]
        configs = [str(value) for value in fit.get("selected_configs", [])]
        config_stats = []
        standardized_train: list[list[float]] = []
        for config in configs:
            all_values = np.asarray([_risk_for_config(row, config) for row in rows], dtype=np.float64)
            values = all_values[np.asarray(train, dtype=np.int64)]
            center = float(values.mean()) if values.size else 0.0
            variance = float(((values - center) ** 2).mean()) if values.size else 0.0
            scale = math.sqrt(variance) if variance > 1e-16 else 1.0
            standardized = (all_values - center) / scale
            config_stats.append(
                {"name": config, "mean": center, "std": scale, "standardized_values": standardized}
            )
            standardized_train.append(standardized[np.asarray(train, dtype=np.int64)])
        if standardized_train:
            train_evidence = np.vstack(standardized_train).mean(axis=0)
        else:
            train_evidence = np.zeros(len(train), dtype=np.float64)

        def mean_std(values: Sequence[float]) -> tuple[float, float]:
            center = float(mean(values)) if values else 0.0
            variance = float(mean((value - center) ** 2 for value in values)) if values else 0.0
            return center, math.sqrt(variance) if variance > 1e-16 else 1.0

        conf_mean, conf_std = mean_std([confidence[index] for index in train])
        evidence_mean, evidence_std = mean_std(train_evidence.tolist())
        plans.append(
            {
                "fold": fold,
                "test": test,
                "configs": config_stats,
                "beta": float(fit.get("selected_beta", 0.0)),
                "confidence_mean": conf_mean,
                "confidence_std": conf_std,
                "evidence_mean": evidence_mean,
                "evidence_std": evidence_std,
            }
        )
    return plans


def replay_from_frozen_plan(
    rows: Sequence[dict[str, Any]],
    plans: Sequence[dict[str, Any]],
    *,
    donor_by_index: dict[int, int] | None = None,
    swap_prefixes: Sequence[str] = (),
) -> list[float]:
    donor_by_index = donor_by_index or {}
    swap_prefixes = tuple(str(value) for value in swap_prefixes)
    confidence = np.asarray([float(row.get("confidence_risk", 0.0)) for row in rows], dtype=np.float64)
    donor_indices = np.arange(len(rows), dtype=np.int64)
    if donor_by_index:
        targets = np.fromiter(donor_by_index.keys(), dtype=np.int64)
        sources = np.fromiter(donor_by_index.values(), dtype=np.int64)
        donor_indices[targets] = sources
    scores = np.zeros(len(rows), dtype=np.float64)
    for plan in plans:
        configs = plan["configs"]
        test = np.asarray(plan["test"], dtype=np.int64)
        evidence_values = []
        for config in configs:
            name = str(config["name"])
            source = donor_indices[test] if swap_prefixes and name.startswith(swap_prefixes) else test
            evidence_values.append(config["standardized_values"][source])
        evidence = (
            np.vstack(evidence_values).mean(axis=0)
            if evidence_values
            else np.zeros(test.size, dtype=np.float64)
        )
        conf_z = (confidence[test] - float(plan["confidence_mean"])) / float(plan["confidence_std"])
        evidence_z = (evidence - float(plan["evidence_mean"])) / float(plan["evidence_std"])
        scores[test] = conf_z + float(plan["beta"]) * evidence_z
    return scores.tolist()


def _valid_indices(labels: Sequence[float], indices: Iterable[int], *, minimum: int = 20) -> list[int]:
    values = list(indices)
    positives = sum(float(labels[index]) > 0.5 for index in values)
    if len(values) < minimum or positives == 0 or positives == len(values):
        return []
    return values


def _metric_bundle(labels: Sequence[float], scores: Sequence[float], indices: Sequence[int]) -> dict[str, float | int]:
    y = [float(labels[index]) for index in indices]
    s = [float(scores[index]) for index in indices]
    return {
        "num_samples": len(indices),
        "num_errors": int(sum(value > 0.5 for value in y)),
        "error_rate": float(mean(y)),
        "ap": float(average_precision(y, s)),
        "auroc": float(roc_auc(y, s)),
    }


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * float(q)
    lower = int(math.floor(position))
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution_summary(values: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in values]
    return {
        "mean": float(mean(values)) if values else 0.0,
        "interval95": [_percentile(values, 0.025), _percentile(values, 0.975)],
        "positive_fraction": float(sum(value > 0 for value in values) / len(values)) if values else 0.0,
        "num_trials": len(values),
        "values": values,
    }


def _paired_bootstrap_delta(
    labels: Sequence[float],
    left: Sequence[float],
    right: Sequence[float],
    indices: Sequence[int],
    *,
    num_bootstrap: int,
    seed: int,
    cluster_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    y = [float(labels[index]) for index in indices]
    a = [float(left[index]) for index in indices]
    b = [float(right[index]) for index in indices]
    point = float(average_precision(y, a) - average_precision(y, b))
    rng = random.Random(int(seed))
    distribution = []
    groups: dict[str, list[int]] = defaultdict(list)
    if cluster_keys is not None:
        for position, original_index in enumerate(indices):
            key = str(cluster_keys[original_index])
            if not key:
                raise ValueError(f"Missing cluster key for row {original_index}")
            groups[key].append(position)
    group_names = sorted(groups)
    for _ in range(int(num_bootstrap)):
        if group_names:
            sampled_groups = [group_names[rng.randrange(len(group_names))] for _ in group_names]
            sample = [position for key in sampled_groups for position in groups[key]]
        else:
            sample = [rng.randrange(len(indices)) for _ in indices]
        sample_y = [y[index] for index in sample]
        distribution.append(
            float(
                average_precision(sample_y, [a[index] for index in sample])
                - average_precision(sample_y, [b[index] for index in sample])
            )
        )
    return {
        "delta_ap": point,
        "delta_ap_ci95": [_percentile(distribution, 0.025), _percentile(distribution, 0.975)],
        "bootstrap_distribution": distribution,
        "bootstrap_key": "image_group" if cluster_keys is not None else "example",
    }


def _residual_only_report(
    rows: Sequence[dict[str, Any]], *, fold_key: str = "sample_id"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    residual_rows = filter_routes(rows, ("contrast_", "residual_"))
    report = evidence_ensemble_portfolio_analysis(
        residual_rows,
        top_k_rule="select",
        top_k_candidates=(1, 2, 3, 5, 8, 13, 21, 36),
        folds=5,
        seed=0,
        selection_metric="error_average_precision",
        include_scores=True,
        fold_key=fold_key,
    )
    return residual_rows, report


def _unwrap_report(payload: dict[str, Any], variant: str) -> dict[str, Any]:
    """Accept either a direct portfolio report or an image-grouped cell wrapper."""

    variants = payload.get("variants")
    if isinstance(variants, dict):
        report = variants.get(variant)
        if not isinstance(report, dict):
            raise ValueError(f"Grouped cell report has no {variant!r} variant")
        return report
    return payload


def analyze_question_dependence_cell(
    *,
    model: str,
    dataset: str,
    feature_path: str | Path,
    full_report_path: str | Path,
    global_report_path: str | Path,
    metadata: dict[str, dict[str, str]],
    similarity_threshold: float = 0.8,
    swap_trials: int = 100,
    num_bootstrap: int = 1000,
    seed: int = 2027,
    match_correctness: bool = False,
    donor_strategy: str = "random",
) -> dict[str, Any]:
    rows = read_feature_rows(feature_path)
    missing_meta = [str(row.get("sample_id")) for row in rows if str(row.get("sample_id")) not in metadata]
    if missing_meta:
        raise ValueError(f"Missing metadata for {len(missing_meta)} rows; examples: {missing_meta[:3]}")
    rows = [
        {**row, "image_group": metadata[str(row.get("sample_id"))]["image"]}
        for row in rows
    ]
    full_report = _unwrap_report(json.loads(Path(full_report_path).read_text(encoding="utf-8")), "full")
    global_report = _unwrap_report(json.loads(Path(global_report_path).read_text(encoding="utf-8")), "global")
    fold_key = str(full_report.get("fold_key", "sample_id"))
    if str(global_report.get("fold_key", fold_key)) != fold_key:
        raise ValueError("Full and global reports use different fold keys")
    labels = [float(row.get("error", 0.0)) for row in rows]
    full_scores = frozen_route_replay(rows, full_report)
    global_rows = filter_routes(rows, ("global_",))
    global_scores = frozen_route_replay(global_rows, global_report)
    if full_report.get("score_rows"):
        stored_scores = aligned_report_scores(rows, full_report)
        max_replay_error = max(abs(left - right) for left, right in zip(stored_scores, full_scores))
        if max_replay_error > 1e-8:
            raise ValueError(f"Frozen full replay mismatch: {max_replay_error:.3g}")
    else:
        max_replay_error = 0.0

    residual_rows, residual_report = _residual_only_report(rows, fold_key=fold_key)
    residual_scores = aligned_report_scores(residual_rows, residual_report)
    full_plan = build_frozen_replay_plan(rows, full_report)
    residual_plan = build_frozen_replay_plan(residual_rows, residual_report)
    global_plan = build_frozen_replay_plan(global_rows, global_report)
    choices = eligible_question_swap_choices(
        rows,
        metadata,
        match_correctness=match_correctness,
    )
    eligible = _valid_indices(labels, sorted(choices))
    if not eligible:
        raise ValueError(f"No valid same-image question-swap slice for {model}/{dataset}")
    cluster_keys = [str(row["image_group"]) for row in rows]

    full_drops: list[float] = []
    residual_drops: list[float] = []
    global_drops: list[float] = []
    full_swapped_sum = np.zeros(len(rows), dtype=np.float64)
    residual_swapped_sum = np.zeros(len(rows), dtype=np.float64)
    global_swapped_sum = np.zeros(len(rows), dtype=np.float64)
    full_matched_ap = float(_metric_bundle(labels, full_scores, eligible)["ap"])
    residual_matched_ap = float(_metric_bundle(labels, residual_scores, eligible)["ap"])
    global_matched_ap = float(_metric_bundle(labels, global_scores, eligible)["ap"])
    for trial in range(int(swap_trials)):
        donors = sample_question_swap(
            choices,
            seed=seed + trial * 1009,
            rows=rows,
            strategy=donor_strategy,
        )
        swapped_full = replay_from_frozen_plan(
            rows,
            full_plan,
            donor_by_index=donors,
            swap_prefixes=("contrast_", "residual_"),
        )
        swapped_residual = replay_from_frozen_plan(
            residual_rows,
            residual_plan,
            donor_by_index=donors,
            swap_prefixes=("contrast_", "residual_"),
        )
        swapped_global = replay_from_frozen_plan(
            global_rows,
            global_plan,
            donor_by_index=donors,
            swap_prefixes=("global_",),
        )
        full_swapped_sum += np.asarray(swapped_full, dtype=np.float64)
        residual_swapped_sum += np.asarray(swapped_residual, dtype=np.float64)
        global_swapped_sum += np.asarray(swapped_global, dtype=np.float64)
        full_drops.append(full_matched_ap - float(_metric_bundle(labels, swapped_full, eligible)["ap"]))
        residual_drops.append(
            residual_matched_ap - float(_metric_bundle(labels, swapped_residual, eligible)["ap"])
        )
        global_drops.append(global_matched_ap - float(_metric_bundle(labels, swapped_global, eligible)["ap"]))

    denominator = max(1, int(swap_trials))
    full_expected_swap = (full_swapped_sum / denominator).tolist()
    residual_expected_swap = (residual_swapped_sum / denominator).tolist()
    global_expected_swap = (global_swapped_sum / denominator).tolist()
    swap_bootstrap = {
        "full_residual_swap": _paired_bootstrap_delta(
            labels,
            full_scores,
            full_expected_swap,
            eligible,
            num_bootstrap=num_bootstrap,
            seed=seed + 201_101,
            cluster_keys=cluster_keys,
        ),
        "residual_only_swap": _paired_bootstrap_delta(
            labels,
            residual_scores,
            residual_expected_swap,
            eligible,
            num_bootstrap=num_bootstrap,
            seed=seed + 201_211,
            cluster_keys=cluster_keys,
        ),
        "global_only_swap": _paired_bootstrap_delta(
            labels,
            global_scores,
            global_expected_swap,
            eligible,
            num_bootstrap=num_bootstrap,
            seed=seed + 201_307,
            cluster_keys=cluster_keys,
        ),
    }

    similarities = nearest_same_image_similarity(rows, metadata)
    high = _valid_indices(labels, [index for index, value in enumerate(similarities) if value >= similarity_threshold])
    low = _valid_indices(labels, [index for index, value in enumerate(similarities) if value < similarity_threshold])
    slices: dict[str, Any] = {}
    for offset, (name, indices) in enumerate((("minimal_pair", high), ("non_minimal", low))):
        if not indices:
            slices[name] = {"status": "insufficient", "num_samples": 0}
            continue
        comparison = _paired_bootstrap_delta(
            labels,
            full_scores,
            global_scores,
            indices,
            num_bootstrap=num_bootstrap,
            seed=seed + 100_003 + offset * 10_007,
            cluster_keys=cluster_keys,
        )
        slices[name] = {
            "status": "ok",
            "similarity_rule": (
                f"nearest_same_image_token_jaccard>={similarity_threshold}"
                if name == "minimal_pair"
                else f"nearest_same_image_token_jaccard<{similarity_threshold}"
            ),
            "full": _metric_bundle(labels, full_scores, indices),
            "global_only": _metric_bundle(labels, global_scores, indices),
            **comparison,
        }

    slice_contrast: dict[str, Any] = {"status": "insufficient"}
    if slices.get("minimal_pair", {}).get("status") == "ok" and slices.get("non_minimal", {}).get("status") == "ok":
        high_dist = slices["minimal_pair"]["bootstrap_distribution"]
        low_dist = slices["non_minimal"]["bootstrap_distribution"]
        distribution = [left - right for left, right in zip(high_dist, low_dist)]
        slice_contrast = {
            "status": "ok",
            "delta_ap_difference": float(slices["minimal_pair"]["delta_ap"] - slices["non_minimal"]["delta_ap"]),
            "delta_ap_difference_ci95": [_percentile(distribution, 0.025), _percentile(distribution, 0.975)],
            "bootstrap_distribution": distribution,
        }

    return {
        "model": model,
        "model_label": MODEL_LABELS[model],
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "num_samples": len(rows),
        "fold_key": fold_key,
        "bootstrap_key": "image_group",
        "max_frozen_replay_error": max_replay_error,
        "question_swap": {
            "matching_rule": (
                "same image, same predicted candidate, same correctness, different question"
                if match_correctness
                else "same image, same predicted candidate, different question"
            ),
            "match_correctness": bool(match_correctness),
            "donor_strategy": donor_strategy,
            "num_eligible": len(eligible),
            "num_errors": int(sum(labels[index] > 0.5 for index in eligible)),
            "full_matched_ap": full_matched_ap,
            "residual_only_matched_ap": residual_matched_ap,
            "global_only_matched_ap": global_matched_ap,
            "full_residual_swap_drop": _distribution_summary(full_drops),
            "residual_only_swap_drop": _distribution_summary(residual_drops),
            "global_only_swap_drop": _distribution_summary(global_drops),
            "expected_swap_bootstrap": swap_bootstrap,
        },
        "predefined_slices": slices,
        "minimal_pair_minus_non_minimal": slice_contrast,
        "residual_report": residual_report,
    }


def _macro_from_cell_distributions(cells: Sequence[dict[str, Any]], path: Sequence[str]) -> dict[str, Any]:
    distributions = []
    points = []
    for cell in cells:
        value: Any = cell
        for key in path:
            value = value.get(key, {}) if isinstance(value, dict) else {}
        if not isinstance(value, dict) or not value.get("values"):
            continue
        distributions.append([float(item) for item in value["values"]])
        points.append(float(value["mean"]))
    if not distributions:
        return {"num_cells": 0}
    count = min(len(values) for values in distributions)
    macro_distribution = [mean(values[index] for values in distributions) for index in range(count)]
    return {
        "num_cells": len(distributions),
        "mean": float(mean(points)),
        "interval95": [_percentile(macro_distribution, 0.025), _percentile(macro_distribution, 0.975)],
        "positive_cells": int(sum(value > 0 for value in points)),
        "randomization_p_le_zero": float((1 + sum(value <= 0 for value in macro_distribution)) / (count + 1)),
    }


def _macro_slice(cells: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    items = [cell["predefined_slices"][name] for cell in cells if cell["predefined_slices"].get(name, {}).get("status") == "ok"]
    if not items:
        return {"num_cells": 0}
    count = min(len(item["bootstrap_distribution"]) for item in items)
    distribution = [mean(item["bootstrap_distribution"][index] for item in items) for index in range(count)]
    return {
        "num_cells": len(items),
        "num_samples": int(sum(item["full"]["num_samples"] for item in items)),
        "mean_full_minus_global_ap": float(mean(item["delta_ap"] for item in items)),
        "ci95": [_percentile(distribution, 0.025), _percentile(distribution, 0.975)],
        "positive_cells": int(sum(item["delta_ap"] > 0 for item in items)),
    }


def _macro_swap_bootstrap(cells: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    items = [cell["question_swap"]["expected_swap_bootstrap"][name] for cell in cells]
    if not items:
        return {"num_cells": 0}
    count = min(len(item["bootstrap_distribution"]) for item in items)
    distribution = [mean(item["bootstrap_distribution"][index] for item in items) for index in range(count)]
    points = [float(item["delta_ap"]) for item in items]
    return {
        "num_cells": len(items),
        "mean_delta_ap": float(mean(points)),
        "ci95": [_percentile(distribution, 0.025), _percentile(distribution, 0.975)],
        "positive_cells": int(sum(value > 0 for value in points)),
        "strict_positive_ci_cells": int(sum(float(item["delta_ap_ci95"][0]) > 0 for item in items)),
    }


def _macro_slice_contrast(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    items = [cell["minimal_pair_minus_non_minimal"] for cell in cells if cell["minimal_pair_minus_non_minimal"].get("status") == "ok"]
    if not items:
        return {"num_cells": 0}
    count = min(len(item["bootstrap_distribution"]) for item in items)
    distribution = [mean(item["bootstrap_distribution"][index] for item in items) for index in range(count)]
    points = [float(item["delta_ap_difference"]) for item in items]
    return {
        "num_cells": len(items),
        "mean_delta_ap_difference": float(mean(points)),
        "ci95": [_percentile(distribution, 0.025), _percentile(distribution, 0.975)],
        "positive_cells": int(sum(value > 0 for value in points)),
    }


def summarize_question_dependence(cells: Sequence[dict[str, Any]], *, similarity_threshold: float) -> dict[str, Any]:
    return {
        "num_cells": len(cells),
        "similarity_threshold": float(similarity_threshold),
        "question_swap": {
            "full_residual_swap_drop": _macro_from_cell_distributions(cells, ("question_swap", "full_residual_swap_drop")),
            "residual_only_swap_drop": _macro_from_cell_distributions(cells, ("question_swap", "residual_only_swap_drop")),
            "global_only_swap_drop": _macro_from_cell_distributions(cells, ("question_swap", "global_only_swap_drop")),
            "expected_swap_bootstrap": {
                "full_residual_swap": _macro_swap_bootstrap(cells, "full_residual_swap"),
                "residual_only_swap": _macro_swap_bootstrap(cells, "residual_only_swap"),
                "global_only_swap": _macro_swap_bootstrap(cells, "global_only_swap"),
            },
        },
        "predefined_slices": {
            "minimal_pair": _macro_slice(cells, "minimal_pair"),
            "non_minimal": _macro_slice(cells, "non_minimal"),
            "minimal_pair_minus_non_minimal": _macro_slice_contrast(cells),
        },
    }


def compact_question_dependence_report(report: dict[str, Any]) -> dict[str, Any]:
    """Drop stored randomization/bootstrap vectors after summary construction."""

    output = json.loads(json.dumps(report))
    for cell in output.get("cells", []):
        for item in cell.get("question_swap", {}).values():
            if isinstance(item, dict):
                item.pop("values", None)
        for item in cell.get("question_swap", {}).get("expected_swap_bootstrap", {}).values():
            if isinstance(item, dict):
                item.pop("bootstrap_distribution", None)
        for item in cell.get("predefined_slices", {}).values():
            if isinstance(item, dict):
                item.pop("bootstrap_distribution", None)
        cell.get("minimal_pair_minus_non_minimal", {}).pop("bootstrap_distribution", None)
        cell.pop("residual_report", None)
    return output


def question_dependence_markdown(report: dict[str, Any]) -> str:
    macro = report["macro"]
    protocol = report.get("protocol", {})
    donor_strategy = protocol.get("donor_strategy", "random")
    swap_trials = int(protocol.get("swap_trials", 100))
    donor_description = (
        "the different-question donor with nearest candidate-confidence risk"
        if donor_strategy == "nearest_confidence"
        else f"{swap_trials} randomly sampled different-question donors"
    )
    lines = [
        "# WEP Question-Dependence Diagnostics",
        "",
        f"Residual swaps use {donor_description}; donors share the image and predicted candidate. "
        "All route ids, fold fits, normalization statistics, and fusion weights remain frozen.",
        "",
        "## Image-Fixed Question Swap",
        "",
        "| Model | Dataset | Eligible | Full residual-swap drop | Residual-only swap drop | Global-only swap drop |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for cell in report["cells"]:
        swap = cell["question_swap"]
        lines.append(
            f"| {cell['model_label']} | {cell['dataset_label']} | {swap['num_eligible']} | "
            f"{swap['full_residual_swap_drop']['mean']:+.3f} | "
            f"{swap['residual_only_swap_drop']['mean']:+.3f} | "
            f"{swap['global_only_swap_drop']['mean']:+.3f} |"
        )
    lines.extend(["", "### Macro", ""])
    if donor_strategy == "random":
        for key, label in (
            ("full_residual_swap_drop", "Full WEP: matched residual minus swapped residual"),
            ("residual_only_swap_drop", "Residual-only: matched minus swapped"),
            ("global_only_swap_drop", "Global-only: matched minus swapped"),
        ):
            row = macro["question_swap"][key]
            lines.append(
                f"- **{label}:** {row.get('mean', 0.0):+.3f} "
                f"[{row.get('interval95', [0, 0])[0]:+.3f}, {row.get('interval95', [0, 0])[1]:+.3f}]; "
                f"positive cells {row.get('positive_cells', 0)}/{row.get('num_cells', 0)}."
            )
    bootstrap_unit = "image clusters" if protocol.get("bootstrap_key") == "image_group" else "examples"
    bootstrap_description = (
        f"Paired bootstrap over {bootstrap_unit} after nearest-confidence donor replacement:"
        if donor_strategy == "nearest_confidence"
        else f"Paired bootstrap over {bootstrap_unit} after averaging the {swap_trials} swapped-donor scores:"
    )
    lines.extend(["", bootstrap_description, ""])
    for key, label in (
        ("full_residual_swap", "Full WEP residual swap"),
        ("residual_only_swap", "Residual-only swap"),
        ("global_only_swap", "Global-only swap"),
    ):
        row = macro["question_swap"]["expected_swap_bootstrap"][key]
        lines.append(
            f"- **{label}:** {row.get('mean_delta_ap', 0.0):+.3f} "
            f"[{row.get('ci95', [0, 0])[0]:+.3f}, {row.get('ci95', [0, 0])[1]:+.3f}]; "
            f"strict positive cells {row.get('strict_positive_ci_cells', 0)}/{row.get('num_cells', 0)}."
        )
    lines.extend(
        [
            "",
            "## Predefined Minimal-Pair Slice",
            "",
            f"The slice is label-free: nearest same-image token-set Jaccard >= {report['similarity_threshold']:.2f}.",
            "",
            "| Model | Dataset | Minimal n | Full-global AP | Other n | Full-global AP | Difference |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cell in report["cells"]:
        high = cell["predefined_slices"]["minimal_pair"]
        low = cell["predefined_slices"]["non_minimal"]
        contrast = cell["minimal_pair_minus_non_minimal"]
        high_n = high.get("full", {}).get("num_samples", 0)
        low_n = low.get("full", {}).get("num_samples", 0)
        high_delta = high.get("delta_ap")
        low_delta = low.get("delta_ap")
        diff = contrast.get("delta_ap_difference")
        lines.append(
            f"| {cell['model_label']} | {cell['dataset_label']} | {high_n} | "
            f"{high_delta:+.3f} | {low_n} | {low_delta:+.3f} | {diff:+.3f} |"
            if high_delta is not None and low_delta is not None and diff is not None
            else f"| {cell['model_label']} | {cell['dataset_label']} | {high_n} | -- | {low_n} | -- | -- |"
        )
    slices = macro["predefined_slices"]
    lines.extend(
        [
            "",
            "### Macro",
            "",
            f"- **Minimal-pair full-global:** {slices['minimal_pair'].get('mean_full_minus_global_ap', 0.0):+.3f} "
            f"[{slices['minimal_pair'].get('ci95', [0, 0])[0]:+.3f}, {slices['minimal_pair'].get('ci95', [0, 0])[1]:+.3f}].",
            f"- **Non-minimal full-global:** {slices['non_minimal'].get('mean_full_minus_global_ap', 0.0):+.3f} "
            f"[{slices['non_minimal'].get('ci95', [0, 0])[0]:+.3f}, {slices['non_minimal'].get('ci95', [0, 0])[1]:+.3f}].",
            f"- **Difference:** {slices['minimal_pair_minus_non_minimal'].get('mean_delta_ap_difference', 0.0):+.3f} "
            f"[{slices['minimal_pair_minus_non_minimal'].get('ci95', [0, 0])[0]:+.3f}, "
            f"{slices['minimal_pair_minus_non_minimal'].get('ci95', [0, 0])[1]:+.3f}].",
            "",
        ]
    )
    return "\n".join(lines)


def question_dependence_tex(report: dict[str, Any]) -> str:
    macro = report["macro"]
    swap = macro["question_swap"]["expected_swap_bootstrap"]
    slices = macro["predefined_slices"]
    protocol = report.get("protocol", {})
    donor_strategy = protocol.get("donor_strategy", "random")
    swap_trials = int(protocol.get("swap_trials", 100))

    def interval(row: dict[str, Any], key: str = "mean", ci_key: str = "interval95") -> str:
        ci = row.get(ci_key, [0.0, 0.0])
        return f"{row.get(key, 0.0):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Diagnostic & Mean AP effect [95\% interval] \\",
        r"\midrule",
        "Full WEP residual swap & "
        + interval(swap["full_residual_swap"], "mean_delta_ap", "ci95")
        + r" \\",
        "Residual-only swap & "
        + interval(swap["residual_only_swap"], "mean_delta_ap", "ci95")
        + r" \\",
        "Global-only swap & "
        + interval(swap["global_only_swap"], "mean_delta_ap", "ci95")
        + r" \\",
        r"\midrule",
        "Minimal-pair: full $-$ global & "
        + interval(slices["minimal_pair"], "mean_full_minus_global_ap", "ci95")
        + r" \\",
        "Other questions: full $-$ global & "
        + interval(slices["non_minimal"], "mean_full_minus_global_ap", "ci95")
        + r" \\",
        "Slice difference & "
        + interval(slices["minimal_pair_minus_non_minimal"], "mean_delta_ap_difference", "ci95")
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        "\\caption{Question-dependence diagnostics. Swap rows report image-cluster paired-bootstrap AP differences between matched routes and "
        + (
            "the confidence-nearest same-image, same-prediction route from another question"
            if donor_strategy == "nearest_confidence"
            else f"expected scores over {swap_trials} same-image, same-prediction donors from another question"
        )
        + ". Minimal pairs are defined without labels by nearest same-image token Jaccard at least 0.80.}",
        r"\label{tab:question-dependence}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def question_swap_tex(report: dict[str, Any]) -> str:
    swap = report["macro"]["question_swap"]["expected_swap_bootstrap"]
    protocol = report.get("protocol", {})
    donor_strategy = protocol.get("donor_strategy", "random")
    swap_trials = int(protocol.get("swap_trials", 100))
    rows = (
        ("Full WEP; swap residual only", swap["full_residual_swap"]),
        ("Residual-only; swap residual", swap["residual_only_swap"]),
        ("Global-only; swap global", swap["global_only_swap"]),
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}p{0.52\columnwidth}r@{}}",
        r"\toprule",
        r"Detector / swapped basis & AP drop [95\% CI] \\",
        r"\midrule",
    ]
    for label, row in rows:
        ci = row["ci95"]
        lines.append(
            f"{label} & {row['mean_delta_ap']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] \\\\"
        )
    if donor_strategy == "nearest_confidence":
        donor_clause = (
            "the donor that shares the image and predicted candidate, uses another question, "
            "and has the nearest candidate-confidence risk"
        )
    else:
        donor_clause = (
            f"the expected score over {swap_trials} donors that share the image and predicted "
            "candidate but use another question"
        )
    counts = ", ".join(
        f"{row['positive_cells']}/{row['strict_positive_ci_cells']}"
        for _, row in rows
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "\\caption{Image-fixed question-swap test. For each eligible answer, we replace selected route values with "
            + donor_clause
            + ". Fold fits, route ids, normalization, confidence, and fusion weights remain frozen. "
            + "Positive drops mean that routes matched to the current question rank errors better. "
            + f"Intervals use a paired bootstrap over image clusters. Positive-cell/strict-CI counts are {counts} for the three rows.}}",
            r"\label{tab:question-swap}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "analyze_question_dependence_cell",
    "build_frozen_replay_plan",
    "compact_question_dependence_report",
    "eligible_question_swap_choices",
    "filter_routes",
    "frozen_route_replay",
    "nearest_same_image_similarity",
    "question_dependence_markdown",
    "question_dependence_tex",
    "question_swap_tex",
    "read_metadata",
    "replay_from_frozen_plan",
    "sample_question_swap",
    "summarize_question_dependence",
    "token_jaccard",
]
