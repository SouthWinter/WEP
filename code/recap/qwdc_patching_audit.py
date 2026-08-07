"""Paired statistical audit for QWDC activation-patching records."""

from __future__ import annotations

import random
import statistics
from typing import Any

from recap.metrics import mean, roc_auc


def audit_patching(records: list[dict[str, Any]], *, bootstrap_repeats: int = 5000, seed: int = 0):
    rows = []
    for record in records:
        predicted = str(record.get("pred_answer", ""))
        labels = [str(value) for value in record.get("candidate_labels", [])]
        predicted_index = labels.index(predicted) if predicted in labels else None
        for key, patch in record.get("patching", {}).items():
            patched_logits = [float(value) for value in patch.get("top_candidate_logits", [])]
            flipped = bool(
                predicted_index is not None
                and patched_logits
                and max(range(len(patched_logits)), key=patched_logits.__getitem__) != predicted_index
            )
            top = float(patch["top_margin_drop"])
            random_drop = float(patch["random_margin_drop_mean"])
            rows.append(
                {
                    "sample_id": record.get("sample_id", ""),
                    "relation": record.get("relation", ""),
                    "k": int(key),
                    "error": 0.0 if record.get("correct", False) else 1.0,
                    "top": top,
                    "random": random_drop,
                    "gap": top - random_drop,
                    "flipped": float(flipped),
                }
            )
    reports = []
    for k in sorted({row["k"] for row in rows}):
        selected = [row for row in rows if row["k"] == k]
        gaps = [row["gap"] for row in selected]
        errors = [row["error"] for row in selected]
        rng = random.Random(seed + k)
        bootstrap = []
        for _ in range(max(0, bootstrap_repeats)):
            bootstrap.append(mean([gaps[rng.randrange(len(gaps))] for _ in gaps]))
        bootstrap.sort()
        lower = bootstrap[int(0.025 * len(bootstrap))] if bootstrap else 0.0
        upper = bootstrap[min(len(bootstrap) - 1, int(0.975 * len(bootstrap)))] if bootstrap else 0.0

        def group(key: str, error: bool) -> float:
            return mean([row[key] for row in selected if bool(row["error"]) == error])

        reports.append(
            {
                "k": k,
                "num_samples": len(selected),
                "top_margin_drop_mean": mean([row["top"] for row in selected]),
                "top_margin_drop_median": statistics.median(row["top"] for row in selected),
                "random_margin_drop_mean": mean([row["random"] for row in selected]),
                "random_margin_drop_median": statistics.median(row["random"] for row in selected),
                "paired_gap_mean": mean(gaps),
                "paired_gap_median": statistics.median(gaps),
                "paired_gap_bootstrap_ci95": [lower, upper],
                "top_beats_random_rate": mean([float(value > 0.0) for value in gaps]),
                "top_noninferior_random_rate": mean([float(value >= 0.0) for value in gaps]),
                "prediction_flip_rate": mean([row["flipped"] for row in selected]),
                "paired_gap_correct": group("gap", False),
                "paired_gap_error": group("gap", True),
                "flip_rate_correct": group("flipped", False),
                "flip_rate_error": group("flipped", True),
                "gap_error_auroc": roc_auc(errors, gaps),
                "top_drop_error_auroc": roc_auc(errors, [row["top"] for row in selected]),
            }
        )
    return {"num_samples": len({row["sample_id"] for row in rows}), "by_k": reports}



def audit_bbox_patching(
    records: list[dict[str, Any]], *, bootstrap_repeats: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Audit entity/background and top/random paired intervention effects."""

    rows = []
    for record in records:
        predicted = str(record.get("pred_answer", ""))
        labels = [str(value) for value in record.get("candidate_labels", [])]
        predicted_index = labels.index(predicted) if predicted in labels else None
        for key, patch in record.get("bbox_patching", {}).items():
            entity_logits = [float(value) for value in patch["entity_top_candidate_logits"]]
            background_logits = [
                float(value) for value in patch["background_top_candidate_logits"]
            ]

            def flipped(logits: list[float]) -> float:
                return float(
                    predicted_index is not None
                    and logits
                    and max(range(len(logits)), key=logits.__getitem__) != predicted_index
                )

            entity_top = float(patch["entity_top_margin_drop"])
            entity_random = float(patch["entity_random_margin_drop_mean"])
            background_top = float(patch["background_top_margin_drop"])
            background_random = float(patch["background_random_margin_drop_mean"])
            rows.append(
                {
                    "sample_id": record.get("sample_id", ""),
                    "relation": record.get("relation", ""),
                    "k": int(key),
                    "error": 0.0 if record.get("correct", False) else 1.0,
                    "entity_top": entity_top,
                    "entity_random": entity_random,
                    "background_top": background_top,
                    "background_random": background_random,
                    "entity_rank_gap": entity_top - entity_random,
                    "background_rank_gap": background_top - background_random,
                    "entity_vs_background_gap": entity_top - background_top,
                    "global_top_entity_fraction": float(
                        patch.get("global_top_entity_fraction", 0.0)
                    ),
                    "entity_flipped": flipped(entity_logits),
                    "background_flipped": flipped(background_logits),
                }
            )

    reports = []
    for k in sorted({row["k"] for row in rows}):
        selected = [row for row in rows if row["k"] == k]
        rng = random.Random(seed + k)

        def values(key: str) -> list[float]:
            return [float(row[key]) for row in selected]

        def bootstrap_ci(key: str) -> list[float]:
            observed = values(key)
            if not observed or bootstrap_repeats <= 0:
                return [0.0, 0.0]
            draws = [
                mean([observed[rng.randrange(len(observed))] for _ in observed])
                for _ in range(bootstrap_repeats)
            ]
            draws.sort()
            return [
                draws[int(0.025 * len(draws))],
                draws[min(len(draws) - 1, int(0.975 * len(draws)))],
            ]

        def group_mean(key: str, error: bool) -> float:
            return mean(
                [
                    float(row[key])
                    for row in selected
                    if bool(row["error"]) == error
                ]
            )

        entity_rank_gap = values("entity_rank_gap")
        background_rank_gap = values("background_rank_gap")
        location_gap = values("entity_vs_background_gap")
        errors = values("error")
        reports.append(
            {
                "k": k,
                "num_samples": len(selected),
                "global_top_entity_fraction": mean(
                    values("global_top_entity_fraction")
                ),
                "entity_top_margin_drop": mean(values("entity_top")),
                "entity_random_margin_drop": mean(values("entity_random")),
                "entity_rank_gap": mean(entity_rank_gap),
                "entity_rank_gap_ci95": bootstrap_ci("entity_rank_gap"),
                "entity_top_beats_random_rate": mean(
                    [float(value > 0.0) for value in entity_rank_gap]
                ),
                "background_top_margin_drop": mean(values("background_top")),
                "background_random_margin_drop": mean(values("background_random")),
                "background_rank_gap": mean(background_rank_gap),
                "background_rank_gap_ci95": bootstrap_ci("background_rank_gap"),
                "background_top_beats_random_rate": mean(
                    [float(value > 0.0) for value in background_rank_gap]
                ),
                "entity_vs_background_top_gap": mean(location_gap),
                "entity_vs_background_top_gap_ci95": bootstrap_ci(
                    "entity_vs_background_gap"
                ),
                "entity_top_beats_background_top_rate": mean(
                    [float(value > 0.0) for value in location_gap]
                ),
                "entity_top_flip_rate": mean(values("entity_flipped")),
                "background_top_flip_rate": mean(values("background_flipped")),
                "entity_vs_background_gap_correct": group_mean(
                    "entity_vs_background_gap", False
                ),
                "entity_vs_background_gap_error": group_mean(
                    "entity_vs_background_gap", True
                ),
                "entity_top_flip_rate_correct": group_mean("entity_flipped", False),
                "entity_top_flip_rate_error": group_mean("entity_flipped", True),
                "entity_vs_background_gap_error_auroc": roc_auc(
                    errors, location_gap
                ),
                "entity_rank_gap_error_auroc": roc_auc(errors, entity_rank_gap),
            }
        )
    return {
        "num_samples": len({row["sample_id"] for row in rows}),
        "by_k": reports,
    }



def audit_spatial_patching(
    records: list[dict[str, Any]], *, bootstrap_repeats: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Audit entity/context/far-background intervention effects."""

    zone_names = ("entity", "context", "far_background")
    rows = []
    for record in records:
        predicted = str(record.get("pred_answer", ""))
        labels = [str(value) for value in record.get("candidate_labels", [])]
        predicted_index = labels.index(predicted) if predicted in labels else None
        total_pool = sum(int(record.get(f"{name}_pool_size", 0)) for name in zone_names)
        for key, patch in record.get("spatial_patching", {}).items():
            row: dict[str, Any] = {
                "sample_id": record.get("sample_id", ""),
                "relation": record.get("relation", ""),
                "k": int(key),
                "correct": float(bool(record.get("correct", False))),
                "error": 0.0 if record.get("correct", False) else 1.0,
            }
            for name in zone_names:
                top = float(patch[f"{name}_top_margin_drop"])
                random_drop = float(patch[f"{name}_random_margin_drop_mean"])
                logits = [
                    float(value)
                    for value in patch[f"{name}_top_candidate_logits"]
                ]
                row[f"{name}_top"] = top
                row[f"{name}_random"] = random_drop
                row[f"{name}_rank_gap"] = top - random_drop
                row[f"{name}_flipped"] = float(
                    predicted_index is not None
                    and logits
                    and max(range(len(logits)), key=logits.__getitem__)
                    != predicted_index
                )
                pool_share = (
                    int(record.get(f"{name}_pool_size", 0)) / total_pool
                    if total_pool
                    else 0.0
                )
                top_fraction = float(
                    patch.get(f"global_top_{name}_fraction", 0.0)
                )
                row[f"{name}_pool_share"] = pool_share
                row[f"{name}_top_fraction"] = top_fraction
                row[f"{name}_top_enrichment"] = top_fraction - pool_share
            row["entity_vs_context_top_gap"] = (
                row["entity_top"] - row["context_top"]
            )
            row["context_vs_far_top_gap"] = (
                row["context_top"] - row["far_background_top"]
            )
            row["entity_vs_far_top_gap"] = (
                row["entity_top"] - row["far_background_top"]
            )
            winner = max(zone_names, key=lambda name: row[f"{name}_top"])
            for name in zone_names:
                row[f"{name}_top_winner"] = float(name == winner)
            rows.append(row)

    def summarize(selected: list[dict[str, Any]], *, rng: random.Random) -> dict[str, Any]:
        def values(key: str) -> list[float]:
            return [float(row[key]) for row in selected]

        def average(key: str) -> float:
            return mean(values(key))

        def bootstrap_ci(key: str) -> list[float]:
            observed = values(key)
            if not observed or bootstrap_repeats <= 0:
                return [0.0, 0.0]
            draws = [
                mean([observed[rng.randrange(len(observed))] for _ in observed])
                for _ in range(bootstrap_repeats)
            ]
            draws.sort()
            return [
                draws[int(0.025 * len(draws))],
                draws[min(len(draws) - 1, int(0.975 * len(draws)))],
            ]

        report: dict[str, Any] = {
            "num_samples": len(selected),
            "accuracy": average("correct"),
        }
        for name in zone_names:
            gap_key = f"{name}_rank_gap"
            report.update(
                {
                    f"{name}_pool_share": average(f"{name}_pool_share"),
                    f"{name}_global_top_fraction": average(
                        f"{name}_top_fraction"
                    ),
                    f"{name}_top_enrichment": average(
                        f"{name}_top_enrichment"
                    ),
                    f"{name}_top_margin_drop": average(f"{name}_top"),
                    f"{name}_random_margin_drop": average(f"{name}_random"),
                    gap_key: average(gap_key),
                    f"{gap_key}_ci95": bootstrap_ci(gap_key),
                    f"{name}_top_beats_random_rate": mean(
                        [float(value > 0.0) for value in values(gap_key)]
                    ),
                    f"{name}_top_flip_rate": average(f"{name}_flipped"),
                    f"{name}_top_winner_rate": average(
                        f"{name}_top_winner"
                    ),
                }
            )
        for key in (
            "entity_vs_context_top_gap",
            "context_vs_far_top_gap",
            "entity_vs_far_top_gap",
        ):
            report[key] = average(key)
            report[f"{key}_ci95"] = bootstrap_ci(key)

        errors = values("error")
        report["context_vs_far_gap_correct"] = mean(
            [
                float(row["context_vs_far_top_gap"])
                for row in selected
                if not bool(row["error"])
            ]
        )
        report["context_vs_far_gap_error"] = mean(
            [
                float(row["context_vs_far_top_gap"])
                for row in selected
                if bool(row["error"])
            ]
        )
        report["context_vs_far_gap_error_auroc"] = roc_auc(
            errors, values("context_vs_far_top_gap")
        )
        report["entity_vs_context_gap_error_auroc"] = roc_auc(
            errors, values("entity_vs_context_top_gap")
        )
        return report

    by_k = []
    by_relation = []
    for k in sorted({row["k"] for row in rows}):
        selected = [row for row in rows if row["k"] == k]
        report = {"k": k}
        report.update(summarize(selected, rng=random.Random(seed + k)))
        by_k.append(report)
        for relation in sorted({str(row["relation"]) for row in selected}):
            relation_rows = [
                row for row in selected if str(row["relation"]) == relation
            ]
            relation_report = {
                "k": k,
                "relation": relation,
            }
            relation_report.update(
                summarize(
                    relation_rows,
                    rng=random.Random(seed + k * 1009 + sum(map(ord, relation))),
                )
            )
            by_relation.append(relation_report)
    return {
        "num_samples": len({row["sample_id"] for row in rows}),
        "by_k": by_k,
        "by_relation": by_relation,
    }



def audit_layerwise_spatial_patching(
    records: list[dict[str, Any]], *, bootstrap_repeats: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Reuse the spatial audit at each independently patched language layer."""

    layers = sorted(
        {
            int(layer)
            for record in records
            for layer in record.get("layerwise_spatial_patching", {})
        }
    )
    by_layer = []
    by_layer_relation = []
    for layer in layers:
        converted = []
        for record in records:
            layer_rows = record.get("layerwise_spatial_patching", {}).get(
                str(layer)
            )
            if not layer_rows:
                continue
            item = dict(record)
            item["spatial_patching"] = layer_rows
            converted.append(item)
        report = audit_spatial_patching(
            converted,
            bootstrap_repeats=bootstrap_repeats,
            seed=seed + layer * 10007,
        )
        for row in report["by_k"]:
            by_layer.append({"layer": layer, **row})
        for row in report["by_relation"]:
            by_layer_relation.append({"layer": layer, **row})
    return {
        "num_samples": len(records),
        "layers": layers,
        "by_layer": by_layer,
        "by_layer_relation": by_layer_relation,
    }
