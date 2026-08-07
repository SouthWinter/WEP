"""Audit helpers for matched-layer QWDC activation patching."""

from __future__ import annotations

import random

from typing import Any

from recap.metrics import mean
from recap.qwdc_patching_audit import audit_patching


def audit_matched_layer_patching(
    records: list[dict[str, Any]],
    *,
    bootstrap_repeats: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize same-layer evidence ranking faithfulness by layer and relation."""

    layers = sorted(
        {
            int(layer)
            for record in records
            for layer in record.get("matched_layer_patching", {})
        }
    )
    by_layer = []
    by_layer_relation = []

    def summarize(selected: list[dict[str, Any]], layer: int, local_seed: int):
        converted = []
        for record in selected:
            layer_rows = record.get("matched_layer_patching", {}).get(str(layer))
            if not layer_rows:
                continue
            item = dict(record)
            item["patching"] = layer_rows
            converted.append(item)
        report = audit_patching(
            converted,
            bootstrap_repeats=bootstrap_repeats,
            seed=local_seed,
        )
        for row in report["by_k"]:
            patches = [
                record["matched_layer_patching"][str(layer)][str(row["k"])]
                for record in converted
                if str(row["k"])
                in record["matched_layer_patching"][str(layer)]
            ]
            gates = [
                float(patch["layer_gate"])
                for patch in patches
                if patch.get("layer_gate") is not None
            ]
            row["mean_layer_gate"] = mean(gates)
            row["mean_positive_evidence_mass"] = mean(
                [float(patch["positive_evidence_mass"]) for patch in patches]
            )
            row["mean_negative_evidence_mass"] = mean(
                [float(patch["negative_evidence_mass"]) for patch in patches]
            )
            rng = random.Random(local_seed + int(row["k"]) * 1009)

            def bootstrap_ci(values: list[float]) -> list[float]:
                if not values or bootstrap_repeats <= 0:
                    return [0.0, 0.0]
                draws = [
                    mean([values[rng.randrange(len(values))] for _ in values])
                    for _ in range(bootstrap_repeats)
                ]
                draws.sort()
                return [
                    draws[int(0.025 * len(draws))],
                    draws[min(len(draws) - 1, int(0.975 * len(draws)))],
                ]

            support = [float(patch["top_margin_drop"]) for patch in patches]
            random_drop = [float(patch["random_margin_drop_mean"]) for patch in patches]
            contradiction = [
                float(patch.get("contradiction_margin_drop", 0.0))
                for patch in patches
            ]
            signed_gap = [a - b for a, b in zip(support, contradiction)]
            contradiction_vs_random = [a - b for a, b in zip(contradiction, random_drop)]
            row["contradiction_margin_drop_mean"] = mean(contradiction)
            row["signed_support_minus_contradiction_gap"] = mean(signed_gap)
            row["signed_support_minus_contradiction_gap_ci95"] = bootstrap_ci(signed_gap)
            row["signed_gap_positive_rate"] = mean([float(value > 0.0) for value in signed_gap])
            row["contradiction_vs_random_gap"] = mean(contradiction_vs_random)
            row["contradiction_vs_random_gap_ci95"] = bootstrap_ci(contradiction_vs_random)
        return report

    for layer in layers:
        report = summarize(records, layer, seed + layer * 10007)
        for row in report["by_k"]:
            by_layer.append({"layer": layer, **row})
        relations = sorted(
            {
                str(record.get("relation", ""))
                for record in records
                if str(layer) in record.get("matched_layer_patching", {})
            }
        )
        for relation in relations:
            selected = [
                record
                for record in records
                if str(record.get("relation", "")) == relation
            ]
            relation_report = summarize(
                selected,
                layer,
                seed + layer * 10007 + sum(map(ord, relation)),
            )
            for row in relation_report["by_k"]:
                by_layer_relation.append(
                    {"layer": layer, "relation": relation, **row}
                )

    return {
        "num_samples": len(records),
        "layers": layers,
        "by_layer": by_layer,
        "by_layer_relation": by_layer_relation,
    }
