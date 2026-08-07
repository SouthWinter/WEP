#!/usr/bin/env python
"""Add image-cluster paired uncertainty to zero-target-label WEP transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from recap.qwdc_evidence_ensemble_portfolio import (
    _candidate_top_ks,
    _ensemble_scores,
    _resolve_top_k,
    _select_ensemble_fit,
)
from recap.qwdc_fusion import default_betas
from recap.qwdc_global_fused_portfolio import _combine_standardized
from recap.qwdc_question_dependence import _paired_bootstrap_delta, _percentile, read_metadata
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen", "llava", "internvl")
DATASETS = ("amber", "causal", "vsr", "hallusion")
MODEL_LABELS = {"qwen": "Qwen", "llava": "LLaVA", "internvl": "InternVL"}
DATASET_LABELS = {
    "amber": "AMBER-D",
    "causal": "Causal-HalBench",
    "vsr": "VSR",
    "hallusion": "HallusionBench",
}
METADATA_PATHS = {
    "amber": ROOT / "runs/fwep_qwen_full/amber_formula_scores.jsonl",
    "causal": ROOT / "runs/fwep_qwen_full/causal_formula_scores.jsonl",
    "vsr": ROOT / "runs/wep_formula_frozen_v1/scores/qwen_vsr_formula_scores.jsonl",
    "hallusion": ROOT / "runs/fwep_qwen_full/hallusion_formula_scores.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "runs/wep_reference_final_v2/features",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs/wep_transfer_bootstrap_v1",
    )
    parser.add_argument(
        "--table-output",
        type=Path,
        default=ROOT / "outputs/table_transfer_uncertainty.tex",
    )
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2701)
    args = parser.parse_args()

    metadata = {dataset: read_metadata(path) for dataset, path in METADATA_PATHS.items()}
    cells: list[dict[str, Any]] = []
    distributions: list[list[float]] = []
    for model in MODELS:
        groups = {
            dataset: _load_group(
                model=model,
                dataset=dataset,
                path=args.features_dir / f"{model}_{dataset}.jsonl",
                metadata=metadata[dataset],
            )
            for dataset in DATASETS
        }
        for dataset in DATASETS:
            target = groups[dataset]
            sources = [groups[name] for name in DATASETS if name != dataset]
            cell, distribution = _evaluate_target(
                target,
                sources,
                num_bootstrap=args.num_bootstrap,
                seed=args.seed + len(cells) * 1_000_003,
            )
            cells.append(cell)
            distributions.append(distribution)
            print(
                f"[transfer-bootstrap] {cell['target']}: "
                f"{cell['delta_ap']:+.3f} "
                f"[{cell['delta_ap_ci95'][0]:+.3f}, {cell['delta_ap_ci95'][1]:+.3f}]",
                flush=True,
            )

    trials = min(len(values) for values in distributions)
    macro_distribution = [
        mean(values[index] for values in distributions) for index in range(trials)
    ]
    report = {
        "protocol": {
            "training_scope": "same-model leave-dataset-out",
            "target_labels_used": False,
            "bootstrap_unit": "image",
            "num_bootstrap": int(args.num_bootstrap),
            "selection": "route ids, normalization, top-k, and fusion fixed from source datasets",
        },
        "cells": cells,
        "macro": {
            "mean_delta_ap": mean(float(cell["delta_ap"]) for cell in cells),
            "delta_ap_ci95": [
                _percentile(macro_distribution, 0.025),
                _percentile(macro_distribution, 0.975),
            ],
            "positive_cells": sum(float(cell["delta_ap"]) > 0 for cell in cells),
            "strict_positive_cells": sum(
                float(cell["delta_ap_ci95"][0]) > 0 for cell in cells
            ),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "transfer_bootstrap.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "transfer_bootstrap.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    args.table_output.parent.mkdir(parents=True, exist_ok=True)
    args.table_output.write_text(_latex(report), encoding="utf-8")
    print(json.dumps(report["macro"], indent=2), flush=True)


def _load_group(
    *,
    model: str,
    dataset: str,
    path: Path,
    metadata: dict[str, dict[str, str]],
) -> dict[str, Any]:
    rows = []
    for row in read_feature_rows(path):
        if not row.get("layer_risks"):
            continue
        sample_id = str(row.get("sample_id", ""))
        image = str(metadata.get(sample_id, {}).get("image", ""))
        if not image:
            raise ValueError(f"{model}_{dataset}: no image group for {sample_id!r}")
        rows.append({**row, "image_group": image})
    return {
        "name": f"{MODEL_LABELS[model]}-{DATASET_LABELS[dataset]}",
        "model": model,
        "dataset": dataset,
        "rows": rows,
    }


def _evaluate_target(
    target: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    num_bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    train_rows = [row for source in sources for row in source["rows"]]
    target_rows = target["rows"]
    all_rows = [*train_rows, *target_rows]
    train_indices = list(range(len(train_rows)))
    target_indices = list(range(len(train_rows), len(all_rows)))
    labels = [float(row.get("error", 0.0)) for row in all_rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in all_rows]
    config_names = _shared_configs(train_rows, target_rows)
    resolved_k = _resolve_top_k(len(config_names), top_k=None, top_k_rule="select")
    candidate_ks = _candidate_top_ks(
        len(config_names), (1, 2, 3, 5, 8, 13, 21, 36)
    )
    selected_k, selected_configs, beta, train_metric, _, _ = _select_ensemble_fit(
        all_rows,
        labels,
        confidence,
        train_indices,
        config_names=config_names,
        top_k=resolved_k,
        candidate_ks=candidate_ks,
        betas=list(default_betas()),
        selection_metric="error_average_precision",
    )
    train_ensemble = _ensemble_scores(
        all_rows, train_indices, train_indices, selected_configs
    )
    target_ensemble = _ensemble_scores(
        all_rows, train_indices, target_indices, selected_configs
    )
    fused = _combine_standardized(
        [confidence[index] for index in train_indices],
        train_ensemble,
        [confidence[index] for index in target_indices],
        target_ensemble,
        beta,
    )
    target_labels = [labels[index] for index in target_indices]
    target_confidence = [confidence[index] for index in target_indices]
    comparison = _paired_bootstrap_delta(
        target_labels,
        fused,
        target_confidence,
        list(range(len(target_rows))),
        num_bootstrap=num_bootstrap,
        seed=seed,
        cluster_keys=[str(row["image_group"]) for row in target_rows],
    )
    distribution = comparison.pop("bootstrap_distribution")
    return {
        "target": target["name"],
        "model": target["model"],
        "dataset": target["dataset"],
        "train_groups": [source["name"] for source in sources],
        "num_train": len(train_rows),
        "num_test": len(target_rows),
        "num_images": len({str(row["image_group"]) for row in target_rows}),
        "selected_k": int(selected_k),
        "selected_beta": float(beta),
        "selected_train_metric": float(train_metric),
        **comparison,
    }, distribution


def _shared_configs(
    train_rows: list[dict[str, Any]], target_rows: list[dict[str, Any]]
) -> list[str]:
    train = {key for row in train_rows for key in row.get("layer_risks", {})}
    target = {key for row in target_rows for key in row.get("layer_risks", {})}
    return sorted(train & target, key=_config_sort_key)


def _markdown(report: dict[str, Any]) -> str:
    macro = report["macro"]
    lines = [
        "# Zero-Target-Label Transfer Uncertainty",
        "",
        (
            f"- Macro delta AP: {macro['mean_delta_ap']:+.3f} "
            f"[{macro['delta_ap_ci95'][0]:+.3f}, {macro['delta_ap_ci95'][1]:+.3f}]"
        ),
        f"- Positive targets: {macro['positive_cells']}/{len(report['cells'])}",
        f"- Strict positive target intervals: {macro['strict_positive_cells']}/{len(report['cells'])}",
        "",
        "| Target | n | Images | Delta AP [95% CI] |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cell in report["cells"]:
        lines.append(
            f"| {cell['target']} | {cell['num_test']} | {cell['num_images']} | "
            f"{cell['delta_ap']:+.3f} "
            f"[{cell['delta_ap_ci95'][0]:+.3f}, {cell['delta_ap_ci95'][1]:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


def _latex(report: dict[str, Any]) -> str:
    macro = report["macro"]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Transfer comparison & Mean $\Delta$AP [95\% CI] & Positive \\",
            r"\midrule",
            (
                f"WEP $-$ confidence & {macro['mean_delta_ap']:+.3f} "
                f"[{macro['delta_ap_ci95'][0]:+.3f}, "
                f"{macro['delta_ap_ci95'][1]:+.3f}] & "
                f"{macro['positive_cells']}/{len(report['cells'])} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Paired uncertainty for same-model leave-dataset-out "
                r"transfer. Target labels, normalization statistics, route selection, "
                r"and fusion selection are excluded. The interval macro-averages 1,000 "
                r"paired image-cluster bootstrap replicates across 12 targets.}"
            ),
            r"\label{tab:transfer-uncertainty}",
            r"\end{table}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
