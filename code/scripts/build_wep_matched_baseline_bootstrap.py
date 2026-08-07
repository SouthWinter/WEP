#!/usr/bin/env python
"""Paired image-cluster uncertainty for WEP versus the matched hidden MLP."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from typing import Any

import json
import numpy as np

from recap.metrics import average_precision
from recap.qwdc_matched_budget_baselines import _fit_mlp
from recap.qwdc_question_dependence import _percentile
from recap.qwdc_witness_route import _fold_bucket
from scripts.build_wep_hidden_mlp_robustness import _features, _load_cells


ROOT = Path(__file__).resolve().parents[1]
_CELLS: list[dict[str, Any]] = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-csv",
        default="outputs/main_results_12.csv",
    )
    parser.add_argument("--hidden-root", default="runs/wep_all_layer_hidden_2k")
    parser.add_argument(
        "--wep-transfer-report",
        default="runs/wep_all_layer_hidden_mlp_transfer_final_v2/hidden_mlp_transfer.json",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/wep_matched_baseline_bootstrap_v1",
    )
    parser.add_argument(
        "--table-output",
        default="outputs/table_matched_baseline_uncertainty.tex",
    )
    parser.add_argument("--dim-per-layer", type=int, default=16)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2711)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    load_args = SimpleNamespace(
        main_csv=args.main_csv,
        hidden_root=args.hidden_root,
        grouped_report_dir="",
        wep_transfer_report=args.wep_transfer_report,
    )
    cells = _load_cells(load_args)
    if any(args.dim_per_layer > int(cell["stored_dim_per_layer"]) for cell in cells):
        raise ValueError("Requested projection width exceeds a cached cell")

    global _CELLS
    _CELLS = cells
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    jobs = [(index, int(args.dim_per_layer), seeds) for index in range(len(cells))]
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.max_workers)),
        initializer=_init_worker,
        initargs=(cells,),
    ) as pool:
        score_rows = list(pool.map(_fit_cell, jobs))

    comparisons = []
    distributions = []
    for index, (cell, score_row) in enumerate(zip(cells, score_rows)):
        comparison, distribution = _bootstrap_cell(
            cell,
            score_row,
            num_bootstrap=args.num_bootstrap,
            seed=args.seed + index * 1_000_003,
        )
        comparisons.append(comparison)
        distributions.append(distribution)
        print(
            f"[matched-bootstrap] {comparison['cell']}: "
            f"{comparison['delta_ap']:+.3f} "
            f"[{comparison['delta_ap_ci95'][0]:+.3f}, "
            f"{comparison['delta_ap_ci95'][1]:+.3f}]",
            flush=True,
        )

    trials = min(len(values) for values in distributions)
    macro_distribution = [
        mean(values[index] for values in distributions) for index in range(trials)
    ]
    report = {
        "protocol": {
            "comparison": "WEP minus five-seed mean matched hidden MLP",
            "folds": 5,
            "fold_key": "image_group",
            "dim_per_layer": int(args.dim_per_layer),
            "mlp_seeds": seeds,
            "num_bootstrap": int(args.num_bootstrap),
            "bootstrap_unit": "image",
        },
        "cells": comparisons,
        "macro": {
            "wep_ap": mean(float(row["wep_ap"]) for row in comparisons),
            "mlp_ap": mean(float(row["mlp_ap"]) for row in comparisons),
            "delta_ap": mean(float(row["delta_ap"]) for row in comparisons),
            "delta_ap_ci95": [
                _percentile(macro_distribution, 0.025),
                _percentile(macro_distribution, 0.975),
            ],
            "wep_wins": sum(float(row["delta_ap"]) > 0 for row in comparisons),
            "strict_wep_wins": sum(
                float(row["delta_ap_ci95"][0]) > 0 for row in comparisons
            ),
            "strict_mlp_wins": sum(
                float(row["delta_ap_ci95"][1]) < 0 for row in comparisons
            ),
        },
    }
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "matched_baseline_bootstrap.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "matched_baseline_bootstrap.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    table_path = ROOT / args.table_output
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_latex(report), encoding="utf-8")
    print(json.dumps(report["macro"], indent=2), flush=True)


def _init_worker(cells: list[dict[str, Any]]) -> None:
    global _CELLS
    _CELLS = cells


def _fit_cell(job: tuple[int, int, list[int]]) -> dict[str, Any]:
    index, dim, seeds = job
    cell = _CELLS[index]
    x = _features(cell, dim)
    labels = cell["labels"]
    seed_scores = []
    for seed in seeds:
        scores = np.zeros(len(labels), dtype=np.float64)
        for fold in range(5):
            test = np.asarray(
                [
                    row_index
                    for row_index, group in enumerate(cell["image_groups"])
                    if _fold_bucket(
                        group, seed=cell["fold_seed"], folds=5
                    )
                    == fold
                ],
                dtype=np.int64,
            )
            train_mask = np.ones(len(labels), dtype=bool)
            train_mask[test] = False
            train = np.flatnonzero(train_mask)
            scores[test] = _fit_mlp(
                x[train],
                labels[train],
                x[test],
                seed=1009 * int(seed) + fold,
            )
        seed_scores.append(scores.tolist())
    return {"cell": cell["name"], "scores": seed_scores}


def _bootstrap_cell(
    cell: dict[str, Any],
    score_row: dict[str, Any],
    *,
    num_bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    labels = cell["labels"].tolist()
    wep = cell["wep"].tolist()
    mlp_scores = score_row["scores"]
    wep_ap = average_precision(labels, wep)
    mlp_ap = mean(average_precision(labels, scores) for scores in mlp_scores)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(cell["image_groups"]):
        groups[str(group)].append(index)
    group_names = sorted(groups)
    rng = random.Random(int(seed))
    distribution = []
    for _ in range(int(num_bootstrap)):
        sampled_groups = [
            group_names[rng.randrange(len(group_names))] for _ in group_names
        ]
        sample = [index for group in sampled_groups for index in groups[group]]
        y = [labels[index] for index in sample]
        wep_value = average_precision(y, [wep[index] for index in sample])
        mlp_value = mean(
            average_precision(y, [scores[index] for index in sample])
            for scores in mlp_scores
        )
        distribution.append(float(wep_value - mlp_value))
    return {
        "cell": cell["name"],
        "num_samples": len(labels),
        "num_images": len(group_names),
        "wep_ap": float(wep_ap),
        "mlp_ap": float(mlp_ap),
        "delta_ap": float(wep_ap - mlp_ap),
        "delta_ap_ci95": [
            _percentile(distribution, 0.025),
            _percentile(distribution, 0.975),
        ],
    }, distribution


def _markdown(report: dict[str, Any]) -> str:
    macro = report["macro"]
    lines = [
        "# Matched-Budget Baseline Uncertainty",
        "",
        f"- WEP AP: {macro['wep_ap']:.3f}",
        f"- Hidden MLP AP: {macro['mlp_ap']:.3f}",
        (
            f"- WEP minus MLP: {macro['delta_ap']:+.3f} "
            f"[{macro['delta_ap_ci95'][0]:+.3f}, "
            f"{macro['delta_ap_ci95'][1]:+.3f}]"
        ),
        f"- WEP point wins: {macro['wep_wins']}/{len(report['cells'])}",
        "",
        "| Cell | n | Images | WEP AP | MLP AP | WEP - MLP [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["cells"]:
        lines.append(
            f"| {row['cell']} | {row['num_samples']} | {row['num_images']} | "
            f"{row['wep_ap']:.3f} | {row['mlp_ap']:.3f} | "
            f"{row['delta_ap']:+.3f} "
            f"[{row['delta_ap_ci95'][0]:+.3f}, "
            f"{row['delta_ap_ci95'][1]:+.3f}] |"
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
            r"Matched comparison & AP & Paired difference [95\% CI] \\",
            r"\midrule",
            f"Projected hidden MLP & {macro['mlp_ap']:.3f} & -- \\\\",
            (
                f"WEP & {macro['wep_ap']:.3f} & "
                f"{macro['delta_ap']:+.3f} "
                f"[{macro['delta_ap_ci95'][0]:+.3f}, "
                f"{macro['delta_ap_ci95'][1]:+.3f}] \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Paired common-row comparison with the five-seed "
                r"projected hidden MLP. The difference is WEP minus the mean MLP "
                r"AP under 1,000 image-cluster bootstrap replicates, macro-averaged "
                r"over the 12 deterministic matched subsets.}"
            ),
            r"\label{tab:matched-baseline-uncertainty}",
            r"\end{table}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
