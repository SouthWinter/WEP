#!/usr/bin/env python3
"""Audit nested WEP after removing every question-residual route."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import _bootstrap_samples
from recap.qwdc_global_fused_portfolio import _percentile_ci
from scripts.build_wep_concentration_controls import (
    nested_branch_selected_portfolio_scores,
    read_control_rows,
    read_route_features,
)


MODELS = ("qwen", "llava", "internvl")
DATASETS = ("amber", "causal", "vsr", "hallusion")
RUN_ROOT = ROOT / "runs" / "wep_concentration_full_v1"
FEATURE_ROOT = ROOT / "runs" / "wep_reference_final_v2" / "features"


def _nested_report(model: str, dataset: str) -> Path:
    return RUN_ROOT / model / "nested" / dataset / f"{model}_{dataset}.json"


def _nested_scores(model: str, dataset: str) -> Path:
    return (
        RUN_ROOT
        / model
        / "nested_scores"
        / dataset
        / f"{model}_{dataset}_scores.jsonl"
    )


def _score_map(path: Path) -> dict[str, float]:
    output = {}
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                row = json.loads(line)
                output[str(row.get("sample_id", index))] = float(row["wep_risk"])
    return output


def _paired_intervals(
    rows: list[dict[str, Any]],
    labels: list[float],
    restricted: list[float],
    confidence: list[float],
    full: list[float],
    *,
    num_bootstrap: int,
) -> dict[str, list[float]]:
    samples, _ = _bootstrap_samples(
        rows,
        num_bootstrap=num_bootstrap,
        seed=2027,
        key_field="image_group",
    )
    vs_confidence = []
    vs_full = []
    for sample in samples:
        sample_labels = [labels[index] for index in sample]
        if len(set(sample_labels)) < 2:
            continue
        restricted_ap = average_precision(
            sample_labels, [restricted[index] for index in sample]
        )
        vs_confidence.append(
            restricted_ap
            - average_precision(
                sample_labels, [confidence[index] for index in sample]
            )
        )
        vs_full.append(
            restricted_ap
            - average_precision(sample_labels, [full[index] for index in sample])
        )
    return {
        "restricted_minus_confidence_ci95": _percentile_ci(vs_confidence),
        "restricted_minus_full_ci95": _percentile_ci(vs_full),
    }


def _run_cell(spec: tuple[str, str, int]) -> dict[str, Any]:
    model, dataset, num_bootstrap = spec
    report = json.loads(_nested_report(model, dataset).read_text(encoding="utf-8"))
    score_path = Path(report["scores"])
    if not score_path.is_absolute():
        score_path = ROOT / score_path
    residuals = read_route_features(FEATURE_ROOT / f"{model}_{dataset}.jsonl")
    rows = read_control_rows(score_path, residual_features=residuals)
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]

    full_map = _score_map(_nested_scores(model, dataset))
    full = [full_map[row["sample_id"]] for row in rows]
    if len(full_map) != len(rows):
        raise ValueError(
            f"{model}-{dataset}: full nested rows do not align "
            f"({len(full_map)} != {len(rows)})"
        )

    restricted = nested_branch_selected_portfolio_scores(
        rows,
        geometry_family="entropy_concentration",
        folds=5,
        seed=0,
        wep_route_prefixes=("global_",),
    )
    restricted_scores = [float(value) for value in restricted.pop("scores")]
    confidence_ap = average_precision(labels, confidence)
    full_ap = average_precision(labels, full)
    restricted_ap = average_precision(labels, restricted_scores)
    return {
        "model": model,
        "dataset": dataset,
        "num_samples": len(rows),
        "num_images": len({row["image_group"] for row in rows}),
        "confidence_ap": confidence_ap,
        "full_nested_ap": full_ap,
        "restricted_ap": restricted_ap,
        "restricted_minus_confidence": restricted_ap - confidence_ap,
        "restricted_minus_full": restricted_ap - full_ap,
        "confidence_auroc": roc_auc(labels, confidence),
        "full_nested_auroc": roc_auc(labels, full),
        "restricted_auroc": roc_auc(labels, restricted_scores),
        "selected_global_folds": sum(
            fold["selected_branch"] == "wep" for fold in restricted["folds"]
        ),
        "selected_concentration_folds": sum(
            fold["selected_branch"] == "geometry" for fold in restricted["folds"]
        ),
        **_paired_intervals(
            rows,
            labels,
            restricted_scores,
            confidence,
            full,
            num_bootstrap=num_bootstrap,
        ),
        **restricted,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Nested WEP without Question-Residual Routes",
        "",
        "| Model | Dataset | Conf. AP | Full WEP | Global/conc. | "
        "Restricted-conf. [95% CI] | Restricted-full [95% CI] | G/C folds |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in report["cells"]:
        ci_conf = row["restricted_minus_confidence_ci95"]
        ci_full = row["restricted_minus_full_ci95"]
        lines.append(
            f"| {row['model']} | {row['dataset']} | "
            f"{row['confidence_ap']:.3f} | {row['full_nested_ap']:.3f} | "
            f"{row['restricted_ap']:.3f} | "
            f"{row['restricted_minus_confidence']:+.3f} "
            f"[{ci_conf[0]:+.3f},{ci_conf[1]:+.3f}] | "
            f"{row['restricted_minus_full']:+.3f} "
            f"[{ci_full[0]:+.3f},{ci_full[1]:+.3f}] | "
            f"{row['selected_global_folds']}/"
            f"{row['selected_concentration_folds']} |"
        )
    macro = report["macro"]
    lines.extend(
        [
            "",
            f"- Mean restricted-minus-confidence: "
            f"{macro['restricted_minus_confidence']:+.4f}.",
            f"- Mean restricted-minus-full WEP: "
            f"{macro['restricted_minus_full']:+.4f}.",
            f"- Restricted controller beats confidence on "
            f"{macro['restricted_beats_confidence']}/12 cells.",
            f"- Full WEP beats the restricted controller on "
            f"{macro['full_beats_restricted']}/12 cells.",
            f"- Global/concentration outer-fold selections: "
            f"{macro['global_folds']}/{macro['concentration_folds']}.",
        ]
    )
    return "\n".join(lines) + "\n"


def _latex(report: dict[str, Any]) -> str:
    macro = report["macro"]
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{@{}lrrr@{}}",
            r"\toprule",
            r"Controller & AP & $\Delta$ vs. conf. & Positive \\",
            r"\midrule",
            f"Confidence & {macro['confidence_ap']:.3f} & -- & -- \\\\",
            f"Global/concentration nested & {macro['restricted_ap']:.3f} & "
            f"{macro['restricted_minus_confidence']:+.3f} & "
            f"{macro['restricted_beats_confidence']}/12 \\\\",
            f"Full WEP & {macro['full_nested_ap']:.3f} & "
            f"{macro['full_minus_confidence']:+.3f} & 12/12 \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Question-residual removal under the complete nested protocol. "
            r"The restricted controller selects between global signed-evidence routes "
            r"and concentration routes using the same grouped folds, top-$k$ grid, "
            r"standardization, and confidence-fusion grid as full WEP.}",
            r"\label{tab:no-question-residual}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "wep_no_question_residual_v1",
    )
    args = parser.parse_args()

    specs = [
        (model, dataset, args.num_bootstrap)
        for model in MODELS
        for dataset in DATASETS
    ]
    cells = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(_run_cell, spec): spec for spec in specs}
        for future in as_completed(futures):
            model, dataset, _ = futures[future]
            row = future.result()
            cells.append(row)
            print(
                f"[no-residual] {model}-{dataset}: "
                f"{row['restricted_minus_confidence']:+.4f}; "
                f"vs full {row['restricted_minus_full']:+.4f}",
                flush=True,
            )
    order = {
        (model, dataset): index
        for index, (model, dataset) in enumerate(
            (model, dataset) for model in MODELS for dataset in DATASETS
        )
    }
    cells.sort(key=lambda row: order[(row["model"], row["dataset"])])
    macro = {
        "confidence_ap": statistics.mean(row["confidence_ap"] for row in cells),
        "full_nested_ap": statistics.mean(row["full_nested_ap"] for row in cells),
        "restricted_ap": statistics.mean(row["restricted_ap"] for row in cells),
        "full_minus_confidence": statistics.mean(
            row["full_nested_ap"] - row["confidence_ap"] for row in cells
        ),
        "restricted_minus_confidence": statistics.mean(
            row["restricted_minus_confidence"] for row in cells
        ),
        "restricted_minus_full": statistics.mean(
            row["restricted_minus_full"] for row in cells
        ),
        "restricted_beats_confidence": sum(
            row["restricted_minus_confidence"] > 0 for row in cells
        ),
        "full_beats_restricted": sum(
            row["restricted_minus_full"] < 0 for row in cells
        ),
        "global_folds": sum(row["selected_global_folds"] for row in cells),
        "concentration_folds": sum(
            row["selected_concentration_folds"] for row in cells
        ),
    }
    report = {
        "protocol": "nested_global_or_concentration_without_question_residual",
        "route_prefixes": ["global_"],
        "geometry_family": "entropy_concentration",
        "macro": macro,
        "cells": cells,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "audit.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    (args.output_dir / "table_no_question_residual.tex").write_text(
        _latex(report), encoding="utf-8"
    )
    print(args.output_dir / "audit.md")


if __name__ == "__main__":
    main()
