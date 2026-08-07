#!/usr/bin/env python
"""Build matched-subset candidate-trajectory baselines for WEP."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.qwdc_evidence_ensemble_portfolio import replay_evidence_ensemble_portfolio
from recap.qwdc_matched_budget_baselines import _metric_row
from recap.qwdc_overthinking_baseline import overthinking_baseline_analysis
from recap.qwdc_question_dependence import read_metadata
from recap.qwdc_witness_route import read_feature_rows


METADATA_PATHS = {
    "amber": ROOT / "runs/fwep_qwen_full/amber_formula_scores.jsonl",
    "causal": ROOT / "runs/fwep_qwen_full/causal_formula_scores.jsonl",
    "vsr": ROOT / "runs/wep_formula_frozen_v1/scores/qwen_vsr_formula_scores.jsonl",
    "hallusion": ROOT / "runs/fwep_qwen_full/hallusion_formula_scores.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-csv", default="outputs/main_results_12.csv")
    parser.add_argument("--hidden-root", default="runs/wep_all_layer_hidden_2k")
    parser.add_argument(
        "--grouped-report-dir",
        default="",
        help="Optional legacy report override; the default replays the final WEP report.",
    )
    parser.add_argument("--output-dir", default="runs/wep_overthinking_baselines_v1")
    parser.add_argument(
        "--table-output",
        default="outputs/table_matched_budget_baselines.tex",
    )
    parser.add_argument(
        "--hidden-report",
        default="runs/wep_all_layer_hidden_mlp_final_v2/matched_budget_baselines.json",
    )
    args = parser.parse_args()

    cells = list(csv.DictReader((ROOT / args.main_csv).open(encoding="utf-8")))
    results = []
    for cell in cells:
        original = json.loads((ROOT / cell["report"]).read_text(encoding="utf-8"))
        if args.grouped_report_dir:
            grouped = json.loads(
                (
                    ROOT
                    / args.grouped_report_dir
                    / f"{cell['model_key']}_{cell['dataset_key']}.json"
                ).read_text(encoding="utf-8")
            )
            grouped = grouped.get("variants", {}).get("full", grouped)
        else:
            grouped = original
        metadata = read_metadata(METADATA_PATHS[cell["dataset_key"]])
        base_rows = _add_image_groups(read_feature_rows(ROOT / original["features"]), metadata)
        score_rows = replay_evidence_ensemble_portfolio(base_rows, grouped, seed=int(grouped.get("seed", 0)))
        hidden_path = ROOT / args.hidden_root / _hidden_filename(cell)
        hidden_rows = _add_image_groups(read_feature_rows(hidden_path), metadata)
        hidden_ids = {str(row["sample_id"]) for row in hidden_rows}
        score_rows = [row for row in score_rows if str(row["sample_id"]) in hidden_ids]
        report = overthinking_baseline_analysis(
            hidden_rows,
            score_rows,
            folds=int(grouped.get("fold_count", 5)),
            seed=int(grouped.get("seed", 0)),
            fold_key="image_group",
        )
        labels = [int(row["error"]) for row in score_rows]
        wep = [float(row["ensemble_fused"]) for row in score_rows]
        report["methods"].append(_metric_row("wep", labels, wep))
        report.update(
            {
                "name": cell["name"],
                "model": cell["model_label"],
                "dataset": cell["dataset_label"],
                "features": str(hidden_path.relative_to(ROOT)),
            }
        )
        print(f"[overthinking] {cell['name']} n={report['num_samples']}", flush=True)
        results.append(report)

    hidden_report = json.loads((ROOT / args.hidden_report).read_text(encoding="utf-8"))
    hidden_mlp = next(
        row for row in hidden_report["hidden_subset_summary"] if row["name"] == "hidden_mlp_conf"
    )
    payload = {"rows": results, "summary": _summary(results), "hidden_mlp_summary": hidden_mlp}
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "overthinking_baselines.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "overthinking_baselines.md").write_text(_markdown(payload), encoding="utf-8")
    table = ROOT / args.table_output
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(_latex(payload), encoding="utf-8")
    print(output / "overthinking_baselines.md")
    print(table)


def _add_image_groups(rows: list[dict[str, Any]], metadata: dict[str, dict[str, str]]):
    output = []
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", index))
        image = metadata.get(sample_id, {}).get("image", "")
        if not image:
            raise ValueError(f"Missing image group for sample_id={sample_id!r}")
        item = dict(row)
        item["image_group"] = image
        output.append(item)
    return output


def _hidden_filename(row: dict[str, str]) -> str:
    return f"{row['model'].lower().replace('-', '_')}_{row['dataset'].lower().replace('-', '_')}_hidden_features.jsonl"


def _summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        for method in row["methods"]:
            grouped[method["name"]].append(method)
    order = [
        "confidence",
        "candidate_overthinking",
        "overthinking_conf_logistic",
        "trajectory_conf_logistic",
        "wep",
    ]
    return [
        {
            "name": name,
            "num_cells": len(grouped[name]),
            "mean_ap": mean(item["error_average_precision"] for item in grouped[name]),
            "mean_auroc": mean(item["error_auroc"] for item in grouped[name]),
            "mean_aurc": mean(item["aurc"] for item in grouped[name]),
        }
        for name in order
        if grouped[name]
    ]


def _markdown(payload):
    labels = {
        "confidence": "Confidence margin",
        "candidate_overthinking": "Candidate Overthinking Score",
        "overthinking_conf_logistic": "Overthinking+confidence logistic",
        "trajectory_conf_logistic": "Trajectory+confidence logistic",
        "wep": "WEP",
    }
    lines = [
        "# Candidate-Trajectory Baselines",
        "",
        "The published Overthinking Score is adapted from vocabulary hypotheses to the closed candidate set. All calibrated rows use the same image-grouped folds as WEP.",
        "",
        "| Method | Cells | Mean AP | Mean AUROC | Mean AURC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["summary"]:
        lines.append(
            f"| {labels[row['name']]} | {row['num_cells']} | {row['mean_ap']:.3f} | "
            f"{row['mean_auroc']:.3f} | {row['mean_aurc']:.3f} |"
        )
    lines.extend(["", "## Per cell", ""])
    lines.append("| Cell | Confidence AP | Overthinking AP | Trajectory+conf AP | WEP AP |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in payload["rows"]:
        methods = {item["name"]: item for item in row["methods"]}
        lines.append(
            f"| {row['name']} | {methods['confidence']['error_average_precision']:.3f} | "
            f"{methods['candidate_overthinking']['error_average_precision']:.3f} | "
            f"{methods['trajectory_conf_logistic']['error_average_precision']:.3f} | "
            f"{methods['wep']['error_average_precision']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _latex(payload):
    summary = {row["name"]: row for row in payload["summary"]}

    def line(name, label):
        row = summary[name]
        return (
            f"{label} & {row['mean_ap']:.3f} & {row['mean_auroc']:.3f} & "
            f"{row['mean_aurc']:.3f} \\\\"
        )

    rows = "\n".join(
        [
            line("confidence", "Confidence margin"),
            line("candidate_overthinking", "Candidate Overthinking"),
            line("overthinking_conf_logistic", "Overthinking+conf. LR"),
            line("trajectory_conf_logistic", "Trajectory+conf. LR"),
            (
                f"All-layer hidden MLP & {payload['hidden_mlp_summary']['mean_ap']:.3f} & "
                f"{payload['hidden_mlp_summary']['mean_auroc']:.3f} & "
                f"{payload['hidden_mlp_summary']['mean_aurc']:.3f} \\\\"
            ),
            line("wep", "WEP"),
        ]
    )
    return rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrr}}
\toprule
Single-prefill detector & AP $\uparrow$ & AUROC $\uparrow$ & AURC $\downarrow$ \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\caption{{Matched candidate-trajectory baselines over 12 model--dataset cells.
The published Overthinking Score is restricted to the closed candidate set;
LR and the 34k--38k parameter hidden MLP use the same image-grouped folds and
labels as WEP. Qwen/LLaVA use up to 2,000 examples per cell and InternVL uses
300.}}
\label{{tab:matched-budget-baselines}}
\end{{table}}
"""


if __name__ == "__main__":
    main()
