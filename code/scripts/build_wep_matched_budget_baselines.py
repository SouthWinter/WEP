#!/usr/bin/env python
"""Build same-prefill calibration and matched hidden-probe comparisons."""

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
from recap.qwdc_matched_budget_baselines import matched_budget_baseline_analysis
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
    parser.add_argument("--hidden-root", default="runs/wep_matched_budget/hidden_features")
    parser.add_argument("--output-dir", default="runs/wep_matched_budget")
    parser.add_argument("--table-output", default="outputs/table_matched_budget_baselines.tex")
    parser.add_argument(
        "--grouped-report-dir",
        default="",
        help="Optional image-grouped cell-report directory; enables image-grouped folds.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main_rows = list(csv.DictReader((ROOT / args.main_csv).open(encoding="utf-8")))
    results = []
    for row in main_rows:
        report_path = ROOT / row["report"]
        original_report = json.loads(report_path.read_text(encoding="utf-8"))
        report = original_report
        fold_key = "sample_id"
        metadata = None
        if args.grouped_report_dir:
            grouped_path = ROOT / args.grouped_report_dir / f"{row['model_key']}_{row['dataset_key']}.json"
            grouped_cell = json.loads(grouped_path.read_text(encoding="utf-8"))
            report = grouped_cell["variants"]["full"]
            fold_key = str(report.get("fold_key", ""))
            if fold_key != "image_group":
                raise ValueError(f"Expected image_group folds in {grouped_path}, found {fold_key!r}")
            metadata = read_metadata(METADATA_PATHS[row["dataset_key"]])
        base_features = ROOT / original_report["features"]
        hidden_path = ROOT / args.hidden_root / _hidden_filename(row)
        feature_path = hidden_path if hidden_path.is_file() else base_features
        print(f"[matched-budget] {row['name']} features={feature_path}", flush=True)
        base_rows = read_feature_rows(base_features)
        if metadata is not None:
            base_rows = _add_image_groups(base_rows, metadata)
        score_rows = replay_evidence_ensemble_portfolio(
            base_rows,
            report,
            seed=int(report.get("seed", args.seed)),
        )
        full_calibration = matched_budget_baseline_analysis(
            base_rows,
            score_rows,
            folds=int(report.get("fold_count", args.folds)),
            seed=int(report.get("seed", args.seed)),
            fold_key=fold_key,
        )
        feature_rows = read_feature_rows(feature_path)
        if metadata is not None:
            feature_rows = _add_image_groups(feature_rows, metadata)
        if hidden_path.is_file() and len(feature_rows) != len(score_rows):
            feature_ids = {str(item.get("sample_id", "")) for item in feature_rows}
            score_rows = [item for item in score_rows if str(item.get("sample_id", "")) in feature_ids]
        analysis = matched_budget_baseline_analysis(
            feature_rows,
            score_rows,
            folds=int(report.get("fold_count", args.folds)),
            seed=int(report.get("seed", args.seed)),
            fold_key=fold_key,
        )
        analysis.update(
            {
                "name": row["name"],
                "model": row["model_label"],
                "dataset": row["dataset_label"],
                "features": str(feature_path.relative_to(ROOT)),
                "has_hidden_probe": hidden_path.is_file(),
                "fold_key": fold_key,
                "full_calibration_methods": full_calibration["methods"],
            }
        )
        expected = float(row["method_ap"])
        measured = _method(analysis, "wep")["error_average_precision"]
        if not args.grouped_report_dir and len(feature_rows) == int(row["n"]) and abs(expected - measured) > 1e-9:
            raise ValueError(f"WEP AP reconstruction mismatch for {row['name']}: {measured} vs {expected}")
        results.append(analysis)

    summary = _summary([{"methods": row["full_calibration_methods"]} for row in results])
    hidden_subset_summary = _summary([row for row in results if row["has_hidden_probe"]])
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "fold_key": "image_group" if args.grouped_report_dir else "sample_id",
            "grouped_report_dir": args.grouped_report_dir or None,
        },
        "rows": results,
        "summary": summary,
        "hidden_subset_summary": hidden_subset_summary,
    }
    (output / "matched_budget_baselines.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "matched_budget_baselines.md").write_text(
        _markdown(results, summary, hidden_subset_summary), encoding="utf-8"
    )
    table_path = ROOT / args.table_output
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_latex(summary, hidden_subset_summary), encoding="utf-8")
    print(output / "matched_budget_baselines.md")
    print(table_path)


def _add_image_groups(
    rows: list[dict[str, Any]], metadata: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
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
    model = row["model"].lower().replace("-", "_")
    dataset = row["dataset"].lower().replace("-", "_")
    return f"{model}_{dataset}_hidden_features.jsonl"


def _method(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(method for method in report["methods"] if method["name"] == name)


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for method in row["methods"]:
            grouped[method["name"]].append(method)
    order = [
        "confidence",
        "temperature",
        "platt",
        "isotonic",
        "hidden_matched",
        "hidden_matched_conf",
        "hidden_full_conf",
        "hidden_mlp_conf",
        "wep",
    ]
    out = []
    for name in order:
        methods = grouped.get(name, [])
        if not methods:
            continue
        out.append(
            {
                "name": name,
                "num_cells": len(methods),
                "mean_ap": mean(method["error_average_precision"] for method in methods),
                "mean_auroc": mean(method["error_auroc"] for method in methods),
                "mean_aurc": mean(method["aurc"] for method in methods),
                "mean_eaurc": mean(method["eaurc"] for method in methods),
                "mean_accuracy_at_90_coverage": mean(method["accuracy_at_90_coverage"] for method in methods),
                "mean_coverage_at_10_error": mean(method["coverage_at_10_error"] for method in methods),
            }
        )
    return out


def _markdown(
    rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    hidden_subset_summary: list[dict[str, Any]],
) -> str:
    labels = _labels()
    lines = [
        "# Matched-Budget Single-Prefill Baselines",
        "",
        "Calibration rows use exactly the confidence margin and the same held-out folds. "
        "Hidden rows appear only after compact hidden signatures have been extracted from the same prefill.",
        "",
        "| Method | Cells | Mean AP | Mean AUROC | Mean AURC | Acc@90% | Cov@10% err. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        lines.append(
            f"| {labels.get(item['name'], item['name'])} | {item['num_cells']} | {item['mean_ap']:.3f} | "
            f"{item['mean_auroc']:.3f} | {item['mean_aurc']:.3f} | "
            f"{item['mean_accuracy_at_90_coverage']:.3f} | {item['mean_coverage_at_10_error']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Matched hidden-probe subset",
            "",
            "| Method | Cells | Mean AP | Mean AUROC | Mean AURC |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in hidden_subset_summary:
        lines.append(
            f"| {labels.get(item['name'], item['name'])} | {item['num_cells']} | "
            f"{item['mean_ap']:.3f} | {item['mean_auroc']:.3f} | {item['mean_aurc']:.3f} |"
        )
    lines.extend(["", "## Per cell", ""])
    lines.append("| Cell | Hidden | Confidence AP | Platt AP | Isotonic AP | Matched hidden+conf AP | WEP AP |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        methods = {method["name"]: method for method in row["methods"]}
        hidden = methods.get("hidden_matched_conf", {}).get("error_average_precision")
        hidden_text = f"{hidden:.3f}" if hidden is not None else "--"
        lines.append(
            f"| {row['name']} | {'yes' if row['has_hidden_probe'] else 'no'} | "
            f"{methods['confidence']['error_average_precision']:.3f} | "
            f"{methods['platt']['error_average_precision']:.3f} | "
            f"{methods['isotonic']['error_average_precision']:.3f} | {hidden_text} | "
            f"{methods['wep']['error_average_precision']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _latex(
    summary: list[dict[str, Any]], hidden_subset_summary: list[dict[str, Any]]
) -> str:
    labels = _labels()
    overall_names = {"confidence", "temperature", "platt", "isotonic", "wep"}
    subset_names = {
        "confidence",
        "hidden_matched",
        "hidden_matched_conf",
        "hidden_full_conf",
        "hidden_mlp_conf",
        "wep",
    }

    def line(item, denominator):
        return (
            f"{labels.get(item['name'], item['name'])} & {item['num_cells']}/{denominator} & "
            f"{item['mean_ap']:.3f} & {item['mean_auroc']:.3f} & {item['mean_aurc']:.3f} \\\\"
        )

    overall = "\n".join(line(item, 12) for item in summary if item["name"] in overall_names)
    hidden_cells = max((int(item["num_cells"]) for item in hidden_subset_summary), default=0)
    subset = "\n".join(
        line(item, hidden_cells) for item in hidden_subset_summary if item["name"] in subset_names
    )
    return rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{lrrrr}}
\toprule
Single-prefill detector & Cells & AP $\uparrow$ & AUROC $\uparrow$ & AURC $\downarrow$ \\
\midrule
\multicolumn{{5}}{{l}}{{\emph{{Complete evaluation sets}}}} \\
{overall}
\midrule
\multicolumn{{5}}{{l}}{{\emph{{Matched hidden-probe subset}}}} \\
{subset}
\bottomrule
\end{{tabular}}
\caption{{Matched-protocol risk baselines. The upper block compares calibration
on the complete evaluation sets. The lower block compares WEP and hidden probes on a
deterministic matched subset of at most 2,000 examples per cell (full data for
smaller VSR/Hallusion cells). Matched probes use the same number of features as
the selected WEP portfolio; all-coordinate rows use every cached projected
hidden feature.}}
\label{{tab:matched-budget-baselines}}
\end{{table}}
"""


def _labels() -> dict[str, str]:
    return {
        "confidence": "Confidence margin",
        "temperature": "Temperature scaling",
        "platt": "Platt calibration",
        "isotonic": "Isotonic calibration",
        "hidden_matched": "Matched hidden probe",
        "hidden_matched_conf": "Matched hidden+confidence",
        "hidden_full_conf": "All projected hidden+confidence",
        "hidden_mlp_conf": "Projected hidden MLP+confidence",
        "wep": "WEP",
    }


if __name__ == "__main__":
    main()
