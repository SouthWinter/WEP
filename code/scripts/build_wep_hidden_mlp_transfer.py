#!/usr/bin/env python
"""Evaluate a nonlinear hidden-state probe under zero-target-label transfer."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import replay_evidence_ensemble_portfolio
from recap.qwdc_evidence_ensemble_transfer import _transfer_row as _wep_transfer_row
from recap.qwdc_matched_budget_baselines import _fit_mlp, _interleaved_hidden, _mlp_parameter_count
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
    parser.add_argument("--hidden-root", default="runs/wep_matched_budget/hidden_features_2k")
    parser.add_argument(
        "--grouped-report-dir",
        default="",
        help="Optional legacy report override; the default replays the final WEP report.",
    )
    parser.add_argument("--output-dir", default="runs/wep_hidden_mlp_transfer_v1")
    parser.add_argument("--table-output", default="")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    groups = _load_groups(args)
    rows = []
    for target in groups:
        sources = [group for group in groups if group["model"] == target["model"] and group is not target]
        row = _transfer_row(target, sources, seeds=seeds)
        row["wep_transfer"] = _wep_transfer_row(
            target,
            sources,
            top_k=None,
            top_k_rule="select",
            top_k_candidates=(1, 2, 3, 5, 8, 13, 21, 36),
            betas=None,
            selection_metric="error_average_precision",
            training_scope="same_model_leave_dataset_out_matched_subset",
        )
        rows.append(row)

    payload = {
        "protocol": {
            "training_scope": "same_model_leave_dataset_out",
            "target_labels_used": False,
            "hidden_representation": "fixed label-independent projections from the cached decoder depths",
            "classifier": "standardized hidden MLP plus candidate confidence",
            "seeds": seeds,
            "feature_dimensions": sorted({int(group["feature_dim"]) for group in groups}),
            "parameter_counts": sorted(
                {_mlp_parameter_count(int(group["feature_dim"]) + 1) for group in groups}
            ),
        },
        "rows": rows,
        "summary": _summary(rows),
    }
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "hidden_mlp_transfer.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "hidden_mlp_transfer.md").write_text(_markdown(payload), encoding="utf-8")
    if args.table_output:
        table = ROOT / args.table_output
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(_latex(payload), encoding="utf-8")
    print(output / "hidden_mlp_transfer.md")


def _load_groups(args) -> list[dict[str, Any]]:
    main_rows = list(csv.DictReader((ROOT / args.main_csv).open(encoding="utf-8")))
    groups = []
    for cell in main_rows:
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
        score_rows = replay_evidence_ensemble_portfolio(
            base_rows,
            grouped,
            seed=int(grouped.get("seed", 0)),
        )
        score_by_id = {str(row["sample_id"]): row for row in score_rows}
        base_by_id = {str(row["sample_id"]): row for row in base_rows}
        hidden_path = ROOT / args.hidden_root / _hidden_filename(cell)
        hidden_rows = read_feature_rows(hidden_path)
        aligned = []
        for hidden in hidden_rows:
            score = score_by_id.get(str(hidden.get("sample_id", "")))
            if score is None:
                raise ValueError(f"Missing frozen score for {cell['name']}:{hidden.get('sample_id')}")
            base = base_by_id[str(hidden["sample_id"])]
            aligned.append(
                {
                    "sample_id": str(hidden["sample_id"]),
                    "x": [float(score["confidence"]), *_interleaved_hidden(hidden)],
                    "error": int(score["error"]),
                    "confidence": float(score["confidence"]),
                    "confidence_risk": float(score["confidence"]),
                    "wep": float(score["ensemble_fused"]),
                    "layer_risks": dict(base.get("layer_risks", {})),
                }
            )
        groups.append(
            {
                "name": cell["name"],
                "model": cell["model_key"],
                "dataset": cell["dataset_key"],
                "rows": aligned,
                "features": str(hidden_path.relative_to(ROOT)),
                "feature_dim": len(aligned[0]["x"]) - 1 if aligned else 0,
            }
        )
    return groups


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
    model = row["model"].lower().replace("-", "_")
    dataset = row["dataset"].lower().replace("-", "_")
    return f"{model}_{dataset}_hidden_features.jsonl"


def _transfer_row(target: dict[str, Any], sources: list[dict[str, Any]], *, seeds: list[int]):
    train_rows = [row for source in sources for row in source["rows"]]
    target_rows = target["rows"]
    train_x = np.asarray([row["x"] for row in train_rows], dtype=np.float64)
    train_y = np.asarray([row["error"] for row in train_rows], dtype=np.int64)
    target_x = np.asarray([row["x"] for row in target_rows], dtype=np.float64)
    labels = [int(row["error"]) for row in target_rows]
    confidence = [float(row["confidence"]) for row in target_rows]
    wep = [float(row["wep"]) for row in target_rows]
    seed_metrics = []
    for seed in seeds:
        scores = _fit_mlp(train_x, train_y, target_x, seed=seed)
        seed_metrics.append(_metrics(labels, scores.tolist()))
    confidence_metrics = _metrics(labels, confidence)
    wep_metrics = _metrics(labels, wep)
    return {
        "target": target["name"],
        "model": target["model"],
        "dataset": target["dataset"],
        "train_groups": [source["name"] for source in sources],
        "num_train": len(train_rows),
        "num_test": len(target_rows),
        "hidden_feature_dim": int(target["feature_dim"]),
        "parameter_count": _mlp_parameter_count(int(target["feature_dim"]) + 1),
        "confidence": confidence_metrics,
        "target_oof_wep": wep_metrics,
        "hidden_mlp_seed_metrics": seed_metrics,
        "hidden_mlp_mean": _mean_metrics(seed_metrics),
        "hidden_mlp_std": _std_metrics(seed_metrics),
        "mean_ap_delta": mean(item["ap"] for item in seed_metrics) - confidence_metrics["ap"],
        "mean_auroc_delta": mean(item["auroc"] for item in seed_metrics) - confidence_metrics["auroc"],
    }


def _metrics(labels, scores):
    return {
        "ap": average_precision(labels, scores),
        "auroc": roc_auc(labels, scores),
        "aurc": aurc(labels, scores),
    }


def _mean_metrics(rows):
    return {key: mean(row[key] for row in rows) for key in ("ap", "auroc", "aurc")}


def _std_metrics(rows):
    return {key: pstdev(row[key] for row in rows) for key in ("ap", "auroc", "aurc")}


def _summary(rows):
    return {
        "num_targets": len(rows),
        "mean_confidence_ap": mean(row["confidence"]["ap"] for row in rows),
        "mean_hidden_mlp_ap": mean(row["hidden_mlp_mean"]["ap"] for row in rows),
        "mean_ap_delta": mean(row["mean_ap_delta"] for row in rows),
        "positive_ap_delta_count": sum(row["mean_ap_delta"] > 0 for row in rows),
        "mean_confidence_auroc": mean(row["confidence"]["auroc"] for row in rows),
        "mean_hidden_mlp_auroc": mean(row["hidden_mlp_mean"]["auroc"] for row in rows),
        "mean_auroc_delta": mean(row["mean_auroc_delta"] for row in rows),
        "positive_auroc_delta_count": sum(row["mean_auroc_delta"] > 0 for row in rows),
        "mean_wep_transfer_ap": mean(row["wep_transfer"]["transfer_ap"] for row in rows),
        "mean_wep_transfer_ap_delta": mean(row["wep_transfer"]["ap_delta"] for row in rows),
        "positive_wep_transfer_ap_count": sum(row["wep_transfer"]["ap_delta"] > 0 for row in rows),
    }


def _markdown(payload):
    summary = payload["summary"]
    lines = [
        "# Hidden-MLP Zero-Target-Label Transfer",
        "",
        "The probe is trained on the other three datasets from the same backbone and evaluated on the held-out target without target labels.",
        "",
        f"- Mean AP delta over confidence: {summary['mean_ap_delta']:+.3f}",
        f"- Positive AP targets: {summary['positive_ap_delta_count']}/{summary['num_targets']}",
        f"- Mean AUROC delta over confidence: {summary['mean_auroc_delta']:+.3f}",
        f"- Positive AUROC targets: {summary['positive_auroc_delta_count']}/{summary['num_targets']}",
        f"- Matched-subset WEP transfer AP delta: {summary['mean_wep_transfer_ap_delta']:+.3f}",
        f"- Positive matched-subset WEP transfer targets: {summary['positive_wep_transfer_ap_count']}/{summary['num_targets']}",
        "",
        "| Target | Confidence AP | Hidden MLP transfer | MLP delta | WEP transfer | WEP delta | Target OOF WEP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['target']} | {row['confidence']['ap']:.3f} | {row['hidden_mlp_mean']['ap']:.3f} | "
            f"{row['mean_ap_delta']:+.3f} | {row['wep_transfer']['transfer_ap']:.3f} | "
            f"{row['wep_transfer']['ap_delta']:+.3f} | {row['target_oof_wep']['ap']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _latex(payload):
    summary = payload["summary"]
    return rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrr}}
\toprule
Zero-target-label score & AP & $\Delta$AP & Positive \\
\midrule
Confidence margin & {summary['mean_confidence_ap']:.3f} & +0.000 & -- \\
All-layer hidden MLP & {summary['mean_hidden_mlp_ap']:.3f} & {summary['mean_ap_delta']:+.3f} & {summary['positive_ap_delta_count']}/12 \\
WEP transfer & {summary['mean_wep_transfer_ap']:.3f} & {summary['mean_wep_transfer_ap_delta']:+.3f} & {summary['positive_wep_transfer_ap_count']}/12 \\
\bottomrule
\end{{tabular}}
\caption{{Same-model leave-dataset-out transfer on the matched internal-probe
subsets. The target dataset supplies no labels, normalization statistics, or
model-selection signal. The hidden MLP has 34k--38k parameters; WEP transfers
selected route identities and one fusion weight.}}
\label{{tab:hidden-mlp-transfer}}
\end{{table}}
"""


if __name__ == "__main__":
    main()
