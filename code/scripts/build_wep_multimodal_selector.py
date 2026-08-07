#!/usr/bin/env python
"""Evaluate a generic image-question-decision selector on cached prefills."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import replay_evidence_ensemble_portfolio
from recap.qwdc_matched_budget_baselines import _fit_mlp
from recap.qwdc_witness_route import _fold_bucket, read_feature_rows


METADATA_PATHS = {
    "amber": ROOT / "runs/fwep_qwen_full/amber_formula_scores.jsonl",
    "causal": ROOT / "runs/fwep_qwen_full/causal_formula_scores.jsonl",
    "vsr": ROOT / "runs/wep_formula_frozen_v1/scores/qwen_vsr_formula_scores.jsonl",
    "hallusion": ROOT / "runs/fwep_qwen_full/hallusion_formula_scores.jsonl",
}

_CELLS: list[dict[str, Any]] = []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main-csv", default="outputs/main_results_12.csv"
    )
    parser.add_argument("--feature-root", default="runs/wep_multimodal_selector_v1")
    parser.add_argument(
        "--grouped-report-dir",
        default="",
        help="Optional legacy report override; the default replays the final WEP report.",
    )
    parser.add_argument(
        "--wep-transfer-report",
        default="runs/wep_all_layer_hidden_mlp_transfer_final_v2/hidden_mlp_transfer.json",
    )
    parser.add_argument(
        "--decision-report",
        default="runs/wep_hidden_mlp_robustness_final_v2/hidden_mlp_robustness.json",
    )
    parser.add_argument("--output-dir", default="runs/wep_multimodal_selector_analysis_v1")
    parser.add_argument(
        "--table-output",
        default="outputs/table_multimodal_selector.tex",
    )
    parser.add_argument("--dims-per-stream", default="4,6,8")
    parser.add_argument("--primary-dim", type=int, default=6)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--max-workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()

    dims = [int(value) for value in args.dims_per_stream.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if args.primary_dim not in dims:
        raise ValueError("primary-dim must be included in dims-per-stream")
    cells = _load_cells(args)
    if any(dim <= 0 or dim > cell["stored_dim_per_stream"] for dim in dims for cell in cells):
        raise ValueError("Each requested stream width must fit every cached cell")

    global _CELLS
    _CELLS = cells
    jobs = [(index, dim, seed) for index in range(len(cells)) for dim in dims for seed in seeds]
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.max_workers)), initializer=_init_worker, initargs=(cells,)
    ) as pool:
        in_domain_rows = list(pool.map(_oof_job, jobs))
        transfer_rows = list(pool.map(_transfer_job, jobs))

    wep_transfer = json.loads((ROOT / args.wep_transfer_report).read_text(encoding="utf-8"))
    decision_report = json.loads((ROOT / args.decision_report).read_text(encoding="utf-8"))
    summary = _summarize(
        cells,
        in_domain_rows,
        transfer_rows,
        wep_transfer,
        decision_report,
        dims,
        seeds,
        primary_dim=int(args.primary_dim),
    )
    payload = {
        "protocol": {
            "features": "fixed label-independent pooled image, pooled question, and decision-state projections",
            "stream_order": ["image", "question", "decision"],
            "folds": 5,
            "fold_assignment": "frozen image-group folds from each WEP cell report",
            "architecture": [64, 16, 1],
            "dims_per_stream": dims,
            "primary_dim_per_stream": int(args.primary_dim),
            "primary_dim_registered_before_evaluation": True,
            "seeds": seeds,
            "target_labels_used_in_transfer": False,
        },
        "cells": [_cell_metadata(cell) for cell in cells],
        "in_domain_rows": in_domain_rows,
        "transfer_rows": transfer_rows,
        "summary": summary,
    }
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "multimodal_selector.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "multimodal_selector.md").write_text(_markdown(payload), encoding="utf-8")
    table = ROOT / args.table_output
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(_latex(payload), encoding="utf-8")
    print(output / "multimodal_selector.md")
    print(table)


def _init_worker(cells: list[dict[str, Any]]) -> None:
    global _CELLS
    _CELLS = cells


def _read_metadata(path: str | Path) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("sample_id", ""))
            if sample_id:
                metadata[sample_id] = {
                    "image": str(record.get("image_id") or record.get("image") or "")
                }
    return metadata


def _load_cells(args) -> list[dict[str, Any]]:
    rows = list(csv.DictReader((ROOT / args.main_csv).open(encoding="utf-8")))
    cells = []
    for row in rows:
        original = json.loads((ROOT / row["report"]).read_text(encoding="utf-8"))
        if args.grouped_report_dir:
            grouped = json.loads(
                (
                    ROOT
                    / args.grouped_report_dir
                    / f"{row['model_key']}_{row['dataset_key']}.json"
                ).read_text(encoding="utf-8")
            )
            grouped = grouped.get("variants", {}).get("full", grouped)
        else:
            grouped = original
        metadata = _read_metadata(METADATA_PATHS[row["dataset_key"]])
        base_rows = _add_image_groups(read_feature_rows(ROOT / original["features"]), metadata)
        score_rows = replay_evidence_ensemble_portfolio(
            base_rows, grouped, seed=int(grouped.get("seed", 0))
        )
        score_by_id = {str(item["sample_id"]): item for item in score_rows}
        feature_path = ROOT / args.feature_root / _feature_filename(row)
        feature_rows = _add_image_groups(read_feature_rows(feature_path), metadata)
        aligned_features = []
        aligned_scores = []
        for feature in feature_rows:
            score = score_by_id.get(str(feature["sample_id"]))
            if score is None:
                raise ValueError(f"Missing WEP score for {row['name']}:{feature['sample_id']}")
            aligned_features.append(feature)
            aligned_scores.append(score)
        decision, context, layers, stored_dim = _multimodal_tensors(aligned_features)
        cells.append(
            {
                "name": row["name"],
                "model": row["model_key"],
                "dataset": row["dataset_key"],
                "labels": np.asarray(
                    [int(item["error"]) for item in aligned_scores], dtype=np.int64
                ),
                "confidence": np.asarray(
                    [float(item["confidence"]) for item in aligned_scores], dtype=np.float64
                ),
                "wep": np.asarray(
                    [float(item["ensemble_fused"]) for item in aligned_scores], dtype=np.float64
                ),
                "image_groups": [str(item["image_group"]) for item in aligned_features],
                "fold_seed": int(grouped.get("seed", 0)),
                "decision": decision,
                "context": context,
                "num_layers": layers,
                "stored_dim_per_stream": stored_dim,
                "features": str(feature_path.relative_to(ROOT)),
            }
        )
        print(f"[multimodal-selector] loaded {row['name']} n={len(aligned_features)}", flush=True)
    return cells


def _add_image_groups(rows, metadata):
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


def _feature_filename(row: dict[str, str]) -> str:
    model = row["model"].lower().replace("-", "_")
    dataset = row["dataset"].lower().replace("-", "_")
    return f"{model}_{dataset}_hidden_features.jsonl"


def _multimodal_tensors(rows: list[dict[str, Any]]):
    if not rows:
        raise ValueError("No multimodal selector rows")
    layer_counts = {len(row.get("hidden_probe_layers", [])) for row in rows}
    dims = {int(row.get("hidden_probe_dim_per_layer", 0)) for row in rows}
    streams = {tuple(row.get("hidden_probe_context_streams", [])) for row in rows}
    if len(layer_counts) != 1 or len(dims) != 1 or streams != {("image", "question")}:
        raise ValueError("Inconsistent multimodal projection metadata")
    layers = layer_counts.pop()
    dim = dims.pop()
    decision = np.asarray(
        [row.get("hidden_probe_features", []) for row in rows], dtype=np.float32
    )
    context = np.asarray(
        [row.get("hidden_probe_context_features", []) for row in rows], dtype=np.float32
    )
    if decision.shape != (len(rows), layers * dim):
        raise ValueError(f"Malformed decision tensor shape: {decision.shape}")
    if context.shape != (len(rows), layers * 2 * dim):
        raise ValueError(f"Malformed context tensor shape: {context.shape}")
    return (
        decision.reshape(len(rows), layers, dim),
        context.reshape(len(rows), layers, 2, dim),
        layers,
        dim,
    )


def _features(cell: dict[str, Any], dim: int) -> np.ndarray:
    image_question = cell["context"][:, :, :, :dim]
    decision = cell["decision"][:, :, None, :dim]
    multimodal = np.concatenate([image_question, decision], axis=2)
    multimodal = multimodal.transpose(0, 2, 3, 1).reshape(len(cell["labels"]), -1)
    return np.column_stack([cell["confidence"], multimodal]).astype(
        np.float64, copy=False
    )


def _oof_job(job):
    index, dim, seed = job
    cell = _CELLS[index]
    x = _features(cell, dim)
    labels = cell["labels"]
    scores = np.zeros(len(labels), dtype=np.float64)
    for fold in range(5):
        test = np.asarray(
            [
                i
                for i, group in enumerate(cell["image_groups"])
                if _fold_bucket(group, seed=cell["fold_seed"], folds=5) == fold
            ],
            dtype=np.int64,
        )
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test] = False
        train = np.flatnonzero(train_mask)
        scores[test] = _fit_mlp(
            x[train], labels[train], x[test], seed=1009 * int(seed) + fold
        )
    return {"cell": cell["name"], "dim_per_stream": dim, "seed": seed, **_metrics(labels, scores)}


def _transfer_job(job):
    index, dim, seed = job
    target = _CELLS[index]
    sources = [
        cell
        for cell in _CELLS
        if cell["model"] == target["model"] and cell["dataset"] != target["dataset"]
    ]
    train_x = np.concatenate([_features(cell, dim) for cell in sources], axis=0)
    train_y = np.concatenate([cell["labels"] for cell in sources], axis=0)
    scores = _fit_mlp(train_x, train_y, _features(target, dim), seed=int(seed))
    metrics = _metrics(target["labels"], scores)
    confidence_ap = average_precision(target["labels"].tolist(), target["confidence"].tolist())
    return {
        "cell": target["name"],
        "dim_per_stream": dim,
        "seed": seed,
        **metrics,
        "ap_delta": metrics["ap"] - confidence_ap,
    }


def _metrics(labels: np.ndarray, scores: np.ndarray):
    y = labels.tolist()
    s = scores.tolist()
    return {"ap": average_precision(y, s), "auroc": roc_auc(y, s), "aurc": aurc(y, s)}


def _cell_metadata(cell):
    return {
        "name": cell["name"],
        "model": cell["model"],
        "dataset": cell["dataset"],
        "num_samples": len(cell["labels"]),
        "num_layers": cell["num_layers"],
        "stored_dim_per_stream": cell["stored_dim_per_stream"],
        "features": cell["features"],
    }


def _summarize(
    cells,
    in_rows,
    transfer_rows,
    wep_transfer,
    decision_report,
    dims,
    seeds,
    *,
    primary_dim,
):
    transfer_by_cell = {row["target"]: row["wep_transfer"] for row in wep_transfer["rows"]}
    decision_16 = next(
        row for row in decision_report["summary"]["dimensions"] if row["dim_per_layer"] == 16
    )
    summary = {
        "confidence": {
            "ap": mean(average_precision(c["labels"].tolist(), c["confidence"].tolist()) for c in cells)
        },
        "wep_in_domain": {
            "ap": mean(average_precision(c["labels"].tolist(), c["wep"].tolist()) for c in cells),
            "auroc": mean(roc_auc(c["labels"].tolist(), c["wep"].tolist()) for c in cells),
            "aurc": mean(aurc(c["labels"].tolist(), c["wep"].tolist()) for c in cells),
        },
        "wep_transfer": {
            "ap_delta": mean(float(row["ap_delta"]) for row in transfer_by_cell.values()),
            "positive": sum(float(row["ap_delta"]) > 0 for row in transfer_by_cell.values()),
        },
        "decision_selector": {
            "dim_per_layer": 16,
            "parameter_counts": decision_16["parameter_counts"],
            "in_domain": decision_16["in_domain"],
            "transfer": decision_16["transfer"],
            "transfer_positive_cells": decision_16["transfer_positive_cells"],
        },
        "primary_dim_per_stream": primary_dim,
        "dimensions": [],
    }
    for dim in dims:
        current_in = [row for row in in_rows if row["dim_per_stream"] == dim]
        current_transfer = [row for row in transfer_rows if row["dim_per_stream"] == dim]
        seed_in = [
            {
                "seed": seed,
                **{
                    metric: mean(row[metric] for row in current_in if row["seed"] == seed)
                    for metric in ("ap", "auroc", "aurc")
                },
            }
            for seed in seeds
        ]
        seed_transfer = [
            {
                "seed": seed,
                "ap": mean(row["ap"] for row in current_transfer if row["seed"] == seed),
                "ap_delta": mean(
                    row["ap_delta"] for row in current_transfer if row["seed"] == seed
                ),
            }
            for seed in seeds
        ]
        cell_mean = {
            cell["name"]: mean(
                row["ap"] for row in current_in if row["cell"] == cell["name"]
            )
            for cell in cells
        }
        transfer_cell_delta = {
            cell["name"]: mean(
                row["ap_delta"]
                for row in current_transfer
                if row["cell"] == cell["name"]
            )
            for cell in cells
        }
        summary["dimensions"].append(
            {
                "dim_per_stream": dim,
                "feature_dimensions": sorted({cell["num_layers"] * dim * 3 for cell in cells}),
                "parameter_counts": sorted(
                    {_mlp_parameter_count(cell["num_layers"] * dim * 3 + 1) for cell in cells}
                ),
                "in_domain": _seed_summary(seed_in, ("ap", "auroc", "aurc")),
                "wep_ap_win_cells": sum(
                    average_precision(cell["labels"].tolist(), cell["wep"].tolist())
                    > cell_mean[cell["name"]]
                    for cell in cells
                ),
                "transfer": _seed_summary(seed_transfer, ("ap", "ap_delta")),
                "transfer_positive_cells": sum(value > 0 for value in transfer_cell_delta.values()),
            }
        )
    return summary


def _seed_summary(rows, metrics):
    return {
        metric: {
            "mean": mean(row[metric] for row in rows),
            "std": pstdev(row[metric] for row in rows),
            "min": min(row[metric] for row in rows),
            "max": max(row[metric] for row in rows),
        }
        for metric in metrics
    }


def _mlp_parameter_count(input_dim: int) -> int:
    return (input_dim + 1) * 64 + (64 + 1) * 16 + (16 + 1)


def _markdown(payload):
    summary = payload["summary"]
    lines = [
        "# Matched-Budget Multimodal Correctness Selector",
        "",
        "The primary selector uses six fixed coordinates per stream and layer. Width 4/8 are sensitivity checks, not test-selected variants.",
        "",
        "| Selector | Parameters | In-domain AP | AUROC | AURC | WEP AP wins | Transfer delta AP | Positive targets |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    decision = summary["decision_selector"]
    lines.append(
        f"| Decision-only, 16/layer | {_range(decision['parameter_counts'])} | "
        f"{_pm(decision['in_domain']['ap'])} | {_pm(decision['in_domain']['auroc'])} | "
        f"{_pm(decision['in_domain']['aurc'])} | 8/12 | "
        f"{_pm(decision['transfer']['ap_delta'], signed=True)} | {decision['transfer_positive_cells']}/12 |"
    )
    for row in summary["dimensions"]:
        marker = " (primary)" if row["dim_per_stream"] == summary["primary_dim_per_stream"] else ""
        lines.append(
            f"| Image+question+decision, {row['dim_per_stream']}/stream{marker} | "
            f"{_range(row['parameter_counts'])} | {_pm(row['in_domain']['ap'])} | "
            f"{_pm(row['in_domain']['auroc'])} | {_pm(row['in_domain']['aurc'])} | "
            f"{row['wep_ap_win_cells']}/12 | {_pm(row['transfer']['ap_delta'], signed=True)} | "
            f"{row['transfer_positive_cells']}/12 |"
        )
    lines.append(
        f"| WEP | sparse | {summary['wep_in_domain']['ap']:.3f} | "
        f"{summary['wep_in_domain']['auroc']:.3f} | {summary['wep_in_domain']['aurc']:.3f} | -- | "
        f"{summary['wep_transfer']['ap_delta']:+.3f} | {summary['wep_transfer']['positive']}/12 |"
    )
    return "\n".join(lines) + "\n"


def _latex(payload):
    summary = payload["summary"]
    primary = next(
        row
        for row in summary["dimensions"]
        if row["dim_per_stream"] == summary["primary_dim_per_stream"]
    )
    decision = summary["decision_selector"]
    return rf"""\begin{{table}}[t]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{lrrr}}
\toprule
Detector & ID AP & Transfer $\Delta$AP & Pos. \\
\midrule
Confidence margin & {summary['confidence']['ap']:.3f} & +0.000 & -- \\
Decision-state MLP & ${_latex_pm(decision['in_domain']['ap'])}$ & ${_latex_pm(decision['transfer']['ap_delta'], signed=True)}$ & {decision['transfer_positive_cells']}/12 \\
Multimodal MLP & ${_latex_pm(primary['in_domain']['ap'])}$ & ${_latex_pm(primary['transfer']['ap_delta'], signed=True)}$ & {primary['transfer_positive_cells']}/12 \\
WEP & {summary['wep_in_domain']['ap']:.3f} & {summary['wep_transfer']['ap_delta']:+.3f} & {summary['wep_transfer']['positive']}/12 \\
\bottomrule
\end{{tabular}}
\caption{{Matched-budget learned-selector comparison on the same cached subsets.
The generic multimodal selector concatenates fixed label-independent pooled image,
pooled question, and decision-state projections with confidence; it uses six
coordinates per stream and layer. Values are macro mean $\pm$ standard
deviation over five fitting seeds. Transfer uses no target labels.}}
\label{{tab:multimodal-selector}}
\end{{table}}
"""


def _pm(row, *, signed=False):
    prefix = "+" if signed and row["mean"] >= 0 else ""
    return f"{prefix}{row['mean']:.3f} +/- {row['std']:.3f}"


def _latex_pm(row, *, signed=False):
    prefix = "+" if signed and row["mean"] >= 0 else ""
    return f"{prefix}{row['mean']:.3f}\\pm{row['std']:.3f}"


def _range(values):
    return f"{min(values):,}--{max(values):,}"


def _range_latex(values):
    return f"{min(values) / 1000:.1f}--{max(values) / 1000:.1f}k"


if __name__ == "__main__":
    main()
