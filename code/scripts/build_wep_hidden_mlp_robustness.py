#!/usr/bin/env python
"""Audit hidden-MLP seed and projection-width sensitivity on cached prefills."""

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
    parser.add_argument("--main-csv", default="outputs/main_results_12.csv")
    parser.add_argument("--hidden-root", default="runs/wep_all_layer_hidden_2k")
    parser.add_argument(
        "--grouped-report-dir",
        default="",
        help="Optional legacy report override; the default replays the final WEP report.",
    )
    parser.add_argument(
        "--wep-transfer-report",
        default="runs/wep_all_layer_hidden_mlp_transfer_final_v2/hidden_mlp_transfer.json",
    )
    parser.add_argument("--output-dir", default="runs/wep_hidden_mlp_robustness_v1")
    parser.add_argument(
        "--table-output",
        default="outputs/table_hidden_mlp_robustness.tex",
    )
    parser.add_argument("--dims-per-layer", default="4,8,16")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--max-workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()

    dims = [int(value) for value in args.dims_per_layer.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    cells = _load_cells(args)
    if any(dim <= 0 or dim > cell["stored_dim_per_layer"] for dim in dims for cell in cells):
        raise ValueError("Each requested projection width must fit every cached cell")

    global _CELLS
    _CELLS = cells
    oof_jobs = [(index, dim, seed) for index in range(len(cells)) for dim in dims for seed in seeds]
    transfer_jobs = [(index, dim, seed) for index in range(len(cells)) for dim in dims for seed in seeds]
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.max_workers)), initializer=_init_worker, initargs=(cells,)
    ) as pool:
        oof_rows = list(pool.map(_oof_job, oof_jobs))
        transfer_rows = list(pool.map(_transfer_job, transfer_jobs))

    wep_transfer = json.loads((ROOT / args.wep_transfer_report).read_text(encoding="utf-8"))
    payload = {
        "protocol": {
            "folds": 5,
            "fold_assignment": "frozen image-group folds from the WEP cell report",
            "mlp_seeds": seeds,
            "dims_per_layer": dims,
            "architecture": [64, 16, 1],
            "target_labels_used_in_transfer": False,
            "num_workers": int(args.max_workers),
        },
        "cells": [_cell_metadata(cell) for cell in cells],
        "in_domain_rows": oof_rows,
        "transfer_rows": transfer_rows,
        "summary": _summarize(cells, oof_rows, transfer_rows, wep_transfer, dims, seeds),
    }
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "hidden_mlp_robustness.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "hidden_mlp_robustness.md").write_text(_markdown(payload), encoding="utf-8")
    table = ROOT / args.table_output
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(_latex(payload), encoding="utf-8")
    print(output / "hidden_mlp_robustness.md")
    print(table)


def _init_worker(cells: list[dict[str, Any]]) -> None:
    global _CELLS
    _CELLS = cells


def _read_metadata(path: str | Path) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("sample_id", ""))
            if sample_id:
                metadata[sample_id] = {
                    "image": str(record.get("image_id") or record.get("image") or ""),
                    "question": str(record.get("question") or ""),
                    "relation": str(record.get("relation") or record.get("base_relation") or ""),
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
        hidden_path = ROOT / args.hidden_root / _hidden_filename(row)
        hidden_rows = _add_image_groups(read_feature_rows(hidden_path), metadata)
        aligned_hidden = []
        aligned_score = []
        for hidden in hidden_rows:
            score = score_by_id.get(str(hidden["sample_id"]))
            if score is None:
                raise ValueError(f"Missing frozen WEP score for {row['name']}:{hidden['sample_id']}")
            aligned_hidden.append(hidden)
            aligned_score.append(score)
        raw, layers, stored_dim = _hidden_tensor(aligned_hidden)
        cells.append(
            {
                "name": row["name"],
                "model": row["model_key"],
                "dataset": row["dataset_key"],
                "labels": np.asarray([int(item["error"]) for item in aligned_score], dtype=np.int64),
                "confidence": np.asarray(
                    [float(item["confidence"]) for item in aligned_score], dtype=np.float64
                ),
                "wep": np.asarray(
                    [float(item["ensemble_fused"]) for item in aligned_score], dtype=np.float64
                ),
                "image_groups": [str(item["image_group"]) for item in aligned_hidden],
                "fold_seed": int(grouped.get("seed", 0)),
                "hidden": raw,
                "num_layers": layers,
                "stored_dim_per_layer": stored_dim,
                "features": str(hidden_path.relative_to(ROOT)),
            }
        )
        print(f"[hidden-robustness] loaded {row['name']} n={len(aligned_hidden)}", flush=True)
    return cells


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


def _hidden_tensor(rows: list[dict[str, Any]]):
    layer_counts = {len(row.get("hidden_probe_layers", [])) for row in rows}
    dims = {int(row.get("hidden_probe_dim_per_layer", 0)) for row in rows}
    if len(layer_counts) != 1 or len(dims) != 1 or not rows:
        raise ValueError("Inconsistent cached hidden projection metadata")
    layers = layer_counts.pop()
    per_layer = dims.pop()
    values = np.asarray(
        [row.get("hidden_probe_features", []) for row in rows], dtype=np.float32
    )
    if values.shape != (len(rows), layers * per_layer):
        raise ValueError(f"Malformed hidden tensor shape: {values.shape}")
    return values.reshape(len(rows), layers, per_layer), layers, per_layer


def _features(cell: dict[str, Any], dim: int) -> np.ndarray:
    hidden = cell["hidden"][:, :, :dim].transpose(0, 2, 1).reshape(len(cell["labels"]), -1)
    return np.column_stack([cell["confidence"], hidden]).astype(np.float64, copy=False)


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
    metrics = _metrics(labels, scores)
    return {"cell": cell["name"], "dim_per_layer": dim, "seed": seed, **metrics}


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
        "dim_per_layer": dim,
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
        "stored_dim_per_layer": cell["stored_dim_per_layer"],
        "features": cell["features"],
    }


def _summarize(cells, oof_rows, transfer_rows, wep_transfer, dims, seeds):
    transfer_by_cell = {row["target"]: row["wep_transfer"] for row in wep_transfer["rows"]}
    wep_ap = mean(average_precision(c["labels"].tolist(), c["wep"].tolist()) for c in cells)
    wep_auroc = mean(roc_auc(c["labels"].tolist(), c["wep"].tolist()) for c in cells)
    wep_aurc = mean(aurc(c["labels"].tolist(), c["wep"].tolist()) for c in cells)
    output = {
        "wep_in_domain": {"ap": wep_ap, "auroc": wep_auroc, "aurc": wep_aurc},
        "wep_transfer": {
            "ap": mean(float(row["transfer_ap"]) for row in transfer_by_cell.values()),
            "ap_delta": mean(float(row["ap_delta"]) for row in transfer_by_cell.values()),
            "positive": sum(float(row["ap_delta"]) > 0 for row in transfer_by_cell.values()),
        },
        "dimensions": [],
    }
    for dim in dims:
        in_dim = [row for row in oof_rows if row["dim_per_layer"] == dim]
        tr_dim = [row for row in transfer_rows if row["dim_per_layer"] == dim]
        seed_in = [
            {
                "seed": seed,
                **{
                    metric: mean(row[metric] for row in in_dim if row["seed"] == seed)
                    for metric in ("ap", "auroc", "aurc")
                },
            }
            for seed in seeds
        ]
        seed_tr = [
            {
                "seed": seed,
                "ap": mean(row["ap"] for row in tr_dim if row["seed"] == seed),
                "ap_delta": mean(row["ap_delta"] for row in tr_dim if row["seed"] == seed),
            }
            for seed in seeds
        ]
        cell_mean = {
            cell["name"]: mean(
                row["ap"] for row in in_dim if row["cell"] == cell["name"]
            )
            for cell in cells
        }
        transfer_cell_delta = {
            cell["name"]: mean(
                row["ap_delta"] for row in tr_dim if row["cell"] == cell["name"]
            )
            for cell in cells
        }
        parameter_counts = sorted(
            {_mlp_parameter_count(cell["num_layers"] * dim + 1) for cell in cells}
        )
        output["dimensions"].append(
            {
                "dim_per_layer": dim,
                "feature_dimensions": sorted({cell["num_layers"] * dim for cell in cells}),
                "parameter_counts": parameter_counts,
                "in_domain": _seed_summary(seed_in, ("ap", "auroc", "aurc")),
                "in_domain_seed_rows": seed_in,
                "wep_ap_win_cells": sum(
                    average_precision(cell["labels"].tolist(), cell["wep"].tolist())
                    > cell_mean[cell["name"]]
                    for cell in cells
                ),
                "transfer": _seed_summary(seed_tr, ("ap", "ap_delta")),
                "transfer_seed_rows": seed_tr,
                "transfer_positive_cells": sum(value > 0 for value in transfer_cell_delta.values()),
            }
        )
    return output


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
        "# Hidden-MLP Seed and Projection Sensitivity",
        "",
        "Five MLP fitting seeds reuse fixed image-group folds and cached prefill projections.",
        "",
        "| Dim/layer | Parameters | In-domain AP | AUROC | AURC | WEP AP wins | Transfer delta AP | Positive targets |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["dimensions"]:
        params = row["parameter_counts"]
        lines.append(
            f"| {row['dim_per_layer']} | {params[0]:,}--{params[-1]:,} | "
            f"{_pm(row['in_domain']['ap'])} | {_pm(row['in_domain']['auroc'])} | "
            f"{_pm(row['in_domain']['aurc'])} | {row['wep_ap_win_cells']}/12 | "
            f"{_pm(row['transfer']['ap_delta'])} | {row['transfer_positive_cells']}/12 |"
        )
    lines.append(
        f"| WEP | sparse routes | {summary['wep_in_domain']['ap']:.3f} | "
        f"{summary['wep_in_domain']['auroc']:.3f} | {summary['wep_in_domain']['aurc']:.3f} | -- | "
        f"{summary['wep_transfer']['ap_delta']:+.3f} | {summary['wep_transfer']['positive']}/12 |"
    )
    return "\n".join(lines) + "\n"


def _pm(row):
    return f"{row['mean']:.3f} +/- {row['std']:.3f}"


def _latex(payload):
    summary = payload["summary"]
    lines = []
    for row in summary["dimensions"]:
        params = row["parameter_counts"]
        lines.append(
            f"MLP, {row['dim_per_layer']}/layer & {params[0] / 1000:.1f}--{params[-1] / 1000:.1f}k & "
            f"${_latex_pm(row['in_domain']['ap'])}$ & {row['wep_ap_win_cells']}/12 & "
            f"${_latex_pm(row['transfer']['ap_delta'], signed=True)}$ & "
            f"{row['transfer_positive_cells']}/12 \\\\"
        )
    lines.append(
        f"WEP & sparse & {summary['wep_in_domain']['ap']:.3f} & -- & "
        f"{summary['wep_transfer']['ap_delta']:+.3f} & {summary['wep_transfer']['positive']}/12 \\\\"
    )
    body = "\n".join(lines)
    return rf"""\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{lrrrrr}}
\toprule
Detector & Params & In-domain AP & WEP wins & Transfer $\Delta$AP & Pos. \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Hidden-MLP robustness over five fitting seeds with fixed image-group
folds. MLP entries vary the number of cached label-independent projections per
decoder layer; values are macro mean $\pm$ standard deviation across seeds.
Transfer trains on the other three datasets from the same backbone without
target labels and is evaluated on the same deterministic per-cell subsets.
``WEP wins'' compares WEP AP with each cell's seed-mean MLP AP.}}
\label{{tab:hidden-mlp-robustness}}
\end{{table*}}
"""


def _latex_pm(row, *, signed=False):
    prefix = "+" if signed and row["mean"] >= 0 else ""
    return f"{prefix}{row['mean']:.3f}\\pm{row['std']:.3f}"


if __name__ == "__main__":
    main()
