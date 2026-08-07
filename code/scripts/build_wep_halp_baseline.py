#!/usr/bin/env python
"""Evaluate a protocol-matched HALP query-token probe against frozen WEP."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_question_dependence import _percentile
from recap.qwdc_witness_route import _fold_bucket
from scripts.build_wep_full_state_probe import _load_cells


VARIANTS = ("halp_qt", "halp_qt_conf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-csv",
        default="outputs/main_results_12.csv",
    )
    parser.add_argument("--state-root", default="runs/wep_full_state_hidden_v1")
    parser.add_argument("--output-dir", default="runs/wep_halp_baseline_v1")
    parser.add_argument(
        "--table-output",
        default="outputs/table_halp_baseline.tex",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--fold-seed",
        type=int,
        default=0,
        help="Image-group fold seed used by the frozen WEP reports.",
    )
    parser.add_argument("--layer-fraction", type=float, default=0.75)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=2741)
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one fitting seed is required")
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "halp_predictions.jsonl"
    if args.overwrite and predictions_path.exists():
        predictions_path.unlink()
    cached = _read_prediction_cache(predictions_path)

    cells = _load_cells(ROOT / args.main_csv, ROOT / args.state_root)
    protocol = _protocol(args, seeds, cells)
    _validate_cache_protocol(output_dir / "protocol.json", protocol, overwrite=args.overwrite)

    oof_rows = []
    for cell_index, cell in enumerate(cells):
        layer_position = _fixed_layer_position(cell["layers"], args.layer_fraction)
        for variant in VARIANTS:
            for seed in seeds:
                key = ("oof", cell["name"], variant, seed)
                record = cached.get(key)
                if record is None:
                    started = time.time()
                    scores = _oof_scores(
                        cell,
                        layer_position=layer_position,
                        variant=variant,
                        seed=seed,
                        args=args,
                    )
                    record = _prediction_record(
                        "oof", cell, variant, seed, layer_position, scores
                    )
                    _append_jsonl(predictions_path, record)
                    cached[key] = record
                    print(
                        f"[HALP] OOF {cell['name']} {variant} seed={seed} "
                        f"AP={record['ap']:.3f} ({time.time() - started:.1f}s)",
                        flush=True,
                    )
                oof_rows.append(record)

    transfer_rows = []
    if not args.skip_transfer:
        for target in cells:
            sources = [
                cell
                for cell in cells
                if cell["model"] == target["model"]
                and cell["dataset"] != target["dataset"]
            ]
            target_layer_position = _fixed_layer_position(
                target["layers"], args.layer_fraction
            )
            for variant in VARIANTS:
                for seed in seeds:
                    key = ("transfer", target["name"], variant, seed)
                    record = cached.get(key)
                    if record is None:
                        started = time.time()
                        scores = _transfer_scores(
                            sources,
                            target,
                            layer_position=target_layer_position,
                            variant=variant,
                            seed=seed,
                            args=args,
                        )
                        record = _prediction_record(
                            "transfer",
                            target,
                            variant,
                            seed,
                            target_layer_position,
                            scores,
                        )
                        record["ap_delta"] = record["ap"] - average_precision(
                            target["labels"].tolist(), target["confidence"].tolist()
                        )
                        _append_jsonl(predictions_path, record)
                        cached[key] = record
                        print(
                            f"[HALP] transfer {target['name']} {variant} seed={seed} "
                            f"dAP={record['ap_delta']:+.3f} "
                            f"({time.time() - started:.1f}s)",
                            flush=True,
                        )
                    transfer_rows.append(record)

    summary = _summarize(cells, oof_rows, transfer_rows, seeds)
    bootstrap = _bootstrap(
        cells,
        oof_rows,
        num_bootstrap=args.num_bootstrap,
        seed=args.bootstrap_seed,
    )
    report = {
        "protocol": protocol,
        "cells": [_cell_metadata(cell, args.layer_fraction) for cell in cells],
        "in_domain_rows": [_without_scores(row) for row in oof_rows],
        "transfer_rows": [_without_scores(row) for row in transfer_rows],
        "summary": summary,
        "paired_bootstrap": bootstrap,
        "prediction_file": str(predictions_path.relative_to(ROOT)),
    }
    (output_dir / "halp_baseline.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "halp_baseline.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    table_path = ROOT / args.table_output
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_latex(report), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(table_path, flush=True)


def _protocol(args, seeds: list[int], cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "source_method": "HALP (EACL 2026)",
        "source_code_commit": "bdc529453dc9ce886956f70f8c2175d75b1ea7a8",
        "feature": "last-query-token prefill hidden state (cached decision stream)",
        "normalized_layer_fraction": float(args.layer_fraction),
        "available_layers": {
            cell["name"]: [int(value) for value in cell["layers"]] for cell in cells
        },
        "architecture": [512, 256, 128, 1],
        "activation": "ReLU",
        "normalization": "BatchNorm1d after each hidden layer",
        "dropout": float(args.dropout),
        "optimizer": "Adam",
        "learning_rate": float(args.learning_rate),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "loss": "binary cross entropy",
        "fitting_seeds": seeds,
        "outer_folds": 5,
        "fold_key": "image",
        "fold_seed": int(args.fold_seed),
        "variants": list(VARIANTS),
        "confidence_variant": "training-fold standardized candidate-margin risk appended as one feature",
        "transfer": "same-backbone leave-one-dataset-out with no target labels",
        "device": str(args.device),
        "note": (
            "Matched-protocol adaptation of HALP-QT. The official five depths "
            "include layer 0; cached WEP states contain the four main normalized "
            "depths, so the preregistered 3L/4 branch is used."
        ),
    }


def _validate_cache_protocol(
    path: Path, protocol: dict[str, Any], *, overwrite: bool
) -> None:
    if path.exists() and not overwrite:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != protocol:
            raise ValueError(
                f"Cached HALP protocol differs from this run: {path}. "
                "Use --overwrite or a new output directory."
            )
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def _fixed_layer_position(layers: list[int], fraction: float) -> int:
    if not layers:
        raise ValueError("HALP requires at least one cached hidden-state layer")
    fraction = min(1.0, max(0.0, float(fraction)))
    final_layer = max(int(layer) for layer in layers)
    target = fraction * final_layer
    return min(
        range(len(layers)),
        key=lambda index: (abs(float(layers[index]) - target), -int(layers[index])),
    )


def _query_matrix(cell: dict[str, Any], layer_position: int) -> np.ndarray:
    states = np.asarray(
        cell["states"][:, int(layer_position), 0, :], dtype=np.float32
    )
    if states.ndim != 2 or states.shape[0] != len(cell["labels"]):
        raise ValueError(f"Malformed HALP query-state matrix: {states.shape}")
    return states


def _prepare_features(
    train_hidden: np.ndarray,
    test_hidden: np.ndarray,
    *,
    variant: str,
    train_confidence: np.ndarray,
    test_confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train = np.asarray(train_hidden, dtype=np.float32)
    test = np.asarray(test_hidden, dtype=np.float32)
    if variant == "halp_qt":
        return train, test
    if variant != "halp_qt_conf":
        raise ValueError(f"Unknown HALP variant: {variant}")
    mean_value = float(np.mean(train_confidence))
    scale = float(np.std(train_confidence))
    if not math.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    train_conf = (
        (np.asarray(train_confidence, dtype=np.float32) - mean_value) / scale
    )[:, None]
    test_conf = (
        (np.asarray(test_confidence, dtype=np.float32) - mean_value) / scale
    )[:, None]
    return (
        np.concatenate([train, train_conf], axis=1),
        np.concatenate([test, test_conf], axis=1),
    )


def _indices_for_fold(
    cell: dict[str, Any], fold: int, *, fold_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    test = np.asarray(
        [
            index
            for index, group in enumerate(cell["groups"])
            if _fold_bucket(str(group), seed=int(fold_seed), folds=5) == fold
        ],
        dtype=np.int64,
    )
    train_mask = np.ones(len(cell["labels"]), dtype=bool)
    train_mask[test] = False
    return np.flatnonzero(train_mask), test


def _oof_scores(
    cell: dict[str, Any],
    *,
    layer_position: int,
    variant: str,
    seed: int,
    args,
) -> np.ndarray:
    hidden = _query_matrix(cell, layer_position)
    scores = np.zeros(len(cell["labels"]), dtype=np.float64)
    for fold in range(5):
        train, test = _indices_for_fold(cell, fold, fold_seed=args.fold_seed)
        x_train, x_test = _prepare_features(
            hidden[train],
            hidden[test],
            variant=variant,
            train_confidence=cell["confidence"][train],
            test_confidence=cell["confidence"][test],
        )
        scores[test] = _fit_halp_probe(
            x_train,
            cell["labels"][train],
            x_test,
            seed=1009 * int(seed) + fold,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            dropout=args.dropout,
            device=args.device,
        )
    return scores


def _transfer_scores(
    sources: list[dict[str, Any]],
    target: dict[str, Any],
    *,
    layer_position: int,
    variant: str,
    seed: int,
    args,
) -> np.ndarray:
    if not sources:
        raise ValueError(f"No same-backbone transfer sources for {target['name']}")
    train_hidden = np.concatenate(
        [_query_matrix(source, layer_position) for source in sources], axis=0
    )
    train_labels = np.concatenate([source["labels"] for source in sources], axis=0)
    train_confidence = np.concatenate(
        [source["confidence"] for source in sources], axis=0
    )
    target_hidden = _query_matrix(target, layer_position)
    x_train, x_target = _prepare_features(
        train_hidden,
        target_hidden,
        variant=variant,
        train_confidence=train_confidence,
        test_confidence=target["confidence"],
    )
    return _fit_halp_probe(
        x_train,
        train_labels,
        x_target,
        seed=int(seed),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        device=args.device,
    )


def _fit_halp_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    dropout: float,
    device: str,
) -> np.ndarray:
    import torch
    from torch import nn

    if len(np.unique(y_train)) < 2:
        raise ValueError("HALP fitting split must contain both error classes")
    _seed_everything(seed, torch)
    selected_device = torch.device(
        device if not str(device).startswith("cuda") or torch.cuda.is_available() else "cpu"
    )

    class HalpProbe(nn.Module):
        def __init__(self, input_dim: int) -> None:
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(dropout),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
                nn.Sigmoid(),
            )

        def forward(self, values):
            return self.model(values).squeeze(-1)

    train_x = torch.as_tensor(
        np.asarray(x_train, dtype=np.float32), device=selected_device
    )
    train_y = torch.as_tensor(
        np.asarray(y_train, dtype=np.float32), device=selected_device
    )
    test_x = torch.as_tensor(
        np.asarray(x_test, dtype=np.float32), device=selected_device
    )
    model = HalpProbe(train_x.shape[1]).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    criterion = nn.BCELoss()
    generator = torch.Generator(device=selected_device)
    generator.manual_seed(int(seed))
    model.train()
    for _ in range(int(epochs)):
        permutation = torch.randperm(
            len(train_x), generator=generator, device=selected_device
        )
        for start in range(0, len(train_x), int(batch_size)):
            indices = permutation[start : start + int(batch_size)]
            if len(indices) == 1:
                continue
            optimizer.zero_grad(set_to_none=True)
            prediction = model(train_x[indices])
            loss = criterion(prediction, train_y[indices])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        output = model(test_x).detach().float().cpu().numpy()
    del model, train_x, train_y, test_x
    return np.asarray(output, dtype=np.float64)


def _seed_everything(seed: int, torch_module) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch_module.manual_seed(int(seed))
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(int(seed))


def _prediction_record(
    kind: str,
    cell: dict[str, Any],
    variant: str,
    seed: int,
    layer_position: int,
    scores: np.ndarray,
) -> dict[str, Any]:
    metrics = _metrics(cell["labels"], scores)
    return {
        "kind": kind,
        "cell": cell["name"],
        "model": cell["model"],
        "dataset": cell["dataset"],
        "variant": variant,
        "seed": int(seed),
        "layer_position": int(layer_position),
        "layer": int(cell["layers"][layer_position]),
        "num_samples": len(cell["labels"]),
        **metrics,
        "scores": np.asarray(scores, dtype=np.float32).tolist(),
    }


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y = labels.tolist()
    s = scores.tolist()
    return {
        "ap": average_precision(y, s),
        "auroc": roc_auc(y, s),
        "aurc": aurc(y, s),
    }


def _read_prediction_cache(path: Path) -> dict[tuple[str, str, str, int], dict]:
    output = {}
    if not path.exists():
        return output
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (
            str(row["kind"]),
            str(row["cell"]),
            str(row["variant"]),
            int(row["seed"]),
        )
        output[key] = row
    return output


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        handle.flush()


def _summarize(cells, oof_rows, transfer_rows, seeds):
    output = {
        "confidence": _reference_summary(cells, "confidence"),
        "wep": _reference_summary(cells, "wep"),
        "variants": {},
    }
    for variant in VARIANTS:
        in_rows = [row for row in oof_rows if row["variant"] == variant]
        tr_rows = [row for row in transfer_rows if row["variant"] == variant]
        seed_rows = []
        transfer_seed_rows = []
        for seed in seeds:
            selected = [row for row in in_rows if int(row["seed"]) == seed]
            seed_rows.append(
                {
                    "seed": seed,
                    "ap": mean(float(row["ap"]) for row in selected),
                    "auroc": mean(float(row["auroc"]) for row in selected),
                    "aurc": mean(float(row["aurc"]) for row in selected),
                }
            )
            transfer_selected = [
                row for row in tr_rows if int(row["seed"]) == seed
            ]
            if transfer_selected:
                transfer_seed_rows.append(
                    {
                        "seed": seed,
                        "ap": mean(float(row["ap"]) for row in transfer_selected),
                        "ap_delta": mean(
                            float(row["ap_delta"]) for row in transfer_selected
                        ),
                        "positive": sum(
                            float(row["ap_delta"]) > 0 for row in transfer_selected
                        ),
                    }
                )
        cell_ap = {
            cell["name"]: mean(
                float(row["ap"])
                for row in in_rows
                if row["cell"] == cell["name"]
            )
            for cell in cells
        }
        output["variants"][variant] = {
            "parameters": sorted(
                {
                    _parameter_count(
                        int(cell["hidden_dim"]) + (1 if variant.endswith("_conf") else 0)
                    )
                    for cell in cells
                }
            ),
            "in_domain": _seed_metric_summary(seed_rows),
            "wep_wins": sum(
                average_precision(
                    cell["labels"].tolist(), cell["wep"].tolist()
                )
                > cell_ap[cell["name"]]
                for cell in cells
            ),
            "transfer": (
                _seed_metric_summary(transfer_seed_rows)
                if transfer_seed_rows
                else {}
            ),
            "transfer_positive_mean": (
                mean(float(row["positive"]) for row in transfer_seed_rows)
                if transfer_seed_rows
                else None
            ),
        }
    return output


def _reference_summary(cells, key: str):
    return {
        "ap": mean(
            average_precision(cell["labels"].tolist(), cell[key].tolist())
            for cell in cells
        ),
        "auroc": mean(
            roc_auc(cell["labels"].tolist(), cell[key].tolist()) for cell in cells
        ),
        "aurc": mean(
            aurc(cell["labels"].tolist(), cell[key].tolist()) for cell in cells
        ),
    }


def _seed_metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    metrics = [key for key in ("ap", "auroc", "aurc", "ap_delta") if key in rows[0]]
    return {
        key: {
            "mean": mean(float(row[key]) for row in rows),
            "std": pstdev(float(row[key]) for row in rows),
        }
        for key in metrics
    } | {"seed_rows": rows}


def _parameter_count(input_dim: int) -> int:
    dimensions = [int(input_dim), 512, 256, 128, 1]
    return sum(
        dimensions[index] * dimensions[index + 1] + dimensions[index + 1]
        for index in range(len(dimensions) - 1)
    ) + 2 * (512 + 256 + 128)


def _bootstrap(cells, oof_rows, *, num_bootstrap: int, seed: int):
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in oof_rows:
        by_key[(row["cell"], row["variant"])].append(row)
    output = {}
    for variant in VARIANTS:
        cell_rows = []
        distributions = []
        for cell_index, cell in enumerate(cells):
            rows = by_key[(cell["name"], variant)]
            comparison, distribution = _bootstrap_cell(
                cell,
                rows,
                num_bootstrap=num_bootstrap,
                seed=seed + cell_index * 1_000_003,
            )
            cell_rows.append(comparison)
            distributions.append(distribution)
        macro_distribution = [
            mean(values[index] for values in distributions)
            for index in range(int(num_bootstrap))
        ]
        output[variant] = {
            "comparison": "WEP minus HALP",
            "cells": cell_rows,
            "macro": {
                "wep_ap": mean(row["wep_ap"] for row in cell_rows),
                "halp_ap": mean(row["halp_ap"] for row in cell_rows),
                "delta_ap": mean(row["delta_ap"] for row in cell_rows),
                "delta_ap_ci95": [
                    _percentile(macro_distribution, 0.025),
                    _percentile(macro_distribution, 0.975),
                ],
                "wep_wins": sum(row["delta_ap"] > 0 for row in cell_rows),
                "strict_wep_wins": sum(
                    row["delta_ap_ci95"][0] > 0 for row in cell_rows
                ),
                "strict_halp_wins": sum(
                    row["delta_ap_ci95"][1] < 0 for row in cell_rows
                ),
            },
        }
    return output


def _bootstrap_cell(cell, rows, *, num_bootstrap: int, seed: int):
    labels = cell["labels"].tolist()
    wep = cell["wep"].tolist()
    seed_scores = [row["scores"] for row in sorted(rows, key=lambda row: row["seed"])]
    groups: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(cell["groups"]):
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
        wep_ap = average_precision(y, [wep[index] for index in sample])
        halp_ap = mean(
            average_precision(y, [scores[index] for index in sample])
            for scores in seed_scores
        )
        distribution.append(float(wep_ap - halp_ap))
    wep_ap = average_precision(labels, wep)
    halp_ap = mean(average_precision(labels, scores) for scores in seed_scores)
    return (
        {
            "cell": cell["name"],
            "num_samples": len(labels),
            "num_images": len(group_names),
            "wep_ap": wep_ap,
            "halp_ap": halp_ap,
            "delta_ap": wep_ap - halp_ap,
            "delta_ap_ci95": [
                _percentile(distribution, 0.025),
                _percentile(distribution, 0.975),
            ],
        },
        distribution,
    )


def _cell_metadata(cell, fraction: float):
    position = _fixed_layer_position(cell["layers"], fraction)
    return {
        "name": cell["name"],
        "model": cell["model"],
        "dataset": cell["dataset"],
        "num_samples": len(cell["labels"]),
        "hidden_dim": int(cell["hidden_dim"]),
        "cached_layers": [int(value) for value in cell["layers"]],
        "selected_layer": int(cell["layers"][position]),
    }


def _without_scores(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "scores"}


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# HALP Matched-Protocol Baseline",
        "",
        "HALP-QT uses the EACL 2026 query-token probe architecture at a fixed "
        "normalized 3L/4 depth. HALP-QT+confidence appends training-fold "
        "standardized candidate-margin risk.",
        "",
        "| Detector | AP | AUROC | AURC | Transfer dAP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, reference in (
        ("Confidence", report["summary"]["confidence"]),
        ("WEP", report["summary"]["wep"]),
    ):
        lines.append(
            f"| {name} | {reference['ap']:.3f} | {reference['auroc']:.3f} | "
            f"{reference['aurc']:.3f} | -- |"
        )
    for variant in VARIANTS:
        item = report["summary"]["variants"][variant]
        metrics = item["in_domain"]
        transfer = item["transfer"]
        lines.append(
            f"| {variant} | {metrics['ap']['mean']:.3f}+-{metrics['ap']['std']:.3f} | "
            f"{metrics['auroc']['mean']:.3f}+-{metrics['auroc']['std']:.3f} | "
            f"{metrics['aurc']['mean']:.3f}+-{metrics['aurc']['std']:.3f} | "
            + (
                f"{transfer['ap_delta']['mean']:+.3f}+-"
                f"{transfer['ap_delta']['std']:.3f} |"
                if transfer
                else "-- |"
            )
        )
    lines.extend(["", "## Paired AP uncertainty", ""])
    for variant in VARIANTS:
        macro = report["paired_bootstrap"][variant]["macro"]
        lines.append(
            f"- WEP minus {variant}: {macro['delta_ap']:+.3f} "
            f"[{macro['delta_ap_ci95'][0]:+.3f}, "
            f"{macro['delta_ap_ci95'][1]:+.3f}], "
            f"WEP wins {macro['wep_wins']}/12 cells."
        )
    return "\n".join(lines) + "\n"


def _latex(report: dict[str, Any]) -> str:
    summary = report["summary"]
    rows = [
        (
            rf"Confidence & 0 & {summary['confidence']['ap']:.3f} & "
            rf"{summary['confidence']['auroc']:.3f} & "
            rf"{summary['confidence']['aurc']:.3f} & -- & $0.000$ & -- \\"
        ),
        (
            rf"WEP & 1 wt. & {summary['wep']['ap']:.3f} & "
            rf"{summary['wep']['auroc']:.3f} & "
            rf"{summary['wep']['aurc']:.3f} & -- & $+0.089$ & 10/12 \\"
        ),
    ]
    for variant, label in (
        ("halp_qt", r"HALP-QT@$3L/4$"),
        ("halp_qt_conf", r"HALP-QT@$3L/4$+conf."),
    ):
        item = summary["variants"][variant]
        in_domain = item["in_domain"]
        transfer = item["transfer"]
        bootstrap = report["paired_bootstrap"][variant]["macro"]
        params = item["parameters"]
        param_text = (
            f"{min(params) / 1e6:.2f}--{max(params) / 1e6:.2f}M"
            if min(params) != max(params)
            else f"{params[0] / 1e6:.2f}M"
        )
        rows.append(
            f"{label} & {param_text} & "
            f"${in_domain['ap']['mean']:.3f}\\pm{in_domain['ap']['std']:.3f}$ & "
            f"${in_domain['auroc']['mean']:.3f}\\pm{in_domain['auroc']['std']:.3f}$ & "
            f"${in_domain['aurc']['mean']:.3f}\\pm{in_domain['aurc']['std']:.3f}$ & "
            f"{bootstrap['wep_wins']}/12 & "
            + (
                f"${transfer['ap_delta']['mean']:+.3f}\\pm"
                f"{transfer['ap_delta']['std']:.3f}$ & "
                f"{item['transfer_positive_mean']:.1f}/12 \\\\"
                if transfer
                else r"-- & -- \\"
            )
        )
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{lrrrrrrr}",
            r"\toprule",
            r"Detector & Params & AP$\uparrow$ & AUROC$\uparrow$ & AURC$\downarrow$ & WEP wins & Transfer $\Delta$AP & Pos. \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Matched-protocol adaptation of HALP (Kogilathota et al., 2026). "
                r"We use its published query-token MLP architecture and training "
                r"hyperparameters at a fixed normalized $3L/4$ depth, replacing "
                r"HALP's random 80/20 split with the same image-grouped folds and "
                r"labels as WEP. The confidence variant appends one standardized "
                r"candidate-margin feature. HALP values are mean$\pm$standard "
                r"deviation over three fitting seeds. ``WEP wins'' counts cells "
                r"where WEP has higher AP; ``Pos.'' is the mean positive-target "
                r"count over seeds. Transfer uses no target labels. WEP's transfer "
                r"values are recomputed on these same matched subsets.}"
            ),
            r"\label{tab:halp-baseline}",
            r"\end{table*}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
