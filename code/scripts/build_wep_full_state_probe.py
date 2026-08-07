#!/usr/bin/env python
"""Evaluate a selected-layer full pooled-state risk probe against frozen WEP."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import aurc, average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import replay_evidence_ensemble_portfolio
from recap.qwdc_witness_route import _fold_bucket, read_feature_rows


METADATA_PATHS = {
    "amber": ROOT / "runs/fwep_qwen_full/amber_formula_scores.jsonl",
    "causal": ROOT / "runs/fwep_qwen_full/causal_formula_scores.jsonl",
    "vsr": ROOT / "runs/wep_formula_frozen_v1/scores/qwen_vsr_formula_scores.jsonl",
    "hallusion": ROOT / "runs/fwep_qwen_full/hallusion_formula_scores.jsonl",
}
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-csv",
        default="outputs/main_results_12.csv",
    )
    parser.add_argument("--state-root", default="runs/wep_full_state_hidden_v1")
    parser.add_argument("--output-dir", default="runs/wep_full_state_probe_v1")
    parser.add_argument(
        "--table-output",
        default="runs/wep_full_state_probe_v1/table_full_state_probe.tex",
    )
    parser.add_argument(
        "--reuse-detector-report",
        default="",
        help=(
            "Optional completed full-state report whose probe predictions and "
            "selections are unchanged; only confidence/WEP metrics are replayed."
        ),
    )
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    cells = _load_cells(ROOT / args.main_csv, ROOT / args.state_root)
    reused_from = ""
    if args.reuse_detector_report:
        reuse_path = ROOT / args.reuse_detector_report
        previous = json.loads(reuse_path.read_text(encoding="utf-8"))
        rows = _refresh_reused_rows(previous["rows"], cells)
        transfer_rows = previous["transfer_rows"]
        reused_from = str(reuse_path.relative_to(ROOT))
    else:
        rows = [_evaluate_oof(cell, seed=args.seed) for cell in cells]
        transfer_rows = [_evaluate_transfer(cell, cells, seed=args.seed) for cell in cells]
    payload = {
        "protocol": {
            "features": "full pooled decision, image, and question hidden states",
            "candidate_layers": "four fixed normalized-depth layers",
            "classifier": "L2-regularized linear logistic probe (SGD)",
            "alpha_grid": list(ALPHAS),
            "selection": "layer and alpha selected on an inner image-group split",
            "outer_folds": 5,
            "target_labels_used_in_transfer": False,
            "seed": int(args.seed),
            "detector_metrics_reused_from": reused_from,
        },
        "rows": rows,
        "summary": _summary(rows),
        "transfer_rows": transfer_rows,
        "transfer_summary": _transfer_summary(transfer_rows),
    }
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "full_state_probe.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (output_dir / "full_state_probe.md").write_text(_markdown(payload), encoding="utf-8")
    table_path = ROOT / args.table_output
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_latex(payload), encoding="utf-8")
    print(output_dir / "full_state_probe.md")
    print(table_path)


def _refresh_reused_rows(
    previous_rows: list[dict[str, Any]],
    cells: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    previous_by_name = {str(row["name"]): row for row in previous_rows}
    if set(previous_by_name) != {str(cell["name"]) for cell in cells}:
        raise ValueError("Reused full-state report does not cover the current cell grid")

    rows = []
    for cell in cells:
        previous = dict(previous_by_name[str(cell["name"])])
        labels = cell["labels"].tolist()
        if int(previous["num_samples"]) != len(labels):
            raise ValueError(f"{cell['name']} reused full-state sample count changed")
        confidence = cell["confidence"].tolist()
        wep = cell["wep"].tolist()
        refreshed_confidence_ap = average_precision(labels, confidence)
        if not np.isclose(
            float(previous["confidence_ap"]),
            refreshed_confidence_ap,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f"{cell['name']} confidence alignment changed")
        previous.update(
            {
                "confidence_ap": refreshed_confidence_ap,
                "wep_ap": average_precision(labels, wep),
                "confidence_auroc": roc_auc(labels, confidence),
                "wep_auroc": roc_auc(labels, wep),
                "confidence_aurc": aurc(labels, confidence),
                "wep_aurc": aurc(labels, wep),
            }
        )
        rows.append(previous)
    return rows


def _load_cells(main_csv: Path, state_root: Path) -> list[dict[str, Any]]:
    cells = []
    for item in csv.DictReader(main_csv.open(encoding="utf-8")):
        model = item["model_key"]
        dataset = item["dataset_key"]
        prefix = state_root / f"{model}_{dataset}"
        manifest = json.loads(Path(f"{prefix}.manifest.json").read_text(encoding="utf-8"))
        state_path = prefix.parent / manifest["states"]
        states = np.load(state_path, mmap_mode="r")
        metadata = _read_metadata(METADATA_PATHS[dataset])
        ids = [
            str(json.loads(line)["sample_id"])
            for line in Path(f"{prefix}.metadata.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = json.loads((ROOT / item["report"]).read_text(encoding="utf-8"))
        base_rows = _add_image_groups(read_feature_rows(ROOT / report["features"]), metadata)
        score_rows = replay_evidence_ensemble_portfolio(
            base_rows, report, seed=int(report.get("seed", 0))
        )
        scores = {str(row["sample_id"]): row for row in score_rows}
        missing = [sample_id for sample_id in ids if sample_id not in scores or sample_id not in metadata]
        if missing:
            raise ValueError(f"{item['name']} has {len(missing)} unaligned full-state rows")
        if len(ids) != states.shape[0] or len(ids) != int(manifest["num_rows"]):
            raise ValueError(f"{item['name']} binary state count mismatch")
        aligned = [scores[sample_id] for sample_id in ids]
        cells.append(
            {
                "name": item["name"],
                "model": model,
                "model_label": item["model_label"],
                "dataset": dataset,
                "dataset_label": item["dataset_label"],
                "ids": ids,
                "groups": [metadata[sample_id]["image"] for sample_id in ids],
                "labels": np.asarray([int(row["error"]) for row in aligned], dtype=np.int64),
                "confidence": np.asarray([float(row["confidence"]) for row in aligned]),
                "wep": np.asarray([float(row["ensemble_fused"]) for row in aligned]),
                "states": states,
                "layers": [int(value) for value in manifest["layers"]],
                "hidden_dim": int(manifest["hidden_dim"]),
            }
        )
    return cells


def _read_metadata(path: Path) -> dict[str, dict[str, str]]:
    output = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", ""))
            if sample_id:
                output[sample_id] = {
                    "image": str(row.get("image_id") or row.get("image") or "")
                }
    return output


def _add_image_groups(rows, metadata):
    output = []
    for row in rows:
        item = dict(row)
        item["image_group"] = metadata[str(row["sample_id"])]["image"]
        output.append(item)
    return output


def _layer_matrix(cell: dict[str, Any], layer_position: int) -> np.ndarray:
    states = np.asarray(cell["states"][:, layer_position], dtype=np.float32)
    scale = np.sqrt(np.mean(states * states, axis=2, keepdims=True)).clip(1e-6)
    states = states / scale
    return states.reshape(states.shape[0], -1)


def _indices_for_fold(groups, fold: int, *, folds: int, seed: int):
    train, test = [], []
    for index, group in enumerate(groups):
        bucket = _fold_bucket(str(group), seed=seed, folds=folds)
        (test if bucket == fold else train).append(index)
    return np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)


def _fit_predict(x_train, y_train, x_test, *, alpha: float, seed: int):
    scaler = StandardScaler(copy=False)
    train = scaler.fit_transform(np.asarray(x_train, dtype=np.float32).copy())
    test = scaler.transform(np.asarray(x_test, dtype=np.float32).copy())
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=float(alpha),
        class_weight="balanced",
        max_iter=2000,
        tol=1e-4,
        average=True,
        random_state=int(seed),
    )
    model.fit(train, y_train)
    return model.decision_function(test)


def _select(cell, matrices, train, *, outer_fold: int, seed: int):
    groups = cell["groups"]
    inner_train, inner_valid = [], []
    for index in train.tolist():
        bucket = _fold_bucket(str(groups[index]), seed=seed + 7919 * (outer_fold + 1), folds=4)
        (inner_valid if bucket == 0 else inner_train).append(index)
    if len(set(cell["labels"][inner_valid].tolist())) < 2:
        inner_train, inner_valid = train[: max(1, 3 * len(train) // 4)], train[max(1, 3 * len(train) // 4) :]
    best = None
    for layer_position, matrix in enumerate(matrices):
        for alpha in ALPHAS:
            x_train = np.concatenate(
                [cell["confidence"][inner_train, None], matrix[inner_train]], axis=1
            )
            x_valid = np.concatenate(
                [cell["confidence"][inner_valid, None], matrix[inner_valid]], axis=1
            )
            scores = _fit_predict(
                x_train,
                cell["labels"][inner_train],
                x_valid,
                alpha=alpha,
                seed=seed + outer_fold,
            )
            labels = cell["labels"][inner_valid].tolist()
            candidate = (
                average_precision(labels, scores.tolist()),
                roc_auc(labels, scores.tolist()),
                -layer_position,
                -float(alpha),
                layer_position,
                float(alpha),
            )
            if best is None or candidate[:4] > best[:4]:
                best = candidate
    return int(best[4]), float(best[5])


def _evaluate_oof(cell: dict[str, Any], *, seed: int) -> dict[str, Any]:
    matrices = [_layer_matrix(cell, position) for position in range(len(cell["layers"]))]
    scores = np.zeros(len(cell["labels"]), dtype=np.float64)
    selections = []
    for fold in range(5):
        train, test = _indices_for_fold(cell["groups"], fold, folds=5, seed=0)
        layer_position, alpha = _select(cell, matrices, train, outer_fold=fold, seed=seed)
        x_train = np.concatenate([cell["confidence"][train, None], matrices[layer_position][train]], axis=1)
        x_test = np.concatenate([cell["confidence"][test, None], matrices[layer_position][test]], axis=1)
        scores[test] = _fit_predict(
            x_train, cell["labels"][train], x_test, alpha=alpha, seed=seed + fold
        )
        selections.append({"fold": fold, "layer": cell["layers"][layer_position], "alpha": alpha})
    labels = cell["labels"].tolist()
    return {
        "name": cell["name"],
        "model": cell["model_label"],
        "dataset": cell["dataset_label"],
        "num_samples": len(labels),
        "parameter_count": 3 * cell["hidden_dim"] + 2,
        "confidence_ap": average_precision(labels, cell["confidence"].tolist()),
        "wep_ap": average_precision(labels, cell["wep"].tolist()),
        "probe_ap": average_precision(labels, scores.tolist()),
        "confidence_auroc": roc_auc(labels, cell["confidence"].tolist()),
        "wep_auroc": roc_auc(labels, cell["wep"].tolist()),
        "probe_auroc": roc_auc(labels, scores.tolist()),
        "confidence_aurc": aurc(labels, cell["confidence"].tolist()),
        "wep_aurc": aurc(labels, cell["wep"].tolist()),
        "probe_aurc": aurc(labels, scores.tolist()),
        "selections": selections,
    }


def _evaluate_transfer(target, cells, *, seed: int):
    source = [cell for cell in cells if cell["model"] == target["model"] and cell["dataset"] != target["dataset"]]
    source_matrices = [[_layer_matrix(cell, pos) for pos in range(len(cell["layers"]))] for cell in source]
    target_matrices = [_layer_matrix(target, pos) for pos in range(len(target["layers"]))]
    best = None
    for layer_position in range(len(target["layers"])):
        for alpha in ALPHAS:
            aps = []
            for valid_index, valid_cell in enumerate(source):
                train_cells = [index for index in range(len(source)) if index != valid_index]
                x_train = np.concatenate(
                    [source_matrices[index][layer_position] for index in train_cells], axis=0
                )
                y_train = np.concatenate([source[index]["labels"] for index in train_cells])
                conf_train = np.concatenate([source[index]["confidence"] for index in train_cells])[:, None]
                x_train = np.concatenate([conf_train, x_train], axis=1)
                x_valid = np.concatenate(
                    [valid_cell["confidence"][:, None], source_matrices[valid_index][layer_position]], axis=1
                )
                scores = _fit_predict(x_train, y_train, x_valid, alpha=alpha, seed=seed + valid_index)
                aps.append(average_precision(valid_cell["labels"].tolist(), scores.tolist()))
            candidate = (mean(aps), -layer_position, -float(alpha), layer_position, float(alpha))
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    layer_position, alpha = int(best[3]), float(best[4])
    x_train = np.concatenate([matrices[layer_position] for matrices in source_matrices], axis=0)
    y_train = np.concatenate([cell["labels"] for cell in source])
    conf_train = np.concatenate([cell["confidence"] for cell in source])[:, None]
    x_train = np.concatenate([conf_train, x_train], axis=1)
    x_target = np.concatenate([target["confidence"][:, None], target_matrices[layer_position]], axis=1)
    scores = _fit_predict(x_train, y_train, x_target, alpha=alpha, seed=seed)
    labels = target["labels"].tolist()
    conf_ap = average_precision(labels, target["confidence"].tolist())
    return {
        "name": target["name"],
        "confidence_ap": conf_ap,
        "probe_ap": average_precision(labels, scores.tolist()),
        "probe_delta_ap": average_precision(labels, scores.tolist()) - conf_ap,
        "selected_layer": target["layers"][layer_position],
        "selected_alpha": alpha,
    }


def _summary(rows):
    parameter_counts = [int(row["parameter_count"]) for row in rows]
    return {
        "confidence_ap": mean(row["confidence_ap"] for row in rows),
        "wep_ap": mean(row["wep_ap"] for row in rows),
        "probe_ap": mean(row["probe_ap"] for row in rows),
        "confidence_auroc": mean(row["confidence_auroc"] for row in rows),
        "wep_auroc": mean(row["wep_auroc"] for row in rows),
        "probe_auroc": mean(row["probe_auroc"] for row in rows),
        "confidence_aurc": mean(row["confidence_aurc"] for row in rows),
        "wep_aurc": mean(row["wep_aurc"] for row in rows),
        "probe_aurc": mean(row["probe_aurc"] for row in rows),
        "wep_wins": sum(row["wep_ap"] > row["probe_ap"] for row in rows),
        "probe_wins": sum(row["probe_ap"] > row["wep_ap"] for row in rows),
        "parameter_count_min": min(parameter_counts),
        "parameter_count_max": max(parameter_counts),
        "layer_counts": dict(Counter(sel["layer"] for row in rows for sel in row["selections"])),
    }


def _transfer_summary(rows):
    return {
        "mean_ap": mean(row["probe_ap"] for row in rows),
        "mean_delta_ap": mean(row["probe_delta_ap"] for row in rows),
        "positive": sum(row["probe_delta_ap"] > 0 for row in rows),
    }


def _markdown(payload):
    summary = payload["summary"]
    transfer = payload["transfer_summary"]
    lines = [
        "# Full Pooled-State Probe",
        "",
        f"- In-domain AP: confidence={summary['confidence_ap']:.4f}, full-state={summary['probe_ap']:.4f}, WEP={summary['wep_ap']:.4f}",
        f"- WEP/full-state wins: {summary['wep_wins']}/{summary['probe_wins']}",
        f"- Transfer full-state delta AP: {transfer['mean_delta_ap']:+.4f} ({transfer['positive']}/12 positive)",
        "",
        "| Cell | Confidence | Full-state | WEP |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['name']} | {row['confidence_ap']:.3f} | {row['probe_ap']:.3f} | {row['wep_ap']:.3f} |"
        for row in payload["rows"]
    )
    return "\n".join(lines) + "\n"


def _latex(payload):
    summary = payload["summary"]
    transfer = payload["transfer_summary"]
    if summary["parameter_count_min"] == summary["parameter_count_max"]:
        parameter_label = f"{summary['parameter_count_min'] / 1000:.1f}k"
    else:
        parameter_label = (
            f"{summary['parameter_count_min'] / 1000:.1f}--"
            f"{summary['parameter_count_max'] / 1000:.1f}k"
        )
    return rf"""\begin{{table}}[t]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{lrrrr}}
\toprule
Detector & Fit coefs. & AP $\uparrow$ & AUROC $\uparrow$ & AURC $\downarrow$ \\
\midrule
Confidence margin & 0 & {summary['confidence_ap']:.3f} & {summary['confidence_auroc']:.3f} & {summary['confidence_aurc']:.3f} \\
Full-state selected-layer LR & {parameter_label} & {summary['probe_ap']:.3f} & {summary['probe_auroc']:.3f} & {summary['probe_aurc']:.3f} \\
WEP & 1 & {summary['wep_ap']:.3f} & {summary['wep_auroc']:.3f} & {summary['wep_aurc']:.3f} \\
\bottomrule
\end{{tabular}}
\caption{{Full pooled-state matched baseline on the same subsets and image-grouped folds. The hidden layer and L2 strength are selected only on inner calibration data. WEP fits one fusion coefficient after selecting route identities. In same-model leave-dataset-out transfer, the full-state probe has mean $\Delta$AP ${transfer['mean_delta_ap']:+.3f}$ with {transfer['positive']}/12 positive targets.}}
\label{{tab:full-state-probe}}
\end{{table}}
"""


if __name__ == "__main__":
    main()
