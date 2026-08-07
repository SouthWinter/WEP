#!/usr/bin/env python3
"""Summarize WEP local readout fidelity from compact score records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def _correlation(left: list[float], right: list[float], *, rank: bool = False) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    if rank:
        x = _rank(x)
        y = _rank(y)
    return float(np.corrcoef(x, y)[0, 1])


def _summary(rows: list[dict[str, float]]) -> dict[str, float | int]:
    linear = [row["linear_delta"] for row in rows]
    exact = [row["exact_margin_delta"] for row in rows]
    closure = np.asarray([row["closure_symmetric_error"] for row in rows])
    linearization = np.asarray([row["linearization_symmetric_error"] for row in rows])
    sign = np.asarray([row["sign_agreement"] for row in rows])
    finite_sign = sign[np.isfinite(sign)]
    return {
        "num_observations": len(rows),
        "closure_symmetric_error_median": float(np.median(closure)),
        "closure_symmetric_error_p95": float(np.quantile(closure, 0.95)),
        "linearization_symmetric_error_median": float(np.median(linearization)),
        "linearization_symmetric_error_p95": float(np.quantile(linearization, 0.95)),
        "pearson_linear_vs_exact": _correlation(linear, exact),
        "spearman_linear_vs_exact": _correlation(linear, exact, rank=True),
        "sign_agreement": (
            float(finite_sign.mean()) if len(finite_sign) else float("nan")
        ),
        "sign_coverage": float(len(finite_sign) / max(1, len(sign))),
    }


def summarize(path: Path, *, model_name: str = "") -> dict:
    rows: list[dict[str, float]] = []
    by_depth: dict[str, list[dict[str, float]]] = {
        "early": [],
        "middle": [],
        "late": [],
    }
    num_records = 0
    layer_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            fidelity = record.get("qwdc_readout_fidelity")
            if not fidelity:
                continue
            num_records += 1
            logits = np.asarray(record["candidate_logits"], dtype=np.float64)
            predicted = int(np.argmax(logits))
            layers = [int(value) for value in fidelity["layer_indices"]]
            for position, layer in enumerate(layers):
                layer_ids.add(layer)
                depth_index = min(2, (3 * position) // max(1, len(layers)))
                depth = ("early", "middle", "late")[depth_index]
                source_sum = float(fidelity["source_sum"][position][predicted])
                linear_delta = float(fidelity["linear_delta"][position][predicted])
                exact_delta = float(
                    fidelity["exact_margin_delta"][position][predicted]
                )
                closure_error = abs(source_sum - linear_delta) / max(
                    abs(source_sum) + abs(linear_delta),
                    1e-8,
                )
                local_error = abs(linear_delta - exact_delta) / max(
                    abs(linear_delta) + abs(exact_delta),
                    1e-8,
                )
                sign_agreement = (
                    float("nan")
                    if abs(linear_delta) <= 1e-8 or abs(exact_delta) <= 1e-8
                    else float(linear_delta * exact_delta > 0)
                )
                row = {
                    "source_sum": source_sum,
                    "linear_delta": linear_delta,
                    "exact_margin_delta": exact_delta,
                    "closure_symmetric_error": closure_error,
                    "linearization_symmetric_error": local_error,
                    "sign_agreement": sign_agreement,
                }
                rows.append(row)
                by_depth[depth].append(row)
    if not rows:
        raise ValueError(f"No qwdc_readout_fidelity records found in {path}")
    return {
        "input": str(path),
        "model": model_name,
        "num_records": num_records,
        "num_layers": len(layer_ids),
        "layer_indices": sorted(layer_ids),
        "overall": _summary(rows),
        "by_depth": {
            depth: _summary(depth_rows)
            for depth, depth_rows in by_depth.items()
            if depth_rows
        },
    }


def _format_percent(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{100.0 * value:.{digits}f}"


def write_latex(reports: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Backbone & Closure err. $\downarrow$ & Spearman $\rho$ $\uparrow$ & Sign agree. $\uparrow$ & Local err. $\downarrow$ \\",
        r"\midrule",
    ]
    for report in reports:
        overall = report["overall"]
        lines.append(
            f"{report['model']} & "
            f"{_format_percent(overall['closure_symmetric_error_median'])} & "
            f"{overall['spearman_linear_vs_exact']:.3f} & "
            f"{_format_percent(overall['sign_agreement'], 1)} & "
            f"{_format_percent(overall['linearization_symmetric_error_median'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--model-name", action="append", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--latex-output", default="")
    args = parser.parse_args()
    if args.model_name and len(args.model_name) != len(args.scores):
        raise ValueError("--model-name must be repeated once per --scores input")
    names = args.model_name or [Path(value).stem for value in args.scores]
    reports = [
        summarize(Path(score_path), model_name=name)
        for score_path, name in zip(args.scores, names)
    ]
    payload = {"reports": reports}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.latex_output:
        write_latex(reports, Path(args.latex_output))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
