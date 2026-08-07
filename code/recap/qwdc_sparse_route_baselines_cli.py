"""CLI for protocol-matched sparse learners over cached WEP routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recap.qwdc_question_dependence import read_metadata
from recap.qwdc_sparse_route_baselines import (
    DEFAULT_BETAS,
    DEFAULT_C_GRID,
    sparse_route_baseline_analysis,
)
from recap.qwdc_witness_route import read_feature_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--metadata",
        default="",
        help="Optional probe/score JSONL used to attach image_group by sample_id.",
    )
    parser.add_argument("--fold-key", default="image_group")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-budget", default="full")
    parser.add_argument("--c-grid", default=",".join(str(value) for value in DEFAULT_C_GRID))
    parser.add_argument("--betas", default=",".join(str(value) for value in DEFAULT_BETAS))
    parser.add_argument("--stability-repeats", type=int, default=12)
    parser.add_argument("--stability-fraction", type=float, default=0.75)
    parser.add_argument("--stability-threshold", type=float, default=0.6)
    parser.add_argument("--stability-max-routes", type=int, default=36)
    args = parser.parse_args()

    rows = read_feature_rows(args.features)
    if args.metadata:
        rows = _attach_image_groups(rows, read_metadata(args.metadata))
    report = sparse_route_baseline_analysis(
        rows,
        folds=args.folds,
        seed=args.seed,
        fold_key=args.fold_key,
        label_budget=_parse_budget(args.label_budget),
        c_grid=_parse_floats(args.c_grid),
        betas=_parse_floats(args.betas),
        stability_repeats=args.stability_repeats,
        stability_fraction=args.stability_fraction,
        stability_threshold=args.stability_threshold,
        stability_max_routes=args.stability_max_routes,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    methods = {row["name"]: row for row in report["methods"]}
    confidence = methods["confidence"]["error_average_precision"]
    print(
        {
            "output": str(output),
            "num_samples": report["num_samples"],
            "confidence_ap": confidence,
            "l1_ap": methods["l1_route_logistic"]["error_average_precision"],
            "stability_l1_ap": methods["stability_l1_route_logistic"][
                "error_average_precision"
            ],
        }
    )


def _attach_image_groups(rows, metadata):
    output = []
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", index))
        image_group = metadata.get(sample_id, {}).get("image", "")
        if not image_group:
            raise ValueError(f"Missing image metadata for sample_id={sample_id!r}")
        item = dict(row)
        item["image_group"] = image_group
        output.append(item)
    return output


def _parse_budget(value: str) -> int | None:
    value = value.strip().lower()
    if value in {"", "all", "full", "none"}:
        return None
    budget = int(value)
    if budget <= 0:
        raise ValueError("--label-budget must be positive or 'full'")
    return budget


def _parse_floats(value: str) -> tuple[float, ...]:
    parsed = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("Expected at least one numeric value")
    return parsed


if __name__ == "__main__":
    main()
