"""CLI for QWDC selective prediction validation."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json
from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions, selective_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate QWDC witness risk for selective prediction.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--coverages", default="0.5,0.7,0.8,0.9,0.95")
    args = parser.parse_args()

    report = selective_analysis(
        read_jsonl(args.scores),
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        coverages=parse_fractions(args.coverages, default=(0.5, 0.7, 0.8, 0.9, 0.95)),
    )
    report["scores"] = args.scores
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
