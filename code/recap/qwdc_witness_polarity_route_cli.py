"""CLI for held-out PB-QWDC polarity-normalized route analysis."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_polarity_route import polarity_route_analysis, read_polarity_feature_rows, write_polarity_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PB-QWDC features with fold-wise polarity normalization.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--normalization", default="pred_confidence_bin", choices=["none", "pred_answer", "pred_confidence_bin"])
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--high-confidence-fractions", default="0.3,0.5")
    args = parser.parse_args()

    report = polarity_route_analysis(
        read_polarity_feature_rows(args.features),
        normalization=args.normalization,
        bins=args.bins,
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.3, 0.5)),
    )
    report["features"] = args.features
    write_polarity_report(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
