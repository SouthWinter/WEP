"""CLI for witness-layer route analysis."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_route import (
    extract_feature_rows_from_scores,
    parse_ints,
    read_feature_rows,
    route_analysis,
    write_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out witness-layer routing from compact QWDC features.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--scores", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--layers", default="")
    extract.add_argument("--contradiction-weight", type=float, default=1.0)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--features", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--betas", default="")
    analyze.add_argument("--folds", type=int, default=5)
    analyze.add_argument("--seed", type=int, default=0)
    analyze.add_argument("--selection-metric", default="error_average_precision")
    analyze.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    analyze.add_argument("--high-confidence-fractions", default="0.3,0.5")

    run = subparsers.add_parser("run")
    run.add_argument("--scores", required=True)
    run.add_argument("--features", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--layers", default="")
    run.add_argument("--contradiction-weight", type=float, default=1.0)
    run.add_argument("--betas", default="")
    run.add_argument("--folds", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--selection-metric", default="error_average_precision")
    run.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    run.add_argument("--high-confidence-fractions", default="0.3,0.5")

    args = parser.parse_args()
    if args.command == "extract":
        report = extract_feature_rows_from_scores(
            args.scores,
            args.output,
            layers=parse_ints(args.layers),
            contradiction_weight=args.contradiction_weight,
        )
        print(report)
        return

    if args.command == "analyze":
        report = route_analysis(
            read_feature_rows(args.features),
            betas=parse_betas(args.betas),
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.3, 0.5)),
        )
        report["features"] = args.features
        write_report(args.output, report)
        print(report)
        return

    extract_report = extract_feature_rows_from_scores(
        args.scores,
        args.features,
        layers=parse_ints(args.layers),
        contradiction_weight=args.contradiction_weight,
    )
    report = route_analysis(
        read_feature_rows(args.features),
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.3, 0.5)),
    )
    report["scores"] = args.scores
    report["features"] = args.features
    report["extract"] = extract_report
    write_report(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
