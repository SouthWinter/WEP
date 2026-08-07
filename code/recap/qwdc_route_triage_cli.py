"""CLI for witness-route selective triage reports."""

from __future__ import annotations

import argparse

from recap.qwdc_route_triage import DEFAULT_COVERAGES, DEFAULT_REVIEW_BUDGETS, run_route_triage
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate witness-route risk as a selective triage signal.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--coverages", default="0.5,0.7,0.8,0.9,0.95")
    args = parser.parse_args()

    report = run_route_triage(
        features_path=args.features,
        route_report_path=args.route_report,
        output_path=args.output,
        review_budgets=parse_fractions(args.review_budgets, default=DEFAULT_REVIEW_BUDGETS),
        coverages=parse_fractions(args.coverages, default=DEFAULT_COVERAGES),
    )
    print(
        {
            "output": args.output,
            "num_samples": report["num_samples"],
            "base_accuracy": report["base_accuracy"],
            "best_by_top_10_precision": report["best_by_top_10_precision"],
            "best_by_90_coverage_accuracy": report["best_by_90_coverage_accuracy"],
        }
    )


if __name__ == "__main__":
    main()
