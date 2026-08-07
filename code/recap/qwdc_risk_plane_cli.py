"""CLI for 2D confidence-vs-witness risk-plane analysis."""

from __future__ import annotations

import argparse

from recap.qwdc_risk_plane import DEFAULT_BUDGETS, run_risk_plane
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the confidence/witness 2D risk plane.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--witness-source", default="consistent", choices=["consistent", "bucket_consistent"])
    parser.add_argument("--budgets", default="0.05,0.1,0.2")
    parser.add_argument("--case-count", type=int, default=30)
    args = parser.parse_args()

    report = run_risk_plane(
        features_path=args.features,
        route_report_path=args.route_report,
        output_path=args.output,
        output_dir=args.output_dir or None,
        witness_source=args.witness_source,
        budgets=parse_fractions(args.budgets, default=DEFAULT_BUDGETS),
        case_count=args.case_count,
    )
    print(
        {
            "output": args.output,
            "num_samples": report.get("num_samples", 0),
            "error_rate": report.get("error_rate", 0.0),
            "budgets": report.get("budgets", []),
        }
    )


if __name__ == "__main__":
    main()
