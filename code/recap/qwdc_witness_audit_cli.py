"""CLI for witness-route sanity audits."""

from __future__ import annotations

import argparse

from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_audit import build_witness_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit high-confidence and near-perfect witness-route results.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fractions", default="0.1,0.2,0.3,0.5")
    parser.add_argument("--near-perfect-threshold", type=float, default=0.995)
    parser.add_argument("--min-slice-size", type=int, default=20)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    report = build_witness_audit(
        features_path=args.features,
        route_report_path=args.route_report,
        output_dir=args.output_dir,
        fractions=parse_fractions(args.fractions, default=(0.1, 0.2, 0.3, 0.5)),
        near_perfect_threshold=args.near_perfect_threshold,
        min_slice_size=args.min_slice_size,
        make_plots=not args.no_plots,
    )
    print(report)


if __name__ == "__main__":
    main()
