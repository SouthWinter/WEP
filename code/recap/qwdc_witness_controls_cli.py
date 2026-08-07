"""CLI for witness-route artifact-control analyses."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_witness_controls import build_witness_controls


def main() -> None:
    parser = argparse.ArgumentParser(description="Run artifact controls for witness-route QWDC signals.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-slice-size", type=int, default=20)
    parser.add_argument("--betas", default="")
    parser.add_argument("--selection-metric", default="error_average_precision")
    args = parser.parse_args()

    report = build_witness_controls(
        features_path=args.features,
        route_report_path=args.route_report or None,
        output_dir=args.output_dir,
        bins=args.bins,
        min_slice_size=args.min_slice_size,
        betas=parse_betas(args.betas),
        selection_metric=args.selection_metric,
    )
    print(report)


if __name__ == "__main__":
    main()
