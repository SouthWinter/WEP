"""CLI for witness-route report artifacts."""

from __future__ import annotations

import argparse

from recap.qwdc_witness_report import build_witness_route_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tables and plots for witness-route analyses.")
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    report = build_witness_route_report(
        route_report_path=args.route_report,
        output_dir=args.output_dir,
        make_plots=not args.no_plots,
    )
    print(report)


if __name__ == "__main__":
    main()
