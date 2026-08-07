"""CLI for QWDC cross-dataset witness-risk reports."""

from __future__ import annotations

import argparse

from recap.qwdc_cross_dataset_report import build_cross_dataset_report, default_runs, parse_run_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a cross-dataset QWDC witness-risk report.")
    parser.add_argument("--run", action="append", default=[], help="Dataset run as NAME=/path/to/witness_router_selection.json")
    parser.add_argument("--output-dir", default="runs/qwdc_cross_dataset_report")
    parser.add_argument("--route", default="selected_router", choices=["global", "selected_router"])
    args = parser.parse_args()

    runs = parse_run_specs(args.run) if args.run else default_runs()
    if not runs:
        raise SystemExit("No router reports found. Pass --run NAME=/path/to/witness_router_selection.json.")
    result = build_cross_dataset_report(runs, output_dir=args.output_dir, route=args.route)
    print(result)


if __name__ == "__main__":
    main()
