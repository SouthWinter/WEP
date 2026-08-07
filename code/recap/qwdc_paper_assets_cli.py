"""CLI for QWDC paper assets."""

from __future__ import annotations

import argparse

from recap.qwdc_paper_assets import build_paper_assets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-ready QWDC tables and SVGs.")
    parser.add_argument("--frontier-csv", default="runs/qwdc_method_frontier/method_frontier_methods.csv")
    parser.add_argument("--bootstrap-csv", default="runs/qwdc_bootstrap_ci/bootstrap_ci.csv")
    parser.add_argument("--output-dir", default="runs/qwdc_paper_assets")
    args = parser.parse_args()
    print(build_paper_assets(frontier_csv=args.frontier_csv, bootstrap_csv=args.bootstrap_csv, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
