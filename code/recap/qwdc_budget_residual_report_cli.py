"""CLI for budget-aware residual summary reports."""

from __future__ import annotations

import argparse

from recap.qwdc_budget_residual_report import build_budget_residual_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build budget residual summary.")
    parser.add_argument("--output-dir", default="runs/qwdc_budget_residual_report")
    args = parser.parse_args()
    print(build_budget_residual_report(output_dir=args.output_dir))


if __name__ == "__main__":
    main()
