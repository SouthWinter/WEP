"""CLI for dual-risk oracle reports."""

from __future__ import annotations

import argparse

from recap.qwdc_dual_risk_oracle import DEFAULT_RISK_TYPES, build_dual_risk_oracle_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dual-risk oracle report.")
    parser.add_argument("--output-dir", default="runs/qwdc_dual_risk_oracle")
    parser.add_argument("--objective", default="p1_delta")
    parser.add_argument(
        "--risk-types",
        nargs="*",
        default=list(DEFAULT_RISK_TYPES),
        help="Risk types to include. Use 'all' to include every risk row in the source reports.",
    )
    args = parser.parse_args()
    risk_types = None if args.risk_types == ["all"] else args.risk_types
    print(build_dual_risk_oracle_report(output_dir=args.output_dir, objective=args.objective, risk_types=risk_types))


if __name__ == "__main__":
    main()
