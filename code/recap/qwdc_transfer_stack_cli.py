"""CLI for transfer tests of supervised QWDC evidence stacking."""

from __future__ import annotations

import argparse

from recap.qwdc_comparison_baselines_cli import _parse_pairs
from recap.qwdc_transfer_stack import write_transfer_stack_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run transfer linear-stack tests.")
    parser.add_argument("--features", action="append", required=True, help="NAME=PATH. Can be repeated.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--logistic-c", type=float, default=1.0)
    args = parser.parse_args()

    report = write_transfer_stack_report(
        _parse_pairs(args.features),
        output_path=args.output,
        logistic_c=args.logistic_c,
    )
    print(
        {
            "summary": report["summary_path"],
            "json": report["json_path"],
            "num_rows": len(report["rows"]),
            "by_scope": report["by_scope"],
        }
    )


if __name__ == "__main__":
    main()
