"""CLI for QWDC method frontier reports."""

from __future__ import annotations

import argparse

from recap.qwdc_method_frontier import build_method_frontier_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-facing QWDC method frontier report.")
    parser.add_argument("--output-dir", default="runs/qwdc_method_frontier")
    args = parser.parse_args()
    print(build_method_frontier_report(output_dir=args.output_dir))


if __name__ == "__main__":
    main()
