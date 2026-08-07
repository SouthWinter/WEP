"""CLI for final QWDC polarity reports."""

from __future__ import annotations

import argparse

from recap.qwdc_final_report import build_final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final QWDC polarity cross-dataset report.")
    parser.add_argument("--output-dir", default="runs/qwdc_final_report")
    args = parser.parse_args()
    print(build_final_report(output_dir=args.output_dir))


if __name__ == "__main__":
    main()
