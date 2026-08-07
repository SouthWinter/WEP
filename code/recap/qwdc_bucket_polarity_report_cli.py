"""CLI for bucket-level polarity guard reports."""

from __future__ import annotations

import argparse

from recap.qwdc_bucket_polarity_report import build_bucket_polarity_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bucket-level polarity guard summary.")
    parser.add_argument("--output-dir", default="runs/qwdc_bucket_polarity_report")
    args = parser.parse_args()
    print(build_bucket_polarity_report(output_dir=args.output_dir))


if __name__ == "__main__":
    main()
