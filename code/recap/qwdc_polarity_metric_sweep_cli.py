"""CLI for polarity guard metric sweep summaries."""

from __future__ import annotations

import argparse

from recap.qwdc_polarity_metric_sweep import summarize_metric_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize polarity guard metric sweep reports.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(summarize_metric_sweep(input_dir=args.input_dir, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
