"""CLI for answer-contrastive QWDC feature extraction."""

from __future__ import annotations

import argparse

from recap.qwdc_answer_contrast_features import extract_answer_contrast_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract answer-contrastive QWDC features.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-original-risks", action="store_true")
    args = parser.parse_args()
    print(
        extract_answer_contrast_rows(
            args.input,
            args.output,
            include_original_risks=args.include_original_risks,
        )
    )


if __name__ == "__main__":
    main()
