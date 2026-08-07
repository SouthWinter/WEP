"""CLI for PB-QWDC witness-margin feature extraction."""

from __future__ import annotations

import argparse

from recap.qwdc_witness_polarity import extract_polarity_feature_rows_from_scores
from recap.qwdc_witness_route import parse_ints


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract polarity-balanced QWDC witness-margin features.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", default="")
    parser.add_argument("--contradiction-weight", type=float, default=1.0)
    parser.add_argument("--no-candidate-scores", action="store_true")
    args = parser.parse_args()

    report = extract_polarity_feature_rows_from_scores(
        args.scores,
        args.output,
        layers=parse_ints(args.layers),
        contradiction_weight=args.contradiction_weight,
        save_candidate_scores=not args.no_candidate_scores,
    )
    print(report)


if __name__ == "__main__":
    main()
