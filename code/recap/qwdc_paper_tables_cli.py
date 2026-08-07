"""CLI for generating LaTeX tables from QWDC portfolio reports."""

from __future__ import annotations

import argparse

from .qwdc_paper_tables import write_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, help="Path to SUMMARY_THREE_MODELS_THREE_DATASETS.json")
    parser.add_argument("--ablation", required=True, help="Path to ABLATION_THREE_MODELS.json")
    parser.add_argument("--review", required=True, help="Path to REVIEW_BUDGET_THREE_MODELS.json")
    parser.add_argument("--output", required=True, help="Output .tex file")
    args = parser.parse_args()

    output = write_tables(
        summary_json=args.summary,
        ablation_json=args.ablation,
        review_json=args.review,
        output=args.output,
    )
    print(f"Wrote LaTeX tables to {output}")


if __name__ == "__main__":
    main()
