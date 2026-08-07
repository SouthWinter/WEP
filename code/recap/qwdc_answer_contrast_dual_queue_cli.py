"""CLI for answer-contrastive dual queue evaluation."""

from __future__ import annotations

import argparse

from recap.qwdc_answer_contrast_dual_queue import run_answer_contrast_dual_queue
from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run answer-contrastive dual queue selector.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-prefixes", default="omission::,dual::")
    parser.add_argument("--yes-prefixes", default="fabrication::,dual::")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="top_10_precision")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    args = parser.parse_args()
    report = run_answer_contrast_dual_queue(
        features_path=args.features,
        output_path=args.output,
        no_prefixes=[value.strip() for value in args.no_prefixes.split(",") if value.strip()],
        yes_prefixes=[value.strip() for value in args.yes_prefixes.split(",") if value.strip()],
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
    )
    print({"output": args.output, "num_samples": report["num_samples"], "selection_counts": report["selection_counts"]})


if __name__ == "__main__":
    main()
