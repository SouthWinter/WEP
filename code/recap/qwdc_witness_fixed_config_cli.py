"""CLI for frozen QWDC witness-route config evaluation."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_fixed_config import run_fixed_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a fixed QWDC witness-route layer/sign config.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    args = parser.parse_args()

    report = run_fixed_config(
        features_path=args.features,
        output_path=args.output,
        config=args.config,
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)),
    )
    print({"output": args.output, "fixed_config": report["fixed_config"], "num_samples": report["num_samples"]})


if __name__ == "__main__":
    main()
