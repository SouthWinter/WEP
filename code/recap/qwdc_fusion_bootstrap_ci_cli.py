"""CLI for bootstrap CIs of confidence/QWDC fusion deltas."""

from __future__ import annotations

import argparse

from recap.qwdc_confidence_fusion_report import parse_fusion_betas
from recap.qwdc_fusion_bootstrap_ci import write_fusion_bootstrap_ci_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bootstrap CIs for held-out confidence/QWDC fusion deltas.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-bootstrap", type=int, default=500)
    parser.add_argument("--selection-metric", default="ap", choices=["ap", "auroc"])
    args = parser.parse_args()
    report = write_fusion_bootstrap_ci_report(
        scores_path=args.scores,
        output_path=args.output,
        betas=parse_fusion_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        num_bootstrap=args.num_bootstrap,
        selection_metric=args.selection_metric,
    )
    print(report)


if __name__ == "__main__":
    main()
