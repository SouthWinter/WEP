"""CLI for confidence/QWDC fusion analysis."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json
from recap.qwdc_fusion import fusion_analysis, parse_betas


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze whether QWDC adds error signal beyond confidence.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group-key", default="relation")
    args = parser.parse_args()

    report = fusion_analysis(
        read_jsonl(args.scores),
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        bootstrap_repeats=args.bootstrap_repeats,
        group_key=args.group_key,
    )
    report["scores"] = args.scores
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
