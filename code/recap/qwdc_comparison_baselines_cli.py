"""CLI for QWDC comparison baseline tables."""

from __future__ import annotations

import argparse

from recap.qwdc_comparison_baselines import write_comparison_report


def _parse_pairs(values: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        pairs.append((name, path))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QWDC comparison baselines.")
    parser.add_argument("--features", action="append", required=True, help="NAME=PATH. Can be repeated.")
    parser.add_argument("--ablation", action="append", default=[], help="NAME=PATH. Can be repeated.")
    parser.add_argument("--ensemble", action="append", default=[], help="NAME=PATH top-k ensemble report. Can be repeated.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logistic-c", type=float, default=1.0)
    args = parser.parse_args()

    features = _parse_pairs(args.features)
    ablations = dict(_parse_pairs(args.ablation))
    ensembles = dict(_parse_pairs(args.ensemble))
    report = write_comparison_report(
        features,
        output_path=args.output,
        ablation_reports=ablations,
        ensemble_reports=ensembles,
        folds=args.folds,
        seed=args.seed,
        logistic_c=args.logistic_c,
    )
    print(
        {
            "summary": report["summary_path"],
            "json": report["json_path"],
            "num_groups": len(report["groups"]),
            "folds": report["folds"],
            "seed": report["seed"],
        }
    )


if __name__ == "__main__":
    main()
