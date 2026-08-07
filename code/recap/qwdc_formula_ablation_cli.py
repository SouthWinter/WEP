"""CLI for formula-level WEP ablations and formula-family controllers."""

from __future__ import annotations

import argparse

from recap.qwdc_formula_ablation import (
    extract_formula_feature_rows,
    run_formula_ablation,
    run_formula_family_controller,
)


def _parse_runs(values: list[str]) -> list[tuple[str, str]]:
    runs = []
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--run must look like NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        runs.append((name.strip(), path.strip()))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formula-level WEP ablations from stored token-map records.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ablation = sub.add_parser("ablation", help="Run fixed formula-level ablation variants.")
    ablation.add_argument("--run", action="append", default=[], help="Dataset run as NAME=/path/to/scores.jsonl")
    ablation.add_argument("--output-dir", default="runs/qwdc_formula_ablation")
    ablation.add_argument("--folds", type=int, default=5)
    ablation.add_argument("--seed", type=int, default=0)
    ablation.add_argument("--selection-metric", default="error_average_precision")

    controller = sub.add_parser("controller", help="Run guarded formula-family WEP controller.")
    controller.add_argument("--run", action="append", default=[], help="Dataset run as NAME=/path/to/scores.jsonl")
    controller.add_argument("--output-dir", default="runs/qwdc_formula_controller")
    controller.add_argument("--folds", type=int, default=5)
    controller.add_argument("--seed", type=int, default=0)
    controller.add_argument("--selection-metric", default="error_average_precision")
    controller.add_argument("--min-train-gain", type=float, default=0.0)
    controller.add_argument("--confidence-ap-guard", type=float, default=None)
    controller.add_argument("--low-error-rate-guard", type=float, default=None)
    controller.add_argument("--low-error-confidence-ap-guard", type=float, default=None)

    extract = sub.add_parser("extract", help="Extract one compact formula-family variant.")
    extract.add_argument("--scores", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--variant", default="full_wep")

    args = parser.parse_args()
    if args.cmd == "ablation":
        result = run_formula_ablation(
            runs=_parse_runs(args.run) if args.run else None,
            output_dir=args.output_dir,
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
        )
    elif args.cmd == "controller":
        result = run_formula_family_controller(
            runs=_parse_runs(args.run) if args.run else None,
            output_dir=args.output_dir,
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            min_train_gain=args.min_train_gain,
            confidence_ap_guard=args.confidence_ap_guard,
            low_error_rate_guard=args.low_error_rate_guard,
            low_error_confidence_ap_guard=args.low_error_confidence_ap_guard,
        )
    elif args.cmd == "extract":
        result = extract_formula_feature_rows(
            scores_path=args.scores,
            output_path=args.output,
            variant=args.variant,
        )
        print(
            {
                "scores": result["scores"],
                "output": result["output"],
                "variant": result["variant"],
                "num_samples": result["num_samples"],
                "num_configs": result["num_configs"],
            }
        )
        return
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")
    print(result["output_dir"])


if __name__ == "__main__":
    main()
