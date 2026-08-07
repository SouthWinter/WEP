"""CLI for offline QWDC layer-sign calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recap.io import read_json, read_jsonl, write_json, write_jsonl
from recap.qwdc_analysis import summarize_qwdc
from recap.qwdc_layer_sign import (
    apply_layer_sign_calibration,
    derive_layer_signs_from_audit,
    parse_layer_signs,
    project_record_layers,
    split_select_layer_sign_configs,
    sweep_layer_sign_configs,
)


def _parse_k_values(text: str) -> set[int] | None:
    values = {int(value.strip()) for value in str(text or "").split(",") if value.strip()}
    return values or None


def _parse_alphas(text: str) -> list[float]:
    return [float(value.strip()) for value in str(text or "").split(",") if value.strip()]


def _parse_layers(text: str) -> list[int] | None:
    values = [int(value.strip()) for value in str(text or "").split(",") if value.strip()]
    return values or None


def _load_signs(args) -> dict[int, float]:
    signs: dict[int, float] = {}
    if getattr(args, "signs_json", ""):
        payload = read_json(args.signs_json)
        signs.update({int(layer): float(sign) for layer, sign in payload.get("layer_signs", {}).items()})
    signs.update(parse_layer_signs(getattr(args, "signs", "") or ""))
    return signs


def _project_scores_file(args) -> None:
    layers = _parse_layers(args.layers)
    if not layers:
        raise ValueError("Provide --layers for project")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.scores).open("r", encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            projected = project_record_layers(record, layers)
            target.write(json.dumps(projected, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} projected layer records to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline layer-sign calibration for QWDC-Entity scores.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    derive = subparsers.add_parser("derive")
    derive.add_argument("--audit", required=True)
    derive.add_argument("--output", required=True)
    derive.add_argument("--metric", default="signed_support_minus_contradiction_gap")
    derive.add_argument("--ci-key", default="signed_support_minus_contradiction_gap_ci95")
    derive.add_argument("--include-insignificant", action="store_true")
    derive.add_argument("--default-sign", type=float, default=1.0)
    derive.add_argument("--k-values", default="")

    project = subparsers.add_parser("project")
    project.add_argument("--scores", required=True)
    project.add_argument("--output", required=True)
    project.add_argument("--layers", required=True)

    apply = subparsers.add_parser("apply")
    apply.add_argument("--scores", required=True)
    apply.add_argument("--output", required=True)
    apply.add_argument("--signs-json", default="")
    apply.add_argument("--signs", default="")
    apply.add_argument("--default-sign", type=float, default=1.0)
    apply.add_argument("--alpha", type=float, default=0.0)
    apply.add_argument("--contradiction-weight", type=float, default=1.0)
    apply.add_argument("--summary-output", default="")
    apply.add_argument("--alphas", default="0")
    apply.add_argument("--keep-token-maps", action="store_true", help="Keep large token-map diagnostics in the calibrated output.")

    sweep = subparsers.add_parser("sweep")
    sweep.add_argument("--scores", required=True)
    sweep.add_argument("--output", required=True)
    sweep.add_argument("--signs-json", default="")
    sweep.add_argument("--signs", default="")
    sweep.add_argument("--layers", default="")
    sweep.add_argument("--alphas", default="0")

    split_select = subparsers.add_parser("split-select")
    split_select.add_argument("--scores", required=True)
    split_select.add_argument("--output", required=True)
    split_select.add_argument("--signs-json", default="")
    split_select.add_argument("--signs", default="")
    split_select.add_argument("--layers", default="")
    split_select.add_argument("--alphas", default="0")
    split_select.add_argument("--folds", type=int, default=5)
    split_select.add_argument("--seed", type=int, default=0)
    split_select.add_argument("--selection-metric", default="qwdc_error_auroc")

    args = parser.parse_args()
    if args.command == "derive":
        report = derive_layer_signs_from_audit(
            read_json(args.audit),
            metric=args.metric,
            ci_key=args.ci_key,
            significant_only=not args.include_insignificant,
            default_sign=args.default_sign,
            k_values=_parse_k_values(args.k_values),
        )
        report["source_audit"] = args.audit
        write_json(args.output, report)
        print(report)
        return

    if args.command == "project":
        _project_scores_file(args)
        return

    if args.command == "sweep":
        report = {
            "scores": args.scores,
            "results": sweep_layer_sign_configs(
                read_jsonl(args.scores),
                layers=_parse_layers(args.layers),
                manual_signs=_load_signs(args),
                alphas=_parse_alphas(args.alphas),
            ),
        }
        write_json(args.output, report)
        print(report)
        return

    if args.command == "split-select":
        report = split_select_layer_sign_configs(
            read_jsonl(args.scores),
            folds=args.folds,
            seed=args.seed,
            layers=_parse_layers(args.layers),
            manual_signs=_load_signs(args),
            alphas=_parse_alphas(args.alphas),
            selection_metric=args.selection_metric,
        )
        report["scores"] = args.scores
        write_json(args.output, report)
        print(report)
        return

    signs = _load_signs(args)
    if not signs:
        raise ValueError("Provide --signs-json, --signs, or both")
    records = apply_layer_sign_calibration(
        read_jsonl(args.scores),
        layer_signs=signs,
        default_sign=args.default_sign,
        alpha=args.alpha,
        contradiction_weight=args.contradiction_weight,
        drop_token_maps=not args.keep_token_maps,
    )
    write_jsonl(args.output, records)
    print(f"Wrote {len(records)} layer-sign calibrated records to {args.output}")
    if args.summary_output:
        report = summarize_qwdc(records, alphas=_parse_alphas(args.alphas))
        write_json(args.summary_output, report)
        print(report)


if __name__ == "__main__":
    main()
