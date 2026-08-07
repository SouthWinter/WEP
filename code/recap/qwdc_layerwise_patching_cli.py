"""CLI for single-layer three-zone QWDC activation patching."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep three-zone QWDC interventions over language-model layers."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run single-layer spatial patching.")
    run.add_argument("--scores", required=True)
    run.add_argument("--annotations", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--pretrained", required=True)
    run.add_argument("--layers", default="0,12,24,30,35")
    run.add_argument("--k-values", default="5")
    run.add_argument("--random-repeats", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--rank-mode", choices=["positive", "absolute"], default="positive")
    run.add_argument("--overlap-threshold", type=float, default=0.5)
    run.add_argument("--allow-overlap-controls", action="store_true")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--device", default="cuda")
    run.add_argument("--device-map", default="auto")
    run.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    run.add_argument("--attn-implementation", default="")
    run.add_argument("--min-pixels", type=int, default=50176)
    run.add_argument("--max-pixels", type=int, default=50176)
    run.add_argument("--use-fast-processor", action="store_true")
    run.add_argument("--target-delimiter", default=" ")
    run.add_argument("--allow-missing-images", action="store_true")

    audit = subparsers.add_parser("audit", help="Audit spatial effects by layer.")
    audit.add_argument("--records", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument("--bootstrap-repeats", type=int, default=2000)
    audit.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.command == "audit":
        from recap.qwdc_patching_audit import audit_layerwise_spatial_patching

        report = audit_layerwise_spatial_patching(
            read_jsonl(args.records),
            bootstrap_repeats=args.bootstrap_repeats,
            seed=args.seed,
        )
        write_json(args.output, report)
        print(report)
        return

    from recap.qwen_qwdc_patching import (
        run_qwen_qwdc_layerwise_spatial_patching,
    )

    records = read_jsonl(args.scores)
    if args.limit is not None:
        records = records[: args.limit]
    output = run_qwen_qwdc_layerwise_spatial_patching(
        records,
        read_jsonl(args.annotations),
        pretrained=args.pretrained,
        layer_indices=[
            int(value) for value in args.layers.split(",") if value.strip()
        ],
        k_values=[int(value) for value in args.k_values.split(",") if value.strip()],
        random_repeats=args.random_repeats,
        seed=args.seed,
        rank_mode=args.rank_mode,
        overlap_threshold=args.overlap_threshold,
        disjoint_controls=not args.allow_overlap_controls,
        device=args.device,
        device_map=args.device_map,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation or None,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        use_fast_processor=args.use_fast_processor,
        target_delimiter=args.target_delimiter,
        strict_images=not args.allow_missing_images,
    )
    write_jsonl(args.output, output)
    print(f"Wrote {len(output)} layer-wise patching records to {args.output}")


if __name__ == "__main__":
    main()
