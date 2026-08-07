"""CLI for QWDC localization and activation-patching validation."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json, write_jsonl
from recap.qwdc_faithfulness import evaluate_bbox_localization, summarize_patching


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate QWDC witness faithfulness.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    localize = subparsers.add_parser("localize", help="Evaluate saved entity maps against subject/object boxes.")
    localize.add_argument("--scores", required=True)
    localize.add_argument("--annotations", required=True)
    localize.add_argument("--output", required=True)
    localize.add_argument("--samples-output", default="")

    patch = subparsers.add_parser("patch-qwen", help="Run top-k and matched-random activation patching.")
    patch.add_argument("--scores", required=True)
    patch.add_argument("--output", required=True)
    patch.add_argument("--pretrained", required=True)
    patch.add_argument("--k-values", default="1,3,5")
    patch.add_argument("--random-repeats", type=int, default=3)
    patch.add_argument("--seed", type=int, default=0)
    patch.add_argument("--rank-mode", choices=["absolute", "positive", "negative"], default="positive")
    patch.add_argument("--limit", type=int, default=None)
    patch.add_argument("--device", default="cuda")
    patch.add_argument("--device-map", default="auto")
    patch.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    patch.add_argument("--attn-implementation", default="")
    patch.add_argument("--min-pixels", type=int, default=50176)
    patch.add_argument("--max-pixels", type=int, default=50176)
    patch.add_argument("--use-fast-processor", action="store_true")
    patch.add_argument("--target-delimiter", default=" ")
    patch.add_argument("--allow-missing-images", action="store_true")

    patch_llava = subparsers.add_parser("patch-llava", help="Run LLaVA top-k and matched-random activation patching.")
    patch_llava.add_argument("--scores", required=True)
    patch_llava.add_argument("--output", required=True)
    patch_llava.add_argument("--pretrained", required=True)
    patch_llava.add_argument("--revision", default="main")
    patch_llava.add_argument("--k-values", default="1,3,5")
    patch_llava.add_argument("--random-repeats", type=int, default=3)
    patch_llava.add_argument("--seed", type=int, default=0)
    patch_llava.add_argument("--rank-mode", choices=["absolute", "positive", "negative"], default="absolute")
    patch_llava.add_argument("--limit", type=int, default=None)
    patch_llava.add_argument("--device", default="cuda")
    patch_llava.add_argument("--device-map", default="auto")
    patch_llava.add_argument("--dtype", default="float16", choices=["auto", "bfloat16", "float16", "float32"])
    patch_llava.add_argument("--trust-remote-code", action="store_true")
    patch_llava.add_argument("--attn-implementation", default="")
    patch_llava.add_argument("--chat-template", default=None)
    patch_llava.add_argument("--target-delimiter", default=" ")
    patch_llava.add_argument("--allow-missing-images", action="store_true")

    patch_internvl = subparsers.add_parser("patch-internvl", help="Run InternVL top-k and matched-random activation patching.")
    patch_internvl.add_argument("--scores", required=True)
    patch_internvl.add_argument("--output", required=True)
    patch_internvl.add_argument("--pretrained", required=True)
    patch_internvl.add_argument("--revision", default="main")
    patch_internvl.add_argument("--k-values", default="1,3,5")
    patch_internvl.add_argument("--random-repeats", type=int, default=3)
    patch_internvl.add_argument("--seed", type=int, default=0)
    patch_internvl.add_argument("--rank-mode", choices=["absolute", "positive", "negative"], default="absolute")
    patch_internvl.add_argument("--limit", type=int, default=None)
    patch_internvl.add_argument("--device", default="cuda")
    patch_internvl.add_argument("--device-map", default="auto")
    patch_internvl.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    patch_internvl.add_argument("--trust-remote-code", action="store_true")
    patch_internvl.add_argument("--low-cpu-mem-usage", action="store_true")
    patch_internvl.add_argument("--attn-implementation", default="")
    patch_internvl.add_argument("--min-patches", type=int, default=1)
    patch_internvl.add_argument("--max-patches", type=int, default=12)
    patch_internvl.add_argument("--target-delimiter", default=" ")
    patch_internvl.add_argument("--allow-missing-images", action="store_true")

    summarize = subparsers.add_parser("summarize-patching", help="Aggregate patching margin drops and AOPC.")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "localize":
        report = evaluate_bbox_localization(read_jsonl(args.scores), read_jsonl(args.annotations))
        samples = report.pop("samples")
        if args.samples_output:
            write_jsonl(args.samples_output, samples)
        write_json(args.output, report)
        print(report)
        return

    if args.command == "patch-qwen":
        from recap.qwen_qwdc_patching import run_qwen_qwdc_patching

        records = read_jsonl(args.scores)
        if args.limit is not None:
            records = records[: args.limit]
        output = run_qwen_qwdc_patching(
            records,
            pretrained=args.pretrained,
            k_values=[int(value) for value in args.k_values.split(",") if value.strip()],
            random_repeats=args.random_repeats,
            seed=args.seed,
            rank_mode=args.rank_mode,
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
        print(f"Wrote {len(output)} activation-patching records to {args.output}")
        return

    if args.command == "patch-llava":
        from recap.llava_qwdc_patching import run_llava_qwdc_patching

        records = read_jsonl(args.scores)
        if args.limit is not None:
            records = records[: args.limit]
        output = run_llava_qwdc_patching(
            records,
            pretrained=args.pretrained,
            revision=args.revision,
            k_values=[int(value) for value in args.k_values.split(",") if value.strip()],
            random_repeats=args.random_repeats,
            seed=args.seed,
            rank_mode=args.rank_mode,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation or None,
            chat_template=args.chat_template,
            target_delimiter=args.target_delimiter,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, output)
        print(f"Wrote {len(output)} LLaVA activation-patching records to {args.output}")
        return

    if args.command == "patch-internvl":
        from recap.internvl_qwdc_patching import run_internvl_qwdc_patching

        records = read_jsonl(args.scores)
        if args.limit is not None:
            records = records[: args.limit]
        output = run_internvl_qwdc_patching(
            records,
            pretrained=args.pretrained,
            revision=args.revision,
            k_values=[int(value) for value in args.k_values.split(",") if value.strip()],
            random_repeats=args.random_repeats,
            seed=args.seed,
            rank_mode=args.rank_mode,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            attn_implementation=args.attn_implementation or None,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
            target_delimiter=args.target_delimiter,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, output)
        print(f"Wrote {len(output)} InternVL activation-patching records to {args.output}")
        return

    report = summarize_patching(read_jsonl(args.records))
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
