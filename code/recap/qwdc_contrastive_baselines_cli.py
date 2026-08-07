"""CLI for contrastive hallucination-detection baselines."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl
from recap.qwdc_contrastive_baselines import (
    DEFAULT_CONTRASTIVE_ALPHAS,
    DEFAULT_HEDGE_VIEWS,
    DEFAULT_ICD_TEMPLATE,
    DEFAULT_VCD_VIEW,
    derive_contrastive_risks_from_records,
    iter_qwen_icd_margin_records,
    iter_qwen_fast_contrastive_records,
    iter_internvl_contrastive_baselines,
    iter_internvl_fast_contrastive_records,
    iter_llava_contrastive_baselines,
    iter_llava_fast_contrastive_records,
    iter_qwen_contrastive_baselines,
    summarize_contrastive_baselines,
    write_jsonl,
    write_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run contrastive VLM hallucination baselines.")
    sub = parser.add_subparsers(dest="command", required=True)

    qwen = sub.add_parser("score-qwen")
    _add_common_score_args(qwen)
    _add_qwen_model_args(qwen)

    qwen_fast = sub.add_parser("score-qwen-fast", help="Batch Qwen orig/VCD/ICD logits for published baselines.")
    _add_common_score_args(qwen_fast)
    qwen_fast.add_argument("--batch-size", type=int, default=64)
    _add_qwen_model_args(qwen_fast)

    qwen_icd = sub.add_parser("score-qwen-icd", help="Score only ICD disturbed-instruction logits for saved records.")
    qwen_icd.add_argument("--records", required=True)
    qwen_icd.add_argument("--output", required=True)
    qwen_icd.add_argument("--candidates", default="")
    qwen_icd.add_argument("--icd-template", default=DEFAULT_ICD_TEMPLATE)
    qwen_icd.add_argument("--contrastive-alphas", default=_format_alphas(DEFAULT_CONTRASTIVE_ALPHAS))
    qwen_icd.add_argument("--target-delimiter", default=" ")
    qwen_icd.add_argument("--batch-size", type=int, default=8)
    qwen_icd.add_argument("--limit", type=int, default=None)
    qwen_icd.add_argument("--allow-missing-images", action="store_true")
    _add_qwen_model_args(qwen_icd)

    llava = sub.add_parser("score-llava")
    _add_common_score_args(llava)
    _add_llava_model_args(llava)

    llava_fast = sub.add_parser("score-llava-fast", help="Batch LLaVA orig/VCD/ICD logits for published baselines.")
    _add_common_score_args(llava_fast)
    llava_fast.add_argument("--batch-size", type=int, default=16)
    _add_llava_model_args(llava_fast)

    internvl = sub.add_parser("score-internvl")
    _add_common_score_args(internvl)
    _add_internvl_model_args(internvl)

    internvl_fast = sub.add_parser("score-internvl-fast", help="Batch InternVL orig/VCD/ICD logits for published baselines.")
    _add_common_score_args(internvl_fast)
    internvl_fast.add_argument("--batch-size", type=int, default=8)
    _add_internvl_model_args(internvl_fast)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("--records", required=True)
    summarize.add_argument("--output", required=True)

    derive = sub.add_parser("derive", help="Recompute VCD/ICD margin risks from saved contrastive logits.")
    derive.add_argument("--records", required=True)
    derive.add_argument("--output", required=True)
    derive.add_argument("--contrastive-alphas", default=_format_alphas(DEFAULT_CONTRASTIVE_ALPHAS))

    args = parser.parse_args()
    if args.command == "summarize":
        report = summarize_contrastive_baselines(read_jsonl(args.records))
        paths = write_summary(args.output, report)
        print({**paths, "num_samples": report["num_samples"]})
        return
    if args.command == "derive":
        rows = derive_contrastive_risks_from_records(
            read_jsonl(args.records),
            contrastive_alphas=_parse_alphas(args.contrastive_alphas),
        )
        count = write_jsonl(args.output, rows)
        print(f"Wrote {count} derived contrastive baseline records to {args.output}")
        return
    if args.command == "score-qwen-icd":
        records = read_jsonl(args.records)
        if args.limit is not None:
            records = records[: args.limit]
        candidates = [value.strip() for value in args.candidates.split(",") if value.strip()] or None
        rows = iter_qwen_icd_margin_records(
            records,
            pretrained=args.pretrained,
            icd_template=args.icd_template,
            contrastive_alphas=_parse_alphas(args.contrastive_alphas),
            candidates=candidates,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
            target_delimiter=args.target_delimiter,
            batch_size=args.batch_size,
            strict_images=not args.allow_missing_images,
        )
        count = write_jsonl(args.output, rows)
        print(f"Wrote {count} ICD-margin records to {args.output}")
        return

    probes = read_jsonl(args.probes)
    if args.limit is not None:
        filtered = [row for row in probes if not args.probe_name or str(row.get("probe", "")) == args.probe_name]
        keep_ids = {id(row) for row in filtered[: args.limit]}
        probes = [row for row in probes if id(row) in keep_ids]

    common = {
        "probes": probes,
        "pretrained": args.pretrained,
        "candidates": [value.strip() for value in args.candidates.split(",") if value.strip()],
        "probe_name": args.probe_name,
        "vcd_view": args.vcd_view,
        "hedge_views": [value.strip() for value in args.hedge_views.split(",") if value.strip()],
        "include_m3id": not args.no_m3id,
        "include_icd": not args.no_icd,
        "icd_template": args.icd_template,
        "contrastive_alphas": _parse_alphas(args.contrastive_alphas),
        "device": args.device,
        "device_map": args.device_map,
        "dtype": args.dtype,
        "target_delimiter": args.target_delimiter,
        "strict_images": not args.allow_missing_images,
    }
    if args.command == "score-qwen-fast":
        fast_common = dict(common)
        fast_common.pop("hedge_views", None)
        fast_common.pop("include_m3id", None)
        fast_common.pop("include_icd", None)
        rows = iter_qwen_fast_contrastive_records(
            **fast_common,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
            batch_size=args.batch_size,
        )
    elif args.command == "score-qwen":
        rows = iter_qwen_contrastive_baselines(
            **common,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
        )
    elif args.command == "score-llava-fast":
        fast_common = dict(common)
        fast_common.pop("hedge_views", None)
        fast_common.pop("include_m3id", None)
        fast_common.pop("include_icd", None)
        rows = iter_llava_fast_contrastive_records(
            **fast_common,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation or None,
            chat_template=args.chat_template or None,
            batch_size=args.batch_size,
        )
    elif args.command == "score-llava":
        rows = iter_llava_contrastive_baselines(
            **common,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation or None,
            chat_template=args.chat_template or None,
        )
    elif args.command == "score-internvl-fast":
        fast_common = dict(common)
        fast_common.pop("hedge_views", None)
        fast_common.pop("include_m3id", None)
        fast_common.pop("include_icd", None)
        rows = iter_internvl_fast_contrastive_records(
            **fast_common,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            attn_implementation=args.attn_implementation or None,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
            batch_size=args.batch_size,
        )
    elif args.command == "score-internvl":
        rows = iter_internvl_contrastive_baselines(
            **common,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=args.low_cpu_mem_usage,
            attn_implementation=args.attn_implementation or None,
            min_patches=args.min_patches,
            max_patches=args.max_patches,
        )
    else:
        raise ValueError(args.command)
    count = write_jsonl(args.output, rows)
    print(f"Wrote {count} contrastive baseline records to {args.output}")


def _add_common_score_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--probes", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidates", default="yes,no")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--vcd-view", default=DEFAULT_VCD_VIEW, choices=["blur", "gray", "downsample", "blank", "flip"])
    parser.add_argument("--hedge-views", default=",".join(DEFAULT_HEDGE_VIEWS))
    parser.add_argument("--no-m3id", action="store_true")
    parser.add_argument("--no-icd", action="store_true")
    parser.add_argument("--icd-template", default=DEFAULT_ICD_TEMPLATE)
    parser.add_argument("--contrastive-alphas", default=_format_alphas(DEFAULT_CONTRASTIVE_ALPHAS))
    parser.add_argument("--target-delimiter", default=" ")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-missing-images", action="store_true")


def _add_qwen_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--attn-implementation", default="")
    parser.add_argument("--min-pixels", type=int, default=50176)
    parser.add_argument("--max-pixels", type=int, default=50176)
    parser.add_argument("--use-fast-processor", action="store_true")


def _add_llava_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="float16", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--chat-template", default="")


def _add_internvl_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--low-cpu-mem-usage", action="store_true")
    parser.add_argument("--attn-implementation", default="")
    parser.add_argument("--min-patches", type=int, default=1)
    parser.add_argument("--max-patches", type=int, default=12)


def _parse_alphas(value: str) -> list[float]:
    alphas = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    return alphas or [1.0]


def _format_alphas(values) -> str:
    return ",".join(f"{float(value):g}" for value in values)


if __name__ == "__main__":
    main()
