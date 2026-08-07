"""CLI for preparing Grounded-VSR localization annotations."""

from __future__ import annotations

import argparse

from recap.grounded_vsr import prepare_grounded_vsr_annotations
from recap.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Grounded-VSR bbox annotations.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", choices=["random", "zeroshot"], default="random")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-path", default="tomhodemon/grounded-visual-spatial-reasoning")
    parser.add_argument("--metadata-file", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = prepare_grounded_vsr_annotations(
        config=args.config,
        split=args.split,
        dataset_path=args.dataset_path,
        metadata_file=args.metadata_file or None,
        cache_dir=args.cache_dir or None,
        local_files_only=args.local_files_only,
        limit=args.limit,
    )
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} Grounded-VSR annotations to {args.output}")


if __name__ == "__main__":
    main()
