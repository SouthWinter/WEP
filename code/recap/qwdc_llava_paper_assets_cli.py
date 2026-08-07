"""CLI for LLaVA QWDC paper assets."""

from __future__ import annotations

import argparse

from recap.qwdc_llava_paper_assets import build_llava_paper_assets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper assets for LLaVA confidence/QWDC fusion results.")
    parser.add_argument("--summary-json", default="runs/backbone_llava_qwdc_ci_complementarity_summary.json")
    parser.add_argument("--output-dir", default="runs/backbone_llava_qwdc_paper_assets")
    parser.add_argument("--model-name", default="LLaVA")
    parser.add_argument("--file-prefix", default="llava")
    args = parser.parse_args()
    print(
        build_llava_paper_assets(
            summary_json=args.summary_json,
            output_dir=args.output_dir,
            model_name=args.model_name,
            file_prefix=args.file_prefix,
        )
    )


if __name__ == "__main__":
    main()
