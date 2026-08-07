#!/usr/bin/env python3
"""Verify that VSR entity spans can be recovered from the visible question."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.qwdc_entity import extract_relation_entities


def _question_only_probe(question: str) -> dict[str, str]:
    text = str(question).strip().rstrip("?. ")
    contains = re.fullmatch(
        r"Does\s+(.+?)\s+contain\s+(.+)",
        text,
        flags=re.IGNORECASE,
    )
    if contains:
        text = f"{contains.group(1)} contains {contains.group(2)}"
    else:
        text = re.sub(r"^(?:Is|Are)\s+", "", text, flags=re.IGNORECASE)
    return {"question": text}


def _entity_pair(value: tuple[str, str, str]) -> tuple[str, str]:
    return value[0].strip().lower(), value[1].strip().lower()


def audit(path: Path) -> dict[str, Any]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    current_pairs = 0
    question_pairs = 0
    exact_pair_matches = 0
    fallback_agreements = 0
    relation_matches = 0
    mismatches = []
    for row in rows:
        current = extract_relation_entities(row)
        question_only = extract_relation_entities(
            _question_only_probe(row.get("question", ""))
        )
        current_has_pair = all(_entity_pair(current))
        question_has_pair = all(_entity_pair(question_only))
        current_pairs += int(current_has_pair)
        question_pairs += int(question_has_pair)
        relation_matches += int(current[2] == question_only[2])
        if current_has_pair:
            matched = (
                _entity_pair(current) == _entity_pair(question_only)
                and current[2] == question_only[2]
            )
            exact_pair_matches += int(matched)
            if not matched and len(mismatches) < 20:
                mismatches.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "question": row.get("question", ""),
                        "current": current,
                        "question_only": question_only,
                    }
                )
        elif not question_has_pair:
            fallback_agreements += 1

    return {
        "num_samples": len(rows),
        "current_pair_specific": current_pairs,
        "question_only_pair_specific": question_pairs,
        "exact_pair_and_relation_matches": exact_pair_matches,
        "fallback_agreements": fallback_agreements,
        "relation_matches": relation_matches,
        "pair_coverage": question_pairs / len(rows) if rows else 0.0,
        "all_operational_maps_equivalent": (
            exact_pair_matches == current_pairs
            and fallback_agreements == len(rows) - current_pairs
        ),
        "mismatches": mismatches,
    }


def _markdown(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# VSR Question-Only Entity-Span Audit",
            "",
            f"- Samples: {report['num_samples']}.",
            f"- Pair-specific maps in cached experiment: "
            f"{report['current_pair_specific']}/{report['num_samples']}.",
            f"- Pair-specific maps from visible question only: "
            f"{report['question_only_pair_specific']}/{report['num_samples']}.",
            f"- Exact pair-and-relation matches: "
            f"{report['exact_pair_and_relation_matches']}/"
            f"{report['current_pair_specific']}.",
            f"- Full-question fallback agreements: "
            f"{report['fallback_agreements']}/"
            f"{report['num_samples'] - report['current_pair_specific']}.",
            f"- Operational witness maps equivalent: "
            f"{report['all_operational_maps_equivalent']}.",
            "",
            "The question-only parser receives no caption, relation field, "
            "bounding box, target label, or benchmark annotation.",
            "",
        ]
    )


def _latex(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\footnotesize",
            r"\begin{tabular}{@{}lr@{}}",
            r"\toprule",
            r"Question-only span audit & Count \\",
            r"\midrule",
            f"Pair-specific maps & {report['question_only_pair_specific']}/"
            f"{report['num_samples']} \\\\",
            f"Exact cached-map matches & "
            f"{report['exact_pair_and_relation_matches']}/"
            f"{report['current_pair_specific']} \\\\",
            f"Fallback agreements & {report['fallback_agreements']}/"
            f"{report['num_samples'] - report['current_pair_specific']} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{VSR entity-span audit using only the visible question. "
            r"No caption, relation metadata, box, or target label is provided.}",
            r"\label{tab:vsr-question-only-spans}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probes",
        type=Path,
        default=ROOT / "runs" / "published_baselines_matrix" / "vsr_probes.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "wep_vsr_question_only_spans_v1",
    )
    args = parser.parse_args()
    report = audit(args.probes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "audit.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    (args.output_dir / "table_vsr_question_only_spans.tex").write_text(
        _latex(report), encoding="utf-8"
    )
    print(args.output_dir / "audit.md")


if __name__ == "__main__":
    main()
