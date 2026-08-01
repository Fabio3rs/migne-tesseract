#!/usr/bin/env python3
"""Measure H(current character | previous character), stratified by transition."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

try:
    from scripts.unicode_analysis_common import (
        add_input_arguments,
        codepoints,
        conditional_entropy,
        display_text,
        iter_sequences,
        print_input_summary,
        resolve_input_files,
        shannon_entropy,
        transition_class,
        unicode_escape,
        unicode_names,
        write_tsv,
    )
except ModuleNotFoundError:
    from unicode_analysis_common import (  # type: ignore
        add_input_arguments,
        codepoints,
        conditional_entropy,
        display_text,
        iter_sequences,
        print_input_summary,
        resolve_input_files,
        shannon_entropy,
        transition_class,
        unicode_escape,
        unicode_names,
        write_tsv,
    )


SUMMARY_FIELDS = (
    "transition_type",
    "samples",
    "distinct_previous",
    "distinct_current",
    "distinct_pairs",
    "h_current_bits",
    "h_current_given_previous_bits",
    "conditional_perplexity",
)
CONTEXT_FIELDS = (
    "transition_type",
    "previous_display",
    "previous_escape",
    "previous_codepoint",
    "previous_name",
    "samples",
    "distinct_current",
    "entropy_bits",
    "perplexity",
    "rare_context",
    "high_variability",
    "top_current",
)


def count_transitions(sequences):
    # transition type -> previous char -> Counter(current char)
    grouped = defaultdict(lambda: defaultdict(Counter))
    samples = 0
    codepoint_count = 0
    for sequence in sequences:
        samples += 1
        codepoint_count += len(sequence)
        for previous, current in zip(sequence, sequence[1:]):
            grouped[transition_class(previous, current)][previous][current] += 1
    return grouped, samples, codepoint_count


def summary_rows(grouped):
    for kind in sorted(grouped):
        contexts = grouped[kind]
        current_counts = Counter()
        for counter in contexts.values():
            current_counts.update(counter)
        entropy = conditional_entropy(contexts)
        yield {
            "transition_type": kind,
            "samples": sum(current_counts.values()),
            "distinct_previous": len(contexts),
            "distinct_current": len(current_counts),
            "distinct_pairs": sum(len(counter) for counter in contexts.values()),
            "h_current_bits": f"{shannon_entropy(current_counts.values()):.9f}",
            "h_current_given_previous_bits": f"{entropy:.9f}",
            "conditional_perplexity": f"{2 ** entropy:.9f}",
        }


def context_rows(grouped, rare_threshold, high_entropy_threshold, top_k):
    rows = []
    for kind, contexts in grouped.items():
        for previous, counter in contexts.items():
            count = sum(counter.values())
            entropy = shannon_entropy(counter.values())
            top = counter.most_common(top_k)
            top_text = " | ".join(
                f"{display_text(current)} [{unicode_escape(current)}]:{frequency}"
                for current, frequency in top
            )
            rows.append(
                {
                    "transition_type": kind,
                    "previous_display": display_text(previous),
                    "previous_escape": unicode_escape(previous),
                    "previous_codepoint": codepoints(previous),
                    "previous_name": unicode_names(previous),
                    "samples": count,
                    "distinct_current": len(counter),
                    "entropy_bits": f"{entropy:.9f}",
                    "perplexity": f"{2 ** entropy:.9f}",
                    "rare_context": count < rare_threshold,
                    "high_variability": entropy >= high_entropy_threshold,
                    "top_current": top_text,
                    "_entropy": entropy,
                }
            )
    return sorted(
        rows,
        key=lambda row: (
            row["transition_type"],
            not (row["rare_context"] and row["high_variability"]),
            -row["_entropy"],
            row["samples"],
            row["previous_codepoint"],
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rare-threshold", type=int, default=100)
    parser.add_argument(
        "--high-entropy-threshold",
        type=float,
        default=1.0,
        help="flag per-context entropy at or above this many bits (default: 1.0)",
    )
    parser.add_argument("--top-k", type=int, default=8)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.rare_threshold < 1 or args.high_entropy_threshold < 0 or args.top_k < 1:
        raise SystemExit("thresholds and --top-k must be non-negative/positive")
    files = resolve_input_files(args.inputs, args.pattern)
    grouped, samples, codepoint_count = count_transitions(
        iter_sequences(
            files,
            args.normalization,
            args.cross_lines,
            args.encoding_errors,
        )
    )
    summary_path = args.output_dir / "transition_entropy_summary.tsv"
    contexts_path = args.output_dir / "transition_entropy_contexts.tsv"
    rows = context_rows(
        grouped, args.rare_threshold, args.high_entropy_threshold, args.top_k
    )
    write_tsv(summary_path, SUMMARY_FIELDS, summary_rows(grouped))
    write_tsv(contexts_path, CONTEXT_FIELDS, rows)
    print_input_summary(files, samples, codepoint_count)
    confusing = sum(
        row["rare_context"] and row["high_variability"] for row in rows
    )
    print(
        f"transition_types={len(grouped)} contexts={len(rows)} "
        f"rare_high_variability_contexts={confusing}"
    )
    print(f"wrote {summary_path}")
    print(f"wrote {contexts_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
