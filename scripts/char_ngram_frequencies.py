#!/usr/bin/env python3
"""Count character n-grams after canonical decomposition (NFD by default)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

try:
    from scripts.unicode_analysis_common import (
        add_input_arguments,
        class_pattern,
        codepoints,
        display_text,
        iter_sequences,
        print_input_summary,
        resolve_input_files,
        unicode_escape,
        unicode_names,
        write_tsv,
    )
except ModuleNotFoundError:  # Allow direct execution from scripts/.
    from unicode_analysis_common import (  # type: ignore
        add_input_arguments,
        class_pattern,
        codepoints,
        display_text,
        iter_sequences,
        print_input_summary,
        resolve_input_files,
        unicode_escape,
        unicode_names,
        write_tsv,
    )


FIELDS = (
    "n",
    "count",
    "total_ngrams_for_n",
    "frequency_per_million",
    "is_rare",
    "display",
    "unicode_escape",
    "codepoints",
    "names",
    "class_pattern",
    "contains_mark",
)


def count_ngrams(sequences, orders=(2, 3, 4)):
    counters = {order: Counter() for order in orders}
    samples = 0
    codepoint_count = 0
    for sequence in sequences:
        samples += 1
        codepoint_count += len(sequence)
        for order, counter in counters.items():
            counter.update(
                sequence[index : index + order]
                for index in range(max(0, len(sequence) - order + 1))
            )
    return counters, samples, codepoint_count


def make_rows(counters, rare_threshold, min_count=1, max_count=None, marks_only=False):
    for order in sorted(counters):
        counter = counters[order]
        denominator = sum(counter.values())
        for ngram, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
            has_mark = "M" in class_pattern(ngram)
            if count < min_count or (max_count is not None and count > max_count):
                continue
            if marks_only and not has_mark:
                continue
            yield {
                "n": order,
                "count": count,
                "total_ngrams_for_n": denominator,
                "frequency_per_million": f"{count / denominator * 1_000_000:.6f}",
                "is_rare": count < rare_threshold,
                "display": display_text(ngram),
                "unicode_escape": unicode_escape(ngram),
                "codepoints": codepoints(ngram),
                "names": unicode_names(ngram),
                "class_pattern": class_pattern(ngram),
                "contains_mark": has_mark,
            }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="output TSV file")
    parser.add_argument(
        "--orders",
        type=int,
        nargs="+",
        choices=range(1, 9),
        default=(2, 3, 4),
        help="n-gram orders (default: 2 3 4)",
    )
    parser.add_argument(
        "--rare-threshold",
        type=int,
        default=100,
        help="mark counts below this value as rare (default: 100)",
    )
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--max-count", type=int)
    parser.add_argument(
        "--marks-only",
        action="store_true",
        help="write only n-grams containing at least one combining mark",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.rare_threshold < 1 or args.min_count < 1:
        raise SystemExit("--rare-threshold and --min-count must be positive")
    if args.max_count is not None and args.max_count < args.min_count:
        raise SystemExit("--max-count must be greater than or equal to --min-count")
    files = resolve_input_files(args.inputs, args.pattern)
    counters, samples, codepoint_count = count_ngrams(
        iter_sequences(
            files,
            args.normalization,
            args.cross_lines,
            args.encoding_errors,
        ),
        tuple(sorted(set(args.orders))),
    )
    write_tsv(
        args.output,
        FIELDS,
        make_rows(
            counters,
            args.rare_threshold,
            args.min_count,
            args.max_count,
            args.marks_only,
        ),
    )
    print_input_summary(files, samples, codepoint_count)
    for order, counter in sorted(counters.items()):
        rare = sum(1 for count in counter.values() if count < args.rare_threshold)
        print(
            f"n={order} tokens={sum(counter.values())} all_types={len(counter)} "
            f"all_rare_types(<{args.rare_threshold})={rare}"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
