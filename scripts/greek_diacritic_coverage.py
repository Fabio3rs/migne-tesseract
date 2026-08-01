#!/usr/bin/env python3
"""Audit observed vs candidate polytonic Greek base+combining-mark stacks."""

from __future__ import annotations

import argparse
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:
    from scripts.unicode_analysis_common import (
        add_input_arguments,
        codepoints,
        display_text,
        iter_sequences,
        print_input_summary,
        read_unicharset_entries,
        resolve_input_files,
        unicode_escape,
        unicode_names,
        unicharset_representation,
        write_tsv,
    )
except ModuleNotFoundError:
    from unicode_analysis_common import (  # type: ignore
        add_input_arguments,
        codepoints,
        display_text,
        iter_sequences,
        print_input_summary,
        read_unicharset_entries,
        resolve_input_files,
        unicode_escape,
        unicode_names,
        unicharset_representation,
        write_tsv,
    )


GRAVE = "\u0300"
ACUTE = "\u0301"
MACRON = "\u0304"
BREVE = "\u0306"
DIAERESIS = "\u0308"
SMOOTH = "\u0313"
ROUGH = "\u0314"
PERISPOMENI = "\u0342"
YPOGEGRAMMENI = "\u0345"

LOWER_VOWELS = "αεηιουω"
UPPER_VOWELS = "ΑΕΗΙΟΥΩ"
POLYTONIC_BASES = set(LOWER_VOWELS + UPPER_VOWELS + "ρΡ")

COVERAGE_FIELDS = (
    "base_stack_display",
    "base_stack_escape",
    "base_stack_codepoints",
    "base_stack_names",
    "base",
    "marks_display",
    "marks_escape",
    "mark_count",
    "corpus_count",
    "is_rare",
    "observed",
    "core_candidate",
    "unicode_precomposed",
    "coverage_status",
    "unicharset_exact_nfd_entry",
    "unicharset_nfc_entry",
    "unicharset_all_nfd_parts",
)
SIGNATURE_FIELDS = (
    "marks_display",
    "marks_escape",
    "marks_codepoints",
    "marks_names",
    "mark_count",
    "corpus_count",
    "observed_base_stacks",
    "core_candidate_base_stacks",
    "unicode_precomposed_base_stacks",
    "coverage_status",
)


def is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def canonical_cluster(base: str, marks: str) -> tuple[str, ...]:
    return tuple(unicodedata.normalize("NFD", base + marks))


def iter_starter_mark_clusters(sequence: str):
    """Yield canonical combining sequences as starter + following marks."""
    cluster: list[str] = []
    for char in sequence:
        if is_mark(char):
            if cluster:
                cluster.append(char)
            else:
                # Preserve an orphan mark as a mark-only diagnostic cluster.
                yield (char,)
        else:
            if cluster:
                yield tuple(cluster)
            cluster = [char]
    if cluster:
        yield tuple(cluster)


def count_observed_stacks(sequences):
    counts = Counter()
    orphan_marks = 0
    samples = 0
    codepoint_count = 0
    for sequence in sequences:
        samples += 1
        codepoint_count += len(sequence)
        for cluster in iter_starter_mark_clusters(sequence):
            if is_mark(cluster[0]):
                orphan_marks += 1
            elif cluster[0] in POLYTONIC_BASES and len(cluster) > 1:
                counts[cluster] += 1
    return counts, orphan_marks, samples, codepoint_count


def core_candidate_inventory() -> set[tuple[str, ...]]:
    """Build a transparent, base-sensitive diagnostic inventory.

    This is a candidate inventory rather than a claim about word-level
    grammatical validity.  It enforces the important orthographic constraints:
    one accent slot; breathing and diaeresis are mutually exclusive;
    ypogegrammeni only on alpha/eta/omega; no perispomeni on short epsilon or
    omicron.  Word position, dialect, vowel quantity and capitalization can
    impose additional restrictions.
    """
    inventory: set[tuple[str, ...]] = set()
    accents = ("", GRAVE, ACUTE, PERISPOMENI)
    breathings = ("", SMOOTH, ROUGH)
    for base in LOWER_VOWELS + UPPER_VOWELS:
        lower = base.lower()
        allowed_accents = accents if lower not in "εο" else ("", GRAVE, ACUTE)
        articulations = list(breathings)
        if lower in "ιυ":
            articulations.append(DIAERESIS)
        subscripts = ("", YPOGEGRAMMENI) if lower in "αηω" else ("",)
        for articulation in articulations:
            for accent in allowed_accents:
                for subscript in subscripts:
                    marks = articulation + accent + subscript
                    if marks:
                        inventory.add(canonical_cluster(base, marks))
    for base in "ρΡ":
        for breathing in (SMOOTH, ROUGH):
            inventory.add(canonical_cluster(base, breathing))
    return inventory


def unicode_precomposed_inventory() -> set[tuple[str, ...]]:
    """Find canonical Greek decompositions represented by one Unicode scalar."""
    inventory: set[tuple[str, ...]] = set()
    for value in range(sys.maxunicode + 1):
        char = chr(value)
        if not unicodedata.category(char).startswith("L"):
            continue
        decomposition = tuple(unicodedata.normalize("NFD", char))
        if (
            len(decomposition) > 1
            and decomposition[0] in POLYTONIC_BASES
            and all(is_mark(mark) for mark in decomposition[1:])
        ):
            inventory.add(decomposition)
    return inventory


def coverage_status(observed: bool, count: int, candidate: bool, rare_threshold: int):
    if observed and count < rare_threshold:
        return "observed_rare"
    if observed:
        return "observed"
    if candidate:
        return "candidate_absent"
    return "not_in_core_candidate_inventory"


def coverage_rows(observed, core, unicode_inventory, rare_threshold, entries=None):
    universe = set(observed) | core | unicode_inventory
    rows = []
    for cluster in universe:
        base = cluster[0]
        marks = cluster[1:]
        count = observed.get(cluster, 0)
        candidate = cluster in core
        row = {
            "base_stack_display": display_text("".join(cluster)),
            "base_stack_escape": unicode_escape("".join(cluster)),
            "base_stack_codepoints": codepoints("".join(cluster)),
            "base_stack_names": unicode_names("".join(cluster)),
            "base": base,
            "marks_display": display_text("".join(marks)),
            "marks_escape": unicode_escape("".join(marks)),
            "mark_count": len(marks),
            "corpus_count": count,
            "is_rare": 0 < count < rare_threshold,
            "observed": count > 0,
            "core_candidate": candidate,
            "unicode_precomposed": cluster in unicode_inventory,
            "coverage_status": coverage_status(
                count > 0, count, candidate, rare_threshold
            ),
        }
        row.update(unicharset_representation(cluster, entries))
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            row["coverage_status"] != "candidate_absent",
            row["coverage_status"] != "observed_rare",
            row["corpus_count"],
            row["base_stack_codepoints"],
        ),
    )


def signature_rows(observed, core, unicode_inventory, rare_threshold):
    by_signature = defaultdict(
        lambda: {"observed": Counter(), "core": set(), "unicode": set()}
    )
    for cluster, count in observed.items():
        by_signature[cluster[1:]]["observed"][cluster] = count
    for cluster in core:
        by_signature[cluster[1:]]["core"].add(cluster)
    for cluster in unicode_inventory:
        by_signature[cluster[1:]]["unicode"].add(cluster)
    rows = []
    for marks, groups in by_signature.items():
        count = sum(groups["observed"].values())
        observed_types = len(groups["observed"])
        core_types = len(groups["core"])
        if observed_types and count < rare_threshold:
            status = "observed_rare"
        elif observed_types:
            status = "observed"
        elif core_types:
            status = "candidate_absent"
        else:
            status = "unicode_only_absent"
        mark_text = "".join(marks)
        rows.append(
            {
                "marks_display": display_text(mark_text),
                "marks_escape": unicode_escape(mark_text),
                "marks_codepoints": codepoints(mark_text),
                "marks_names": unicode_names(mark_text),
                "mark_count": len(marks),
                "corpus_count": count,
                "observed_base_stacks": observed_types,
                "core_candidate_base_stacks": core_types,
                "unicode_precomposed_base_stacks": len(groups["unicode"]),
                "coverage_status": status,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["coverage_status"] != "candidate_absent",
            row["coverage_status"] != "observed_rare",
            row["corpus_count"],
            row["marks_codepoints"],
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rare-threshold", type=int, default=100)
    parser.add_argument(
        "--unicharset",
        type=Path,
        help="optional Tesseract (lstm-)unicharset to audit label representation",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.rare_threshold < 1:
        raise SystemExit("--rare-threshold must be positive")
    files = resolve_input_files(args.inputs, args.pattern)
    observed, orphan_marks, samples, codepoint_count = count_observed_stacks(
        iter_sequences(
            files,
            args.normalization,
            args.cross_lines,
            args.encoding_errors,
        )
    )
    core = core_candidate_inventory()
    unicode_inventory = unicode_precomposed_inventory()
    entries = read_unicharset_entries(args.unicharset) if args.unicharset else None
    coverage = coverage_rows(
        observed, core, unicode_inventory, args.rare_threshold, entries
    )
    signatures = signature_rows(
        observed, core, unicode_inventory, args.rare_threshold
    )
    coverage_path = args.output_dir / "greek_base_stack_coverage.tsv"
    signature_path = args.output_dir / "greek_stack_signatures.tsv"
    write_tsv(coverage_path, COVERAGE_FIELDS, coverage)
    write_tsv(signature_path, SIGNATURE_FIELDS, signatures)
    print_input_summary(files, samples, codepoint_count)
    print(
        f"observed_base_stacks={len(observed)} "
        f"observed_signatures={len({cluster[1:] for cluster in observed})} "
        f"core_candidate_base_stacks={len(core)} "
        f"core_candidate_signatures={len({cluster[1:] for cluster in core})} "
        f"unicode_precomposed_base_stacks={len(unicode_inventory)}"
    )
    print(
        f"candidate_base_stacks_absent={sum(row['coverage_status'] == 'candidate_absent' for row in coverage)} "
        f"observed_base_stacks_rare(<{args.rare_threshold})="
        f"{sum(row['coverage_status'] == 'observed_rare' for row in coverage)} "
        f"orphan_marks={orphan_marks}"
    )
    if entries is not None:
        observed_rows = [row for row in coverage if row["observed"]]
        print(
            f"unicharset_entries={len(entries)} "
            f"observed_stacks_with_nfc_label="
            f"{sum(bool(row.get('unicharset_nfc_entry')) for row in observed_rows)} "
            f"observed_stacks_with_all_nfd_parts="
            f"{sum(bool(row.get('unicharset_all_nfd_parts')) for row in observed_rows)}"
        )
    print(f"wrote {coverage_path}")
    print(f"wrote {signature_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
