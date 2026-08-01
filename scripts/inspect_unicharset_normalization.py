#!/usr/bin/env python3
"""Report whether Tesseract unicharset labels are precomposed or mark sequences."""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

try:
    from scripts.unicode_analysis_common import (
        codepoints,
        display_text,
        read_unicharset_entries,
        unicode_escape,
        unicode_names,
        write_tsv,
    )
except ModuleNotFoundError:
    from unicode_analysis_common import (  # type: ignore
        codepoints,
        display_text,
        read_unicharset_entries,
        unicode_escape,
        unicode_names,
        write_tsv,
    )


FIELDS = (
    "label_display",
    "label_escape",
    "label_codepoints",
    "label_names",
    "label_length",
    "normalization_form",
    "nfd_display",
    "nfd_escape",
    "nfd_codepoints",
    "nfd_names",
    "nfd_length",
    "canonically_decomposes",
    "contains_mark_in_label",
    "contains_mark_in_nfd",
    "all_nfd_parts_are_labels",
)


def normalization_form(text: str) -> str:
    forms = [
        form
        for form in ("NFC", "NFD", "NFKC", "NFKD")
        if unicodedata.is_normalized(form, text)
    ]
    return "+".join(forms) or "none"


def make_rows(entries):
    for entry in sorted(entries, key=lambda value: tuple(ord(char) for char in value)):
        label = "".join(entry)
        nfd = unicodedata.normalize("NFD", label)
        nfd_tuple = tuple(nfd)
        yield {
            "label_display": display_text(label),
            "label_escape": unicode_escape(label),
            "label_codepoints": codepoints(label),
            "label_names": unicode_names(label),
            "label_length": len(label),
            "normalization_form": normalization_form(label),
            "nfd_display": display_text(nfd),
            "nfd_escape": unicode_escape(nfd),
            "nfd_codepoints": codepoints(nfd),
            "nfd_names": unicode_names(nfd),
            "nfd_length": len(nfd),
            "canonically_decomposes": nfd != label,
            "contains_mark_in_label": any(
                unicodedata.category(char).startswith("M") for char in label
            ),
            "contains_mark_in_nfd": any(
                unicodedata.category(char).startswith("M") for char in nfd
            ),
            "all_nfd_parts_are_labels": all((char,) in entries for char in nfd_tuple),
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unicharset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    entries = read_unicharset_entries(args.unicharset)
    rows = list(make_rows(entries))
    write_tsv(args.output, FIELDS, rows)
    decomposable = [row for row in rows if row["canonically_decomposes"]]
    mark_labels = [row for row in rows if row["contains_mark_in_label"]]
    decomposed_parts = [row for row in decomposable if row["all_nfd_parts_are_labels"]]
    print(
        f"entries={len(entries)} multi_codepoint_labels="
        f"{sum(row['label_length'] > 1 for row in rows)} "
        f"canonically_decomposable_labels={len(decomposable)} "
        f"labels_containing_marks={len(mark_labels)} "
        f"decomposable_labels_with_all_nfd_parts={len(decomposed_parts)}"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
