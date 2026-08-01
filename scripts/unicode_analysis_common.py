#!/usr/bin/env python3
"""Shared helpers for character-context corpus analysis.

The analysis scripts normalize an in-memory copy of every sample.  They never
rewrite the training corpus.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence


DEFAULT_PATTERN = "*.gt.txt"


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="UTF-8 files and/or directories containing the corpus",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"recursive glob used for directory inputs (default: {DEFAULT_PATTERN!r})",
    )
    parser.add_argument(
        "--normalization",
        choices=("NFD", "NFKD", "none"),
        default="NFD",
        help="normalization applied in memory (default: NFD)",
    )
    parser.add_argument(
        "--cross-lines",
        action="store_true",
        help="treat each whole file, including newlines, as one sequence",
    )
    parser.add_argument(
        "--encoding-errors",
        choices=("strict", "replace"),
        default="strict",
        help="UTF-8 decoding error policy (default: strict)",
    )


def resolve_input_files(inputs: Sequence[Path], pattern: str) -> list[Path]:
    """Resolve files deterministically and reject empty/missing inputs."""
    files: dict[Path, Path] = {}
    missing: list[Path] = []
    for raw_path in inputs:
        path = raw_path.expanduser()
        if path.is_file():
            files[path.resolve()] = path
        elif path.is_dir():
            for child in path.rglob(pattern):
                if child.is_file():
                    files[child.resolve()] = child
        else:
            missing.append(raw_path)
    if missing:
        joined = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"input path(s) not found: {joined}")
    if not files:
        raise FileNotFoundError(
            f"no input files found (directory pattern: {pattern!r})"
        )
    return [files[key] for key in sorted(files, key=lambda item: str(item))]


def normalize_text(text: str, normalization: str) -> str:
    if normalization == "none":
        return text
    return unicodedata.normalize(normalization, text)


def iter_sequences(
    files: Iterable[Path],
    normalization: str = "NFD",
    cross_lines: bool = False,
    encoding_errors: str = "strict",
) -> Iterator[str]:
    """Yield independent model samples.

    By default a physical line is a sample, matching Tesseract training-text
    and ``*.gt.txt`` semantics.  Line terminators are not model labels and are
    therefore excluded.  Empty samples are harmless and are skipped.
    """
    for path in files:
        text = path.read_text(encoding="utf-8", errors=encoding_errors)
        if cross_lines:
            yield normalize_text(text, normalization)
            continue
        # splitlines handles CRLF without leaving a synthetic CR transition.
        for line in text.splitlines():
            if line:
                yield normalize_text(line, normalization)


def char_class(char: str) -> str:
    """Return a compact class suitable for transition stratification."""
    category = unicodedata.category(char)
    if category.startswith("M"):
        return "mark"
    if category.startswith("L"):
        return "base"
    if char.isspace() or category.startswith("Z"):
        return "space"
    if category.startswith("N"):
        return "number"
    if category.startswith("P"):
        return "punctuation"
    if category.startswith("S"):
        return "symbol"
    if category.startswith("C"):
        return "control"
    return "other"


def transition_class(previous: str, current: str) -> str:
    return f"{char_class(previous)}->{char_class(current)}"


def codepoints(text: str) -> str:
    return " ".join(f"U+{ord(char):04X}" for char in text)


def unicode_escape(text: str) -> str:
    parts = []
    for char in text:
        value = ord(char)
        width = 4 if value <= 0xFFFF else 8
        parts.append(f"\\u{value:0{width}X}")
    return "".join(parts)


def unicode_names(text: str) -> str:
    return " + ".join(unicodedata.name(char, "<UNNAMED>") for char in text)


def display_text(text: str) -> str:
    """Make whitespace and leading combining marks visible in TSV viewers."""
    output: list[str] = []
    previous_was_base = False
    replacements = {" ": "␠", "\t": "⇥", "\n": "↵", "\r": "␍"}
    for char in text:
        if char in replacements:
            output.append(replacements[char])
            previous_was_base = False
        elif unicodedata.category(char).startswith("M"):
            if not previous_was_base:
                output.append("◌")
            output.append(char)
            previous_was_base = True
        elif unicodedata.category(char).startswith("C"):
            output.append(f"<{unicodedata.name(char, codepoints(char))}>")
            previous_was_base = False
        else:
            output.append(char)
            previous_was_base = True
    return "".join(output)


def class_pattern(text: str) -> str:
    abbreviations = {
        "base": "B",
        "mark": "M",
        "space": "W",
        "number": "N",
        "punctuation": "P",
        "symbol": "S",
        "control": "C",
        "other": "O",
    }
    return "".join(abbreviations[char_class(char)] for char in text)


def shannon_entropy(counts: Iterable[int]) -> float:
    values = [count for count in counts if count > 0]
    total = sum(values)
    if not total or len(values) == 1:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in values)


def conditional_entropy(contexts: Mapping[str, Counter[str]]) -> float:
    """Compute H(current | previous) from per-previous next-char counts."""
    total = sum(sum(counter.values()) for counter in contexts.values())
    if not total:
        return 0.0
    return sum(
        (sum(counter.values()) / total) * shannon_entropy(counter.values())
        for counter in contexts.values()
    )


def write_tsv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


_UNICHARSET_CODEPOINTS_RE = re.compile(r"\[([0-9A-Fa-f ]+)\s\]")


def read_unicharset_entries(path: Path) -> set[tuple[str, ...]]:
    """Read Unicode labels from a Tesseract unicharset.

    The trailing ``# ... [hex ...]`` field is used because it is unambiguous
    even for whitespace and multi-code-point labels.
    """
    entries: set[tuple[str, ...]] = set()
    with path.open(encoding="utf-8", errors="strict") as handle:
        first_line = next(handle, "").strip()
        if not first_line.isdigit():
            raise ValueError(f"{path} does not look like a Tesseract unicharset")
        for line in handle:
            match = _UNICHARSET_CODEPOINTS_RE.search(line)
            if not match:
                continue
            try:
                entry = tuple(chr(int(value, 16)) for value in match.group(1).split())
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid code point list in {path}: {line.rstrip()}") from exc
            if entry:
                entries.add(entry)
    return entries


def unicharset_representation(
    sequence: tuple[str, ...], entries: set[tuple[str, ...]] | None
) -> dict[str, object]:
    if entries is None:
        return {}
    nfc = tuple(unicodedata.normalize("NFC", "".join(sequence)))
    return {
        "unicharset_exact_nfd_entry": sequence in entries,
        "unicharset_nfc_entry": nfc in entries,
        "unicharset_all_nfd_parts": all((char,) in entries for char in sequence),
    }


def print_input_summary(files: Sequence[Path], samples: int, codepoint_count: int) -> None:
    print(
        f"files={len(files)} samples={samples} normalized_codepoints={codepoint_count} "
        f"unicode={unicodedata.unidata_version}"
    )
