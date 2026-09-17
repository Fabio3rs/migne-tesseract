#!/usr/bin/env python3
"""Clean high-confidence Greek/Latin script mixing from training text.

The default policy is intentionally conservative:

* drop a whole line containing a non-numeral token that mixes the
  Greek/Coptic family and Latin;
* normalize mixed Roman-numeral tokens (for example ``Χvi`` -> ``Xvi``);
* leave pure-Greek, pure-Latin, hyphenated, and lexically rare tokens alone.
* remove a small, explicit set of invisible format characters;
* write every retained line in Unicode NFC.

An audit TSV records every dropped or modified line.  The input is never
modified and output paths are not overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

try:
    from scripts.greek_punctuation_normalization import (
        GreekPunctuationPolicy,
        GreekPunctuationRepair,
        format_repairs as format_greek_punctuation_repairs,
        normalize_greek_punctuation,
        policy_from_unicharset,
    )
except ModuleNotFoundError:
    from greek_punctuation_normalization import (  # type: ignore
        GreekPunctuationPolicy,
        GreekPunctuationRepair,
        format_repairs as format_greek_punctuation_repairs,
        normalize_greek_punctuation,
        policy_from_unicharset,
    )


ROMAN_LATIN_LETTERS = set("IVXLCDMivxlcdm")
GREEK_ROMAN_EQUIVALENTS = {
    "Ι": "I",
    "ι": "i",
    "Χ": "X",
    "χ": "x",
    "Μ": "M",
}
AUDIT_FIELDS = (
    "input_line_number",
    "action",
    "nonroman_mixed_tokens",
    "roman_repairs",
    "greek_punctuation_repairs",
    "removed_format_characters",
    "normalized_to_nfc",
    "original_line",
    "output_line",
)
REMOVABLE_FORMAT_CHARACTERS = {
    "\u00ad": None,  # SOFT HYPHEN: discretionary and normally invisible here.
    "\u200b": None,  # ZERO WIDTH SPACE
    "\u200c": None,  # ZERO WIDTH NON-JOINER
    "\u200d": None,  # ZERO WIDTH JOINER
    "\u2060": None,  # WORD JOINER
    "\ufeff": None,  # ZERO WIDTH NO-BREAK SPACE / stray BOM
}
FORMAT_TRANSLATION = str.maketrans(REMOVABLE_FORMAT_CHARACTERS)


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class LineDecision:
    keep: bool
    output_line: str
    action: str
    nonroman_mixed_tokens: tuple[str, ...] = ()
    roman_repairs: tuple[tuple[str, str], ...] = ()
    greek_punctuation_repairs: tuple[GreekPunctuationRepair, ...] = ()
    removed_format_characters: tuple[str, ...] = ()
    normalized_to_nfc: bool = False


def is_token_character(char: str) -> bool:
    """Treat letters and their combining marks as one audit token."""
    return unicodedata.category(char).startswith(("L", "M"))


def iter_token_spans(text: str) -> Iterator[TokenSpan]:
    start: int | None = None
    for index, char in enumerate(text):
        if is_token_character(char):
            if start is None:
                start = index
        elif start is not None:
            yield TokenSpan(start, index, text[start:index])
            start = None
    if start is not None:
        yield TokenSpan(start, len(text), text[start:])


def token_scripts(token: str) -> frozenset[str]:
    """Classify letter families without relying on overlapping block ranges.

    Greek and Coptic are one audit family here.  Coptic historically shares
    Greek characters, while explicitly encoded Coptic letters have ``COPTIC``
    in their Unicode names.  A Greek+Coptic token is therefore not considered
    mixed-script corruption.
    """
    scripts: set[str] = set()
    for char in token:
        if not unicodedata.category(char).startswith("L"):
            continue
        name = unicodedata.name(char, "")
        if "GREEK" in name or "COPTIC" in name:
            scripts.add("Greek/Coptic")
        elif "LATIN" in name:
            scripts.add("Latin")
    return frozenset(scripts)


def is_mixed_greek_latin(token: str) -> bool:
    if token_scripts(token) != frozenset(("Greek/Coptic", "Latin")):
        return False
    latin_letters = {
        char
        for char in token
        if unicodedata.category(char).startswith("L")
        and "LATIN" in unicodedata.name(char, "")
    }
    # Migne material frequently encodes Greek/Coptic lunate sigma with ASCII
    # C/c (ΠΑCΧΑ, ΙΗCΟΥC, ⲦⲢⲒⲀⲢⲬC).  That convention is compatible, not a
    # cross-script OCR corruption.
    return not latin_letters.issubset({"C", "c"})


def roman_replacement(token: str) -> str | None:
    """Return a Latin-only Roman numeral replacement when unambiguous."""
    letters = [
        char for char in token if unicodedata.category(char).startswith("L")
    ]
    allowed = ROMAN_LATIN_LETTERS | set(GREEK_ROMAN_EQUIVALENTS)
    if not letters or not all(char in allowed for char in letters):
        return None
    replacement = "".join(GREEK_ROMAN_EQUIVALENTS.get(char, char) for char in token)
    return replacement if replacement != token else None


def normalize_allowlist_token(token: str) -> str:
    return unicodedata.normalize("NFC", token).casefold()


def load_allowlist(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {
        normalize_allowlist_token(line.strip())
        for line in path.read_text(encoding="utf-8", errors="strict").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def replace_spans(text: str, replacements: Iterable[tuple[TokenSpan, str]]) -> str:
    output: list[str] = []
    cursor = 0
    for span, replacement in sorted(replacements, key=lambda item: item[0].start):
        output.append(text[cursor : span.start])
        output.append(replacement)
        cursor = span.end
    output.append(text[cursor:])
    return "".join(output)


def process_line(
    line: str,
    *,
    roman_policy: str = "normalize",
    allowlist: set[str] | None = None,
    greek_punctuation_policy: GreekPunctuationPolicy | None = None,
) -> LineDecision:
    allowlist = allowlist or set()
    removed_format_characters = tuple(
        char for char in line if char in REMOVABLE_FORMAT_CHARACTERS
    )
    working_line = (
        line.translate(FORMAT_TRANSLATION) if removed_format_characters else line
    )
    normalized_line = unicodedata.normalize("NFC", working_line)
    normalized_to_nfc = normalized_line != working_line
    working_line = normalized_line
    greek_punctuation_repairs: tuple[GreekPunctuationRepair, ...] = ()
    if greek_punctuation_policy is not None:
        working_line, greek_punctuation_repairs = normalize_greek_punctuation(
            working_line, greek_punctuation_policy
        )
    nonroman: list[str] = []
    roman: list[tuple[TokenSpan, str]] = []

    for span in iter_token_spans(working_line):
        token = span.text
        if not is_mixed_greek_latin(token):
            continue
        if normalize_allowlist_token(token) in allowlist:
            continue
        replacement = roman_replacement(token)
        if replacement is None:
            nonroman.append(token)
        else:
            roman.append((span, replacement))

    if nonroman:
        return LineDecision(
            keep=False,
            output_line="",
            action="drop_nonroman_mixed",
            nonroman_mixed_tokens=tuple(nonroman),
            roman_repairs=tuple((span.text, replacement) for span, replacement in roman),
            greek_punctuation_repairs=greek_punctuation_repairs,
            removed_format_characters=removed_format_characters,
            normalized_to_nfc=normalized_to_nfc,
        )

    if roman and roman_policy == "drop-line":
        return LineDecision(
            keep=False,
            output_line="",
            action="drop_mixed_roman",
            roman_repairs=tuple((span.text, replacement) for span, replacement in roman),
            greek_punctuation_repairs=greek_punctuation_repairs,
            removed_format_characters=removed_format_characters,
            normalized_to_nfc=normalized_to_nfc,
        )

    actions: list[str] = []
    if roman and roman_policy == "normalize":
        working_line = replace_spans(working_line, roman)
        actions.append("normalize_mixed_roman")
    if removed_format_characters:
        actions.append("remove_format_characters")
    if normalized_to_nfc:
        actions.append("normalize_nfc")
    if greek_punctuation_repairs:
        actions.append("normalize_greek_punctuation")

    return LineDecision(
        keep=True,
        output_line=working_line,
        action="+".join(actions) if actions else "keep",
        roman_repairs=tuple((span.text, replacement) for span, replacement in roman),
        greek_punctuation_repairs=greek_punctuation_repairs,
        removed_format_characters=removed_format_characters,
        normalized_to_nfc=normalized_to_nfc,
    )


def format_list(values: Iterable[str]) -> str:
    return " | ".join(values)


def format_repairs(values: Iterable[tuple[str, str]]) -> str:
    return " | ".join(f"{before} => {after}" for before, after in values)


def format_characters(values: Iterable[str]) -> str:
    counts = Counter(values)
    return " | ".join(
        f"U+{ord(char):04X} {unicodedata.name(char, '<UNNAMED>')} x{count}"
        for char, count in sorted(counts.items(), key=lambda item: ord(item[0]))
    )


def ensure_output_is_safe(input_path: Path, output_paths: Iterable[Path], force: bool) -> None:
    input_resolved = input_path.resolve()
    for path in output_paths:
        if path.resolve() == input_resolved:
            raise ValueError(f"refusing to overwrite input file: {path}")
        if path.exists() and not force:
            raise FileExistsError(f"output already exists (use --force): {path}")


def temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    return Path(name)


def clean_file(
    input_path: Path,
    output_path: Path,
    *,
    report_path: Path | None,
    roman_policy: str = "normalize",
    allowlist: set[str] | None = None,
    greek_punctuation_policy: GreekPunctuationPolicy | None = None,
    force: bool = False,
) -> Counter[str]:
    destinations = [output_path]
    if report_path is not None:
        destinations.append(report_path)
    ensure_output_is_safe(input_path, destinations, force)

    output_tmp = temporary_path(output_path)
    report_tmp = temporary_path(report_path) if report_path is not None else None
    stats: Counter[str] = Counter()
    source_mode = input_path.stat().st_mode & 0o777

    try:
        with (
            input_path.open(encoding="utf-8", errors="strict", newline="") as source,
            output_tmp.open("w", encoding="utf-8", newline="") as target,
        ):
            report_handle = (
                report_tmp.open("w", encoding="utf-8", newline="")
                if report_tmp is not None
                else None
            )
            try:
                writer = None
                if report_handle is not None:
                    writer = csv.DictWriter(
                        report_handle,
                        fieldnames=AUDIT_FIELDS,
                        delimiter="\t",
                        lineterminator="\n",
                    )
                    writer.writeheader()

                for line_number, raw_line in enumerate(source, 1):
                    line = raw_line.rstrip("\r\n")
                    decision = process_line(
                        line,
                        roman_policy=roman_policy,
                        allowlist=allowlist,
                        greek_punctuation_policy=greek_punctuation_policy,
                    )
                    stats["input_lines"] += 1
                    stats[decision.action] += 1
                    stats["nonroman_mixed_tokens"] += len(
                        decision.nonroman_mixed_tokens
                    )
                    stats["roman_tokens"] += len(decision.roman_repairs)
                    stats["greek_punctuation_repairs"] += len(
                        decision.greek_punctuation_repairs
                    )
                    stats["removed_format_characters"] += len(
                        decision.removed_format_characters
                    )
                    stats["format_character_lines"] += bool(
                        decision.removed_format_characters
                    )
                    stats["normalized_nfc_lines"] += decision.normalized_to_nfc
                    if decision.keep:
                        target.write(decision.output_line + "\n")
                        stats["output_lines"] += 1
                    else:
                        stats["dropped_lines"] += 1
                    if writer is not None and decision.action != "keep":
                        writer.writerow(
                            {
                                "input_line_number": line_number,
                                "action": decision.action,
                                "nonroman_mixed_tokens": format_list(
                                    decision.nonroman_mixed_tokens
                                ),
                                "roman_repairs": format_repairs(
                                    decision.roman_repairs
                                ),
                                "greek_punctuation_repairs": format_greek_punctuation_repairs(
                                    decision.greek_punctuation_repairs
                                ),
                                "removed_format_characters": format_characters(
                                    decision.removed_format_characters
                                ),
                                "normalized_to_nfc": decision.normalized_to_nfc,
                                "original_line": line,
                                "output_line": decision.output_line,
                            }
                        )
                        stats["audit_rows"] += 1
            finally:
                if report_handle is not None:
                    report_handle.close()

        os.chmod(output_tmp, source_mode)
        os.replace(output_tmp, output_path)
        if report_tmp is not None and report_path is not None:
            os.chmod(report_tmp, source_mode)
            os.replace(report_tmp, report_path)
    except Exception:
        output_tmp.unlink(missing_ok=True)
        if report_tmp is not None:
            report_tmp.unlink(missing_ok=True)
        raise
    return stats


def default_report_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".audit.tsv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input training_text")
    parser.add_argument("output", type=Path, help="cleaned training_text")
    parser.add_argument(
        "--roman-policy",
        choices=("normalize", "keep", "drop-line"),
        default="normalize",
        help="handling of mixed-script Roman numerals (default: normalize)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        help="optional file of mixed-script tokens that must be kept",
    )
    parser.add_argument(
        "--unicharset",
        type=Path,
        help=(
            "optional Tesseract unicharset; when supplied, normalize Greek "
            "apostrophe-like marks to automatically selected supported targets"
        ),
    )
    report_group = parser.add_mutually_exclusive_group()
    report_group.add_argument("--report", type=Path, help="audit TSV path")
    report_group.add_argument(
        "--no-report", action="store_true", help="do not create an audit TSV"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing output/report files"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")
    if args.unicharset is not None and not args.unicharset.is_file():
        raise SystemExit(f"unicharset not found: {args.unicharset}")
    report_path = None if args.no_report else (args.report or default_report_path(args.output))
    try:
        greek_punctuation_policy = (
            policy_from_unicharset(args.unicharset)
            if args.unicharset is not None
            else None
        )
        stats = clean_file(
            args.input,
            args.output,
            report_path=report_path,
            roman_policy=args.roman_policy,
            allowlist=load_allowlist(args.allowlist),
            greek_punctuation_policy=greek_punctuation_policy,
            force=args.force,
        )
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(
        f"input_lines={stats['input_lines']} output_lines={stats['output_lines']} "
        f"dropped_lines={stats['dropped_lines']} "
        f"normalized_roman_lines={stats['normalize_mixed_roman']} "
        f"nonroman_mixed_tokens={stats['nonroman_mixed_tokens']} "
        f"roman_tokens={stats['roman_tokens']} "
        f"greek_punctuation_repairs={stats['greek_punctuation_repairs']} "
        f"removed_format_characters={stats['removed_format_characters']} "
        f"normalized_nfc_lines={stats['normalized_nfc_lines']}"
    )
    print(f"wrote {args.output}")
    if report_path is not None:
        print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
