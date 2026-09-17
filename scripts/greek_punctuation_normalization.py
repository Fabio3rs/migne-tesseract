#!/usr/bin/env python3
"""Normalize ambiguous Greek apostrophe-like marks against a unicharset.

The same raised-comma glyph is commonly encoded as an ASCII apostrophe, acute
accent, tonos, koronis, right single quotation mark, or prime.  This module
keeps the two relevant textual functions separate:

* elision uses a punctuation apostrophe (prefer U+2019);
* alphabetic numerals use the Greek numeral sign (prefer U+0374).

Only targets present in the supplied Tesseract unicharset are selected.  The
numeral heuristic is deliberately conservative: a mark is treated as numeric
only after an unaccented Greek numeral token and immediately before explicit
terminal punctuation.  A mark at the end of a training line remains an
apostrophe because line segmentation may have removed its following context.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import unicodedata

try:
    from scripts.unicode_analysis_common import read_unicharset_entries
except ModuleNotFoundError:
    from unicode_analysis_common import read_unicharset_entries  # type: ignore


APOSTROPHE_CANDIDATES = ("\u2019", "\u0027", "\u1fbd", "\u02bc", "\u00b4")
NUMERAL_CANDIDATES = ("\u0374", "\u1fbd", "\u0384", "\u2032", "\u0027")
AMBIGUOUS_MARKS = frozenset(
    ("\u0027", "\u00b4", "\u02b9", "\u02bc", "\u0374", "\u0384", "\u1fbd", "\u2019", "\u2032")
)
NUMERAL_TERMINATORS = frozenset(".,;:!?··)]}»›")

# Milesian numeral letters in their ordinary lowercase forms.  Accented and
# breathing-marked letters are intentionally excluded so that forms such as
# ἀλλ᾽ cannot be classified as numerals.
GREEK_NUMERAL_LETTERS = frozenset(
    "αβγδεϛϝζηθικλμνξοπϟϙρσςτυφχψωϡ"
    "ΑΒΓΔΕϚϜΖΗΘΙΚΛΜΝΞΟΠϞϘΡΣΤΥΦΧΨΩϠ"
)


@dataclass(frozen=True)
class GreekPunctuationPolicy:
    apostrophe: str
    numeral: str


@dataclass(frozen=True)
class GreekPunctuationRepair:
    index: int
    source: str
    target: str
    role: str


def _available_single_characters(unicharset_path: Path) -> set[str]:
    return {
        entry[0]
        for entry in read_unicharset_entries(unicharset_path)
        if len(entry) == 1
    }


def _choose(candidates: tuple[str, ...], available: set[str], role: str) -> str:
    for candidate in candidates:
        if candidate in available:
            return candidate
    formatted = ", ".join(
        f"U+{ord(char):04X} {unicodedata.name(char, '<UNNAMED>')}"
        for char in candidates
    )
    raise ValueError(
        f"unicharset has no supported target for Greek {role}; tried: {formatted}"
    )


def policy_from_unicharset(unicharset_path: Path) -> GreekPunctuationPolicy:
    """Choose semantic targets from the characters supported by a unicharset."""
    available = _available_single_characters(unicharset_path)
    return GreekPunctuationPolicy(
        apostrophe=_choose(APOSTROPHE_CANDIDATES, available, "apostrophe"),
        numeral=_choose(NUMERAL_CANDIDATES, available, "numeral sign"),
    )


def _is_greek_letter(char: str) -> bool:
    return (
        unicodedata.category(char).startswith("L")
        and "GREEK" in unicodedata.name(char, "")
    )


def _preceding_letter_token(text: str, mark_index: int) -> str:
    start = mark_index
    while start and _is_greek_letter(text[start - 1]):
        start -= 1
    return text[start:mark_index]


def _next_nonspace(text: str, index: int) -> str | None:
    while index < len(text) and text[index].isspace():
        index += 1
    return text[index] if index < len(text) else None


def mark_role(text: str, mark_index: int) -> str | None:
    """Return ``numeral``, ``apostrophe``, or ``None`` for one candidate mark."""
    if mark_index == 0 or text[mark_index] not in AMBIGUOUS_MARKS:
        return None
    if not _is_greek_letter(text[mark_index - 1]):
        return None

    token = _preceding_letter_token(text, mark_index)
    following = _next_nonspace(text, mark_index + 1)
    numeric_token = bool(token) and all(char in GREEK_NUMERAL_LETTERS for char in token)
    if numeric_token and following in NUMERAL_TERMINATORS:
        return "numeral"
    return "apostrophe"


def normalize_greek_punctuation(
    text: str, policy: GreekPunctuationPolicy
) -> tuple[str, tuple[GreekPunctuationRepair, ...]]:
    """Normalize contextual Greek raised marks and return an audit trail."""
    output = list(text)
    repairs: list[GreekPunctuationRepair] = []
    for index, source in enumerate(text):
        role = mark_role(text, index)
        if role is None:
            continue
        target = policy.numeral if role == "numeral" else policy.apostrophe
        if source == target:
            continue
        output[index] = target
        repairs.append(GreekPunctuationRepair(index, source, target, role))
    return "".join(output), tuple(repairs)


def describe_character(char: str) -> str:
    return f"U+{ord(char):04X} {unicodedata.name(char, '<UNNAMED>')}"


def format_repairs(repairs: tuple[GreekPunctuationRepair, ...]) -> str:
    return " | ".join(
        f"{repair.role}@{repair.index}: "
        f"{describe_character(repair.source)} => {describe_character(repair.target)}"
        for repair in repairs
    )
