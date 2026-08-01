import json
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.select_training_subset import (
    extract_features,
    feature_key,
    line_stratum,
    proportional_allocation,
    select_training_subset,
    unsupported_units,
)
from scripts.unicode_analysis_common import read_unicharset_entries


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def write_unicharset(path: Path, labels: list[str]) -> None:
    lines = [str(len(labels))]
    for index, label in enumerate(labels, 1):
        hexadecimal = " ".join(f"{ord(char):x}" for char in label)
        lines.append(
            f"{label} 0 props Common {index} 0 {index} {label}"
            f"\t# label [{hexadecimal} ]"
        )
    write_text(path, "\n".join(lines) + "\n")


def test_extract_features_uses_nfc_units_and_nfd_mark_contexts():
    features = extract_features("ἄβ", context_order=3)

    assert features[feature_key("U", "ἄ")] == 1
    assert features[feature_key("S", "α\u0313\u0301")] == 1
    assert features[feature_key("M2", "α\u0313")] == 1
    assert features[feature_key("M2", "\u0313\u0301")] == 1
    assert features[feature_key("M3", "α\u0313\u0301")] == 1
    assert features[feature_key("M4", "α\u0313\u0301β")] == 1
    assert feature_key("N2", "ἄβ") not in features


def test_unicharset_validation_accepts_implicit_ascii_space_only(tmp_path: Path):
    unicharset = tmp_path / "unicharset"
    write_unicharset(unicharset, ["a", "ἄ"])
    entries = read_unicharset_entries(unicharset)

    assert unsupported_units("a ἄ", entries) == ()
    assert unsupported_units("a\u00A0ἄ", entries) == ("\u00A0",)
    assert unsupported_units("a\u200Bἄ", entries) == ("\u200B",)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("λόγος", "greek_coptic"),
        ("verbum", "latin"),
        ("λόγος est", "bilingual"),
        ("123—", "other"),
    ],
)
def test_line_stratum(text: str, expected: str):
    assert line_stratum(text) == expected


def test_proportional_allocation_is_exact_and_deterministic():
    assert proportional_allocation({"latin": 5, "greek": 3, "other": 2}, 5) == {
        "latin": 2,
        "greek": 2,
        "other": 1,
    }


def test_end_to_end_is_exact_deterministic_nfc_and_rejects_unknowns(
    tmp_path: Path,
):
    corpus = tmp_path / "input.training_text"
    # The acute alpha is deliberately stored as NFD; selected output must be NFC.
    write_text(
        corpus,
        "aaaa\n"
        "aaab\n"
        "aaba\n"
        "abaa\n"
        "αααα\n"
        "αααβ\n"
        "ααβα\n"
        "αβαα\n"
        "aaaa αα\n"
        "α\u0301αα\n"
        "€\n",
    )
    unicharset = tmp_path / "unicharset"
    write_unicharset(unicharset, ["a", "b", "α", "β", "ά"])

    first = tmp_path / "first.training_text"
    first_index = tmp_path / "first.index.tsv"
    first_features = tmp_path / "first.features.tsv"
    summary = select_training_subset(
        corpus,
        first,
        unicharset,
        target_lines=4,
        rare_threshold=1,
        seed=37,
        feature_report_path=first_features,
        index_path=first_index,
    )
    second = tmp_path / "second.training_text"
    second_summary = tmp_path / "second.json"
    select_training_subset(
        corpus,
        second,
        unicharset,
        target_lines=4,
        rare_threshold=1,
        seed=37,
        summary_path=second_summary,
    )

    output_lines = first.read_text(encoding="utf-8").splitlines()
    assert len(output_lines) == 4
    assert output_lines == second.read_text(encoding="utf-8").splitlines()
    assert "άαα" in output_lines
    assert "€" not in output_lines
    assert all(unicodedata.is_normalized("NFC", line) for line in output_lines)
    assert summary["corpus"]["input_lines"] == 11
    assert summary["corpus"]["eligible_lines"] == 10
    assert summary["corpus"]["lines_with_unknown_units"] == 1
    assert summary["selected_lines"] == 4
    assert summary["mandatory_rare_feature_lines"] >= 1
    assert json.loads(
        (tmp_path / "first.training_text.selection.json").read_text(encoding="utf-8")
    )["selected_lines"] == 4
    assert first_features.read_text(encoding="utf-8").startswith("category\t")
    assert first_index.read_text(encoding="utf-8").startswith(
        "input_line_number\treason\tstratum\n"
    )


def test_refuses_target_smaller_than_mandatory_rare_coverage(tmp_path: Path):
    corpus = tmp_path / "input.training_text"
    write_text(corpus, "a\nb\nc\n")
    unicharset = tmp_path / "unicharset"
    write_unicharset(unicharset, ["a", "b", "c"])

    with pytest.raises(ValueError, match="rare-feature protection requires 3 lines"):
        select_training_subset(
            corpus,
            tmp_path / "output.training_text",
            unicharset,
            target_lines=2,
            rare_threshold=1,
        )


def test_refuses_overwrite_without_force(tmp_path: Path):
    corpus = tmp_path / "input.training_text"
    output = tmp_path / "output.training_text"
    unicharset = tmp_path / "unicharset"
    write_text(corpus, "a\n")
    write_text(output, "existing\n")
    write_unicharset(unicharset, ["a"])

    with pytest.raises(FileExistsError, match="--force"):
        select_training_subset(
            corpus,
            output,
            unicharset,
            target_lines=1,
        )
