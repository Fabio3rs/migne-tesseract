import math
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.char_ngram_frequencies import count_ngrams, make_rows
from scripts.conditional_transition_entropy import (
    context_rows,
    count_transitions,
    summary_rows,
)
from scripts.greek_diacritic_coverage import (
    ACUTE,
    DIAERESIS,
    PERISPOMENI,
    SMOOTH,
    YPOGEGRAMMENI,
    canonical_cluster,
    core_candidate_inventory,
    count_observed_stacks,
    coverage_rows,
    signature_rows,
    unicode_precomposed_inventory,
)
from scripts.inspect_unicharset_normalization import make_rows as unicharset_rows
from scripts.unicode_analysis_common import (
    iter_sequences,
    read_unicharset_entries,
    resolve_input_files,
)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def test_iter_sequences_normalizes_nfd_and_keeps_line_boundaries(tmp_path: Path):
    path = tmp_path / "sample.gt.txt"
    write_text(path, "ἄβ\nγδ\n")

    sequences = list(iter_sequences([path]))

    assert sequences == ["α\u0313\u0301β", "γδ"]
    assert all(unicodedata.is_normalized("NFD", item) for item in sequences)


def test_ngram_counts_never_join_independent_samples():
    counters, samples, codepoints = count_ngrams(["ab", "cd"], orders=(2, 3))

    assert samples == 2
    assert codepoints == 4
    assert counters[2] == {"ab": 1, "cd": 1}
    assert counters[3] == {}
    assert "bc" not in counters[2]


def test_ngram_rows_identify_combining_mark_tail():
    counters, _, _ = count_ngrams(["α\u0301β", "α\u0301γ"], orders=(2,))
    rows = list(make_rows(counters, rare_threshold=3, marks_only=True))

    assert {row["unicode_escape"] for row in rows} == {
        "\\u03B1\\u0301",
        "\\u0301\\u03B2",
        "\\u0301\\u03B3",
    }
    alpha_acute = next(row for row in rows if row["class_pattern"] == "BM")
    assert alpha_acute["count"] == 2
    assert alpha_acute["is_rare"] is True


def test_conditional_entropy_is_weighted_within_transition_type():
    grouped, _, _ = count_transitions(["α\u0301", "α\u0301", "α\u0300"])
    summary = {
        row["transition_type"]: row for row in summary_rows(grouped)
    }["base->mark"]

    expected = -(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3)
    assert float(summary["h_current_given_previous_bits"]) == pytest_approx(expected)
    assert summary["samples"] == 3
    assert summary["distinct_current"] == 2


def test_entropy_context_flags_low_sample_high_variability():
    grouped, _, _ = count_transitions(["α\u0301", "α\u0300"])
    rows = context_rows(
        grouped, rare_threshold=3, high_entropy_threshold=1.0, top_k=2
    )
    row = next(item for item in rows if item["transition_type"] == "base->mark")

    assert row["samples"] == 2
    assert row["rare_context"] is True
    assert row["high_variability"] is True
    assert float(row["entropy_bits"]) == 1.0


def test_core_greek_inventory_enforces_slot_constraints():
    inventory = core_candidate_inventory()

    assert canonical_cluster("α", SMOOTH + ACUTE + YPOGEGRAMMENI) in inventory
    assert canonical_cluster("ι", DIAERESIS + ACUTE) in inventory
    assert canonical_cluster("ε", PERISPOMENI) not in inventory
    assert canonical_cluster("α", DIAERESIS) not in inventory
    assert canonical_cluster("ι", YPOGEGRAMMENI) not in inventory
    assert canonical_cluster("α", ACUTE + PERISPOMENI) not in inventory


def test_greek_coverage_counts_nfd_stacks_and_reports_absent_candidates():
    observed, orphan_marks, samples, codepoints = count_observed_stacks(
        [unicodedata.normalize("NFD", "ἄ ἄ ᾇ")]
    )
    core = core_candidate_inventory()
    unicode_inventory = unicode_precomposed_inventory()
    rows = coverage_rows(observed, core, unicode_inventory, rare_threshold=3)

    alpha_smooth_acute = canonical_cluster("α", SMOOTH + ACUTE)
    observed_row = next(
        row
        for row in rows
        if row["base_stack_escape"]
        == "".join(f"\\u{ord(char):04X}" for char in alpha_smooth_acute)
    )
    assert observed_row["corpus_count"] == 2
    assert observed_row["coverage_status"] == "observed_rare"
    assert any(row["coverage_status"] == "candidate_absent" for row in rows)
    assert orphan_marks == 0
    assert samples == 1
    assert codepoints == len(unicodedata.normalize("NFD", "ἄ ἄ ᾇ"))


def test_signature_coverage_collapses_across_bases():
    observed = {
        canonical_cluster("α", ACUTE): 2,
        canonical_cluster("η", ACUTE): 3,
    }
    rows = signature_rows(
        observed, core_candidate_inventory(), set(), rare_threshold=10
    )
    acute = next(row for row in rows if row["marks_escape"] == "\\u0301")

    assert acute["corpus_count"] == 5
    assert acute["observed_base_stacks"] == 2
    assert acute["coverage_status"] == "observed_rare"


def test_unicharset_parser_and_normalization_audit(tmp_path: Path):
    path = tmp_path / "unicharset"
    write_text(
        path,
        "3\n"
        "α 3 props Greek 1 0 1 α\t# α [3b1 ]a\n"
        "́ 0 props Common 2 0 2 ́\t# ́ [301 ]\n"
        "ά 3 props Greek 3 0 3 ά\t# ά [3ac ]a\n",
    )
    entries = read_unicharset_entries(path)
    rows = list(unicharset_rows(entries))
    acute_alpha = next(row for row in rows if row["label_escape"] == "\\u03AC")

    assert entries == {("α",), ("\u0301",), ("ά",)}
    assert acute_alpha["canonically_decomposes"] is True
    assert acute_alpha["nfd_escape"] == "\\u03B1\\u0301"
    assert acute_alpha["all_nfd_parts_are_labels"] is True


def test_resolve_input_files_is_recursive_deduplicated_and_sorted(tmp_path: Path):
    nested = tmp_path / "nested"
    nested.mkdir()
    first = tmp_path / "b.gt.txt"
    second = nested / "a.gt.txt"
    ignored = nested / "ignored.txt"
    for path in (first, second, ignored):
        write_text(path, "x")

    files = resolve_input_files([tmp_path, first], "*.gt.txt")

    assert files == sorted([first, second], key=lambda item: str(item.resolve()))


def pytest_approx(value):
    # Keep this test module usable without importing pytest in production code.
    import pytest

    return pytest.approx(value, abs=1e-9)
