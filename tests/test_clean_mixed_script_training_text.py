import csv
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.clean_mixed_script_training_text import (
    clean_file,
    process_line,
    roman_replacement,
)
from scripts.greek_punctuation_normalization import GreekPunctuationPolicy


def test_drops_nonroman_greek_latin_mixture():
    decision = process_line("λέγει τὸν xριστὸν σοφόν")

    assert decision.keep is False
    assert decision.action == "drop_nonroman_mixed"
    assert decision.nonroman_mixed_tokens == ("xριστὸν",)


def test_normalizes_only_mixed_roman_numerals():
    decision = process_line("κεφάλαιον Χvi καὶ χvιι")

    assert decision.keep is True
    assert decision.output_line == "κεφάλαιον Xvi καὶ xvii"
    assert decision.action == "normalize_mixed_roman"
    assert decision.roman_repairs == (("Χvi", "Xvi"), ("χvιι", "xvii"))


def test_pure_script_roman_numerals_are_untouched():
    assert process_line("caput XVII").output_line == "caput XVII"
    assert process_line("κεφάλαιον ΧΙΙ").output_line == "κεφάλαιον ΧΙΙ"


def test_bilingual_greek_and_latin_words_are_preserved():
    line = "λόγος est verbum"

    decision = process_line(line)

    assert decision.keep is True
    assert decision.output_line == line
    assert decision.action == "keep"


def test_coptic_and_greek_are_one_compatible_audit_family():
    assert process_line("ⲁⲛⲟⲕ λόγος").keep is True
    assert process_line("αⲛⲟⲕ").keep is True


def test_coptic_latin_mixture_inside_token_is_dropped():
    decision = process_line("λέγει xⲣⲓⲥⲧⲟⲥ")

    assert decision.keep is False
    assert decision.nonroman_mixed_tokens == ("xⲣⲓⲥⲧⲟⲥ",)


def test_latin_c_is_accepted_as_greek_coptic_lunate_sigma():
    for line in ("ΠΑCΧΑ ΕΙΔΟΙC", "ΙΗCΟΥC", "ⲦⲢⲒⲀⲢⲬC"):
        decision = process_line(line)
        assert decision.keep is True
        assert decision.output_line == line


def test_hyphenated_fragment_is_kept_without_lexical_validation():
    decision = process_line("τὸ αἰγαῖον πέλαγο-")

    assert decision.keep is True
    assert decision.action == "keep"
    assert decision.output_line.endswith("πέλαγο-")


def test_retained_output_is_always_nfc():
    decision = process_line("λο\u0301γος")

    assert decision.keep is True
    assert decision.output_line == "λόγος"
    assert decision.action == "normalize_nfc"
    assert decision.normalized_to_nfc is True


def test_invisible_format_characters_are_removed():
    decision = process_line("eo\u00adrum ec\u200cclesia\ufeff")

    assert decision.keep is True
    assert decision.output_line == "eorum ecclesia"
    assert decision.action == "remove_format_characters"
    assert decision.removed_format_characters == ("\u00ad", "\u200c", "\ufeff")


def test_allowlist_keeps_an_explicit_mixed_token():
    decision = process_line("λέγει xριστός", allowlist={"xριστόσ"})

    assert decision.keep is True
    assert decision.action == "keep"


def test_roman_policy_can_keep_or_drop_line():
    assert process_line("κεφ. Χvi", roman_policy="keep").output_line == "κεφ. Χvi"
    assert process_line("κεφ. Χvi", roman_policy="drop-line").keep is False


def test_roman_replacement_rejects_ordinary_mixed_words():
    assert roman_replacement("Χvi") == "Xvi"
    assert roman_replacement("xριστοῦ") is None


def test_optional_greek_punctuation_policy_is_audited():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="ʹ")

    decision = process_line(
        "ἀλλ´ ἔπραττεν· κεφάλαιον ιγ᾽.",
        greek_punctuation_policy=policy,
    )

    assert decision.output_line == "ἀλλ’ ἔπραττεν· κεφάλαιον ιγʹ."
    assert decision.action == "normalize_greek_punctuation"
    assert [repair.role for repair in decision.greek_punctuation_repairs] == [
        "apostrophe",
        "numeral",
    ]


def test_clean_file_writes_clean_text_and_audit(tmp_path: Path):
    source = tmp_path / "input.training_text"
    output = tmp_path / "clean.training_text"
    report = tmp_path / "audit.tsv"
    source.write_text(
        "καθαρὰ γραμμή\n"
        "λέγει xριστός\n"
        "κεφάλαιον Χvi\n"
        "λέξη-\n",
        encoding="utf-8",
    )

    stats = clean_file(source, output, report_path=report)

    assert output.read_text(encoding="utf-8").splitlines() == [
        "καθαρὰ γραμμή",
        "κεφάλαιον Xvi",
        "λέξη-",
    ]
    assert stats["input_lines"] == 4
    assert stats["output_lines"] == 3
    assert stats["dropped_lines"] == 1
    assert stats["normalize_mixed_roman"] == 1
    with report.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["action"] for row in rows] == [
        "drop_nonroman_mixed",
        "normalize_mixed_roman",
    ]


def test_clean_file_refuses_to_overwrite_input(tmp_path: Path):
    source = tmp_path / "input.training_text"
    source.write_text("λόγος\n", encoding="utf-8")

    try:
        clean_file(source, source, report_path=None)
    except ValueError as exc:
        assert "input" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_clean_file_preserves_input_permission_mode(tmp_path: Path):
    source = tmp_path / "input.training_text"
    output = tmp_path / "clean.training_text"
    report = tmp_path / "audit.tsv"
    source.write_text("λόγος\n", encoding="utf-8")
    source.chmod(0o640)

    clean_file(source, output, report_path=report)

    assert stat.S_IMODE(output.stat().st_mode) == 0o640
    assert stat.S_IMODE(report.stat().st_mode) == 0o640
