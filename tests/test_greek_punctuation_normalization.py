from pathlib import Path

from scripts.greek_punctuation_normalization import (
    GreekPunctuationPolicy,
    normalize_greek_punctuation,
    policy_from_unicharset,
)


def write_unicharset(path: Path, labels: list[str]) -> None:
    rows = [str(len(labels))]
    for index, label in enumerate(labels):
        hexadecimal = " ".join(f"{ord(char):x}" for char in label)
        rows.append(
            f"{label} 0 props Common {index} 0 {index} {label}"
            f"\t# label [{hexadecimal} ]"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_policy_prefers_semantic_targets_when_available(tmp_path: Path):
    unicharset = tmp_path / "unicharset"
    write_unicharset(unicharset, ["'", "᾽", "’", "ʹ"])

    policy = policy_from_unicharset(unicharset)

    assert policy.apostrophe == "’"
    assert policy.numeral == "ʹ"


def test_policy_uses_supported_legacy_numeral_fallback(tmp_path: Path):
    unicharset = tmp_path / "unicharset"
    write_unicharset(unicharset, ["'", "᾽", "’"])

    policy = policy_from_unicharset(unicharset)

    assert policy.apostrophe == "’"
    assert policy.numeral == "᾽"


def test_normalizes_elision_without_touching_latin_apostrophes():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="ʹ")

    normalized, repairs = normalize_greek_punctuation(
        "ἀλλ´ ἐπ' αὐτόν; l'homme", policy
    )

    assert normalized == "ἀλλ’ ἐπ’ αὐτόν; l'homme"
    assert [repair.role for repair in repairs] == ["apostrophe", "apostrophe"]


def test_separates_terminal_greek_numerals_from_elision():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="ʹ")

    normalized, repairs = normalize_greek_punctuation(
        "κεφάλαιον ιγ᾽. ἀλλ᾽ ἔπραττεν", policy
    )

    assert normalized == "κεφάλαιον ιγʹ. ἀλλ’ ἔπραττεν"
    assert [repair.role for repair in repairs] == ["numeral", "apostrophe"]


def test_does_not_reclassify_supported_numeral_fallback():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="᾽")

    normalized, repairs = normalize_greek_punctuation("κεφάλαιον ιγ᾽.", policy)

    assert normalized == "κεφάλαιον ιγ᾽."
    assert repairs == ()


def test_end_of_line_is_not_assumed_to_be_a_numeral():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="ʹ")

    normalized, repairs = normalize_greek_punctuation("fragmento καθ´", policy)

    assert normalized == "fragmento καθ’"
    assert [repair.role for repair in repairs] == ["apostrophe"]


def test_hyphenated_page_line_is_not_assumed_to_be_a_numeral():
    policy = GreekPunctuationPolicy(apostrophe="’", numeral="ʹ")

    normalized, repairs = normalize_greek_punctuation("fragmento καθ´-", policy)

    assert normalized == "fragmento καθ’-"
    assert [repair.role for repair in repairs] == ["apostrophe"]
