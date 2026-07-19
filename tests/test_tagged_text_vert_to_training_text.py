import unicodedata
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tagged_text_vert_to_training_text import (
    convert,
    extract_lines_from_file,
    load_lexicon,
    to_nfc,
)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def test_extract_lines_groups_words_by_line(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    write_text(
        src,
        """<doc id="PG 124 - AI processed">
<w id="PDF Page 10, Line 1 - word id 1">ΚΕΦΑΛ.</w>
<w id="PDF Page 10, Line 1 - word id 2">κεφαλ</w>
<w id="PDF Page 10, Line 2 - word id 3">Περὶ</w>
<w id="PDF Page 10, Line 2 - word id 4">τῶν</w>
</doc>
""",
    )

    lines = extract_lines_from_file(src)
    assert lines == ["ΚΕΦΑΛ. κεφαλ", "Περὶ τῶν"]


def test_convert_writes_nfc_output(tmp_path: Path):
    src1 = tmp_path / "a_tagged_text.vert"
    src2 = tmp_path / "b_tagged_text.vert"
    out = tmp_path / "out.training_text"

    write_text(
        src1,
        """<doc id="A">
<w id="PDF Page 1, Line 1 - word id 1">A\u0301</w>
<w id="PDF Page 1, Line 1 - word id 2">test</w>
</doc>
""",
    )
    write_text(
        src2,
        """<doc id="B">
<w id="PDF Page 2, Line 1 - word id 1">ἐν</w>
<w id="PDF Page 2, Line 1 - word id 2">ἀρχῇ</w>
</doc>
""",
    )

    n = convert([src1, src2], out)
    text = out.read_text(encoding="utf-8")

    assert n == 2
    assert text.splitlines() == ["Á test", "ἐν ἀρχῇ"]
    assert unicodedata.is_normalized("NFC", text)


def test_extract_lines_uses_first_column_only_and_wraps(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    write_text(
        src,
        """<doc id="PG 124 - AI processed">
<w id="PDF Page 10, Line 1 - word id 1">ΚΕΦΑΛ.\tκεφαλ\tΚεφάλαος\tκεφαλαος\tN+Ant</w>
<w id="PDF Page 10, Line 1 - word id 2">Πʹ.\tπ\tπεγ\tπεγ\tI+Intj</w>
<w id="PDF Page 10, Line 2 - word id 3">Περὶ\tπερι\tπερί\tπερι\tI+Prep</w>
<w id="PDF Page 10, Line 2 - word id 4">τῶν\tτων\tὁ\tο\tDET</w>
<w id="PDF Page 10, Line 2 - word id 5">ἐρωτώντων\tερωτωντων\tἐρωτάω\tερωταω\tV</w>
<w id="PDF Page 10, Line 2 - word id 6">τὸν\tτον\tὁ\tο\tDET</w>
<w id="PDF Page 10, Line 2 - word id 7">Ἰησοῦν\tιησουν\tἸησοῦς\tιησους\tN+Ant</w>
<w id="PDF Page 10, Line 2 - word id 8">περὶ\tπερι\tπερί\tπερι\tI+Prep</w>
<w id="PDF Page 10, Line 2 - word id 9">τοῦ\tτου\tὁ\tο\tDET</w>
<w id="PDF Page 10, Line 2 - word id 10">Πατρδς\tπατρδς\tπατρίς\tπατρις\tN+Com</w>
<w id="PDF Page 10, Line 3 - word id 11">PATROL.\tpatrol\tPATROL.\tpatrol\tN+Com</w>
<w id="PDF Page 10, Line 3 - word id 12">CII.\tcII\tCII.\tcII\tN+Com</w>
</doc>
""",
    )

    lines = extract_lines_from_file(src)
    assert lines[0] == "ΚΕΦΑΛ. Πʹ."
    assert lines[1] == "Περὶ τῶν ἐρωτώντων τὸν ἰησοῦν περὶ τοῦ πατρδς"
    assert lines[2] == "PATROL. CII."
    assert all(len(line) <= 90 for line in lines)


def test_extract_lines_keeps_header_and_footer_text(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    write_text(
        src,
        """<doc id="PG 87.1 - AI processed">
<w id="PDF Page 18, Line 1 - word id 1">ΠΡΟΟΙΜΙΟΝ.\tπροοιμιον\tπροοίμιον\tπροοιμιον\tN+Com</w>
<w id="PDF Page 18, Line 2 - word id 2">Ἡδη\tηδη\tἡδύς\tηδυς\tN+Com</w>
<w id="PDF Page 18, Line 2 - word id 3">μὲν\tμεν\tμέν\tμεν\tI+Part</w>
<w id="PDF Page 18, Line 3 - word id 4">PATROL.\tpatrol\tPATROL.\tpatrol\tN+Com</w>
</doc>
""",
    )

    lines = extract_lines_from_file(src)
    assert lines[0] == "ΠΡΟΟΙΜΙΟΝ."
    assert lines[1].startswith("Ἡδη μὲν")
    assert lines[2] == "PATROL."


def test_normalizes_internal_caps_but_keeps_sentence_starts(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    write_text(
        src,
        """<doc id="PG 1 - AI processed">
<w id="PDF Page 1, Line 1 - word id 1">ΚΥΡΙΛΛΟΥ\tκυριλλου\tΚύριλλος\tκυριλλος\tN+Ant</w>
<w id="PDF Page 1, Line 1 - word id 2">ἐπιστρέΨει\tεπιστρεψει\tἐπιστρέφω\tεπιστρεφω\tV</w>
<w id="PDF Page 1, Line 1 - word id 3">τὸν\tτον\tὁ\tο\tDET</w>
<w id="PDF Page 1, Line 1 - word id 4">Λόγον.\tλογον\tλόγος\tλογος\tN+Com</w>
<w id="PDF Page 1, Line 2 - word id 5">Ἐν\tεν\tἐν\tεν\tI+Prep</w>
<w id="PDF Page 1, Line 2 - word id 6">ἀρχῇ\tαρχη\tἀρχή\tαρχη\tN+Com</w>
</doc>
""",
    )

    lines = extract_lines_from_file(src)
    assert lines[0] == "ΚΥΡΙΛΛΟΥ ἐπιστρέψει τὸν λόγον."
    assert lines[1] == "Ἐν ἀρχῇ"


def test_lexical_filter_can_drop_suspect_lines(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    lex = tmp_path / "lexicon.txt"
    write_text(lex, "λόγος\nἐν\nἀρχῇ\n")
    write_text(
        src,
        """<doc id="PG 1 - AI processed">
<w id="PDF Page 1, Line 1 - word id 1">λόγος\tλόγος\tλόγος\tλόγος\tN+Com</w>
<w id="PDF Page 1, Line 1 - word id 2">ἐν\tἐν\tἐν\tἐν\tI+Prep</w>
<w id="PDF Page 1, Line 1 - word id 3">ἀρχῇ\tἀρχῇ\tἀρχή\tἀρχη\tN+Com</w>
<w id="PDF Page 1, Line 2 - word id 4">ἀνάγνωστος\tἀνάγνωστος\tἀνάγνωστος\tἀνάγνωστος\tA</w>
</doc>
""",
    )

    lines = extract_lines_from_file(src, load_lexicon(lex), min_known_ratio=0.5)
    assert lines == ["λόγος ἐν ἀρχῇ"]


def test_to_nfc_is_idempotent():
    assert to_nfc("A\u0301") == "Á"
    assert unicodedata.is_normalized("NFC", to_nfc("A\u0301"))


def test_verbose_cltk_path_is_non_fatal(tmp_path: Path):
    src = tmp_path / "sample_tagged_text.vert"
    out = tmp_path / "out.training_text"
    write_text(
        src,
        """<doc id="PG 1 - AI processed">
<w id="PDF Page 1, Line 1 - word id 1">λόγος\tλόγος\tλόγος\tλόγος\tN+Com</w>
</doc>
""",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "tagged_text_vert_to_training_text.py"),
            str(src),
            "--out",
            str(out),
            "--use-cltk",
            "--verbose",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert out.read_text(encoding="utf-8").strip() == "λόγος"
    assert "[info]" in result.stdout or "[aviso]" in result.stdout
