#!/usr/bin/env python3
"""Converte arquivos ``*_tagged_text.vert`` em um corpus de treino plano.

O formato esperado é XML com blocos ``<doc>`` e palavras em ``<w>``. O texto
de saída é um único ``.txt`` UTF-8 em NFC, pronto para uso como
``training_text`` do tesstrain.

Uso:
  python3 scripts/tagged_text_vert_to_training_text.py \
      /path/para/tagged_text \
      --out migne.training_text
"""

from __future__ import annotations

import argparse
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path


LINE_ID_RE = re.compile(r"\bLine\s+(\d+)\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)
GREEK_TOKEN_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+", re.UNICODE)


def to_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def clean_word_text(text: str) -> str:
    text = to_nfc(text or "")
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")
    text = text.strip()
    if "\t" in text:
        text = text.split("\t", 1)[0].strip()
    return text


def estimated_width(text: str) -> float:
    width = 0.0
    for ch in text:
        if unicodedata.category(ch).startswith("M"):
            continue
        width += 1.35 if "GREEK" in unicodedata.name(ch, "") else 1.0
    return width


def wrap_text(text: str, max_units: int = 80) -> list[str]:
    words = text.split()
    if not words:
        return []
    out: list[str] = []
    current: list[str] = []
    current_units = 0.0
    for word in words:
        word_units = estimated_width(word)
        sep = 1.0 if current else 0.0
        if current and current_units + sep + word_units > max_units:
            out.append(" ".join(current))
            current = [word]
            current_units = word_units
        else:
            current.append(word)
            current_units += sep + word_units
    if current:
        out.append(" ".join(current))
    return out


def load_lexicon(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    words: set[str] = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = raw.strip()
        if not tok:
            continue
        words.add(to_nfc(tok).casefold())
    return words


def cltk_normalize_token(token: str) -> str:
    try:
        from cltk.alphabet.grc import normalize_grc
    except Exception:
        return token
    try:
        normalized = normalize_grc(token)
        if isinstance(normalized, str) and normalized:
            return normalized
    except Exception:
        pass
    return token


def cltk_available() -> bool:
    try:
        from cltk.alphabet.grc import normalize_grc  # noqa: F401
    except Exception:
        return False
    return True


def is_greekish_token(token: str) -> bool:
    return bool(GREEK_TOKEN_RE.search(token))


def normalize_word_case(word: str, sentence_start: bool) -> str:
    if not word:
        return word
    if any(ch.isalpha() for ch in word) is False:
        return word
    if word.isupper() and len(word) > 1:
        return word
    if any(ch.isupper() for ch in word[1:]):
        return word.lower()
    if sentence_start:
        return word
    if word[0].isupper():
        return word[0].lower() + word[1:]
    return word


def normalize_line_case(text: str) -> str:
    tokens = TOKEN_RE.findall(text)
    out: list[str] = []
    sentence_start = True
    for tok in tokens:
        if tok.isspace():
            out.append(tok)
            continue
        if tok.isalnum() or any(ch.isalpha() for ch in tok):
            norm = normalize_word_case(tok, sentence_start)
            out.append(norm)
            sentence_start = False
            continue
        out.append(tok)
        if tok and tok[-1] in ".!?;:":
            sentence_start = True
    return "".join(out)


def lexical_keep_line(line: str, lexicon: set[str], min_known_ratio: float, use_cltk: bool) -> bool:
    if not lexicon:
        return True
    tokens = [t for t in re.findall(r"\w+", line, flags=re.UNICODE) if is_greekish_token(t)]
    if not tokens:
        return True
    known = 0
    for token in tokens:
        probe = token
        if use_cltk:
            probe = cltk_normalize_token(probe)
        if not isinstance(probe, str):
            probe = token
        probe = to_nfc(probe).casefold()
        if probe in lexicon:
            known += 1
    return (known / len(tokens)) >= min_known_ratio


def iter_input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.name.endswith("_tagged_text.vert")
    )
    return files


def extract_lines_from_file(
    path: Path,
    lexicon: set[str] | None = None,
    min_known_ratio: float = 0.0,
    use_cltk: bool = False,
) -> list[str]:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as exc:
        raise ValueError(f"invalid XML in {path}: {exc}") from exc

    lines_by_id: dict[int | None, list[str]] = {}
    line_order: list[int | None] = []
    fallback_id = 0

    for w in root.iterfind(".//w"):
        raw_text = "".join(w.itertext())
        text = clean_word_text(raw_text)
        if not text:
            continue

        wid = w.get("id", "")
        match = LINE_ID_RE.search(wid)
        line_id = int(match.group(1)) if match else None
        if line_id is None:
            line_id = fallback_id
            fallback_id += 1
        if line_id not in lines_by_id:
            lines_by_id[line_id] = []
            line_order.append(line_id)
        lines_by_id[line_id].append(text)

    lines: list[str] = []
    for line_id in line_order:
        line = " ".join(lines_by_id[line_id])
        line = to_nfc(line)
        line = re.sub(r"\s+", " ", line).strip()
        line = normalize_line_case(line)
        if lexicon is not None and not lexical_keep_line(line, lexicon, min_known_ratio, use_cltk):
            continue
        if line:
            lines.extend(wrap_text(line, 80))
    return lines


def convert(
    inputs: list[Path],
    out: Path,
    lexicon: set[str] | None = None,
    min_known_ratio: float = 0.0,
    use_cltk: bool = False,
) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for path in inputs:
            for line in extract_lines_from_file(path, lexicon, min_known_ratio, use_cltk):
                line = to_nfc(line)
                fh.write(line + "\n")
                total_lines += 1
    return total_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Converte *_tagged_text.vert em training_text")
    parser.add_argument("input", help="Arquivo ou diretório com *_tagged_text.vert")
    parser.add_argument("--out", required=True, help="Arquivo .txt de saída")
    parser.add_argument(
        "--lexicon",
        default="langdata_lstm-main/grc/grc.wordlist",
        help="Wordlist opcional para checagem lexical (padrão: langdata_lstm-main/grc/grc.wordlist)",
    )
    parser.add_argument(
        "--min-known-ratio",
        type=float,
        default=0.5,
        help="Razão mínima de tokens gregos reconhecidos no lexicon para manter a linha",
    )
    parser.add_argument(
        "--use-cltk",
        action="store_true",
        help="Tenta normalizar tokens gregos com CLTK antes da checagem lexical",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mostra avisos e métricas do pipeline",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    files = iter_input_files(input_path)
    if not files:
        raise SystemExit(f"Nenhum arquivo *_tagged_text.vert encontrado em {input_path}")
    lexicon = load_lexicon(Path(args.lexicon)) if args.lexicon else set()
    cltk_ok = False
    if args.use_cltk:
        cltk_ok = cltk_available()
        if args.verbose:
            if cltk_ok:
                print("[info] CLTK disponível; será usado na checagem lexical")
            else:
                print("[aviso] CLTK indisponível ou não inicializou; usando apenas normalização local")
    if args.use_cltk and not lexicon and args.verbose:
        print("[aviso] lexicon não encontrado; checagem lexical desativada")
    convert(files, Path(args.out), lexicon, args.min_known_ratio, args.use_cltk and cltk_ok)


if __name__ == "__main__":
    main()
