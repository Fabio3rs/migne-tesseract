#!/usr/bin/env python3
"""Gera um wordlist a partir de um arquivo de training_text.

Uso:
  scripts/generate_wordlist.py INPUT.txt OUTPUT.wordlist [--lowercase] [--min-len N] [--top N]

O script tokeniza por sequências de caracteres Unicode cuja categoria é Letter (L) ou Mark (M),
mantendo apóstrofo e hífen dentro de palavras. Ordena por frequência decrescente.
"""
import argparse
import collections
import sys
import unicodedata


def is_word_char(ch):
    cat = unicodedata.category(ch)
    # L* are letters, M* are marks (diacritics). Allow apostrophe and hyphen inside words.
    return cat.startswith('L') or cat.startswith('M') or ch in "'-\u2019"


def iter_words(text):
    word = []
    for ch in text:
        if is_word_char(ch):
            word.append(ch)
        else:
            if word:
                yield ''.join(word)
                word = []
    if word:
        yield ''.join(word)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--lowercase', action='store_true')
    p.add_argument('--min-len', type=int, default=1)
    p.add_argument('--top', type=int, default=0, help='keep only top N words (0 = all)')
    args = p.parse_args()

    with open(args.input, 'r', encoding='utf-8') as f:
        text = f.read()

    # normalize to NFC so combining marks are combined where possible
    text = unicodedata.normalize('NFC', text)

    counter = collections.Counter()
    for w in iter_words(text):
        if args.lowercase:
            w = w.lower()
        if len(w) >= args.min_len:
            counter[w] += 1

    items = counter.most_common()
    if args.top > 0:
        items = items[: args.top]

    with open(args.output, 'w', encoding='utf-8', newline='\n') as out:
        for w, _ in items:
            out.write(w + '\n')


if __name__ == '__main__':
    main()
