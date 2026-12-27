#!/usr/bin/env python3
"""Converte fontes Type 1 do TeX, de codificação própria, em TTF com cmap Unicode.

type1-to-unicode.py coptic|armenian ENTRADA.pfb SAIDA.ttf "Nome da família"
A conversão é local: o TTF fica em osd/fonts, fora do repositório.
"""
import sys

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.t1Lib import T1Font

# Posição na codificação LCOP do pacote cbcoptic.
COPTIC = {
    "a": "ⲁ", "b": "ⲃ", "c": "ⲥ", "d": "ⲇ", "e": "ⲉ", "f": "ϥ", "g": "ⲅ", "h": "ⲏ", "i": "ⲓ", "j": "ϧ",
    "k": "ⲕ", "l": "ⲗ", "m": "ⲙ", "n": "ⲛ", "o": "ⲟ", "p": "ⲡ", "q": "ϭ", "r": "ⲣ", "t": "ⲧ", "u": "ⲩ",
    "w": "ⲱ", "x": "ⲭ", "y": "ϣ", "z": "ⲍ", "#": "ⲯ", "(": "Ⲑ", "8": "ⲑ", ")": "ⲝ", "*": "Ⲝ", "+": "ⲫ",
    ",": "Ⲫ", "/": "ϩ", "0": "Ϩ", "3": "ϯ", "4": "Ϯ", ";": "ϫ", "<": "Ϫ", "$": "Ⲯ", ".": ".",
    "A": "Ⲁ", "B": "Ⲃ", "C": "Ⲥ", "D": "Ⲇ", "E": "Ⲉ", "F": "Ϥ", "G": "Ⲅ", "H": "Ⲏ", "I": "Ⲓ", "J": "Ϧ",
    "K": "Ⲕ", "L": "Ⲗ", "M": "Ⲙ", "N": "Ⲛ", "O": "Ⲟ", "P": "Ⲡ", "Q": "Ϭ", "R": "Ⲣ", "T": "Ⲧ", "U": "Ⲩ",
    "W": "Ⲱ", "X": "Ⲭ", "Y": "Ϣ", "Z": "Ⲍ",
}
ARMENIAN = ("ayb ben gim da yech za e at to zhe ini lyun khe tsa ken ho dza ghat tche men hi nu sha vo cha pe je "
            "ra se vev tyun re tso vyun pyur ke o fe").split()


def mapping(kind, encoding):
    if kind == "coptic":
        return {ord(u): encoding[ord(c)] for c, u in COPTIC.items()}
    result = {}
    for i, name in enumerate(ARMENIAN):
        result[0x561 + i] = "arm" + name
        result[0x531 + i] = "Arm" + name
    result |= {0x587: "armew", 0x589: "armfullstop", 0x2C: "armcomma", 0x2E: "armdot", 0x55C: "armexclam",
               0x55E: "armquestion"}
    for i, name in enumerate("zero one two three four five six seven eight nine".split()):
        result[0x30 + i] = name
    return result


def main():
    kind, source, target, family = sys.argv[1:]
    font = T1Font(source)
    font.parse()
    glyphs = font.getGlyphSet()
    scale = round(1 / font["FontMatrix"][0])
    cmap = {u: g for u, g in mapping(kind, font["Encoding"]).items() if g in glyphs.keys()}
    outlines, metrics = {}, {}
    empty = TTGlyphPen(None)
    outlines[".notdef"] = empty.glyph()
    metrics[".notdef"] = (scale // 2, 0)
    outlines["space"] = TTGlyphPen(None).glyph()
    metrics["space"] = (scale * 3 // 10, 0)
    for name in sorted(set(cmap.values())):
        pen = TTGlyphPen(None)
        glyphs[name].draw(Cu2QuPen(pen, scale / 1000, reverse_direction=True))
        outlines[name] = pen.glyph()
        outlines[name].recalcBounds(None)
        metrics[name] = (round(glyphs[name].width), getattr(outlines[name], "xMin", 0))
    if kind == "coptic":
        # Jinkim e traço superior: marcas sem avanço, sobre a letra anterior.
        for code, name, (x0, x1, y0, y1) in ((0x300, "jinkim", (-330, -230, 520, 660)),
                                             (0x305, "overline", (-470, -40, 540, 585))):
            pen = TTGlyphPen(None)
            for k, p in enumerate(((x0, y0), (x0, y1), (x1, y1), (x1, y0))):
                (pen.lineTo if k else pen.moveTo)((p[0] * scale // 1000, p[1] * scale // 1000))
            pen.closePath()
            outlines[name] = pen.glyph()
            outlines[name].recalcBounds(None)
            metrics[name] = (0, outlines[name].xMin)
            cmap[code] = name
    cmap[0x20] = "space"
    order = [".notdef", *sorted(k for k in outlines if k != ".notdef")]
    out = FontBuilder(scale, isTTF=True)
    out.setupGlyphOrder(order)
    out.setupCharacterMap(cmap)
    out.setupGlyf(outlines)
    out.setupHorizontalMetrics(metrics)
    out.setupHorizontalHeader(ascent=scale * 9 // 10, descent=-scale * 3 // 10)
    out.setupNameTable({"familyName": family, "styleName": "Regular"})
    out.setupOS2(sTypoAscender=scale * 9 // 10, sTypoDescender=-scale * 3 // 10)
    out.setupPost()
    out.font["head"].created = out.font["head"].modified = 0  # saída reproduzível
    out.font.recalcTimestamp = False
    out.save(target)
    print(f"{target}: {len(cmap)} caracteres")


main()
