"""Estimate whether the abstract fits one page.

The document is A4 with the project's house margins, Times New Roman 12 pt
justified at 1.5 spacing. python-docx cannot lay text out, so line counts are
estimated from per-character advance widths for Times New Roman.

Widths below are the AFM advance widths (units of 1/1000 em) for the
characters that actually occur in the abstract, so the estimate tracks the real
font rather than a flat average. The result is a conservative upper bound: it
rounds the per-line character count down.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# Times New Roman advance widths, units per 1000 em. Only the characters that
# appear in running English prose are listed; the rest default to 500.
W = {
    " ": 250, "!": 333, '"': 408, "#": 500, "$": 500, "%": 833, "&": 778,
    "'": 180, "(": 333, ")": 333, "*": 500, "+": 564, ",": 250, "-": 333,
    ".": 250, "/": 278,
    "0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500,
    "7": 500, "8": 500, "9": 500, ":": 278, ";": 278, "<": 564, "=": 564,
    ">": 564, "?": 444, "@": 921,
    "A": 722, "B": 667, "C": 667, "D": 722, "E": 611, "F": 556, "G": 722,
    "H": 722, "I": 333, "J": 389, "K": 722, "L": 611, "M": 889, "N": 722,
    "O": 722, "P": 556, "Q": 722, "R": 667, "S": 556, "T": 611, "U": 722,
    "V": 722, "W": 944, "X": 722, "Y": 722, "Z": 611,
    "[": 333, "\\": 278, "]": 333, "^": 469, "_": 500, "`": 333,
    "a": 444, "b": 500, "c": 444, "d": 500, "e": 444, "f": 333, "g": 500,
    "h": 500, "i": 278, "j": 278, "k": 500, "l": 278, "m": 778, "n": 500,
    "o": 500, "p": 500, "q": 500, "r": 333, "s": 389, "t": 278, "u": 500,
    "v": 500, "w": 722, "x": 500, "y": 500, "z": 444,
    "{": 480, "|": 200, "}": 480, "~": 541,
    # Punctuation that appears in the abstract: em dash, en dash, ellipsis.
    "—": 1000, "–": 500, "’": 180,
    "×": 564, "≤": 549, "≥": 549,
}
DEFAULT_W = 500

PAGE_W = 595.3
PAGE_H = 841.9
MARGIN_L = 90.0
MARGIN_R = 65.2
MARGIN_T = 70.7
MARGIN_B = 74.1
BODY_PT = 12.0

# Word renders Times New Roman 12 pt at about 15.8 pt of line height per unit
# of "multiple" line spacing: the builder sets line_spacing = multiple * 1.15 and
# Word applies its own font leading on top of that. Measured against Word over
# two renders of the real document:
#
#   multiple 1.15 -> 18.1 pt per line   (28-line body measured at 280 -> 443 pt
#                                        over 9 lines, = 18.1 pt)
#   multiple 1.50 -> 23.8 pt per line   (same paragraph measured 331 -> 545 pt
#                                        over 9 lines, = 23.8 pt)
#
# An earlier version of this file computed BODY_PT * 1.5 * 1.15 = 20.7 pt,
# understating every line by 15 % and reporting a one-page fit for a document
# that Word rendered on two. The empirical constant replaces it.
LINE_EM = 1.317
MULTIPLE = 1.15  # the spacing tools/build_phase1_abstract.py uses


def line_height(size_pt: float = BODY_PT, multiple: float = MULTIPLE) -> float:
    return size_pt * LINE_EM * multiple


LINE_H = line_height()

TEXT_W = PAGE_W - MARGIN_L - MARGIN_R
TEXT_H = PAGE_H - MARGIN_T - MARGIN_B


def line_count(text: str, width_pt: float = TEXT_W, size_pt: float = BODY_PT,
               first_indent_pt: float = 0.0) -> int:
    """Greedy word wrap using real Times New Roman advance widths."""
    scale = size_pt / 1000.0
    lines = 1
    x = first_indent_pt
    for word in text.split():
        w = sum(W.get(ch, DEFAULT_W) for ch in word) * scale + space(width_pt, size_pt)
        if x + w > width_pt and x > 0:
            lines += 1
            x = w
        else:
            x += w
    return lines


def space(width_pt: float, size_pt: float) -> float:
    return W[" "] / 1000.0 * size_pt


def report(blocks, title=True, heading=True, blank_before_keywords=True,
           title_pt=BODY_PT):
    """blocks: list of (label, text). Returns total height in points."""
    total = 0.0
    usable = TEXT_H
    detail = []

    if title:
        h = line_height(title_pt)
        total += h + 6.0
        detail.append(("title", 1, h + 6.0))
    if heading:
        h = line_height(14.0)
        total += h + 12.0
        detail.append(("heading", 1, h + 12.0))

    for i, (label, text) in enumerate(blocks):
        if label == "blank":
            total += LINE_H
            detail.append(("blank", 1, LINE_H))
            continue
        if label == "keywords" and blank_before_keywords:
            total += LINE_H
            detail.append(("blank before keywords", 1, LINE_H))
        n = line_count(text)
        h = n * LINE_H
        total += h
        detail.append((label, n, h))

    print(f"text area: {TEXT_W:.1f} x {TEXT_H:.1f} pt "
          f"(line height {LINE_H:.2f} pt, {usable / LINE_H:.1f} lines)")
    print()
    for label, n, h in detail:
        print(f"  {label:24s} {n:3d} line(s)  {h:7.1f} pt")
    print()
    print(f"  {'TOTAL':24s} {total / LINE_H:5.1f} lines  {total:7.1f} pt")
    fits = total <= usable
    print()
    print(f"  page capacity {usable:.1f} pt -> {'FITS' if fits else 'OVERFLOWS'} "
          f"by {total - usable:+.1f} pt ({(total - usable) / LINE_H:+.1f} lines)")
    return fits


if __name__ == "__main__":
    from build_phase1_abstract import ABSTRACT_PARAGRAPHS, KEYWORDS

    blocks = [(f"paragraph {i + 1}", p) for i, p in enumerate(ABSTRACT_PARAGRAPHS)]
    blocks.append(("keywords", KEYWORDS))

    words = sum(len(p.split()) for p in ABSTRACT_PARAGRAPHS)
    chars = sum(len(p) for p in ABSTRACT_PARAGRAPHS)
    print(f"body: {words} words, {chars} characters across "
          f"{len(ABSTRACT_PARAGRAPHS)} paragraphs")
    print(f"keywords: {len(KEYWORDS.split())} words")
    print()
    report(blocks)