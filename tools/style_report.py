"""Report the stylistic markers that AI-content detectors tend to key on.

This is not a detector and does not predict a score. Those tools are
unreliable, they vary between versions and vendors, and several are known to
flag non-native English writing. What this does is count the concrete,
checkable features of the prose -- sentence-length uniformity, connective
density, em-dash use, hedging -- so that a change to the writing is a
deliberate one rather than a guess.
"""

from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_phase1_abstract as b  # noqa: E402

CONNECTIVES = (
    "however", "moreover", "furthermore", "therefore", "thus", "hence",
    "consequently", "additionally", "in addition", "overall", "notably",
    "importantly", "significantly", "crucially", "indeed", "nevertheless",
    "nonetheless", "subsequently", "ultimately",
)

HEDGES = (
    "may ", "might ", "could ", "suggests", "appears", "seems", "arguably",
    "somewhat", "relatively", "various", "several", "numerous",
)

PHRASES = (
    "this project proposes", "this paper proposes", "in conclusion",
    "it is important to note", "it should be noted", "plays a crucial role",
    "delve", "leverage", "utilise", "utilize", "realm", "landscape",
    "seamless", "robust and", "highly effective", "state-of-the-art",
)


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def analyse(label: str, paragraphs: list[str]) -> None:
    body = " ".join(paragraphs)
    sents = sentences(body)
    lengths = [len(s.split()) for s in sents]
    words = len(body.split())

    print(f"=== {label}")
    print(f"  words {words} | sentences {len(sents)} | "
          f"mean {statistics.mean(lengths):.1f} words | "
          f"stdev {statistics.pstdev(lengths):.1f}")
    print(f"  shortest {min(lengths)}, longest {max(lengths)}, "
          f"ratio {max(lengths) / max(min(lengths), 1):.1f}x")

    n_connective = sum(len(re.findall(r"\b" + w, body, re.I)) for w in CONNECTIVES)
    n_stock = sum(body.lower().count(p) for p in PHRASES)
    print(f"  connectives            {n_connective:3d} "
          f"({n_connective / max(words, 1) * 100:.2f} per 100 words)")
    print(f"  hedges                 "
          f"{sum(len(re.findall(r'\b' + h, body, re.I)) for h in HEDGES):3d}")
    print(f"  stock AI phrases       {n_stock:3d} "
          f"{[p for p in PHRASES if p in body.lower()]}")
    print(f"  em dashes             {body.count(chr(8212)):3d}")
    print(f"  semicolons            {body.count(';'):3d}")
    print(f"  parentheticals        {body.count('('):3d}")
    print(f"  'present tense verbs' "
          f"{sum(len(re.findall(r'\b(is|are|replaces|gives|lifts|cuts|raises|reports|works|joins|tracks)\b', s, re.I)) for s in sents):3d}")
    print()
    return


if __name__ == "__main__":
    analyse("current abstract", b.ABSTRACT_PARAGRAPHS)