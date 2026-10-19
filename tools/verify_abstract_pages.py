"""Build the one-page abstract and verify the page count with Word itself.

python-docx cannot lay text out, so tools/measure_abstract.py estimates. This
renders through Word instead and reports the real page count, which is the only
figure worth trusting for a "must fit one page" requirement.

Word is driven over COM, which needs the pywin32 package; without it the script
falls back to the estimator and says so.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

WD_STATISTIC_PAGES = 2


def page_count(docx_path: Path) -> int | None:
    try:
        import win32com.client as win32
    except ImportError:
        return None

    word = win32.Dispatch("Word.Application")
    word.Visible = False
    doc = None
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=True)
        # Repaginate before reading, or the count reflects the saved layout.
        doc.Repaginate()
        return int(doc.ComputeStatistics(WD_STATISTIC_PAGES))
    finally:
        if doc is not None:
            doc.Close(False)
        word.Quit()


def main() -> int:
    import build_phase1_abstract

    build_phase1_abstract.build()
    path = build_phase1_abstract.DOCX_PATH

    pages = page_count(path)
    if pages is None:
        print("pywin32 unavailable; falling back to the estimator")
        print("pip install pywin32 to verify the real page count")
        from measure_abstract import report

        blocks = [("paragraph 1", p) for p in build_phase1_abstract.ABSTRACT_PARAGRAPHS]
        blocks.append(("keywords", build_phase1_abstract.KEYWORDS))
        report(blocks)
        return 1

    words = sum(len(p.split()) for p in build_phase1_abstract.ABSTRACT_PARAGRAPHS)
    print(f"\n  pages: {pages}")
    print(f"  body:  {words} words")
    if pages == 1:
        print("\n  FITS on one page")
        return 0
    print(f"\n  OVERFLOWS by {pages - 1} page(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())