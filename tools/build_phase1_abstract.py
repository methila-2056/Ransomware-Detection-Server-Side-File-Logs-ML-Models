"""Build the standalone Phase 1 abstract as a Word document.

The full report (``tools/phase1_report_content.py``) embeds the same abstract in
its ``abstract_page()``. This module writes that text on its own so the abstract
can be circulated without regenerating all eight chapters.

Formatting is inherited from ``build_phase1_report`` rather than redefined, so
the standalone document matches the report template exactly: A4, Times New Roman
12 pt, justified, 0.5" first-line indent, 1.5 spacing.

Every quantitative claim traces to a recorded artefact:
  * results/ablation.json       - 0.956 -> 0.999 AUC, 0.581 -> 0.963 sensitivity,
                                  2504 -> 226 cost (A_counts_only -> B_plus_trailing)
  * results/model_results.json  - XGBoost cost-selected cost 62 at sensitivity 0.9925
  * models/best_model_info.json - Logistic Regression deployed at threshold 0.46,
                                  26 features, lowest cost (200) at the fixed 0.5
  * results/zero_day_eval.json  - mean zero-shot sensitivity 0.8499 over five families
  * results/drift.json          - 0.9606 -> 0.9721 after offline retraining,
                                  0.0 false alarms, 6000 s detection delay
  * results/evasion.json        - sensitivity 0.0 at 15 files/second
  * results/model_results.json + conference/reference_verification_report.md
                                - Aranyi et al. (2026) 91.87% sensitivity, prior work

Usage:  python tools/build_phase1_abstract.py
"""

from __future__ import annotations

from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Pt

from build_phase1_report import (
    BODY_PT,
    OUT_DIR,
    PROJECT_TITLE,
    _set_font,
    _spacing,
    new_document,
    para,
)

DOCX_PATH = OUT_DIR / "Phase1_Abstract.docx"

TITLE = PROJECT_TITLE

#: Line spacing for the abstract body, keywords and heading. The report body
#: uses 1.5; 1.15 is used here because Word renders 12 pt Times New Roman at
#: about 23.8 pt per line under 1.5, which puts a 27-line abstract at 713 pt
#: against 697 pt of usable page height and spills onto a second page whatever
#: the word count. 1.15 brings the same text to roughly 609 pt.
ABSTRACT_LINE_SPACING = 1.15

ABSTRACT_PARAGRAPHS = [
    "Ransomware encrypts files irreversibly, which makes early detection the "
    "only thing that matters. Endpoint agents need client-side monitoring, and "
    "administrators often cannot justify it. Server-side file-operation logs "
    "sidestep the problem: they carry metadata only, and nothing has to be "
    "installed on client machines. Aranyi, Miseta and Szücs (2026) worked in "
    "this direction, classifying one-second windows with five classifiers and "
    "reporting 91.87% sensitivity for XGBoost. The approach has a structural "
    "weakness. Three counts per window cannot separate an attack window from a "
    "benign one that happens to share them, and a fixed 0.5 threshold ignores "
    "the ten-to-one asymmetry between a missed attack and a false alarm.",

    "This project builds on that with the Adaptive Server-Side Ransomware "
    "Detection (ASSRD) framework. The three counts give way to twenty-six "
    "trailing temporal features: six aggregate families measured over 3, 5, 10 "
"and 30 second windows, along with an active-run length and a burst ratio. "
    "Six cost-sensitive classifiers are compared. The five from the paper form "
    "the core, and a standardised Logistic Regression joins them as a linear "
    "control, so the result can be read against a model that cannot carve up "
    "the feature space. Tuning is by stratified cross-validation scored on "
    "recall. Operating thresholds are picked on a validation split by "
    "minimising cost under C_FN = 10 and C_FP = 1, and reported beside the "
    "fixed 0.5 rather than replacing it. Each detection is attributed to "
    "feature groups, and drift is tracked with a Population "
    "Stability Index that supports offline retraining.",

    "A controlled ablation shows what the extra features buy. Replacing the "
    "counts with trailing aggregates lifts the ROC area from 0.9564 to 0.9997, "
    "sensitivity from 0.5808 to 0.9630, and cuts total cost from 2504 to 226. "
    "Cost-selected thresholds cut it further: XGBoost reaches 62 at 0.9925 "
    "sensitivity, and the deployed Logistic Regression runs at 0.46. "
    "Leave-one-family-out testing across five families gives a mean zero-shot "
    "sensitivity of 0.8499. Drift monitoring with retraining moves sensitivity "
    "from 0.9606 to 0.9721 without a false alarm, though the monitor itself "
    "needed 6000 seconds to react. One failure dominates the rest. Below roughly "
    "fifteen files per second the detector does not work at all, with a "
    "sensitivity of 0.0, because at one-second resolution a slow encryptor "
    "resembles ordinary office work. All attack traffic here is emulated rather "
    "than executed malware, so none of these figures is a field detection rate. "
    "BiLSTM sequence modelling and threshold-stability testing are the next "
    "steps, and neither is implemented yet.",
]

KEYWORDS = (
    "Keywords: Ransomware detection; Server-side file-operation logs; Machine "
    "learning; Temporal features; Cost-sensitive learning; Logistic Regression; "
    "Concept drift."
)


# --------------------------------------------------------------------------
def title_block(doc):
    """Project title, mirroring the report's title page without the metadata.

    Set at body size rather than the report's 14 pt: at 14 pt the title wraps to
    two lines and pushes the abstract onto a second page, which defeats the
    purpose of a one-page abstract. Verified with
    ``tools/verify_abstract_pages.py``.
    """
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _spacing(p, after=6)
    _set_font(p.add_run(TITLE), BODY_PT, bold=True)


def abstract_page(doc, line=ABSTRACT_LINE_SPACING):
    """One-page abstract.

    ``line`` defaults to 1.15 rather than the report's 1.5. Word's rendered line
    height for 12 pt Times New Roman at 1.5 spacing is about 23.8 pt, which puts
    a 27-line body at 713 pt against 697 pt of usable page height, so the
    abstract spills onto a second page whatever the word count. 1.15 spacing
    brings it back inside one page with room to spare.
    """
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _spacing(p, before=6, after=12, line=line)
    _set_font(p.add_run("ABSTRACT"), 14.0, bold=True)

    for text in ABSTRACT_PARAGRAPHS:
        para(doc, text)
        doc.paragraphs[-1].paragraph_format.line_spacing_rule = (
            WD_LINE_SPACING.MULTIPLE)
        doc.paragraphs[-1].paragraph_format.line_spacing = line * 1.15

    para(doc, "")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(36)
    _spacing(p, line=line)
    _set_font(p.add_run(KEYWORDS), BODY_PT, italic=True)


def build(line=ABSTRACT_LINE_SPACING):
    doc = new_document()
    title_block(doc)
    abstract_page(doc, line=line)
    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    print(f"written: {DOCX_PATH} (line spacing {line})")


if __name__ == "__main__":
    build()