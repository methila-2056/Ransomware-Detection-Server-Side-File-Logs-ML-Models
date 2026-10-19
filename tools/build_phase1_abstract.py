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
    "Ransomware encrypts files irreversibly, so detection must be early. "
    "Endpoint agents need client-side monitoring and raise privacy concerns; "
    "server-side file-operation logs carry metadata only and require nothing on "
    "clients. Aranyi, Miseta and Szücs (2026) pursued this with fixed "
    "one-second windows, three raw counts and five classifiers — Decision Tree, "
    "Random Forest, SVM, AdaBoost and XGBoost — reporting 91.87% sensitivity for "
    "XGBoost. Three counts and a fixed 0.5 threshold, however, miss slow "
    "encryption and unseen families and ignore the ten-to-one asymmetry between "
    "a missed attack and a false alarm.",

    "This project proposes the Adaptive Server-Side Ransomware Detection (ASSRD) "
    "framework. It replaces the three counts with twenty-six trailing temporal "
    "features — six aggregate families over 3-, 5-, 10- and 30-second windows, "
    "plus an active-run length and a burst ratio. Six cost-sensitive classifiers "
    "are evaluated: those five plus a standardised Logistic Regression as a "
    "linear control, tuned by stratified cross-validation on recall. The "
    "threshold is chosen on a validation split by minimising cost, charging a "
    "missed attack ten times a false alarm (C_FN = 10, C_FP = 1), and reported "
    "beside the fixed 0.5. Detections are attributed by decision-path and "
    "permutation importance, and drift is monitored with a Population Stability "
    "Index supporting offline retraining.",

    "A controlled ablation shows the temporal features raise the ROC area from "
    "0.9564 to 0.9997, sensitivity from 0.5808 to 0.9630, and cut total cost "
    "from 2504 to 226. Cost-selected thresholds lower cost further: XGBoost "
    "reaches 62 at sensitivity 0.9925, and Logistic Regression is deployed at "
    "0.46. Leave-one-family-out testing over five families gives mean zero-shot "
    "sensitivity 0.8499, and drift monitoring with retraining raises sensitivity "
    "from 0.9606 to 0.9721 with no false alarms, though the signal lagged about "
    "6000 seconds. The detector is defeated below roughly fifteen files per "
    "second, where per-window counts are indistinguishable from benign activity; "
    "and because attack traffic is emulated rather than executed malware, field "
    "performance is unestablished. BiLSTM sequence modelling and "
    "threshold-stability testing are planned, not yet evaluated.",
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