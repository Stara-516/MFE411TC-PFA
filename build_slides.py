"""Build the 8-slide presentation for the MFE411TC Individual Project.

Eight slides, designed to be spoken in about five minutes. Larger fonts
and fuller layouts than the first draft for readability when projected.
Run with: .venv\\Scripts\\python.exe build_slides.py
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
PPTX_PATH = BASE / "presentation.pptx"

NAVY = RGBColor(0x1A, 0x36, 0x5D)
ACCENT = RGBColor(0x2B, 0x6C, 0xB0)
RED = RGBColor(0xC5, 0x30, 0x30)
GREY = RGBColor(0x3A, 0x42, 0x52)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0),
                                 prs.slide_width, Inches(1.15))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    return slide


def add_title(slide, text, subtitle=None):
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.18),
                                  Inches(12.4), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(15)
        p2.font.color.rgb = RGBColor(0xC9, 0xD8, 0xE8)


def add_bullets(slide, items, left=0.6, top=1.55, width=6.4, height=5.4,
                size=20):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                  Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(size)
        p.font.color.rgb = GREY
        p.space_after = Pt(14)
    return tb


def add_picture(slide, filename, left, top, width):
    path = OUT / filename
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                 width=Inches(width))


def add_callout(slide, text, left, top, width, height, color=ACCENT, size=17):
    box = slide.shapes.add_shape(1, Inches(left), Inches(top),
                                 Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = color
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.15)
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ---- Slide 1: title ----
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, Inches(0), Inches(0),
                            prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.9), Inches(2.1), Inches(11.6), Inches(2.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Which Process Factors Cause Grinding Defects?"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE
    sub = tf.add_paragraph()
    sub.text = "A reproducible machine-learning analysis for product Yyx"
    sub.font.size = Pt(22)
    sub.font.color.rgb = RGBColor(0xC9, 0xD8, 0xE8)
    info = s.shapes.add_textbox(Inches(0.9), Inches(5.6), Inches(11.6), Inches(1.0))
    itf = info.text_frame
    ip = itf.paragraphs[0]
    ip.text = "[Your Name]   |   [Your ID]   |   MFE411TC Big Data Analysis for Manufacturing"
    ip.font.size = Pt(16)
    ip.font.color.rgb = RGBColor(0xA0, 0xAE, 0xC0)

    # ---- Slide 2: problem and objective ----
    s = add_slide(prs)
    add_title(s, "The Problem and What This Project Delivers")
    add_bullets(s, [
        "Cutting and grinding thins the glass and is a persistent source of "
        "scrap: a defective panel cannot be reworked.",
        "The line records 23 process parameters but has no rule for when a "
        "grinding disc is too worn to use.",
        "Decisions today rely on experience, so wear is caught only after "
        "defects appear.",
        "Task: predict the defect probability from the settings, then explain "
        "which settings drive it.",
        "Deliverable for the engineer: a defensible disc replacement threshold.",
    ], width=7.0, size=19)
    add_callout(s, "Accuracy alone is not enough -\nthe model must be explainable",
                8.0, 2.0, 4.6, 1.7, size=18)
    add_callout(s, "Intended user:\nprocess engineering team",
                8.0, 4.3, 4.6, 1.6, color=RED, size=18)

    # ---- Slide 3: data and audit ----
    s = add_slide(prs)
    add_title(s, "Data and Audit", "2,798 panels x 24 numeric columns")
    add_bullets(s, [
        "Target Y: 747 defects (26.7%) vs 2,051 good (73.3%).",
        "Features: grinding settings, knife pressures, four disc-usage "
        "counters (TFT-A/B, CF2-A/B).",
        "No missing values; 242 duplicate rows kept as valid records.",
        "6.9% of cells are IQR outliers - plausible process extremes, retained.",
        "One constant feature carries no information.",
        "Main audit risk: wear counters may leak data logged after a defect.",
    ], width=6.6, size=18)
    add_picture(s, "eda_target_distribution.png", 7.5, 1.7, 5.3)

    # ---- Slide 4: method ----
    s = add_slide(prs)
    add_title(s, "Method: A Deliberate Model Ladder")
    add_bullets(s, [
        "1. Logistic regression - the simple reference baseline.",
        "2. Random Forest and XGBoost - reproduce the reference PFA report.",
        "3. XGBoost (balanced) - one isolated change: scale_pos_weight "
        "handles the 26.7% imbalance.",
        "Workflow: load -> audit -> stratified 80/20 split -> fit and score -> "
        "SHAP ranking -> usage bins -> 5-fold CV and 3-seed stability.",
        "Reproducible: fixed seed 42, pinned dependencies, relative paths, "
        "one-command run.",
    ], width=7.8, size=19)
    add_callout(s, "Why trees?\nNon-linear wear effects,\nplus exact SHAP values",
                8.9, 2.1, 3.8, 2.0, size=17)

    # ---- Slide 5: model results and robustness ----
    s = add_slide(prs)
    add_title(s, "Results 1: Models Are Accurate and Stable")
    add_bullets(s, [
        "Baseline 94.3% accuracy, ROC-AUC 0.962.",
        "Random Forest 99.6%, XGBoost 99.8%.",
        "Balanced XGBoost matches on every threshold metric and gives the best "
        "calibration (MAE 0.0025 vs 0.0033).",
        "5-fold CV keeps the ordering: baseline 0.957 +/- 0.016, tree models "
        "1.000 +/- 0.000.",
    ], width=6.2, size=18)
    add_picture(s, "robustness_cv_roc_auc.png", 6.8, 1.6, 6.1)

    # ---- Slide 6: SHAP drivers ----
    s = add_slide(prs)
    add_title(s, "Results 2: Disc Wear Dominates the Defect Signal")
    add_bullets(s, [
        "Top factors by mean |SHAP|: TFT-B 3.19, CF2-B 3.02, TFT-A 1.13, CF2 "
        "press-in volume 1.05.",
        "All four disc-usage counters outperform every pressure and speed "
        "setting.",
        "The same five factors appear in the top five under three independent "
        "random seeds, so the ranking is not a lucky fit.",
        "This reproduces the reference PFA report's central conclusion.",
    ], width=6.0, size=18)
    add_picture(s, "shap_summary_bar.png", 6.5, 1.55, 6.3)

    # ---- Slide 7: threshold ----
    s = add_slide(prs)
    add_title(s, "Results 3: A Data-Driven Replacement Threshold")
    add_bullets(s, [
        "Defect rate by TFT-B usage quartile: 2.9% -> 9.3% -> 27.6% -> 67.0%.",
        "Beyond 58,000 uses the rate reaches about 80%.",
        "Suggested replacement point: 58,000 uses (reference report: 60,000).",
        "Practical value: removes the high-risk regime where most defects "
        "concentrate, at the cost of more frequent disc changes.",
    ], width=6.0, size=18)
    add_picture(s, "usage_threshold_analysis.png", 6.4, 1.7, 6.4)

    # ---- Slide 8: conclusions ----
    s = add_slide(prs)
    add_title(s, "Conclusions, Limitations and Next Steps")
    add_bullets(s, [
        "Wear counters, not pressures, drive defects; stable across splits, "
        "seeds and model families.",
        "Recommendation: replace TFT-B at 58,000 uses, inline alarm owned by "
        "process engineering, monthly monitoring.",
        "Limitation: perfect scores may reflect leakage if counters are logged "
        "after a defect. Cross-validation cannot detect that.",
        "Next step: temporally ordered validation on future production weeks "
        "before the policy is enforced.",
    ], width=8.0, size=20)
    add_callout(s, "Association shown.\nCausal claim requires\ntemporal validation.",
                8.9, 2.3, 3.7, 2.1, color=RED, size=17)

    prs.save(str(PPTX_PATH))
    n = sum(1 for _ in prs.slides)
    print(f"Slides saved to: {PPTX_PATH}")
    print(f"Slide count: {n}")


if __name__ == "__main__":
    main()
