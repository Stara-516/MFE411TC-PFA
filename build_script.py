"""Generate the plain-English presentation script as a Word document.

The script is written in simple spoken English (no jargon) and is grouped
by slide with timing cues. Run with the project virtual environment:
    .venv\\Scripts\\python.exe build_script.py
"""

from pathlib import Path

from docx import Document
from docx.shared import Pt

BASE = Path(__file__).resolve().parent
OUT_PATH = BASE / "speaker_script.docx"

SECTIONS = [
    ("Slide 1 - Title  (0:00-0:15)", [
        "Good morning. My project looks at one simple question: which machine "
        "settings in the cutting and grinding step cause bad panels, and can "
        "we use that to know when to change a grinding disc?",
    ]),
    ("Slide 2 - The problem  (0:15-0:55)", [
        "Grinding makes the glass thinner and shapes its edge. It is also "
        "where a lot of scrap is made, because a bad panel cannot be fixed. "
        "The line saves many settings, but there is no clear rule for when a "
        "disc is too old to use, so people only notice wear after defects "
        "show up.",
        "So I had two jobs. First, predict how likely a panel is to be bad. "
        "Second, explain which settings cause that. Just being accurate is "
        "not enough, because an engineer needs to know why, not only a score.",
    ]),
    ("Slide 3 - Data and checks  (0:55-1:35)", [
        "The data has 2,798 panels and 24 columns of numbers. The answer "
        "column is yes or no: 747 panels are bad, that is 26.7 per cent, and "
        "2,051 are good. The other columns are grinding settings, air and "
        "water pressures, and four counters that track disc use.",
        "Checking the data matters as much as the model. No values are "
        "missing, so that is one less thing to worry about. There are 242 "
        "repeated rows, and I kept them, because the same settings can really "
        "happen on different panels. About seven per cent of the numbers look "
        "unusual, but they are possible in a real process, not typing "
        "mistakes. One column never changes, so it tells us nothing.",
        "One risk I want to flag: if a counter is written down after a defect "
        "is found, it is partly an effect of the problem, not a cause.",
    ]),
    ("Slide 4 - Method  (1:35-2:10)", [
        "I used four models, from simple to stronger. Logistic regression is "
        "the basic starting point. Random Forest and XGBoost copy the "
        "reference PFA report. The fourth model changes only one thing: a "
        "setting called scale_pos_weight, so bad panels count for more when "
        "the model learns.",
        "Since only one setting is different, any change in results comes "
        "from that setting. Tree models fit this problem because wear does "
        "not act in a straight line, and SHAP can explain tree models "
        "clearly. The whole code runs with one command and one fixed seed.",
    ]),
    ("Slide 5 - Results: accuracy and stability  (2:10-2:45)", [
        "The basic model gets 94.3 per cent accuracy and a ROC-AUC of 0.962, "
        "so the settings really do carry useful information. The tree models "
        "do better, with XGBoost at 99.8 per cent. The balanced model scores "
        "the same on the main checks but makes smaller errors on its "
        "probabilities, so its answers are more trustworthy.",
        "I did not want to trust just one test, so I ran everything again "
        "with five-fold cross validation. The order stays the same: the basic "
        "model averages 0.957, and the tree models average 1.000 with almost "
        "no change between folds.",
    ]),
    ("Slide 6 - Results: what causes defects  (2:45-3:20)", [
        "Here is the main finding. When I rank factors by their SHAP values, "
        "the TFT-B and CF2-B disc-use counters come first, at 3.19 and 3.02, "
        "far above every pressure setting.",
        "I also retrained the model with three different random seeds, and "
        "the same five factors came up every time, so this is not a lucky "
        "result. It agrees with the reference report, and it makes sense in "
        "real life: a worn disc cuts with more force and heat, and that hurts "
        "the glass edge.",
    ]),
    ("Slide 7 - Results: the threshold  (3:20-3:55)", [
        "Because the top factor is a usage counter, I could turn it into a "
        "rule. When I split disc use into four groups, the defect rate goes "
        "from 2.9, to 9.3, to 27.6, to 67 per cent. After 58,000 uses it "
        "reaches about 80 per cent.",
        "So I suggest changing the disc at 58,000 uses. The reference report "
        "says 60,000, and the small difference comes from how we split the "
        "groups. This rule cuts out the range where most defects happen.",
    ]),
    ("Slide 8 - Conclusions and limits  (3:55-5:00)", [
        "Three things to take away. First, disc wear, not pressure, drives "
        "defects, and this holds true across different splits, seeds and "
        "models. Second, my advice is to change the disc at 58,000 uses, set "
        "up an automatic alarm, and check results every month with the "
        "process team. Third, the one change I made, weighting bad panels "
        "more, is worth it because it gives more reliable probabilities "
        "without losing accuracy.",
        "One honest limit: perfect scores can be a warning sign. If counters "
        "are written down after a defect, no amount of testing will show it. "
        "The real test is to train on older weeks and predict newer ones. "
        "Until we do that, I am showing a strong link, not a proven cause.",
        "Thank you. I am happy to answer any questions.",
    ]),
]


def main():
    doc = Document()
    title = doc.add_paragraph()
    run = title.add_run("Presentation Script (simple English)")
    run.bold = True
    run.font.size = Pt(18)
    doc.add_paragraph("About 5 minutes. Speak at a normal pace.")
    doc.add_paragraph("Change slides where it says 'Next slide'. "
                      "Do not read that line out loud.")

    for heading, paragraphs in SECTIONS:
        doc.add_heading(heading, level=2)
        for text in paragraphs:
            p = doc.add_paragraph(text)
            p.paragraph_format.space_after = Pt(8)
        cue = doc.add_paragraph("Next slide")
        cue.runs[0].italic = True

    doc.save(str(OUT_PATH))
    total = sum(len(t.split()) for _, ps in SECTIONS for t in ps)
    print(f"Saved: {OUT_PATH}")
    print(f"Spoken words: {total}")


if __name__ == "__main__":
    main()
