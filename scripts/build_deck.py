"""
Build the tutorial slide deck: deliverables/MedSAM_LLM_Tutorial.pptx

    uv run python scripts/build_deck.py

Run the notebook first (it writes figures/ and cache/). Headline numbers are computed from the cache files, so the
slides always match the notebook; each one is checked against the value verified in the notebook. App screenshots
come from scripts/capture_app.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FIG, CACHE, OUT = ROOT / "figures", ROOT / "cache", ROOT / "deliverables"
CROPS = OUT / "_crops"
OUT.mkdir(exist_ok=True)
CROPS.mkdir(exist_ok=True)

# ---- Facts: computed from the notebook's cache, checked against the verified values ----------------------------
seg = pd.read_csv(CACHE / "seg_results.csv")
tight = seg[seg.jitter == 0].groupby("model").dice.mean()
feats = pd.read_csv(CACHE / "features.csv")
gt, ms = (feats[feats.source == s].set_index("lesion_id") for s in ("gt", "medsam"))
ms = ms.loc[gt.index]
DESCRIPTORS = ["shape", "orientation", "margin", "echo_pattern", "posterior_features"]
kappa = {d: cohen_kappa_score(gt[d], ms[d]) for d in DESCRIPTORS}
checks = pd.read_csv(CACHE / "report_checks.csv")
abl = pd.read_csv(CACHE / "ablation_checks.csv")
patient = pd.read_csv(CACHE / "patient_checks.csv")
oof = pd.read_csv(CACHE / "classifier_oof.csv")
y = (oof.label == "malignant").astype(int)
cases = sorted(p.stem for p in (CACHE / "reports" / "qwen2.5_7b").glob("*.json"))
ids = pd.read_csv(CACHE / "case_ids.csv").set_index("case_id").loc[cases].lesion_id
wrong = pd.DataFrame({d: gt.loc[ids, d].values != ms.loc[ids, d].values for d in DESCRIPTORS})
rel = json.loads((CACHE / "descriptor_reliability.json").read_text())
flagged = [d for d in DESCRIPTORS if rel[d] in ("low", "moderate")]
naive = abl[abl.setting == "naive prompt"].groupby("model")

F = dict(
    n_lumps=len(pd.read_csv(CACHE / "case_ids.csv")), dup_pairs=186, dup_conflicts=10,     # dup counts: notebook §1.4
    dice_medsam=tight["medsam"], dice_sam=tight["sam"], dice_wrong=tight["medsam_wrong_prep"],
    k_margin=kappa["margin"], k_orient=kappa["orientation"], k_echo=kappa["echo_pattern"],
    k_post=kappa["posterior_features"], k_shape=kappa["shape"],
    qwen_contra=1 - (checks[checks.model == "qwen2.5:7b"].contradictions == "[]").mean(),
    gemma_hedge=checks[checks.model == "gemma3:4b"].hedge_ok.mean(),
    gemini_birads=naive.safety_flags.apply(lambda s: s.str.contains("BI-RADS category").mean())["gemini-3.8-flash"],
    qwen_advice=naive.safety_flags.apply(lambda s: s.str.contains("management advice").mean())["qwen2.5:7b"],
    wrong_words=int(wrong.values.sum()), wrong_reports=int(wrong.any(axis=1).sum()),
    focused_catch=wrong[flagged].values.sum() / wrong.values.sum(),
    auc_gt=roc_auc_score(y, oof.oof_gt), auc_medsam=roc_auc_score(y, oof.oof_medsam), auc_sam=roc_auc_score(y, oof.oof_sam),
    grade_clinical=patient.clinical_grade.median(),
    grade_qwen=patient[patient.model == "qwen2.5:7b"].patient_grade.median(),
    grade_gemini=patient[patient.model == "gemini-3.8-flash"].patient_grade.median(),
)
VERIFIED = dict(n_lumps=540, dice_medsam=0.931, dice_sam=0.826, dice_wrong=0.870, k_margin=0.39, k_orient=0.84,
                k_echo=0.84, k_post=0.91, k_shape=0.62, qwen_contra=0.12, gemma_hedge=0.08, gemini_birads=1.0,
                qwen_advice=1.0, wrong_words=40, wrong_reports=31, focused_catch=0.75, auc_gt=0.995,
                auc_medsam=0.930, auc_sam=0.873, grade_clinical=10.8, grade_qwen=5.7, grade_gemini=6.8)
for k, v in VERIFIED.items():
    tol = 0.006 if v <= 1.5 else (0.051 if v < 30 else 0)        # = the precision shown on the slides
    assert abs(F[k] - v) <= tol, (k, F[k], v)
print("All slide numbers match the notebook ✔")

# ---- Style ------------------------------------------------------------------------------------------------------
INK, MUTED, LIGHT, PANEL, WHITE = "1F1E1C", "52514E", "C3C2B7", "F4F3EF", "FFFFFF"
BLUE, ORANGE, GREEN, VIOLET, MAGENTA, AMBER = "2A78D6", "EB6834", "1BAF7A", "4A3AA7", "E87BA4", "EDA100"
PARTS = ["Intro", "Data", "See", "Measure", "Write", "Verify", "Review", "Bonus", "Wrap-up"]
PART_COLOR = dict(zip(PARTS, [VIOLET, MUTED, BLUE, GREEN, AMBER, ORANGE, MAGENTA, VIOLET, MUTED]))
FONT, CODE_FONT = "Calibri", "Courier New"      # Courier New exists on every system

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
slide_no = [0]
current_part = ["Intro"]      # the part of the slide being built (colours its step box)
current_title = [""]          # its title (looks up its step box)
# Step-by-step instructions for the speaker notes, keyed by slide title: what to run, what you should see, what if not.
DO_FOR = {
    "Set up in 10 minutes": "1) Open the notebook: Colab (Runtime > Change runtime type > T4 GPU) or a laptop with `uv sync`. "
        "2) Install Ollama (ollama.com) and run `ollama pull qwen2.5:7b`; a Gemini key is optional (.env or Colab Secrets). "
        "3) Run §0.1-0.3. You should see the library versions and 'Device cuda', 'mps' or 'cpu'. "
        "If a run is interrupted, re-run the cell: the cache resumes where it stopped. On a laptop keep it awake during "
        "the first run (macOS: caffeinate -i).",
    "Check the data before any model sees it": "1) Run §1.1-1.5 (about 2 min; the 204 MB download happens once). "
        f"2) You should see '{F['dup_pairs']} duplicate pairs; {F['dup_conflicts']} of them have DIFFERENT labels' and "
        f"{F['n_lumps']} lumps after cleaning. 3) Open the gallery in §1.4 and point at one pair with conflicting labels. "
        "If the download fails, use the Kaggle fallback described in §1.1.",
    "Promptable segmentation: SAM in 60 seconds": "1) Run §3.1-3.3. 2) You should see the checkpoint table and one lump "
        "outlined by both models (the sanity check). 3) Point at embed() (once per image) and decode() (once per box) in "
        "§3.2. Without a GPU it still works, only slower.",
    "MedSAM outlines lumps far better than SAM": "1) Run §3.4-3.6 (about 17 min the first time, seconds afterwards). "
        f"2) You should see the results table: MedSAM Dice about {F['dice_medsam']:.2f}, SAM about {F['dice_sam']:.2f}, "
        "with confidence intervals. 3) Show this plot. If the run stops, re-run the cell: finished lumps are cached.",
    "Two traps: sloppy boxes and the wrong preprocessing": "1) Run §2 (box prompts) and §3.8 (ablation). 2) You should "
        f"see Dice falling as the box jitter grows, and about {F['dice_wrong']:.2f} for MedSAM with the wrong "
        "preprocessing. 3) Ask the audience: why was there no error message?",
    "Look at the failures, not just the average": "1) Run §3.7. 2) You should see the gallery of best, worst and hardest "
        "lumps and the error table. 3) Point at a caliper mark (+) that SAM outlined instead of the lump.",
    "Every word is a number compared with a threshold": "1) Run §4.1-4.4. 2) You should see 'All measurement tests "
        "passed' and 'All explanation-caption tests passed', then this figure. 3) Explain one panel: the region, the "
        "number and the rule.",
    "A good outline can still change the words": f"1) Run §4.5-4.6. 2) You should see the agreement table: margin kappa "
        f"about {F['k_margin']:.2f}, the other words 0.6 or higher. 3) Show the margin crosstab under the plot: most "
        "jagged margins are called smooth on MedSAM outlines.",
    "Even experts disagree, most of all on the margin": "1) Run §4.6b. 2) You should see the table of the 4 published "
        "studies and this figure. 3) Read the caveat aloud: this compares outline effects, not clinical accuracy.",
    "The LLM only writes: a label-free JSON in, a fixed schema out": "1) Run §4.8, then §5.1-5.2. 2) You should see "
        f"'{F['n_lumps']} JSON files written (no label leaks)', one JSON printed, and the schema. 3) Ask: why can the "
        "file name not go to the LLM? (It contains the diagnosis.)",
    "Seven rules, one function, local or API": "1) Run §5.3-5.4. 2) You should see the system prompt, 'Gemini API key: "
        "found' or 'not found', and the local models available. 3) If no local model is listed, start Ollama and pull "
        "qwen2.5:7b; without a key the Gemini cells are skipped automatically.",
    "What a draft looks like": "1) Run §5.5-5.7 (about 25 min per local model the first time; cached afterwards). "
        "2) You should see the same lump written by each model, then a table with 100 valid reports per model. 3) Read "
        "the margin sentence aloud: it warns that the margin is uncertain.",
    "Never trust, always check: 300 reports, model by model": "1) Run §6.1-6.2. 2) You should see 'All checker tests "
        "passed' and the results table (Qwen: contradictions in 12%; Gemma: margin warning in 8%). 3) Show this plot.",
    "Without the rules, LLMs act like doctors": "1) Run §6.3 (about 15 min the first time: 60 naive reports). 2) You "
        "should see the ablation table: diagnosis words, BI-RADS categories and advice only with the naive prompt. "
        "3) Show the figure; every 'rules + schema' bar is 0%.",
    "A subtle failure that survived the rules, caught": "1) Run §6.4. 2) You should see this highlighted report. 3) Ask "
        "the audience to find the problem before you point at the highlighted words.",
    "An obvious failure from the naive prompt, caught": "1) Same cell as the previous slide (§6.4): scroll to the second "
        "figure. 2) You should see the flagged words in red boxes. 3) Connect each highlight to a row of the ablation chart.",
    "Check the checker: read what it flags": "1) Open the unit tests in §6.1 and the patient-language tests in §9. "
        "2) You should see these exact sentences as test cases. 3) Explain: every false alarm became a test before any "
        "number was reported.",
    "A person signs: the AI drafts, the doctor decides": "1) Run §7.1-7.2. 2) You should see 'All unit tests passed', "
        "the mm demo report and 'All signing tests passed'. 3) In the app, tab 4 Review & sign: change the margin word "
        "and press Sign; the change is marked in the report and counted in the agreement table.",
    "Where should the reviewer look? Follow the flags": f"1) Run §7.3. 2) You should see '{F['wrong_words']} wrong words "
        f"in {F['wrong_reports']} of 100 drafts' and the three reviewer strategies. 3) Exercise 2 in §7: checking the "
        "margin only near its threshold catches 11 of 15 margin errors with 15 checks instead of 100.",
    "Is there signal? Beware \"too good to be true\"": f"1) Run §8 (under a minute). 2) You should see AUROC "
        f"{F['auc_gt']:.3f} / {F['auc_medsam']:.3f} / {F['auc_sam']:.3f} and 'Hand-computed scores match "
        "scikit-learn'. 3) In the app's teaching tab, score a BUSI lump and compare the honest score with the "
        "'too good' one.",
    "Same facts, different reader: a patient-friendly version": "1) Run §9 (about 12 min the first time: 60 patient "
        f"summaries). 2) You should see the reading-grade table (about {F['grade_clinical']:.0f} for clinical drafts, "
        f"{F['grade_qwen']:.0f}-{F['grade_gemini']:.0f} for patient versions) and the signed-only demo. 3) In the app: "
        "sign in tab 4, then press 'Write a patient-friendly version'.",
    "Try it yourself (1/2): See and Measure": "1) Scroll to the end of the notebook: Section 10 shows the app under its "
        "cell (on a laptop also at http://127.0.0.1:7860; without Jupyter run scripts/run_app.sh). 2) Tab 1: pick malignant_082_m0, press 'Use expert box', then 'Segment'. You should see "
        "the expert, SAM and MedSAM outlines with their Dice scores. 3) Tab 2: show the measurements table and the "
        "'Why these words?' picture.",
    "Try it yourself (2/2): Write, Review & sign, Teaching tab": "1) Tab 3: choose a model and press 'Generate draft "
        "report'. You should see the draft and 6 automatic checks. 2) Tab 4: change the margin word, press 'Sign "
        "report', then 'Write a patient-friendly version'. 3) Teaching tab: press 'Score the current outline' and read "
        "the banner aloud.",
    "Limits, recap, and your turn": "1) Open any notebook section and scroll to its 'Try it yourself' cell. 2) Each "
        "exercise gives the code to paste and the outcome you should see. 3) Offer to run one live, e.g. §4 exercise 1 "
        "(move the margin threshold to 0.95 and watch kappa change).",
}
# Step box per slide title: (step number from the recipe slide, what to run, what you should see).
STEP_FOR = {
    "Check the data before any model sees it": (2, "Run §1.1–1.5", f"{F['dup_pairs']} duplicate pairs; {F['n_lumps']} lumps kept"),
    "Promptable segmentation: SAM in 60 seconds": (3, "Run §3.1–3.3", "one lump outlined by SAM and MedSAM"),
    "MedSAM outlines lumps far better than SAM": (3, "Run §3.4–3.6 (~17 min first time)", f"Dice ≈ {F['dice_medsam']:.2f} vs. {F['dice_sam']:.2f}"),
    "Two traps: sloppy boxes and the wrong preprocessing": (3, "Run §2 and §3.8", f"wrong preprocessing: Dice ≈ {F['dice_wrong']:.2f}"),
    "Look at the failures, not just the average": (3, "Run §3.7", "the best / worst outline gallery"),
    "Every word is a number compared with a threshold": (4, "Run §4.1–4.4", "\"All measurement tests passed\""),
    "A good outline can still change the words": (5, "Run §4.5–4.6", f"margin κ ≈ {F['k_margin']:.2f}"),
    "Even experts disagree, most of all on the margin": (5, "Run §4.6b", "the table of 4 studies + figure"),
    "The LLM only writes: a label-free JSON in, a fixed schema out": (6, "Run §4.8, §5.1–5.2", f"{F['n_lumps']} JSON files, \"no label leaks\""),
    "Seven rules, one function, local or API": (6, "Run §5.3–5.4", "the prompt; models found / key found"),
    "What a draft looks like": (6, "Run §5.5–5.7 (~25 min / model)", "one lump written by each model"),
    "Never trust, always check: 300 reports, model by model": (7, "Run §6.1–6.2", "\"All checker tests passed\" + table"),
    "Without the rules, LLMs act like doctors": (7, "Run §6.3 (~15 min)", "diagnoses only with the naive prompt"),
    "A subtle failure that survived the rules, caught": (7, "Run §6.4", "the highlighted report"),
    "An obvious failure from the naive prompt, caught": (7, "Run §6.4", "the second highlighted report"),
    "Check the checker: read what it flags": (7, "Read the tests in §6.1 and §9", "these sentences as test cases"),
    "A person signs: the AI drafts, the doctor decides": (8, "Run §7.1–7.2; app tab 4", "\"All signing tests passed\""),
    "Where should the reviewer look? Follow the flags": (8, "Run §7.3", f"{F['wrong_words']} wrong words in {F['wrong_reports']} drafts"),
    "Is there signal? Beware \"too good to be true\"": (9, "Run §8 (<1 min)", f"AUROC ≈ {F['auc_medsam']:.2f} (MedSAM)"),
    "Same facts, different reader: a patient-friendly version": (10, "Run §9 (~12 min)", f"reading grade ≈ {F['grade_qwen']:.0f}–{F['grade_gemini']:.0f}"),
    "Try it yourself (1/2): See and Measure": (11, "notebook §10, tabs 1–2", "outlines + the 'why' picture"),
    "Try it yourself (2/2): Write, Review & sign, Teaching tab": (11, "Tabs 3, 4 and teaching tab", "a signed report, change marked"),
    "Limits, recap, and your turn": (12, "The \"Try it yourself\" cells", "the outcome under each exercise"),
}


def rgb(h):
    """'1F1E1C' -> python-pptx RGBColor."""
    return RGBColor.from_string(h)


def text_box(slide, x, y, w, h, text="", size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             font=FONT, italic=False):
    """Add a text box; `text` is a string or a list of lines (each may contain **bold** and `code`)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        add_runs(p, line, size, bold, color, font, italic)
    return tb


def add_runs(p, line, size, bold, color, font, italic=False):
    """Supports **bold** and `code` segments inside a line."""
    for j, part in enumerate(line.split("**")):
        for k, piece in enumerate(part.split("`")):
            if not piece:
                continue
            r = p.add_run()
            r.text = piece
            is_code = k % 2 == 1
            r.font.size, r.font.italic = Pt(size - 1 if is_code else size), italic
            r.font.name = CODE_FONT if is_code else font
            r.font.bold = bold or (j % 2 == 1)
            r.font.color.rgb = rgb(color)


def box(slide, x, y, w, h, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    """Add a filled shape (rounded rectangle by default), optionally outlined."""
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def shape_text(s, lines, size=14, color=INK, bold=False, align=PP_ALIGN.CENTER):
    """Write centred lines of text inside a shape."""
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.06))
    lines = lines if isinstance(lines, list) else [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        add_runs(p, line, size, bold, color, FONT)


def bullets(slide, x, y, w, h, items, size=18, gap=8):
    """Add a bulleted list."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        add_runs(p, "•  " + item, size, False, INK, FONT)
    return tb


def picture(slide, path, x, y, w, h, crop=None):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred. crop=(l, t, r, b) fractions."""
    path = Path(path)
    if crop:
        im = Image.open(path)
        W, H = im.size
        out = CROPS / f"{path.stem}_{'_'.join(str(int(c * 100)) for c in crop)}.png"
        im.crop((int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H))).save(out)
        path = out
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def code(slide, x, y, w, h, src, size=13):
    """A monospace code panel; its height shrinks to fit the code (h is the maximum)."""
    src_lines = src.strip("\n").split("\n")
    longest = max(len(l) for l in src_lines)
    size = min(size, (w - 0.35) * 72 / (0.61 * longest))          # Courier New: ~0.6 em per character, no wrapping
    fit_h = min(h, 0.35 + len(src_lines) * size * 1.22 / 72)
    y, h = y + (h - fit_h) / 2, fit_h                              # centre the panel in the space it was given
    b = box(slide, x, y, w, h, fill="F1F0EA", line="DCDAD2")
    tf = b.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for side in ("margin_left", "margin_right", "margin_top"):
        setattr(tf, side, Inches(0.15))
    for i, line in enumerate(src.strip("\n").split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = line if line else " "
        r.font.size, r.font.name = Pt(round(size, 1)), CODE_FONT
        r.font.color.rgb = rgb("2B2A27" if not line.lstrip().startswith("#") else "6B6A64")


def card(slide, x, y, w, h, heading, body, color, size=13, head_size=15):
    """A white card with a coloured edge, a heading and a body text."""
    box(slide, x, y, w, h, fill=WHITE, line="DCDAD2")
    box(slide, x, y, 0.09, h, fill=color, shape=MSO_SHAPE.RECTANGLE)
    lines = int(np.ceil(len(heading) * 0.43 * head_size / 72 / (w - 0.35)))       # rough wrap estimate
    head_h = 0.12 + lines * head_size * 1.25 / 72
    text_box(slide, x + 0.2, y + 0.08, w - 0.3, head_h, heading, size=head_size, bold=True, color=INK)
    text_box(slide, x + 0.2, y + 0.1 + head_h, w - 0.3, h - head_h - 0.15, body, size=size, color=MUTED)


def table(slide, x, y, w, rows, col_w, size=13, head_fill=INK, row_h=0.38):
    """Add a table; the first row is the header."""
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = shp.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(head_fill if i == 0 else (WHITE if i % 2 else PANEL))
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            add_runs(p, str(val), size, i == 0, WHITE if i == 0 else INK, FONT)
    return shp


def arrow(slide, x, y, w=0.35, h=0.32, color=LIGHT):
    """A small right-pointing arrow shape (for diagrams)."""
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(color)
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def notes(slide, say, do, words=None):
    """Speaker notes in the fixed structure: SAY / DO-SHOW / NEW WORDS (DO_FOR gives step-by-step instructions)."""
    do = DO_FOR.get(current_title[0], do)
    parts = ["SAY: " + say, "DO / SHOW: " + do]
    if words:
        parts.append("NEW WORDS: " + words)
    slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def new_slide(part, title, ref=""):
    """Standard content slide: breadcrumb (current part highlighted), takeaway title, footer with notebook section."""
    slide_no[0] += 1
    current_part[0], current_title[0] = part, title
    s = prs.slides.add_slide(BLANK)
    x = 0.45
    for name in PARTS:
        w = 0.32 + 0.105 * len(name)
        on = name == part
        b = box(s, x, 0.18, w, 0.32, fill=PART_COLOR[name] if on else PANEL)
        shape_text(b, name, size=11, color=WHITE if on else MUTED, bold=on)
        x += w + 0.08
    text_box(s, 0.45, 0.62, 12.4, 0.95, title, size=28, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 0.45, 1.55, 12.43, 0.03, fill=PART_COLOR.get(part, MUTED), shape=MSO_SHAPE.RECTANGLE)
    text_box(s, 0.45, 7.05, 8, 0.3, ("Notebook " + ref) if ref else "", size=11, color=MUTED)
    text_box(s, 11.9, 7.05, 1.0, 0.3, str(slide_no[0]), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def takeaway(slide, text, color=None, y=6.28, step=None):
    """The takeaway box at the bottom of a slide; with step=(n, do, see) a step box comes first, on its left."""
    step = step or STEP_FOR.get(current_title[0])
    if step is None:
        b = box(slide, 0.45, y, 12.43, 0.62, fill="FBF3E2" if color is None else color)
        shape_text(b, "Takeaway: " + text, size=16, color=INK, align=PP_ALIGN.LEFT)
        return
    n, do, see = step
    sb = box(slide, 0.45, 6.2, 5.55, 0.8, fill="2B2A27")
    box(slide, 0.45, 6.2, 0.14, 0.8, fill=PART_COLOR[current_part[0]], shape=MSO_SHAPE.RECTANGLE)
    sb.text_frame.margin_left = Inches(0.25)
    shape_text(sb, [f"**STEP {n}** · {do}", f"You should see: {see}"], size=13, color=WHITE, align=PP_ALIGN.LEFT)
    sb.text_frame.margin_left = Inches(0.25)
    b = box(slide, 6.12, 6.2, 6.76, 0.8, fill="FBF3E2" if color is None else color)
    shape_text(b, "Takeaway: " + text, size=14, color=INK, align=PP_ALIGN.LEFT)


def pipeline(slide, y, h=1.05, labels=None, small=False):
    """The see → measure → write → verify → sign diagram as native shapes."""
    steps = labels or [("Image + box", "you draw a box", MUTED), ("See", "SAM / MedSAM\noutline", BLUE),
                       ("Measure", "Python: numbers\n+ words", GREEN), ("Write", "LLM: draft\nreport", AMBER),
                       ("Verify", "code checks\nthe draft", ORANGE), ("Sign", "a person\ndecides", MAGENTA)]
    n = len(steps)
    gap, aw = 0.12, 0.3
    w = (12.43 - (n - 1) * (aw + 2 * gap)) / n
    x = 0.45
    for i, (head, sub, color) in enumerate(steps):
        b = box(slide, x, y, w, h, fill=color)
        shape_text(b, [f"**{head}**"] + sub.split("\n"), size=12 if small else 14, color=WHITE)
        x += w
        if i < n - 1:
            arrow(slide, x + gap, y + h / 2 - 0.15, aw, 0.3)
            x += aw + 2 * gap


# =================================================================================================================
# 1 · Title
slide_no[0] += 1
s = prs.slides.add_slide(BLANK)
box(s, 0, 0, 13.333, 7.5, fill="1F1E1C", shape=MSO_SHAPE.RECTANGLE)
text_box(s, 0.8, 1.3, 11.7, 1.2, "From Pixels to Plain Language", size=48, bold=True, color=WHITE)
text_box(s, 0.8, 2.45, 11.7, 1.0, "SAM, MedSAM and an LLM that describe breast-ultrasound lumps, checked by code and "
         "signed by a person", size=24, color="D9D8D2")
text_box(s, 0.8, 3.5, 11.7, 0.6, "A step-by-step tutorial for AI students. No medical background needed.", size=18,
         color=LIGHT, italic=True)
pipeline(s, 4.6, h=1.1, small=True)
text_box(s, 0.8, 6.55, 11.7, 0.5, "Teaching project. Not a medical device. Nothing here is a diagnosis.", size=14,
         color=LIGHT)
notes(s, "Welcome. In this session I will show you, step by step, how to build a small pipeline that takes a breast "
         "ultrasound image, outlines a lump with two image foundation models (SAM and MedSAM), measures it with plain "
         "Python, asks an LLM to write a short description, checks that description automatically, and finally lets "
         "a person review and sign it. Everything runs on a laptop or in Google Colab, with a free local LLM.",
      "Open the Colab notebook from the link below and keep it next to the slides: every slide footer says which "
      "notebook section it matches. Code: <COLAB LINK: paste the 'anyone with the link' URL here before submitting>",
      "Foundation model: a large model trained on huge, general data that you can use for new tasks without "
      "retraining. LLM: large language model. Lump (lesion): an area that looks different from the tissue around it.")

# 2 · Motivation
s = new_slide("Intro", "Why I chose this project")
items = [("Physics → medical physics", "My background is physics. Since my bachelor's I have been drawn to medical "
          "physics and nuclear medicine: physics used to see inside the body.", VIOLET),
         ("SAM, since day one", "When Meta released the Segment Anything Model I wanted to build a real application "
          "with it. Medical images are where outlining objects matters most.", BLUE),
         ("Assist humans, not replace them", "Doctors do a lot of manual, repetitive work. I want AI that takes the "
          "typing off their hands while they keep the decisions.", MAGENTA)]
for i, (h, b, c) in enumerate(items):
    card(s, 0.45 + i * 4.19, 2.0, 3.95, 3.4, h, b, c, size=18, head_size=20)
takeaway(s, "the guiding phrase of the whole project is \"AI assists humans, it does not replace them\".")
notes(s, "I come from physics, and medical physics, especially nuclear medicine and medical imaging, has interested "
         "me since my bachelor's degree: it is physics applied to seeing inside the human body. When SAM came out I "
         "immediately wanted to build something real with it, and medical imaging is the natural place, because "
         "outlining structures is a daily task there. Finally, I know how much manual work goes into medical "
         "reporting. My goal is a tool that helps with that work while the doctor keeps every decision.",
      "Point at the three cards from left to right; end on the phrase in the takeaway box: it explains every design "
      "decision you will see later (for example, why a person must sign the report).",
      "Segment Anything Model (SAM): Meta's 2023 model that outlines any object you point at with a click or a box.")

# 3 · The problem
s = new_slide("Intro", "The problem: doctors disagree, reports are slow, LLMs can invent")
stats = [("κ 0.32–0.53", "agreement between radiologists on the \"margin\" word (4 studies; 1 = always agree)", ORANGE),
         ("5–10 min", "to write one breast-ultrasound report by hand", AMBER),
         ("Too few readers", "growing demand for breast ultrasound, and a shortage of specialist doctors", BLUE),
         ("Hallucinations", "LLMs write fluent text that can contain invented findings", MAGENTA)]
for i, (big, small, c) in enumerate(stats):
    x = 0.45 + i * 3.14
    box(s, x, 2.0, 2.95, 3.3, fill=WHITE, line="DCDAD2")
    text_box(s, x + 0.15, 2.1, 2.65, 1.1, big, size=30, bold=True, color=c, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, x + 0.2, 3.3, 2.55, 1.9, small, size=17, color=MUTED, align=PP_ALIGN.CENTER)
takeaway(s, "an LLM could save doctors time, but only if we can trust and check what it writes.")
notes(s, "Breast ultrasound is used every day to look at lumps. Doctors describe each lump with a standard set of "
         "words, but studies show they often disagree with each other, especially on how smooth the outline is: "
         "agreement on that word is only fair. Writing each report takes five to ten minutes, and there are not "
         "enough specialists for the growing number of scans. An LLM could write the first draft, but LLMs are known "
         "to invent findings. So the question of this tutorial is: how do we get the time savings without the risk?",
      "Read the four cards. Sources are on the references slide (inter-reader studies: Lazarus 2006, Park 2007, "
      "Abdullah 2009, Kim 2012; reporting time: Bioengineering 2024).",
      "Radiologist: the doctor who reads medical images. Margin: the outline of a lump (smooth and sharp = "
      "'circumscribed', jagged or blurry = 'not circumscribed'). Cohen's κ (kappa): agreement between two raters after "
      "removing the agreement expected by luck (1 = always agree, 0 = no better than guessing). Hallucination: "
      "confident text that is not supported by the input.")

# 4 · Objectives + agenda
s = new_slide("Intro", "What you will learn, and how this session is organised")
text_box(s, 0.45, 1.8, 6.0, 0.45, "Six AI skills", size=20, bold=True)
bullets(s, 0.45, 2.3, 6.1, 3.9, [
    "Check a dataset **before** using it",
    "Use a **foundation model zero-shot**",
    "Follow **error propagation** downstream",
    "Measure with **traceable code**",
    "Constrain an LLM: **schema + rules**",
    "**Test LLM output**, and test the tests"], size=18, gap=9)
text_box(s, 6.9, 1.8, 6.0, 0.45, "The 9 parts (see the bar at the top of every slide)", size=20, bold=True)
agenda = [("Intro", "why, ultrasound basics, pipeline, setup"), ("Data", "check the dataset"),
          ("See", "segment with SAM / MedSAM"), ("Measure", "outline → numbers → words"),
          ("Write", "the LLM writes a draft"), ("Verify", "code checks the draft"),
          ("Review", "a person reviews and signs"), ("Bonus", "classifier; patient version"),
          ("Wrap-up", "demo, future, recap")]
for i, (name, desc) in enumerate(agenda):
    yy = 2.32 + i * 0.42
    b = box(s, 6.9, yy, 1.3, 0.34, fill=PART_COLOR[name])
    shape_text(b, name, size=12, color=WHITE, bold=True)
    text_box(s, 8.3, yy - 0.03, 4.6, 0.4, desc, size=15, color=MUTED)
takeaway(s, "every slide shows its part at the top and its notebook section at the bottom, so you can follow along.")
notes(s, "On the left are the six skills you will practise; none of them is specific to medicine. On the right is "
         "the plan for the session: nine parts, in the same order as the notebook. The bar at the top of every slide "
         "shows where we are, and the footer tells you which notebook section to open.",
      "Ask the audience to open the notebook at the top. Show the coloured bar on this slide and on the next one.",
      "Zero-shot: using a model on a new task without training it on that task. Schema: a fixed structure the "
      "output must follow.")

# 5 · Ultrasound primer
s = new_slide("Intro", "Ultrasound in 5 minutes: bright, dark, black, and \"behind\"", "Before we start (primer)")
picture(s, FIG / "00_ultrasound_primer.png", 0.45, 1.75, 8.6, 4.4)
bullets(s, 9.25, 1.9, 3.65, 4.3, ["Sound pulses go in, echoes come back", "**Bright** = strong echo, **dark** = weak, "
        "**black** = fluid", "Skin at the top; depth goes **down**", "\"Behind\" a lump = **below** it",
        "Left: smooth, dark, bright behind. Right: jagged, shadow behind"], size=16, gap=9)
takeaway(s, "you only need to read brightness and shape; the code will turn both into numbers.")
notes(s, "An ultrasound probe on the skin sends sound into the body and listens for echoes. Bright pixels reflect a "
         "lot, dark pixels little, and black usually means fluid. The skin is at the top and depth increases "
         "downward, so 'behind the lump' means 'below it in the image'. Left: a smooth, dark, egg-shaped lump with a "
         "brighter area behind it, because sound passed through easily. Right: a jagged lump with a dark shadow "
         "behind it, because the sound was blocked.",
      "Point at the labels on each image. Notebook: the 'Before we start' section and §1.3 draw this figure.",
      "Lesion / mass: a lump that looks different from the tissue around it. Benign: not cancer. Malignant: cancer. "
      "Posterior: behind (below) the lump.")

# 6 · Glossary
s = new_slide("Intro", "Eight words are all the medicine you need", "Before we start (glossary)")
rows = [["Word", "Plain meaning", "What our code measures"],
        ["Lesion / mass", "a lump that looks different from its surroundings", "the region inside the outline (mask)"],
        ["Benign / malignant", "not cancer / cancer", "never: only used to evaluate (Bonus)"],
        ["BI-RADS", "a standard vocabulary for describing breast lumps", "the 5 words below"],
        ["Shape", "oval, round or irregular", "how well an ellipse fits the outline"],
        ["Orientation", "wider than tall (parallel) or not", "height ÷ width"],
        ["Margin", "smooth outline (circumscribed) or jagged", "how much of its convex hull the lump fills"],
        ["Echo pattern", "darker (hypoechoic) / same / brighter than around it", "brightness inside ÷ brightness around"],
        ["Posterior features", "brighter (enhancement) or darker (shadowing) behind", "brightness behind ÷ beside"]]
table(s, 0.45, 1.8, 12.43, rows, [2.4, 5.0, 5.03], size=14, row_h=0.47)
takeaway(s, "each medical word is a measurable image property: that is what makes the pipeline checkable.")
notes(s, "These eight words are the only medicine in this tutorial. The last five are the BI-RADS properties that "
         "doctors use to describe a lump. The right-hand column is the important one for us: each word corresponds "
         "to something we can measure in the image with a simple formula.",
      "Go row by row; for each, point back at the primer image on the previous slide. The notebook prints the full "
      "glossary (14 terms) at the top, and the app has it as a fold-out panel.",
      "BI-RADS: Breast Imaging Reporting and Data System, from the American College of Radiology. Convex hull: the "
      "shape you get by stretching a rubber band around the outline.")

# 7 · Pipeline
s = new_slide("Intro", "The pipeline: see, measure, write, verify, sign")
pipeline(s, 2.0, h=1.45)
expl = [("See", "A promptable model outlines the lump in your box.", BLUE),
        ("Measure", "Code: 12 numbers + 5 words, each with a formula and a test.", GREEN),
        ("Write", "The LLM turns numbers into sentences; it never sees the image.", AMBER),
        ("Verify + Sign", "Code checks each sentence; a person signs.", MAGENTA)]
for i, (h, b, c) in enumerate(expl):
    card(s, 0.45 + i * 3.14, 3.85, 2.95, 2.15, h, b, c, size=15, head_size=17)
takeaway(s, "each step does only what it is good at, so every number in the final report can be traced and checked.")
notes(s, "This is the whole project on one slide. The image foundation model only outlines. Plain code measures, "
         "because code is exact and testable. The LLM only writes sentences from those numbers, so it has nothing to "
         "invent and nothing to calculate. Then code checks the sentences against the numbers, and finally a person "
         "reviews and signs. Remember this split: every later slide is one of these boxes.",
      "Walk left to right along the arrows, then read the four cards.",
      "Promptable model: a model you steer with a prompt such as a click or a box. Unit test: a tiny automatic test "
      "that checks one function gives the expected answer.")

# 8 · Design decisions
s = new_slide("Intro", "Design decisions, and the research behind them")
dec = [("1 · The LLM never sees pixels", "It only rewrites numbers that code measured.", AMBER),
       ("2 · No diagnosis, ever", "Benign or malignant is the doctor's decision.", ORANGE),
       ("3 · Say when unsure", "Every word carries a reliability flag.", GREEN),
       ("4 · A person signs before sending", "Research: doctors want drafts they edit and sign; people rubber-stamp "
        "fluent AI text (automation bias).", MAGENTA),
       ("5 · Code checks, not an LLM judge", "Exact, repeatable checks; LLMs are weak error detectors.", BLUE),
       ("6 · Local first, API optional", "Ollama by default; Gemini sees only the numbers.", VIOLET)]
for i, (h, b, c) in enumerate(dec):
    col, row = i % 3, i // 3
    card(s, 0.45 + col * 4.19, 1.85 + row * 2.2, 3.95, 2.05, h, b, c, size=16, head_size=17)
takeaway(s, "doctors asked for drafts they control: the AI assists, the person decides and signs.")
notes(s, "These six decisions shape the whole system. The most important one comes from research on what doctors "
         "actually need: they want AI to pre-fill a draft that they edit and sign, not an autonomous report. "
         "Studies also warn about automation bias: people approve fluent AI text without checking it. That is why the "
         "app has a review step that shows the uncertain words first. Other decisions: the LLM never sees pixels and "
         "never diagnoses; each word says how reliable it is; code, not another LLM, checks the output (published "
         "work shows LLMs miss many errors when used as checkers); and everything runs locally by default.",
      "Read the cards in order; spend the most time on card 4 and connect it to the motivation slide (assist, not "
      "replace). Sources are on the references slide.",
      "Automation bias: the tendency to accept a machine's suggestion without checking it. Deterministic: always "
      "gives the same answer for the same input.")

# 9 · The recipe (numbered steps, used by the step boxes on later slides)
STEPS = [("Set up", "§0", "versions and the device (cuda / mps / cpu)", "~10 min"),
         ("Check the data", "§1", f"{F['dup_pairs']} duplicate pairs; {F['n_lumps']} lumps kept", "~2 min"),
         ("Prompt and segment", "§2–3", f"MedSAM Dice ≈ {F['dice_medsam']:.2f}, SAM ≈ {F['dice_sam']:.2f}", "~17 min"),
         ("Measure", "§4.1–4.4", "\"All measurement tests passed\"", "~1 min"),
         ("Check error propagation", "§4.5–4.8", f"margin κ ≈ {F['k_margin']:.2f}; {F['n_lumps']} JSON files", "<1 min"),
         ("Write drafts with an LLM", "§5", "100 valid drafts per model", "~25 min / model"),
         ("Verify the drafts", "§6", "\"All checker tests passed\"; results table", "~15 min"),
         ("Review and sign", "§7", f"{F['wrong_words']} wrong words in {F['wrong_reports']} drafts", "~1 min"),
         ("Bonus: classifier (teaching only)", "§8", f"AUROC ≈ {F['auc_medsam']:.2f} (MedSAM outline)", "<1 min"),
         ("Bonus: patient version", "§9", f"reading grade ≈ {F['grade_qwen']:.0f}–{F['grade_gemini']:.0f}", "~12 min"),
         ("Run the app", "§10", "five tabs under the last cell", "~1 min"),
         ("Do the exercises", "end of each §", "the outcome written under each exercise", "5–10 min each")]
s = new_slide("Intro", "The recipe: 12 steps from raw images to a signed report", "every section, in order")
rows = [["Step", "What you do", "Notebook", "You should see", "Time*"]] + \
       [[str(i + 1), what, where, see, t] for i, (what, where, see, t) in enumerate(STEPS)]
table(s, 0.45, 1.75, 12.43, rows, [0.65, 3.45, 1.45, 5.15, 1.73], size=12, row_h=0.33)
takeaway(s, "follow the steps in order; every later slide shows its step in a coloured box at the bottom left. "
            "*First run on a laptop GPU; every later run takes seconds (cache).")
notes(s, "This is the whole tutorial as a recipe. Each row is one step you run in the notebook, in order, with what you "
         "should see when it worked and roughly how long it takes the first time. Every later slide has a coloured "
         "STEP box at the bottom left with its step number, the cells to run and the expected result, so you always "
         "know where you are and whether it worked.",
      "1) Keep this slide in mind as the map of the session. 2) If something does not match the 'You should see' "
      "column, stop and fix it before moving on: later steps read the earlier steps' results from the cache. "
      "3) Times are for a laptop GPU (Apple M3 Pro); Colab with a T4 GPU is similar; with only a CPU, segmentation is slower.",
      "Cache: results saved on disk, so a step that already ran is not repeated.")

# 10 · Setup
s = new_slide("Intro", "Set up in 10 minutes", "§0 Setup")
steps = ["**Open** the notebook: Colab (GPU) or laptop",
         "**Install:** `uv sync` (Colab: the first cell)",
         "**Local LLM:** `ollama pull qwen2.5:7b`",
         "**Optional:** Gemini key in `.env` / Colab Secrets",
         "**Run** every cell, top to bottom",
         "**App:** opens at the end (§10)"]
for i, st in enumerate(steps):
    yy = 1.85 + i * 0.7
    b = box(s, 0.45, yy, 0.55, 0.55, fill=VIOLET, shape=MSO_SHAPE.OVAL)
    shape_text(b, str(i + 1), size=16, color=WHITE, bold=True)
    text_box(s, 1.15, yy + 0.02, 6.6, 0.6, st, size=17, anchor=MSO_ANCHOR.MIDDLE)
code(s, 8.0, 1.85, 4.88, 3.95, """
# config cell (§0.2)
QUICK_RUN = False       # True = ~10-min run
LAUNCH_APP = True       # the app at the end (§10)
LLM_BACKEND = "ollama"  # or "gemini"
OLLAMA_MODEL = "qwen2.5:7b"
GEMINI_MODEL = "gemini-3.8-flash"
N_REPORTS = 100         # lumps per model
FORCE_RECOMPUTE = False
""", size=13)
takeaway(s, "first full run ≈ 1–2 h (mostly LLM drafts); later runs take seconds thanks to the cache.",
         step=(1, "Run §0 (install, config, imports)", "the versions and the device line"))
notes(s, "Two ways to run: Google Colab with a free GPU, or your own laptop. The notebook installs what Colab lacks; "
         "on a laptop one command installs everything. For the LLM you can stay fully local with Ollama, which is "
         "free and keeps everything on your machine, or add a Gemini API key. Then run the notebook from top to "
         "bottom. Everything is cached, so the second run takes seconds.",
      "Show the config cell in §0.2. Tips: on a laptop, keep it awake during the first run (macOS: caffeinate -i); "
      "if a cell is interrupted, just re-run it: the cache resumes where it stopped.",
      "Cache: saved results on disk, so work is not repeated. API key: a password that lets your code use an online "
      "model; never put it in the notebook or the slides.")

# 10 · Data
s = new_slide("Data", "Check the data before any model sees it", "§1 Data")
picture(s, FIG / "03_duplicate_examples.png", 0.45, 1.75, 7.9, 4.4)
bullets(s, 8.55, 1.9, 4.35, 4.3, ["BUSI: 780 public breast-ultrasound images with expert outlines",
        f"Perceptual hashing found **{F['dup_pairs']} duplicate pairs**: the same scan saved twice",
        f"**{F['dup_conflicts']} pairs had different labels** (one copy benign, one malignant)",
        f"After cleaning: **{F['n_lumps']} lumps** to analyse"], size=16, gap=10)
takeaway(s, "a quick data check removed duplicates that would have silently inflated every result.")
notes(s, "Before any model, we inspect the dataset. BUSI is a public dataset of breast ultrasound images with outlines "
         "drawn by experts. Perceptual hashing, a fingerprint that survives small changes like cropping, revealed "
         f"{F['dup_pairs']} pairs of images that are the same scan saved twice, and {F['dup_conflicts']} of those pairs "
         "carry different labels. Left in, duplicates would leak between training and testing and make results look "
         "better than they are.",
      "Run §1.1-1.5. Show the duplicate gallery (§1.4) and the final count. Exercise 1 in §1 shows what happens with "
      "a looser duplicate threshold.",
      "Perceptual hash: a 64-bit fingerprint of how an image looks; similar images get similar fingerprints. Data "
      "leakage: test data that secretly also appears in training.")

# 11 · SAM in 60 seconds
s = new_slide("See", "Promptable segmentation: SAM in 60 seconds", "§3.1–3.2")
parts = [(0.45, 2.0, "Image", "1024 × 1024", MUTED), (2.85, 2.0, "Image encoder", "heavy: run once\nper image", BLUE),
         (0.45, 3.9, "Box prompt", "x0, y0, x1, y1", MUTED), (2.85, 3.9, "Prompt encoder", "tiny", BLUE),
         (5.25, 2.95, "Mask decoder", "light: run once\nper box", BLUE)]
for x, yy, h, sub, c in parts:
    b = box(s, x, yy, 2.0, 1.15, fill=c)
    shape_text(b, [f"**{h}**"] + sub.split("\n"), size=13, color=WHITE)
for x, yy in [(2.47, 2.42), (2.47, 4.32), (4.87, 2.75), (4.87, 4.0), (7.27, 3.37)]:
    arrow(s, x, yy, 0.33, 0.28)
b = box(s, 7.65, 2.95, 1.2, 1.15, fill=GREEN)
shape_text(b, "**Mask**", size=13, color=WHITE)
code(s, 9.1, 1.85, 3.78, 4.2, """
# §3.2: embed once ...
emb, info = embed(model,
                  image, prep)
# ... decode many boxes
masks = decode(model, emb,
               info, [box])

# both models, same box
for key in ["sam", "medsam"]:
    mask = segment(key,
                   image, [box])[0]
""", size=12)
takeaway(s, "you do not train anything: you prompt a pre-trained model with a box, zero-shot.")
notes(s, "SAM has three parts. A heavy image encoder turns the image into an embedding, once per image. A tiny prompt "
         "encoder turns your box into numbers. A light mask decoder combines both and returns the outline. Because "
         "the heavy part runs only once, trying many boxes on one image is fast. MedSAM has exactly the same "
         "architecture.",
      "Show §3.2: embed() once, decode() per box. In §3.3 the sanity check draws one box and both outlines.",
      "Embedding: a compact numerical summary of an image that the decoder can use. Mask: a black-and-white image, "
      "white = the lump.")

# 12 · SAM vs MedSAM
s = new_slide("See", "MedSAM outlines lumps far better than SAM", "§3.4–3.6")
picture(s, FIG / "06_dice_distribution.png", 0.45, 1.75, 7.9, 4.4)
bullets(s, 8.55, 1.9, 4.35, 4.3, [f"Mean Dice: **MedSAM {F['dice_medsam']:.2f}** vs. **SAM {F['dice_sam']:.2f}**",
        "MedSAM wins on 94% of the 540 lumps", "Outlines 3× closer to the expert's (HD95 9 vs. 25 px)",
        "Same architecture: MedSAM = SAM **fine-tuned** on medical images"], size=16, gap=10)
takeaway(s, "domain adaptation pays off: the same model, adapted to medical images, is clearly better.")
notes(s, f"We score each outline against the expert's with Dice: 1 means identical, 0 means no overlap. MedSAM reaches "
         f"{F['dice_medsam']:.2f} on average, SAM {F['dice_sam']:.2f}, and MedSAM is better on 94% of lumps. The "
         "only difference is training data: MedSAM is SAM fine-tuned on over a million medical image-mask pairs.",
      "Show the results table in §3.6 with its confidence intervals, then this distribution plot.",
      "Dice / IoU: overlap scores between two outlines. HD95: how far apart two outlines are at their worst "
      "(95th percentile), in pixels. Fine-tuning / domain adaptation: continuing to train a general model on data "
      "from one field.")

# 13 · Two traps
s = new_slide("See", "Two traps: sloppy boxes and the wrong preprocessing", "§3.6, §3.8")
picture(s, FIG / "07_dice_vs_jitter.png", 0.45, 1.75, 6.1, 3.6)
picture(s, FIG / "10_preprocessing_ablation.png", 6.75, 1.75, 6.1, 3.6)
text_box(s, 0.45, 5.4, 6.1, 0.7, "Sloppy box (20% jitter): MedSAM still matches SAM with a perfect box", size=15,
         color=MUTED, align=PP_ALIGN.CENTER)
text_box(s, 6.75, 5.4, 6.1, 0.7, f"Right weights, wrong preprocessing: Dice {F['dice_medsam']:.2f} → {F['dice_wrong']:.2f}, "
         "with no error message", size=15, color=MUTED, align=PP_ALIGN.CENTER)
takeaway(s, "test robustness to imperfect prompts, and copy the exact preprocessing a model was trained with.")
notes(s, "Two practical lessons. Left: we deliberately shift the box edges to simulate a sloppy user. Both models get "
         "worse, but MedSAM with a sloppy box is about as good as SAM with a perfect one. Right: MedSAM expects its "
         "images resized and normalised in a particular way. Feeding it SAM's preprocessing still runs without any "
         "error, but silently loses more than half of its advantage. We also found that one public 'MedSAM' "
         "checkpoint was mostly plain SAM: always check what a checkpoint contains.",
      "Show §2 (jittered boxes) and §3.8 (ablation). Exercise 1 in §3 shows that on a few single lumps SAM can win: "
      "averages over many lumps matter.",
      "Preprocessing: the resizing and normalisation applied to an image before the model sees it. Ablation: "
      "removing or changing one part to measure its effect.")

# 14 · Failures
s = new_slide("See", "Look at the failures, not just the average", "§3.7")
picture(s, FIG / "09_overlay_gallery.png", 0.45, 1.75, 8.3, 4.4)
bullets(s, 8.95, 1.9, 3.95, 4.3, ["**SAM** outlines the operator's **caliper marks** (+ and dotted lines) instead of "
        "the lump: 7 of its 12 worst cases", "**MedSAM** over-smooths bumpy outlines into one smooth blob",
        "This matters later: smooth outlines change the **margin** word"], size=16, gap=10)
takeaway(s, "every average hides failure modes; look at the worst cases and ask why.")
notes(s, "Averages hide how a model fails. SAM's worst outlines follow the small measurement marks the operator left on "
         "the image, because they are the sharpest edges in the box. MedSAM's typical error is the opposite: it "
         "smooths bumpy outlines. Keep that in mind, because the next part turns the outline's smoothness into a word.",
      "Show the gallery in §3.7 and the error table under it.",
      "Caliper marks: small + or × marks burned into the image by the person scanning, to measure the lump.")

# 15 · Mask to words
s = new_slide("Measure", "Every word is a number compared with a threshold", "§4.2–4.4")
picture(s, FIG / "11_why_these_words.png", 0.45, 1.75, 12.43, 2.9)
code(s, 0.45, 4.75, 12.43, 1.38, """
def describe(f):   # §4.3: numbers -> BI-RADS words, thresholds declared in THRESHOLDS
    shape  = "irregular" if f["ellipse_fit_iou"] < 0.85 else ("round" if f["axis_ratio"] >= 0.80 else "oval")
    margin = "not circumscribed" if f["solidity"] < 0.90 else "circumscribed"
    echo   = "hypoechoic" if f["echo_ratio"] < 0.85 else ...   # darker than the tissue around it
""", size=12)
takeaway(s, "the explanation of each word is the measurement itself: a picture, a number and a rule.")
notes(s, "Here code turns the outline into numbers and words. Shape: does an ellipse fit the outline? Margin: how "
         "much of its convex hull does the lump fill? Dents lower that number. Echo: is the inside darker than a ring "
         "of tissue around it? Each panel shows exactly where its number comes from and the rule underneath. The "
         "thresholds are declared in one place and every function is unit-tested on synthetic shapes.",
      "Show §4.3 (functions and tests) and §4.4 (this figure). Exercise 1 in §4 moves a threshold and shows how "
      "the agreement numbers change.",
      "Feature engineering: designing numbers that describe the data. Threshold: the cut-off that turns a number "
      "into a word.")

# 16 · Error propagation
s = new_slide("Measure", "A good outline can still change the words", "§4.6")
picture(s, FIG / "13_descriptor_agreement.png", 0.45, 1.75, 7.6, 4.4)
bullets(s, 8.25, 1.9, 4.65, 4.3, [f"Words from MedSAM vs. expert outline: posterior κ {F['k_post']:.2f}, orientation "
        f"{F['k_orient']:.2f}, echo {F['k_echo']:.2f}", f"Shape κ {F['k_shape']:.2f}; **margin κ {F['k_margin']:.2f}**",
        "MedSAM smooths outlines → 69% of jagged margins become \"smooth\"",
        "So each word gets a **reliability flag** (margin: low)"], size=16, gap=10)
takeaway(s, "high Dice is not enough: check the features you actually use downstream.")
notes(s, "We compute the five words twice, once from the expert's outline and once from MedSAM's, and measure how "
         f"often they agree. Size, orientation, echo and posterior features survive almost unchanged. Margin does "
         f"not: κ {F['k_margin']:.2f}, because MedSAM's smoothing erases exactly the jaggedness that the margin word "
         "measures. Instead of hiding this, each word carries a reliability flag that the LLM and the reviewer see.",
      "Show §4.6: the agreement table, this plot and the margin crosstab.",
      "Error propagation: a small error in one step causing a larger error in a later step.")

# 17 · Experts disagree
s = new_slide("Measure", "Even experts disagree, most of all on the margin", "§4.6b")
picture(s, FIG / "13b_experts_disagree.png", 0.45, 1.75, 7.9, 4.4)
bullets(s, 8.55, 1.9, 4.35, 4.3, ["Grey: radiologist vs. radiologist, 4 published studies",
        "Blue: our words from MedSAM's vs. the expert's outline", "Margin is the hardest word for both",
        "Caveat: we measure only the effect of a different outline, not clinical accuracy"], size=16, gap=10)
takeaway(s, "\"the expert\" is not a perfect reference; repeatable automated words are part of the value.")
notes(s, "Is a margin κ of 0.39 bad? Four published studies asked several radiologists to describe the same lumps: their "
         "agreement on margin was only 0.32 to 0.53. So margin is hard for everyone. Our comparison is not the same "
         "thing: it only measures what a different outline does to the same formula. But it gives perspective, and "
         "our automated words have one big advantage: the same image and box always give the same words.",
      "Show §4.6b: the table of studies and this figure. Read the caveat aloud.",
      None)

# 18 · LLM job + schema
s = new_slide("Write", "The LLM only writes: a label-free JSON in, a fixed schema out", "§4.8, §5.1–5.2")
code(s, 0.45, 1.8, 5.9, 4.3, """
// what the LLM receives (no image, no label)
{"case_id": "case_0004",
 "size":  {"area_px": 2486, "long_axis_px": 64.6},
 "shape": {"descriptor": "oval",
           "ellipse_fit_iou": 0.919},
 "margin": {"descriptor": "circumscribed",
            "solidity": 0.979},
 "descriptor_reliability": {"margin": "low", ...}}
""", size=12)
code(s, 6.55, 1.8, 6.33, 4.3, """
# what it must return (Pydantic schema, §5.2)
class MarginFinding(BaseModel):
    descriptor: Literal["circumscribed",
                        "not circumscribed",
                        "not assessable"]
    sentence: str

class Report(BaseModel):
    size_sentence: str
    shape: ShapeFinding;   margin: MarginFinding
    ...;                   impression: str
""", size=12)
takeaway(s, "with constrained decoding the model physically cannot write a word outside the allowed list.")
notes(s, "The LLM receives only this JSON: measurements, words and reliability flags. No image, no diagnosis label, not "
         "even the original file name, because file names in this dataset contain the diagnosis. It must answer in "
         "a fixed structure, a schema, where each descriptor can only be one of the allowed words. Both Ollama and "
         "Gemini enforce the schema while generating, and a template adds the header, limitations and disclaimer.",
      "Show the JSON in §4.8 and the schema in §5.2.",
      "JSON: a simple text format for structured data. Schema: the required structure of the output. Constrained "
      "decoding: the model is only allowed to generate tokens that fit the schema. Literal: a list of allowed values.")

# 19 · Rules + backends
s = new_slide("Write", "Seven rules, one function, local or API", "§5.3–5.4")
bullets(s, 0.45, 1.8, 5.9, 4.4, ["**1** Use only the JSON", "**2** Copy every number exactly", "**3** Use the given "
        "descriptor word", "**4** Sizes in pixels, never mm/cm", "**5** No diagnosis, likelihood, category or advice",
        "**6** Say when a word is unreliable", "**7** Impression: at most two sentences"], size=19, gap=9)
code(s, 6.55, 1.8, 6.33, 4.3, """
def generate_report(doc, backend, model):
    user = make_user_prompt(doc)           # the JSON
    call = _call_ollama if backend == "ollama" \\
           else _call_gemini
    for attempt in (1, 2):                 # one retry
        raw = call(model, SYSTEM_PROMPT,
                   user, schema=Report)
        try:
            return Report.model_validate_json(raw)
        except ValidationError:
            continue
""", size=12)
takeaway(s, "each rule is written down so that Section 6 can check it automatically.")
notes(s, "The system prompt states seven explicit rules; none of them is a vague wish, because each one is checked "
         "later. One Python function hides the difference between a local model running on your machine with "
         "Ollama and an online model through the Gemini API. The local model is the default: nothing leaves your "
         "computer. With Gemini, only the JSON is sent, never the image.",
      "Show SYSTEM_PROMPT (§5.3) and generate_report (§5.4). Exercise 1 in §5 deletes rule 6 and measures the damage.",
      "System prompt: instructions the model receives before the user's input. Backend: the service that runs the "
      "model. Ollama: free software to run open LLMs locally.")

# 20 · Example draft
s = new_slide("Write", "What a draft looks like", "§5.5–5.6")
code(s, 0.45, 1.8, 8.2, 4.3, """
Size. The lesion measures 64.6 px along the long axis and 49.5 px along
the short axis, with an area of 2486 px.
Shape (oval). The shape is oval, with an ellipse fit IoU of 0.919.
Orientation (parallel). Depth-to-width ratio of 0.783.
Margin (circumscribed). Solidity 0.979, but the automated assessment is
uncertain and should be confirmed by a radiologist.      <- rule 6
Echo pattern (hypoechoic). Echo ratio of 0.446.
Posterior features (enhancement). Posterior ratio of 1.487.
Impression. An oval, parallel, circumscribed, hypoechoic finding with
posterior enhancement.                                   <- no diagnosis
""", size=12)
bullets(s, 8.85, 1.9, 4.05, 4.2, ["Numbers copied from the JSON", "Words = the JSON's words",
        "Low-reliability margin flagged", "Header and disclaimer: a template"], size=17, gap=10)
takeaway(s, "the LLM saves the typing; the facts come from code.")
notes(s, "This is a real draft from gemini-3.8-flash for one lump (shortened). Notice three things: the numbers are "
         "exactly those of the JSON, the descriptor words are the JSON's words, and the margin sentence warns that "
         "the automated assessment is uncertain, because the JSON flags margin as low reliability. There is no "
         "diagnosis anywhere.",
      "Show §5.6: the same lump written by three models side by side.",
      None)

# 21 · Faithfulness results
s = new_slide("Verify", "Never trust, always check: 300 reports, model by model", "§6.1–6.2")
picture(s, FIG / "15_faithfulness_by_model.png", 0.45, 1.75, 7.9, 4.4)
bullets(s, 8.55, 1.9, 4.35, 4.3, ["Checks: valid schema, numbers, words, contradictions, diagnosis, units, warnings",
        "All 3 models: 100% numbers and words correct, no diagnosis", f"qwen2.5:7b contradicts itself in "
        f"**{F['qwen_contra']:.0%}** (\"high reliability… but uncertain\")", f"gemma3:4b warns about the margin in only "
        f"**{F['gemma_hedge']:.0%}**"], size=16, gap=10)
takeaway(s, "the schema removes the formal errors; models differ on judgement (saying when they are unsure).")
notes(s, "Every report is checked by plain code against the JSON it came from. Each check is unit-tested and points to "
         "the exact words it flags. With the schema and the rules, all three models copy every number and word "
         "correctly and never diagnose. The differences are about uncertainty: Qwen sometimes writes 'high "
         "reliability' and 'uncertain' in the same sentence, and Gemma usually forgets the warning. gemini-3.8-flash "
         "passed every check.",
      "Show the check table and the unit tests in §6.1, then the results table and this plot in §6.2.",
      "Faithfulness: the output says only what the input supports. Confidence interval: the range where the true "
      "value probably lies.")

# 22 · Naive prompt
s = new_slide("Verify", "Without the rules, LLMs act like doctors", "§6.3")
picture(s, FIG / "17_bad_prompt_ablation.png", 0.45, 1.75, 12.43, 3.75)
text_box(s, 0.45, 5.45, 12.43, 0.65, f"Naive prompt (\"write a radiology report\"): Gemini gives a BI-RADS category in "
         f"{F['gemini_birads']:.0%} of reports, Qwen gives medical advice in {F['qwen_advice']:.0%}. With rules + schema: 0%.",
         size=16, color=MUTED, align=PP_ALIGN.CENTER)
takeaway(s, "explicit rules plus a schema are not optional decoration: they remove whole classes of errors.")
notes(s, "Is all that structure necessary? Same models, same lumps, but a naive prompt: 'write a radiology report for "
         "this lesion'. Without rules, the models behave like doctors: Gemini assigns a BI-RADS category in every "
         "report, both give diagnoses and advice such as biopsy or follow-up, and Qwen even adds placeholders like "
         "'[Insert patient name]'. Nothing in the JSON supports a diagnosis. With the rules and schema, every one of "
         "these problems drops to zero.",
      "Show §6.3: the summary table and this figure.",
      "BI-RADS category: a 0–6 score of how worrying a lump is, which only doctors assign. Biopsy: taking a tissue "
      "sample. Follow-up: scanning the lump again some months later.")

# 23a · Subtle failure
s = new_slide("Verify", "A subtle failure that survived the rules, caught", "§6.4")
picture(s, FIG / "18a_subtle_failure.png", 0.45, 1.72, 12.43, 3.75)
text_box(s, 0.45, 5.5, 12.43, 0.5, "qwen2.5:7b wrote \"high level of reliability\" for the margin, which the JSON marks as "
         "LOW reliability, and then \"uncertain\" in the same sentence. The check highlights the exact words.",
         size=15, color=MUTED, align=PP_ALIGN.CENTER)
takeaway(s, "subtle errors are the dangerous ones: a quick human reader would probably miss this.")
notes(s, "This report followed every formal rule: right numbers, right words, no diagnosis. But the margin sentence says "
         "'high level of reliability' although the JSON marks margin as low reliability, and then says 'uncertain' "
         "in the same sentence. Qwen did this in 12% of its reports. The check compares every claimed reliability "
         "level with the JSON and highlights the exact words, so a reviewer sees immediately what is wrong.",
      "Show §6.4; the figure is generated from a real cached report.",
      None)

# 23b · Obvious failure
s = new_slide("Verify", "An obvious failure from the naive prompt, caught", "§6.4")
picture(s, FIG / "18b_obvious_failure.png", 0.45, 1.75, 7.6, 4.4)
bullets(s, 8.25, 1.9, 4.65, 4.3, ["**suspicious**: likelihood language", "**benign**, **malignancy**: diagnosis words",
        "**follow-up**, **biopsy**: medical advice", "**3.2**: a number that is not in the JSON (derived, but never "
        "allowed)", "Highlights come from the same functions that count the errors"], size=16, gap=10)
takeaway(s, "a check is only useful if a human can see exactly what it caught.")
notes(s, "Without rules, the same model writes like a doctor. Each highlighted word was flagged by a check: 'suspicious' "
         "is likelihood language, 'benign' and 'malignancy' are diagnosis words, 'follow-up' and 'biopsy' are medical "
         "advice, and 3.2 is a number that does not appear in the JSON. The highlighting uses the same functions that "
         "produce the statistics, so what you see is exactly what was counted.",
      "Show §6.4, then go back to the ablation chart to connect the highlighted words with the percentages.",
      "Likelihood language: words that hint at how probable cancer is, such as 'suspicious' or 'probably benign'.")

# 24 · Check the checker
s = new_slide("Verify", "Check the checker: read what it flags", "§6.3, §9")
rows = [["Check", "First version said", "After reading the flags", "Why it was wrong"],
        ["Invented numbers (naive Gemini)", "97%", "0%", "list numbers, BI-RADS digits, follow-up intervals, correct rounding"],
        ["Invented units (naive prompts)", "13–23%", "0%", "\"no scale is available for conversion to millimeters\" is correct"],
        ["Contradictions (patient text)", "8 reports", "0", "\"it doesn't look like a perfect circle or oval\" (negation)"]]
table(s, 0.45, 1.85, 12.43, rows, [3.0, 2.0, 2.3, 5.13], size=15, row_h=0.62)
bullets(s, 0.45, 4.6, 12.43, 1.5, ["Every false alarm became a unit test before any number was reported",
        "Regex checks verify facts against the JSON; they cannot judge whether an explanation is medically right"],
        size=16, gap=8)
takeaway(s, "an automatic metric is only as good as the time you spend reading what it flags.")
notes(s, "Evaluations need evaluating too. Our first number check reported that Gemini invented numbers in 97% of naive "
         "reports. Reading the flagged words showed most were list numbering, BI-RADS digits or correct roundings. "
         "The unit check flagged sentences that correctly said no millimetre scale exists. Later, plain-language "
         "summaries were flagged for 'oval' inside 'not a perfect circle or oval'. Each false alarm was fixed and "
         "turned into a unit test before reporting any result.",
      "Show the unit tests in §6.1 (they include these exact sentences).",
      "False positive / false alarm: a check flags something that is actually fine. Regex: a text pattern used to "
      "find words or numbers.")

# 25a · Human in the loop
s = new_slide("Review", "A person signs: the AI drafts, the doctor decides", "§7.1–7.2")
flow = [("Draft", "LLM writes,\ncode checks", AMBER), ("Review", "flagged words\nfirst", MAGENTA),
        ("Sign", "the doctor is\nresponsible", MAGENTA), ("Log", "every change\nbecomes data", MUTED)]
for i, (h, sub, c) in enumerate(flow):
    x = 0.45 + i * 3.2
    b = box(s, x, 1.85, 2.6, 1.1, fill=c)
    shape_text(b, [f"**{h}**"] + sub.split("\n"), size=14, color=WHITE)
    if i < 3:
        arrow(s, x + 2.68, 2.24, 0.42, 0.32)
bullets(s, 0.45, 3.25, 6.2, 2.9, ["In a hospital a report is official **only when a doctor signs it**",
        "Research: doctors want **drafts they edit and sign**", "Risk: **automation bias**, approving fluent text "
        "without reading it", "Sizes in mm need the scanner's pixel size (metadata): then prompt and checks change too"],
        size=16, gap=8)
picture(s, FIG / "app_4_review.png", 6.85, 3.2, 6.03, 2.95, crop=(0, 0.13, 1, 0.42))
takeaway(s, "the signature keeps the human responsible; the AI only saves the typing.")
notes(s, "This is the human in the loop, and it comes straight from the research on what doctors need. A report "
         "becomes official only when a doctor signs it, and doctors ask for drafts they can edit and sign, not "
         "autonomous reports. The known danger is automation bias: when a draft looks fluent, people approve it without "
         "really reading. So the review screen shows the uncertain words first, next to the 'why these words' picture, "
         "and every change is logged. Side lesson from §7.1: with the scanner's pixel size the report can use "
         "millimetres, but because the LLM's input changed, the prompt and the unit check had to change too.",
      "App, tab 4 Review & sign: change the margin word, sign, and show that the change is marked in the report and "
      "counted in the agreement table.",
      "Human in the loop: a person checks and approves the AI's output before it is used. Signing: the doctor approves "
      "the report and becomes responsible for it. DICOM: the hospital image format; its header stores the pixel size.")

# 25b · Where to look
s = new_slide("Review", "Where should the reviewer look? Follow the flags", "§7.3")
picture(s, FIG / "19_where_to_look.png", 0.45, 1.75, 12.43, 3.85)
text_box(s, 0.45, 5.56, 12.43, 0.6, f"Simulated review of 100 drafts: {F['wrong_words']} wrong words in "
         f"{F['wrong_reports']} drafts. Rubber stamp: all signed. Checking only the 2 flagged words: "
         f"{F['focused_catch']:.0%} caught with 40% of the effort.", size=15, color=MUTED, align=PP_ALIGN.CENTER)
takeaway(s, "uncertainty flags make human review efficient, but \"high reliability\" still does not mean \"always right\".")
notes(s, f"We cannot ask a radiologist to review 100 drafts, so we simulate one: the reviewer knows the words from the "
         f"expert's outline and corrects any draft word that differs. {F['wrong_words']} words are wrong, spread over "
         f"{F['wrong_reports']} drafts, and most of them are shape and margin, exactly the two words the pipeline flags. "
         f"A rubber stamp signs all of them. A reviewer who checks only the flagged words catches "
         f"{F['focused_catch']:.0%} of the errors with 40% of the effort, but still misses 10 flawed reports.",
      "Show §7.3. Exercise 2 in §7: checking the margin only when its number is close to the threshold catches 11 of "
      "15 margin errors with 15 checks instead of 100.",
      "Rubber stamp: approving without checking.")

# 26 · Bonus classifier
s = new_slide("Bonus", "Is there signal? Beware \"too good to be true\"", "§8")
picture(s, FIG / "20_diagnostic_signal.png", 0.45, 1.75, 8.3, 4.4)
bullets(s, 8.95, 1.9, 3.95, 4.3, [f"Logistic regression on the 8 numbers: AUROC **{F['auc_medsam']:.2f}** (MedSAM "
        f"outline), {F['auc_sam']:.2f} (SAM)", f"Expert outline: **{F['auc_gt']:.3f}**, all from outline detail drawn "
        "by someone who knew the diagnosis", "**Teaching only.** Never part of the report: no diagnosis, ever"],
        size=16, gap=10)
takeaway(s, "evaluate with the inputs you will really have when the model is used.")
notes(s, "Do our numbers carry information about the diagnosis? A simple logistic regression, evaluated with "
         f"cross-validation grouped by image, reaches AUROC {F['auc_medsam']:.2f} with MedSAM outlines. With the "
         f"expert's outline it reaches {F['auc_gt']:.3f}, almost perfect, which should make you suspicious. The whole "
         "advantage sits in outline roughness: either MedSAM smooths it away, or the expert traced malignant lumps in "
         "more detail because they knew the answer. At diagnosis time no expert outline exists, so the honest number "
         "is the MedSAM one. This model is for teaching only and never enters a report.",
      "Show §8.2. In the app, the 'Teaching only' tab shows the score with a banner, the per-feature "
      "contributions, and the honest vs. 'too good' scores for BUSI lumps.",
      "Logistic regression: a weighted sum of features turned into a 0–1 score. AUROC: the chance that a random "
      "malignant lump scores higher than a random benign one (0.5 = guessing, 1 = perfect). Cross-validation: "
      "testing on data the model was not trained on, in several rounds.")

# 27 · Patient version
s = new_slide("Bonus", "Same facts, different reader: a patient-friendly version", "§9")
picture(s, FIG / "21_reading_level.png", 0.45, 1.75, 7.9, 4.4)
bullets(s, 8.55, 1.9, 4.35, 4.3, [f"Reading grade **{F['grade_clinical']:.1f} → {F['grade_qwen']:.1f}** (Qwen) / "
        f"**{F['grade_gemini']:.1f}** (Gemini)", "Same checks reused: no diagnosis, no changed word, no invented number",
        "Written only from the **signed** report", "Checks guarantee facts, not explanations: a person still reads it"],
        size=16, gap=10)
takeaway(s, "rewrite for the reader, keep the facts, and only show patients what a person has signed.")
notes(s, "Patients often read their reports online before seeing their doctor, and clinical wording is hard to read. "
         f"The same pipeline can rewrite the signed facts in plain words: reading grade drops from about "
         f"{F['grade_clinical']:.0f} to {F['grade_qwen']:.0f}-{F['grade_gemini']:.0f}. The checks from Section 6 work "
         "on the new text almost unchanged. Two cautions: Qwen still wrote meaningless pixel numbers, and once it "
         "explained a word wrongly, which no automatic check can catch.",
      "Show §9.3 (table, figure) and §9.4 (signed-only demo). In the app: sign in tab 4, then 'Write a "
      "patient-friendly version'. Exercise 2 in §9 shows the English safety check missing Spanish words.",
      "Reading grade (Flesch–Kincaid): an estimate of the school grade needed to read a text.")

# 28a · App (1/2)
s = new_slide("Wrap-up", "Try it yourself (1/2): See and Measure", "§10 The app, tabs 1–2")
for i, (name, label, crop) in enumerate([("app_1_see", "Tab 1 · See: draw a box, compare SAM and MedSAM", (0.08, 0.19, 0.92, 0.75)),
                                         ("app_2_measure", "Tab 2 · Measure: numbers, words and why", (0.08, 0.22, 0.92, 0.95))]):
    x = 0.45 + i * 6.32
    text_box(s, x, 1.75, 6.1, 0.4, label, size=15, bold=True, align=PP_ALIGN.CENTER)
    picture(s, FIG / f"{name}.png", x, 2.2, 6.1, 3.95, crop=crop)
takeaway(s, "the app is the last section of the notebook: follow its tabs from left to right.")
notes(s, "The app (notebook Section 10) puts the pipeline in your hands. It calls the same functions as the "
         "notebook, so what you see matches the results above. Tab 1: pick a lump, draw a box with two clicks or use the expert box, "
         "and compare SAM and MedSAM outlines with their Dice scores; the jitter slider simulates a sloppy box. "
         "Tab 2: the measurements from each outline, the 'why these words' picture, and the exact JSON the LLM will "
         "receive.",
      "Live demo: lump malignant_082_m0 → 'Use expert box' → Segment → open tab 2.",
      None)

# 28b · App (2/2)
s = new_slide("Wrap-up", "Try it yourself (2/2): Write, Review & sign, Teaching tab", "§10 The app, tabs 3–5")
text_box(s, 0.45, 1.72, 7.4, 0.4, "Tab 4 · Review & sign: flagged words first, the evidence picture, then sign",
         size=15, bold=True, align=PP_ALIGN.CENTER)
picture(s, FIG / "app_4_review.png", 0.45, 2.15, 7.4, 4.0, crop=(0.08, 0.112, 0.92, 0.40))
text_box(s, 8.05, 1.72, 4.83, 0.4, "Tab 3 · Write & check", size=15, bold=True, align=PP_ALIGN.CENTER)
picture(s, FIG / "app_3_write.png", 8.05, 2.15, 4.83, 1.9, crop=(0.08, 0.24, 0.92, 0.75))
text_box(s, 8.05, 4.15, 4.83, 0.4, "Teaching-only classifier tab", size=15, bold=True, align=PP_ALIGN.CENTER)
picture(s, FIG / "app_5_classifier.png", 8.05, 4.55, 4.83, 1.6, crop=(0.08, 0.24, 0.92, 0.62))
takeaway(s, "draft, check, review, sign; the classifier lives in its own clearly labelled teaching tab.")
notes(s, "Tab 3: choose a local or online model, optionally a pixel size, and generate a draft; the automatic checks "
         "appear next to it. Tab 4: review the words, flagged ones first, change what you disagree with and sign; "
         "then write the patient-friendly version from the signed report. The last tab is the teaching-only "
         "classifier, separated from everything else and labelled 'NOT a diagnosis'.",
      "Live demo: tab 3 → Generate draft report → tab 4 → change the margin word → Sign → patient version → "
      "teaching tab → Score the current outline.",
      None)

# 29 · Future
s = new_slide("Wrap-up", "What this could become, always with a person signing")
apps = [("Draft assistant in reporting software", "Checked drafts in the doctor's tool, with sign-off and export.", AMBER),
        ("Follow-up of \"probably benign\" lumps", "Repeatable sizes to compare scans months apart.", GREEN),
        ("Triage with portable ultrasound", "Support for staff in places with few specialists.", BLUE),
        ("Training tool for students", "Practise each word with its explanation picture.", VIOLET),
        ("The same pattern, other organs", "See, measure, write, verify, sign (e.g. thyroid).", ORANGE),
        ("The rule that stays", "The AI assists; a person decides and signs.", MAGENTA)]
for i, (h, b, c) in enumerate(apps):
    col, row = i % 3, i // 3
    card(s, 0.45 + col * 4.19, 1.85 + row * 2.2, 3.95, 2.05, h, b, c, size=16, head_size=17)
takeaway(s, "the pattern generalises; the rule stays: AI assists, a person decides and signs.", y=6.28)
notes(s, "Where could this go? Inside reporting software, as a draft that the doctor edits and signs, exported in a "
         "structured format. For lumps that are re-scanned after months, repeatable measurements make changes easier "
         "to spot. With cheap portable scanners, a similar tool could support staff in places with few specialists; "
         "published work already shows AI triage of breast lumps on low-cost devices. It is also a good training tool, "
         "and the same see-measure-write-verify-sign pattern applies to other organs. Every one of these keeps a "
         "person signing.",
      "Read the six cards; connect each back to 'assist, not replace'.",
      "Triage: deciding who needs attention first. Structured export: saving results in a standard machine-readable "
      "format that hospital systems can read.")

# 30 · Limits, recap, your turn
s = new_slide("Wrap-up", "Limits, recap, and your turn")
cols = [("Limits", ["One public dataset (BUSI)", "Words are image proxies, not radiologist labels", "Simulated, not real, "
         "reviewers", "Regex checks cannot judge meaning", "Not a medical device; never a diagnosis"], ORANGE),
        ("Five takeaways", ["Check the data first", "Domain adaptation and preprocessing matter", "Let code measure; let "
         "the LLM only write", "Constrain, then check, then check the checks", "A person signs: AI assists"], GREEN),
        ("Your turn", ["Run the notebook top to bottom", "Do the \"Try it yourself\" exercises in each section", "Swap in "
         "another local model", "Use the app: change a word and sign", "Try the Spanish safety-check exercise"], BLUE)]
for i, (h, items, c) in enumerate(cols):
    x = 0.45 + i * 4.19
    box(s, x, 1.85, 3.95, 4.25, fill=WHITE, line="DCDAD2")
    box(s, x, 1.85, 3.95, 0.5, fill=c)
    text_box(s, x + 0.15, 1.88, 3.7, 0.45, h, size=17, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    bullets(s, x + 0.15, 2.5, 3.7, 3.5, items, size=15, gap=8)
takeaway(s, "foundation models see, code measures, the LLM writes, code checks, and a person signs.")
notes(s, "Be honest about the limits: one public dataset, image-based approximations of the BI-RADS words, a simulated "
         "reviewer, and checks that cannot judge meaning. It is a teaching project, not a medical device, and it never "
         "diagnoses. The five takeaways summarise the session. Your turn: every notebook section ends with tested "
         "exercises and their expected results.",
      "Point at the 'Try it yourself' cells in the notebook; offer to run one live.",
      None)

# 31 · References (back-up)
s = new_slide("Wrap-up", "References")
refs = ["Al-Dhabyani W. et al. Dataset of breast ultrasound images (BUSI). Data in Brief 28 (2020) 104863. CC BY 4.0.",
        "Kirillov A. et al. Segment Anything. ICCV 2023. arXiv:2304.02643.",
        "Ma J. et al. Segment anything in medical images (MedSAM). Nature Communications 15, 654 (2024).",
        "American College of Radiology. ACR BI-RADS Atlas, 5th ed.: Ultrasound (2013).",
        "Lazarus E. et al. Radiology 239 (2006) 385–391 · Park C.S. et al. Korean J Radiol 8 (2007) 397–402 · "
        "Abdullah N. et al. Radiology 252 (2009) 665–672 · Kim S.M. et al. J Digit Imaging 25 (2012) 599–606.",
        "Reporting time and semi-automatic reporting: Bioengineering 11 (2024) 890 (PMC11429082).",
        "Supplemental ultrasound and specialist shortage: AuntMinnie, \"Supplemental dense breast screening practices vary\".",
        "LLMs in radiology reporting, systematic review: medRxiv 2025.03.18.25324193 · LLM error detection: arXiv:2504.04336.",
        "AI triage of breast lumps with portable ultrasound in a low-resource setting: Radiology (2024), see TechTarget summary.",
        "Tools: PyTorch, Hugging Face transformers, Ollama (qwen2.5:7b, gemma3:4b), Google Gemini API, Gradio, python-pptx."]
bullets(s, 0.45, 1.8, 12.43, 5.1, refs, size=15, gap=7)
notes(s, "Back-up slide with every source used in the talk and the notebook.", "Show only if asked.", None)

# ---- Save, with anonymous metadata ----------------------------------------------------------------------------
cp = prs.core_properties
cp.author = cp.last_modified_by = cp.comments = cp.keywords = cp.subject = cp.category = ""
cp.title = "From Pixels to Plain Language: a step-by-step tutorial"
out = OUT / "MedSAM_LLM_Tutorial.pptx"
prs.save(out)
print(f"Saved {out.relative_to(ROOT)} with {len(prs.slides)} slides")
