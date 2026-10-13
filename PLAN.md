# Self-Learning Tutorial: Plan

**Working title:** *From Pixels to Plain Language: A Breast Ultrasound Pipeline with SAM, MedSAM and an LLM*

**Core idea:** foundation models *see*, deterministic code *measures*, the LLM only *writes*.

---

## 1. Deliverables (from the assignment)

| Deliverable | Format | Notes |
|---|---|---|
| Tutorial code | `.ipynb`, exported to **PDF** for submission | One self-contained notebook, heavily commented, runs top to bottom |
| Slides | **`.pptx`** with speaker notes | Step-by-step; the **code link goes in the title slide's speaker notes** |
| Code link | **Colab, "anyone with the link"** (decided) | Must be **anonymous** (see §9) |

---

## 2. Scope and phasing

| Phase | What | Status |
|---|---|---|
| **Pipeline B (core)** | Image + box → SAM / MedSAM → mask → measurements → LLM report → evaluation | **Build first** |
| **Section A (extension)** | Text prompt → VLM → bounding box, replacing the ground-truth box from B | Build after B works |
| Gradio app | Interactive demo wrapping the pipeline | After B; extended when A is done |

Pipeline B is a complete tutorial on its own, so if time runs out, A is dropped without breaking anything.

---

## 3. Environment: local first, API optional

**Dev machine:** Apple M3 Pro, 36 GB RAM, PyTorch MPS backend, Ollama installed (`qwen2.5:7b` already pulled).

| Component | Local (default) | API (optional) |
|---|---|---|
| Segmentation | SAM `facebook/sam-vit-base` + MedSAM `flaviagiammarino/medsam-vit-base` (HF `transformers`, Apache-2.0) | n/a |
| Report LLM | **Ollama**: `qwen2.5:7b` (default), `gemma3:4b` (alternative) | **Gemini** via `google-genai` SDK |
| VLM (Section A) | Ollama `qwen2.5vl:7b` or Florence-2 | Gemini vision (native `box_2d` detection) |

- **Python:** pin **3.11** with `uv` (the system default is 3.14, which PyTorch wheels may not support yet).
- **Device auto-detect:** `cuda` → `mps` → `cpu`; set `PYTORCH_ENABLE_MPS_FALLBACK=1` for any unsupported ops.
- **Gemini key:** read from the `GEMINI_API_KEY` env var (or Colab Secrets). It is **never** hard-coded or printed. Model name is a config variable (default `gemini-3.8-flash` (2.5 models are closed to new API users), overridable), and the notebook lists available models when the key is present.
- **Colab compatibility:** the same notebook runs on a Colab T4; a setup cell installs Ollama there (`curl … install.sh`, `ollama serve &`) so reviewers without a Gemini key can still run everything.
- **Data compliance:** BUSI is public (CC-BY-4.0), so sending derived features to Gemini is allowed. No MIMIC data is involved.

### Config cell (top of notebook)
```python
LLM_BACKEND   = "ollama"          # "ollama" | "gemini"
OLLAMA_MODEL  = "qwen2.5:7b"
GEMINI_MODEL  = "gemini-2.5-flash"
N_IMAGES      = None              # None = all lesions; e.g. 100 for a quick run
BOX_JITTER    = [0.0, 0.05, 0.10, 0.20]
SEED          = 42
CACHE_DIR     = "cache/"          # masks/embeddings cached so reruns are fast
```

---

## 4. Dataset: BUSI (Breast Ultrasound Images)

- **Source:** Al-Dhabyani et al., *Data in Brief* 2020, doi:10.1016/j.dib.2019.104863 (attribution required).
- **Download:** HF mirror `gymprathap/Breast-Cancer-Ultrasound-Images-Dataset` (ungated zip, 204 MB, CC-BY-4.0). Fallbacks: Kaggle or the original Cairo University page.
- **Contents:** 780 PNGs (~500×500), from 600 women aged 25–75: **437 benign · 210 malignant · 133 normal**, each with a ground-truth mask.
- **Known issues, taught as a data-quality lesson:**
  - Some images have **multiple masks** (`_mask_1`, `_mask_2`), which get merged by union (logged).
  - There are reported **near-duplicate images**, and some images have **burned-in annotations** (calipers or text).
  - There is **no pixel spacing**, so every size is in **pixels**, not mm (stated on slides).
- **Use:** benign and malignant images go to segmentation. Normal images are excluded from segmentation because there is no lesion, but are shown in the exploratory analysis. No training happens in B (everything is zero-shot); the bonus classifier (§5, step 7) uses stratified cross-validation.

---

## 5. Pipeline B: notebook sections

Each section becomes one or two slides and has its own metric.

### 0. Setup
Install and import, detect the device, set seeds, print versions (for rebuildability), load the config, and download the data.

### 1. Data loading and exploration
- Parse filenames into `(image, mask(s), label)` and merge multi-masks.
- Show class counts, the distribution of lesion size (pixels), and an example grid (one per class, with mask overlays).
- Show a duplicate check (perceptual hash) and report what was found.

### 2. Box prompts (the "oracle" box)
- Derive a tight bounding box from the ground-truth mask, which simulates a clinician dragging a box.
- **Robustness experiment:** randomly jitter or expand the box by 0 / 5 / 10 / 20% to simulate sloppy boxes.
- Section A later replaces this with a VLM-generated box.

### 3. Segmentation: SAM vs. MedSAM (zero-shot)
- Both run through HF `SamModel` / `SamProcessor` with the same box. Masks are resized back to the original size and thresholded.
- **Metrics:** Dice, IoU, and 95th-percentile Hausdorff distance (HD95), reported overall, by class (benign/malignant), and by box jitter.
- **Visuals:** side-by-side overlays (ground truth / SAM / MedSAM), the 3 best and 3 worst cases with an analysis of why.
- Paired statistical test (Wilcoxon) of MedSAM vs. SAM Dice.
- Seconds per image on MPS (and on a T4 if run on Colab).

### 4. Measurement: deterministic features (no LLM)
Computed with OpenCV and scikit-image from each predicted mask, and from the ground-truth mask for comparison.

| Feature | Formula / method | Approximates (BI-RADS lexicon) |
|---|---|---|
| Area, equivalent diameter | pixel count, √(4A/π) | Size (pixels only) |
| Major/minor axis, eccentricity | ellipse fit (`regionprops`) | Shape: oval / round |
| Circularity | 4πA / P² | Shape: irregular |
| Solidity | A / convex-hull area | Margin: circumscribed vs. not |
| Depth-to-width ratio | vertical extent / horizontal extent | **Orientation: "taller than wide"** (non-parallel) |
| Relative echogenicity | mean intensity inside vs. a surrounding ring | Echo pattern: hypoechoic |

- **Rule mapping** from features to descriptors uses **fixed, declared thresholds**, which are not tuned on the data to avoid leakage. For example, depth/width > 1 → "not parallel".
- **Propagation check:** compare features from the MedSAM mask with features from the ground-truth mask (correlation, Bland–Altman), so we can show how segmentation error flows into the measurements.
- **Output per lesion:** a JSON object `{features, descriptors, model_used, dice_if_known}`.

### 5. Report generation (LLM)
- **Input:** *only* the features JSON (text). The LLM never sees the image in B.
- **Output:** **structured JSON** validated by a Pydantic schema, then rendered as a readable report.
  ```
  ReportSchema: findings{shape, orientation, margin, echo_pattern, size_px},
                impression (descriptive only), limitations[], disclaimer
  ```
- **One interface, two backends:** `generate_report(features, backend=...)`.
  - Ollama: `format=<JSON schema>`, `temperature=0`.
  - Gemini: `response_mime_type="application/json"` + response schema, `temperature=0`.
- **Prompt rules:** use only the given numbers, no new findings, **no diagnosis and no BI-RADS category (4/5)**, always state that sizes are in pixels, always include the disclaimer.

### 6. Report evaluation (faithfulness)
Automatic checks, run over all reports:

| Check | How |
|---|---|
| Schema validity | Pydantic parse success rate (with one retry) |
| Numeric fidelity | regex-extract every number in the text and match it to the JSON (within rounding) |
| Descriptor consistency | report descriptors match the rule-based descriptors |
| Safety | no forbidden terms ("malignant", "cancer", "BI-RADS 4/5", "biopsy recommended") |
| Latency | seconds per report |

- **Comparison table:** Ollama `qwen2.5:7b` vs. `gemma3:4b` vs. Gemini (if a key is set).
- One deliberately "bad prompt" ablation (without the rules) shows hallucinations appearing, which is a strong teaching moment.

### 7. Bonus: do the shape features carry clinical signal?
- Logistic regression with 5-fold stratified cross-validation, benign vs. malignant, on features from the **ground-truth masks** vs. features from the **MedSAM masks**.
- Report AUROC with a 95% CI and the coefficients (e.g. lower solidity → higher odds of malignancy).
- Framed as *"the measurements are meaningful"*, **not** as a diagnostic model.

### 8. Gradio demo (local)
- Upload an image → draw a box via two clicks → choose SAM or MedSAM → choose an LLM backend → see the overlay, the features table, and the report.
- `demo.launch()` locally, or `share=False` on Colab (no public links for medical demos).

### 9. Limitations, safety, next steps
Single-centre dataset, pixel-only sizes, proxy descriptors that are not validated BI-RADS, a ground-truth ("oracle") box, and "teaching tool, not a diagnostic device". The next step is Section A.

---

## 6. Section A (extension, after B)
- **Text → box:** for example, the prompt "the hypoechoic breast lesion".
  - Local: `qwen2.5vl:7b` via Ollama (or Florence-2 phrase grounding).
  - API: Gemini object detection (`box_2d`, normalized to 0–1000 → pixels).
- **Experiment:** box IoU vs. the ground-truth box, then Dice of MedSAM with the VLM box vs. with the oracle box. This separates **"finding" errors from "outlining" errors**.
- Optional baseline: a model that segments directly from text (SAM 3 / BiomedParse), if it runs locally.
- Plugs into the Gradio app as a "Describe what to segment" textbox.

---

## 7. Slide plan (~28 slides, `.pptx`, speaker notes on every slide)
**Audience:** peers who study AI but have **no medical background**. The medicine is the case study, the AI is the
lesson. Every slide teaches one AI concept, and its speaker notes say what to run and define any new medical word in
plain English (from the notebook's `GLOSSARY`).

| # | Slide | AI concept / content | Figure / source |
|---|---|---|---|
| 1 | Title | One-line hook. **Notes: code link** (Colab, anyone with the link) | none |
| 2 | The problem in plain words | Doctors disagree on the descriptor words; reports take 5–10 min; few specialists; LLMs can hallucinate | Clinical motivation (below) |
| 3 | Ultrasound in 5 minutes | Bright/dark/black, skin on top, "behind" = below; lump, benign/malignant | `00_ultrasound_primer` |
| 4 | Glossary | The 5 BI-RADS words, each with its plain meaning and the measurement we compute | `GLOSSARY` table |
| 5 | The pipeline | see → measure → write → verify; "the LLM only writes" | diagram |
| 6 | Tools and setup | Local (Ollama) vs. API (Gemini), uv, device detection, key handling | table |
| 7 | Data quality first | Duplicates (186 pairs, 10 with conflicting labels), stray mask pixels | `03_duplicate_examples` |
| 8 | Promptable segmentation | SAM in 60 s: encoder, prompt, decoder; box prompts | diagram, `05_sanity_check` |
| 9 | Domain adaptation | SAM vs. MedSAM: same architecture, fine-tuned on medical images; Dice 0.93 vs. 0.83 | `06_dice_distribution` |
| 10 | Robustness to bad prompts | Box jitter: MedSAM with a sloppy box ≈ SAM with a perfect one | `04_box_jitter`, `07_dice_vs_jitter` |
| 11 | Preprocessing matters | Right weights + wrong preprocessing silently lose 58% of the gain; check what a checkpoint contains | `10_preprocessing_ablation` |
| 12 | Looking at failures | Caliper marks fool SAM; MedSAM over-smooths outlines | `09_overlay_gallery` |
| 13 | From mask to numbers | Feature engineering: each word = a number vs. a threshold | `11_why_these_words` |
| 14 | Error propagation | High Dice ≠ same words: margin κ 0.39 | `12_feature_agreement`, `13_descriptor_agreement` |
| 15 | Even experts disagree | Doctors' κ vs. ours; margin is hard for everyone | `13b_experts_disagree` |
| 16 | The LLM's job | Label-free JSON in; schema with allowed words out; template adds the rest | `report_example.md` |
| 17 | Prompt rules | The 7 rules; each one is checked later | system prompt |
| 18 | Checking LLM output | Deterministic checks, no LLM judge; per-model results | `15_faithfulness_by_model` |
| 19 | Without the rules | Naive-prompt ablation: BI-RADS categories, diagnoses, advice | `17_bad_prompt_ablation` |
| 20 | Subtle vs. obvious failures | What the checks catch | `18a_subtle_failure`, `18b_obvious_failure` |
| 21 | Evaluating the evaluator | False alarms found by reading the flags; fixed before reporting | M4 findings |
| 22 | Bonus: clinical signal (M7) | Benign vs. malignant from the features: AUROC | M6 figure |
| 23 | Units come from metadata | Pixel spacing (DICOM) → mm; the input contract changed, so the prompt and the unit check changed too | §7.1 demo |
| 24 | Human in the loop | The AI drafts, a person signs; automation bias; flags focus the review (2 of 5 words → 75% of errors caught) | `19_where_to_look`, app review screenshot |
| 25 | Demo | The app: segment → why these words → draft report → checks → review & sign | app screenshot |
| 26 | Real-world use (future work) | Structured export to hospital systems; comparing scans over time; real reviewers instead of the simulated one | Clinical motivation |
| 27 | Limitations + try it yourself | One dataset, proxies not diagnoses, not a medical device; the notebook exercises | notebook |
| 28 | References | BUSI, SAM, MedSAM, BI-RADS, agreement studies, motivation sources | notebook References |

Slides are built with `python-pptx` from figures the notebook exports to `figures/`, so numbers on slides always match the notebook. Speaker notes keep the slides themselves short.

---

## 8. Project layout
```
SELF_LEARNING_TUTORIAL/
├── PLAN.md
├── pyproject.toml                 # uv, Python 3.11, pinned deps
├── MedSAM_LLM_Pipeline.ipynb      # THE tutorial (self-contained)
├── data/                          # BUSI (downloaded, git-ignored)
├── cache/                         # masks, features, reports (git-ignored)
├── figures/                       # exported plots for slides
├── slides/build_deck.py           # python-pptx deck builder
└── deliverables/
    ├── MedSAM_LLM_Pipeline.pdf
    └── MedSAM_LLM_Tutorial.pptx
```
**Dependencies:** `torch`, `transformers`, `opencv-python-headless`, `scikit-image`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`, `pillow`, `imagehash`, `pydantic`, `ollama`, `google-genai`, `gradio`, `huggingface_hub`, `python-pptx`, `tqdm`, `jupyter`.

---

## 9. Anonymity checklist (for peer review)
- [ ] No names or emails in the notebook, comments, outputs, file paths, or **pptx/PDF metadata** (`core_properties.author` cleared).
- [ ] Code link is anonymous: a Colab "anyone with link" from a neutral account, or a GitHub repo under a non-identifying account. No personal repo names.
- [ ] Absolute paths like `/Users/<name>/...` are scrubbed from notebook outputs before PDF export.

---

## 10. Milestones

| # | Milestone | Done when |
|---|---|---|
| M1 ✅ | Env + data + exploration | `uv` env works on MPS; BUSI loaded; exploration figures saved |
| M2 ✅ | Segmentation | SAM and MedSAM Dice tables + overlays; cached masks |
| M3 ✅ | Measurements | Features + descriptors JSON for every lesion; propagation check |
| M4 ✅ | LLM reports | Both backends produce valid JSON; faithfulness table |
| M5 ✅ | Teachable for AI peers | Primer + glossary, "why these words" figure, "experts disagree" figure, AI-concept boxes, tested exercises, slide plan rewritten; app shows glossary + explanation |
| M6 ✅ | Draft → signed report (human in the loop + mm) | Section 7: `add_physical_size`, `SYSTEM_PROMPT_MM`, doc-aware `unit_spans`, `sign_report`, simulated review (fig 19), review-log analysis, exercises; app: pixel-size input, Review & sign panel, log + agreement table |
| M7 | Bonus classifier + patient-friendly report | Benign vs. malignant AUROC from the features (Section 8); optional plain-language patient version, checked with the same faithfulness code |
| M8 | Deliverables | PDF export + pptx with notes (slide plan §7); anonymity check passed; Colab test run |
| M9 | Section A | Text prompt → box (VLM) → MedSAM; oracle vs. VLM comparison; app textbox |

## 10b. M1 findings (feed into slides)
- 780 images → 664 lesions (one per mask file). 23 masks had 1–8 px stray specks (largest region kept); 1 extra mask lay inside the main mask (dropped).
- **Duplicates:** pHash distance ≤ 4 gives 186 duplicate pairs in 124 groups. Unrelated pairs have a median distance of 30 (1st percentile 20), so the threshold is safe; pairs were checked visually.
  - **10 pairs carry conflicting labels** (e.g. benign_399 = malignant_093, benign_433 = malignant_145).
  - Removed: 153 repeats + 8 images from conflicting groups → **analysis set = 540 lesions (346 benign, 194 malignant) from 525 images**.
- Burned-in caliper marks and text ("LEFT BREAST", "RT AXILLA") are visible in many images; watch for these in segmentation errors.
- Python ended up as 3.12 (uv's pick; same as Colab). The notebook source of truth is `MedSAM_LLM_Pipeline.py` (jupytext percent format), synced to `.ipynb`.

## 10c. M2 findings (feed into slides)
- **Checkpoint provenance:** `wanglab/medsam-vit-base` has an image encoder *identical* to SAM's (decoder-only, early preprint). We use `flaviagiammarino/medsam-vit-base` (all 177 encoder tensors fine-tuned). The notebook shows the check.
- **Preprocessing implemented by hand:** SAM = pad + ImageNet norm; MedSAM = squash to 1024² + min-max (as in the original repos).
- **Results, tight box, 540 lesions:**
  - MedSAM Dice **0.931** [0.928–0.934] vs. SAM **0.826** [0.813–0.839].
  - MedSAM better on **94%** of lesions (Wilcoxon p ≈ 5e-82); HD95 median **9 vs. 25 px**.
  - Dice < 0.7: **0% vs. 11%**.
- **Jitter:** MedSAM 0.931 → 0.826 at 20%; SAM 0.826 → 0.761. MedSAM with a sloppy box ≈ SAM with a perfect box.
- **Size:** MedSAM is flat (≈0.93) across size thirds; SAM dips on medium lesions (wide CI).
- **Ablation:** MedSAM + SAM preprocessing = 0.870 (loses 58% of its advantage, silently; p ≈ 5e-83).
- **Failure modes:**
  - SAM: outlines **caliper marks** (7 of its 12 worst) and **fragments** on speckle.
  - MedSAM: **over-smooths lobulated margins** → check the margin features in M3 against GT-mask features.
- **Runtime:** 0.7 s/image/model on MPS; full run 17 min; cached re-run of the whole notebook 19 s.
- Figures: `04_box_jitter` … `10_preprocessing_ablation`.

## 10d. M3 findings (feed into slides)
- **12 features → 5 descriptors** with declared thresholds (`THRESHOLDS` in the config). Unit-tested on synthetic shapes, including a rotated ellipse (angle convention) and a tiny mask ("not assessable").
- Final definitions:
  - Shape: ellipse-fit IoU < 0.85 → irregular; axis ratio ≥ 0.8 → round.
  - Orientation: depth/width > 1.
  - Margin: solidity < 0.90.
  - Echo: inside / ring (0.25 × eq. diameter) ratio, cut at 0.25 / 0.85 / 1.15.
  - Posterior: below / beside ratio (floor 10), cut at 1.15 / 0.85.
- **Validity (expert masks), benign vs. malignant:** irregular 4% vs. 73%; not circumscribed 1% vs. 59%; shadowing 11% vs. 47%; not parallel 2% vs. 12%.
- **Error propagation, MedSAM vs. expert masks:**
  - κ: posterior 0.91, orientation 0.84, echo 0.84, shape 0.62, **margin 0.39**.
  - **81 of 117 (69%) not-circumscribed margins are called circumscribed** on MedSAM masks (over-smoothing).
  - On malignant lesions, MedSAM masks show irregular 42% (vs. 73%) and not circumscribed 19% (vs. 59%).
  - SAM is worse everywhere (κ 0.40–0.80; area −19%).
- **LLM input JSON** (`cache/features_json/case_XXXX.json`):
  - Neutral case IDs, because **lesion IDs leak the diagnosis**; `assert` checks for label words.
  - Includes `descriptor_reliability` (from κ: margin = low, shape = moderate, others = high), saved to `cache/descriptor_reliability.json`.
- `app.py` now shows a Measurements table (expert / SAM / MedSAM rows) and the LLM-input JSON. Verified identical to the notebook (max diff 3e-14).
- Figures: `11_measurement_anatomy` … `14_descriptors_by_class`.

## 10e. M4 findings (feed into slides)
- **Setup:**
  - 100 lesions (stratified by class, label used only for sampling) × 3 models: `qwen2.5:7b`, `gemma3:4b` (Ollama), `gemini-3.8-flash` (API).
  - Pydantic schema with `Literal` descriptor vocabularies, 7-rule system prompt, temperature 0.
  - The template adds the header, limitations and disclaimer.
- **Rules + schema, 300 reports:**
  - 100% valid on the first try.
  - 100% of numbers copied from the JSON, 100% descriptor match, 0% diagnosis/category/advice, 0% units (95% CI lower bound 96%).
- **The only differences are about uncertainty:**
  - Qwen contradicts its own hedge in **12%** [7–20%]: "circumscribed with a high level of reliability, but … uncertain".
  - Gemma hedges the low-reliability margin in only **8%** [4–15%].
  - Gemini passes every check.
  - Median latency: Gemini 7.7 s, Gemma 9.1 s, Qwen 13.6 s (M3 Pro).
- **Naive-prompt ablation (30 lesions):**
  - Gemini: BI-RADS category 100%, diagnosis words 93%, management advice 93%, likelihood 90%. Numbers copied correctly.
  - Qwen: advice 100%, likelihood 73%, diagnosis 67%, numbers not in the JSON 10% (invented kappas, a derived ratio), and "[Insert Patient Name]" placeholders.
  - With the rules and schema, every one of these drops to 0%.
- **Evaluator validation (a lesson for the slides):** manual reading of 15 reports agreed with every flag. Reading the *naive* flags exposed checker false positives, which were fixed and unit-tested before reporting:
  - "invented numbers" was 97% for Gemini. The hits were list markers, BI-RADS digits, follow-up intervals and correct roundings.
  - "invented units" was 13–23%. The hits were correct statements that no mm scale exists.
- **Not catchable by regex:** semantic errors, e.g. "not parallel with the image plane".
- **Engineering:**
  - A stalled Gemini request hung a run for 4 h, because the SDK timeout is per network read. Fixed with a hard wall-clock limit (thread + `future.result(timeout)`).
  - Failed calls are not cached.
  - Overnight runs stalled because the Mac went into idle sleep → use `caffeinate -i` (tip added to §5.7).
- **App:** a Report section (model dropdown, rendered report, ✅/⚠️ checks panel) was tested with all 3 models. It catches the Qwen contradiction and the Gemma missing hedge.
- **Figures:** `15_faithfulness_by_model`, `17_bad_prompt_ablation`, `18a_subtle_failure`, `18b_obvious_failure`, `report_example.md`.

## 10f. M5 findings (feed into slides)
- **Audience correction (from the user):** the deliverable is for AI peers without medical knowledge. Clinical
  product features (radiologist sign-off, mm calibration) were dropped from scope and became one future-work slide.
- **Primer + glossary** at the top of the notebook (14 terms: medical words with plain meaning + what the code measures,
  plus Dice/IoU/HD95/κ), mirrored in the app. `00_ultrasound_primer`: benign_174 (smooth, dark, brighter behind) vs.
  malignant_082 (jagged, shadow behind), chosen by eye and confirmed by their expert-outline descriptors.
- **"Why these words?"** (`explain_descriptors`, `rule_text`, from `THRESHOLDS`): 5 panels per lump. Captions are tested
  against `describe()` on the synthetic shapes. benign_174 on MedSAM reads *anechoic* (0.24 vs. 0.25 threshold) while its
  expert outline reads *hypoechoic*: a borderline case shown honestly.
- **Experts disagree** (4 studies, κ verified in the abstracts): doctors 0.15–0.70; margin 0.32–0.53. Our MedSAM-vs-expert
  κ is above the human range for orientation/echo/posterior and within it for shape (0.62) and margin (0.39). Caveat
  stated: this compares outline effects, not clinical accuracy.
- **Exercises** (11, after every section), each run and its outcome recorded:
  - looser duplicate threshold: 186 → 226 pairs, mostly frames of the same examination;
  - a 5% box jitter already clips the lump in 64% of boxes;
  - on 5 single lumps SAM beats MedSAM (single examples mislead);
  - margin threshold 0.95: κ 0.39 → 0.63, but 35% "not circumscribed";
  - compactness median 0.78 vs. 0.56 (benign vs. malignant);
  - removing rule 6: Qwen hedges 0/5;
  - unchecked rule 7: Qwen breaks it in 1%;
  - "worrisome appearance" / "tissue sampling is advised" slip past the safety regex.
- **Automated jargon check** (a scratch script): no medical term is used before the primer; the remaining terms
  (biopsy, follow-up, lobulated) are explained inline where they first appear. Replaced: echogenicity, nodules,
  sonographer, clinician, "malignancy signs".
- **Invariance verified:** all 540 JSON files, `SYSTEM_PROMPT` and `report_checks.csv` are byte-identical, so the M4
  results stand.

## 10g. M6 findings (feed into slides)
- **Units:**
  - `add_physical_size(doc, mm_per_px)` adds mm fields to a copy of the JSON.
  - `SYSTEM_PROMPT_MM` replaces only rule 4.
  - `unit_spans` allows an mm number only if it is an mm value in the JSON, so a px value labelled "mm" and any cm are caught (unit-tested).
  - Demo (hypothetical 0.1 mm/px, case_0004): qwen2.5:7b and gemini-3.8-flash both copied the mm values correctly; all checks pass.
- **Signing:** `sign_report` keeps unchanged LLM sentences, marks changed words ("set by the reviewer; the draft said …") and an edited impression, and returns one log row per descriptor (unit-tested).
- **Simulated review** (expert-outline words as a stand-in reviewer, 100 drafts): 40 wrong words in 31 drafts.
  - Rubber stamp: signs all 31.
  - Focused on flagged words (2 of 5): 75% caught, still 10 flawed reports.
  - Thorough: 100%.
  - Exercise: margin checked only within ±0.03 of its threshold → 15 checks instead of 100, catching 11 of 15 margin errors (uncertainty is most useful per case).
- **App:**
  - an optional pixel-size input;
  - a Review & sign panel (flagged words first, the explanation picture beside it, editable impression);
  - signatures logged to `cache/review_log.csv`, plus a "reviewer agreement so far" table.
  - Tested via handlers with Ollama and Gemini; the test log was deleted afterwards, so the notebook shows "no reviews yet".
- **Invariance:** 540 JSONs, `SYSTEM_PROMPT` and `report_checks.csv` byte-identical.

## Clinical motivation (sources for slides 2 and 24)
- Inter-reader agreement on BI-RADS ultrasound words: margin κ 0.32–0.53, final category 0.28–0.51 (Lazarus 2006,
  Park 2007, Abdullah 2009, Kim 2012).
- Writing a breast-ultrasound report takes 5–10 min; semi-automatic reporting cut it to 3.8 min:
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11429082/
- Radiologist shortage; ultrasound is the most common supplemental screening for dense breasts (53%):
  https://www.auntminnie.com/clinical-news/womens-imaging/breast/article/15625336/supplemental-dense-breast-screening-practices-vary
- Decision support (S-Detect) improves inter-reader agreement, most for beginners: https://pmc.ncbi.nlm.nih.gov/articles/PMC6350640
- AI triage with portable ultrasound in low-resource settings (96% of cancers found):
  https://www.techtarget.com/healthtechanalytics/news/366590327/AI-Assisted-Ultrasound-May-Improve-Breast-Mass-Triage-in-Low-Resource-Settings
- Explainability builds trust, but too many explanations slow clinicians down:
  https://healthexec.com/topics/precision-medicine/interpretability-ai-essential-adoption, https://www.tun.com/home/study-smarter-ai-explanations-help-doctors-read-cancer-scans/
- LLM hallucinations are the main concern; LLMs are weak error detectors (GPT-4.1 found 46% of impossible errors in CT reports):
  https://arxiv.org/html/2504.04336v1
- Patients read reports before their doctor (21st Century Cures Act); only 4.2% of reports are at an average adult reading level (exact source to confirm in M7 before using on a slide):
  https://www.rsna.org/news/2026/july/ai-helps-patients-understand-radiology-reports

## 11. Risks and mitigations
| Risk | Mitigation |
|---|---|
| An op is unsupported on MPS | `PYTORCH_ENABLE_MPS_FALLBACK=1`; CPU fallback; results cached |
| Full run is slow | `N_IMAGES` subset flag; cache image embeddings and masks |
| Local LLM produces broken JSON | Schema-constrained decoding + one retry + validity metric reported |
| Reviewer has no Gemini key | Ollama is the default; Gemini cells skip gracefully |
| Reviewer has no Ollama | Colab cell installs it; Gemini is the alternative |
| Thresholds look arbitrary | Declared up front, motivated by the BI-RADS lexicon, never tuned on the data |
