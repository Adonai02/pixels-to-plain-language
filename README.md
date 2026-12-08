# From Pixels to Plain Language

**A breast-ultrasound pipeline with SAM, MedSAM and an LLM**

Abel Adonai Hernandez Sanchez · University of Texas at Austin · AI in Healthcare self-learning tutorial, October 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adonai02/pixels-to-plain-language/blob/main/MedSAM_LLM_Pipeline.ipynb)

A step-by-step tutorial on a small healthcare-AI pipeline, written for people who study AI and have **no medical
background**. It takes a breast-ultrasound image and a box around a lump, then:

```
image + box ──► SAM / MedSAM ──► mask ──► measure (Python) ──► JSON ──► LLM ──► draft report ──► checks ──► human review
                "see"                     "measure"                      "write"                 "verify"     "sign"
```

**What you learn:** zero-shot foundation models (SAM vs. MedSAM), domain adaptation, why preprocessing matters,
segmentation metrics, error propagation, feature engineering, structured LLM output with explicit rules, automatic
checking of LLM output (and of the checks), and keeping a human in the loop.

> ⚠️ Teaching tool, **not a medical device**. Nothing here should be used for clinical decisions, and nothing in it
> gives a diagnosis.

## Key findings

All numbers come from the full run of the executed notebook, [`MedSAM_LLM_Pipeline.ipynb`](MedSAM_LLM_Pipeline.ipynb)
(section numbers in brackets). Segmentation and measurement use the 540 lesions of the analysis set. The LLM checks use
100 lesions × 3 models, and the bad-prompt ablation uses 30 lesions × 2 models.

| Question | Result |
|---|---|
| Do the LLMs stick to the measurements? | With a schema and explicit rules, **300 of 300 reports** (qwen2.5:7b, gemma3:4b, gemini-3.8-flash) were valid on the first try, copied every number from the JSON, used the JSON's descriptor word, and contained no diagnosis, BI-RADS category, advice or invented mm/cm. The models differ only on uncertainty. Qwen called the low-reliability margin "high reliability" in **12%** of reports (95% CI 7–20%), Gemma flagged it as uncertain in only **8%** (4–15%), and Gemini passed every check. [§6.2] |
| What happens without the rules? | With a naive one-line prompt and no schema, the same models act like a radiologist, which they are not allowed to be. Gemini gave a **BI-RADS category in 100%** of reports, diagnosis words in 93% and management advice in 93%. Qwen gave advice in **100%**, diagnosis words in 67%, and numbers that are not in the JSON in 10%. With the rules and the schema, each of these drops to **0%**. [§6.3] |
| Can we trust the checker? | Not at first. The first version of the number and unit checks flagged "invented numbers" in **97%** of Gemini's naive reports and "invented units" in 13–23%. Most were false alarms: list numbering, BI-RADS digits, correct roundings (158.5 → "159"), and sentences that correctly said no physical scale was available. The checks were fixed and unit-tested on these cases before any number was reported. A hand-read of 15 reports then matched every flag. [§6.1–6.3] |
| Is the margin word unreliable because of our pipeline? | Partly: margin is hard even for doctors. Cohen's κ measures agreement beyond chance (1 = always agree, 0 = no better than guessing). The margin word from MedSAM's outline agrees with the word from the expert's outline at **κ = 0.39**. Four studies of 4–5 radiologists each found **κ = 0.32–0.53** for margin between doctors. For orientation, echo pattern and posterior features our κ (0.84, 0.84, 0.91) is above every study. The two κ measure different things: ours only compares two outlines of the same image, run through the same formula. [§4.6, §4.6b] |
| Is the "MedSAM" we downloaded really MedSAM? | Check, don't trust the name. One public conversion (`wanglab/medsam-vit-base`) has an image encoder identical to plain SAM's. The one we use (`flaviagiammarino/medsam-vit-base`) differs from SAM in **177 of 177** image-encoder tensors and 114 of 120 mask-decoder tensors, with the prompt encoder unchanged, as the MedSAM paper describes. It beats SAM (mean Dice **0.931 vs. 0.826**, tight box). The same weights with SAM's preprocessing fall to 0.870, with no error or warning. [§3.1, §3.8] |

The checks measure faithfulness to the JSON, not whether the JSON is right (the margin word is the least reliable
one), nor whether a radiologist would find the reports useful.

## Rebuild everything, step by step

### Option A: Google Colab (nothing to install)
1. Click **Open in Colab** above and choose *Runtime → Change runtime type → T4 GPU*.
2. *Runtime → Run all*. The first cell installs the few packages Colab lacks and, optionally, a local LLM (Ollama).
   The last section (10) opens the interactive app right under its cell.
3. For a fast check, set `QUICK_RUN = True` in the settings cell (§0.2) before running.
4. Optional: add a Gemini API key under *Secrets* (key icon) as `GEMINI_API_KEY`. Without one, the Gemini parts are
   skipped automatically.

### Option B: your own computer
**Prerequisites:** [uv](https://docs.astral.sh/uv/) (installs Python 3.12 for you), ~15 GB of free disk space
(dataset, model weights, local LLMs), and [Ollama](https://ollama.com) for the free local LLM. A GPU helps but is not
required: NVIDIA (CUDA), Apple Silicon (MPS) and plain CPU are detected automatically.

```bash
uv sync                                        # 1. install the exact package versions in uv.lock
ollama pull qwen2.5:7b                         # 2. the local LLM (add gemma3:4b for the full comparison)
echo "GEMINI_API_KEY=..." > .env               # 3. optional: Gemini as a second LLM (.env is git-ignored)
QUICK_RUN=1 scripts/rebuild.sh                 # 4a. quick rebuild of every section: ≈ 10 min
scripts/rebuild.sh                             # 4b. full run + slides: ≈ 1.5-2 h the first time
scripts/run_app.sh                             # 5. the interactive app (notebook §10) at http://127.0.0.1:7860
```

| Step | What it does | Output |
|---|---|---|
| `scripts/rebuild.sh` 1/4 | syncs the notebook from its Python source (jupytext) | `MedSAM_LLM_Pipeline.ipynb` |
| 2/4 | runs the notebook top to bottom (downloads BUSI and the models on the first run; the app is built, not started) | `cache/`, `figures/` |
| 3/4 | checks that every function has a docstring and that no home path, e-mail or API key is in the files | a pass/fail report |
| 4/4 | builds the slide deck from the figures and the cached numbers | `deliverables/MedSAM_LLM_Tutorial.pptx` |

Quick runs write to `cache_quick/` and `figures_quick/`, so they never overwrite the full results. Every expensive
result is cached: a second full run takes about a minute, and an interrupted run resumes where it stopped.

## Project layout
| Path | What it is |
|---|---|
| `MedSAM_LLM_Pipeline.ipynb` | **The tutorial** (executed, with outputs). Its first cells explain how it is organised; Section 10 is the interactive Gradio app (five tabs: see, measure, write & check, review & sign, and a teaching-only classifier) |
| `MedSAM_LLM_Pipeline.py` | The same notebook as plain Python ([jupytext](https://jupytext.readthedocs.io) percent format): the file to edit and diff |
| `scripts/rebuild.sh` | Runs every step below in order |
| `scripts/run_app.sh` | Opens the app without Jupyter: runs the notebook and keeps the app at http://127.0.0.1:7860 |
| `scripts/check_consistency.py` | Rebuild-safety checks (docstrings, privacy) |
| `scripts/build_deck.py` | Builds the slides; every number on them is read from the cache and checked |
| `scripts/capture_app.py` | Takes the app screenshots used in the slides (start `scripts/run_app.sh` first) |
| `scripts/export_pdf.py` | Optional: exports a PDF of the code (not part of the rebuild) |
| `figures/` | Every figure the notebook produces (the slides use them) |
| `pyproject.toml`, `uv.lock` | Dependencies, pinned |

## Troubleshooting
- **A laptop run seems stuck:** a sleeping laptop pauses the run. Keep it awake (macOS: `caffeinate -i`), then re-run:
  the cache resumes.
- **"No local Ollama models":** start Ollama and run `ollama pull qwen2.5:7b`; the notebook prints what it found.
- **A Gemini call fails or hangs:** calls time out after 120 s and are retried; failed calls are not cached, so
  re-running retries them. Without a key, Gemini is skipped.
- **Recompute something:** set `FORCE_RECOMPUTE = True` in §0.2, or delete the matching file in `cache/`.
- **Another Python environment is active:** `scripts/rebuild.sh` unsets `VIRTUAL_ENV` and always uses this project's
  `.venv`.

## Data and models
- Al-Dhabyani W. et al. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863 (CC BY 4.0).
- Kirillov A. et al. Segment Anything. *ICCV* 2023.
- Ma J. et al. Segment anything in medical images. *Nature Communications* 15, 654 (2024).
- Local LLMs via [Ollama](https://ollama.com) (qwen2.5:7b, gemma3:4b); optional Google Gemini API (gemini-3.8-flash).
