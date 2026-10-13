# From Pixels to Plain Language

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](COLAB_URL)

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

## Rebuild everything, step by step

### Option A: Google Colab (nothing to install)
1. Click **Open in Colab** above and choose *Runtime → Change runtime type → T4 GPU*.
2. *Runtime → Run all*. The first cell installs the few packages Colab lacks and, optionally, a local LLM (Ollama).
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
scripts/rebuild.sh                             # 4b. full run + slides + PDF: ≈ 1.5-2 h the first time
uv run python app.py                           # 5. the interactive app at http://127.0.0.1:7860
```

| Step | What it does | Output |
|---|---|---|
| `scripts/rebuild.sh` 1/5 | syncs the notebook from its Python source (jupytext) | `MedSAM_LLM_Pipeline.ipynb` |
| 2/5 | runs the notebook top to bottom (downloads BUSI and the models on the first run) | `cache/`, `figures/` |
| 3/5 | checks that the app mirrors the notebook, that every function has a docstring, and that nothing identifying is in the files | a pass/fail report |
| 4/5 | builds the slide deck from the figures and the cached numbers | `deliverables/MedSAM_LLM_Tutorial.pptx` |
| 5/5 | prints the notebook plus an appendix with the app and scripts to PDF | `deliverables/MedSAM_LLM_Pipeline.pdf` |

Quick runs write to `cache_quick/` and `figures_quick/`, so they never overwrite the full results. Every expensive
result is cached: a second full run takes about a minute, and an interrupted run resumes where it stopped.

## Project layout
| Path | What it is |
|---|---|
| `MedSAM_LLM_Pipeline.ipynb` | **The tutorial** (executed, with outputs). Its first cells explain how it is organised. |
| `MedSAM_LLM_Pipeline.py` | The same notebook as plain Python ([jupytext](https://jupytext.readthedocs.io) percent format): the file to edit and diff |
| `app.py` | Gradio app, five tabs that follow the pipeline: see, measure, write & check, review & sign, and a teaching-only classifier |
| `scripts/rebuild.sh` | Runs every step below in order |
| `scripts/check_consistency.py` | Rebuild-safety checks (app = notebook, docstrings, anonymity) |
| `scripts/build_deck.py` | Builds the slides; every number on them is read from the cache and checked |
| `scripts/capture_app.py` | Takes the app screenshots used in the slides (start the app first) |
| `scripts/export_pdf.py` | Exports the PDF of the code |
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
