# From Pixels to Plain Language

A step-by-step tutorial on a small healthcare-AI pipeline, written for people who study AI and have **no medical
background**. It takes a breast-ultrasound image and a box around a lump, then:

```
image + box ──► SAM / MedSAM ──► mask ──► measure (Python) ──► JSON ──► LLM ──► draft report ──► checks ──► human review
                "see"                     "measure"                      "write"                 "verify"     "sign"
```

**What you learn:** zero-shot foundation models (SAM vs. MedSAM), domain adaptation, why preprocessing matters,
segmentation metrics, error propagation, feature engineering, structured LLM output with explicit rules, automatic
checking of LLM output (and of the checks), and keeping a human in the loop.

> ⚠️ Teaching tool, **not a medical device**. Nothing here should be used for clinical decisions.

## Contents
| File | What it is |
|---|---|
| `MedSAM_LLM_Pipeline.ipynb` | The tutorial notebook (executed, with outputs) |
| `MedSAM_LLM_Pipeline.py` | The same notebook as plain Python ([jupytext](https://jupytext.readthedocs.io) percent format), easier to diff |
| `app.py` | Gradio playground: segment, see why each word was chosen, generate and check a report, review and sign |
| `figures/` | Figures exported by the notebook |
| `PLAN.md` | Project plan and findings per milestone |

## Run it
**Google Colab:** open the notebook, choose a GPU runtime, run all cells (the first cell installs what Colab lacks).

**Locally** (Python 3.12, [uv](https://docs.astral.sh/uv/)):
```bash
uv sync
uv run jupyter lab MedSAM_LLM_Pipeline.ipynb    # the tutorial
uv run python app.py                             # the playground, at http://127.0.0.1:7860
```
- **Local LLM (default):** install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b` (and optionally `gemma3:4b`).
- **API LLM (optional):** put `GEMINI_API_KEY=...` in a `.env` file (git-ignored). Only the measurements JSON is sent, never the image.

The dataset (BUSI) is downloaded automatically on the first run.

## Data and models
- Al-Dhabyani W. et al. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863 (CC BY 4.0).
- Kirillov A. et al. Segment Anything. *ICCV* 2023.
- Ma J. et al. Segment anything in medical images. *Nature Communications* 15, 654 (2024).
