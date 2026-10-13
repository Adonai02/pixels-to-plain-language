#!/usr/bin/env bash
# Rebuild every result and deliverable, in order. Stops at the first error.
#
#   scripts/rebuild.sh                 full run: ~1.5-2 h the first time, ~1 min when cache/ exists
#   QUICK_RUN=1 scripts/rebuild.sh     quick rebuild of every section on a small subset (writes cache_quick/)
#
# Before the first full run: `uv sync`, install Ollama and `ollama pull qwen2.5:7b gemma3:4b`
# (optional: GEMINI_API_KEY in .env). The app screenshots for the slides are taken separately, with the app running:
#   uv run python app.py   (one terminal)      uv run python scripts/capture_app.py   (another)
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV                    # use this project's .venv even if another environment is active

step() { printf '\n==> %s\n' "$*"; }

step "1/5 Sync the notebook from its Python source (jupytext)"
uv run jupytext --to ipynb MedSAM_LLM_Pipeline.py -o MedSAM_LLM_Pipeline.ipynb

step "2/5 Execute the notebook top to bottom"
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 MedSAM_LLM_Pipeline.ipynb

step "3/5 Check mirrors, docstrings and anonymity"
uv run python scripts/check_consistency.py

if [[ "${QUICK_RUN:-0}" == "1" ]]; then
    echo; echo "Quick rebuild finished. The slides and the PDF are built from the full run only."
    exit 0
fi

step "4/5 Build the slide deck (deliverables/MedSAM_LLM_Tutorial.pptx)"
uv run python scripts/build_deck.py

step "5/5 Export the PDF of the code (deliverables/MedSAM_LLM_Pipeline.pdf)"
uv run python scripts/export_pdf.py

echo; echo "Done. Deliverables are in deliverables/."
