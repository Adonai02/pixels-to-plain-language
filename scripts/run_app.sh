#!/usr/bin/env bash
# Open the interactive app (notebook Section 10) without Jupyter.
#
#   scripts/run_app.sh             runs the notebook (~1 min once cache/ exists) and serves the app at http://127.0.0.1:7860
#   QUICK_RUN=1 scripts/run_app.sh the same on the quick-run data (cache_quick/)
#
# Stop it with Ctrl+C. Inside Jupyter or Colab you do not need this: Run all ends with the app under the last cell.
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV                    # use this project's .venv even if another environment is active
# ipython runs the notebook source (it uses display()); block_thread() keeps the server up until Ctrl+C.
MPLBACKEND=Agg LAUNCH_APP=1 uv run ipython --no-banner \
    -c "get_ipython().run_line_magic('run', 'MedSAM_LLM_Pipeline.py'); APP.block_thread()"
