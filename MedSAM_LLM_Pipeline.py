# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # From Pixels to Plain Language
# ## A breast-ultrasound pipeline with SAM, MedSAM and an LLM
#
# Abel Adonai Hernandez Sanchez · University of Texas at Austin · AI in Healthcare self-learning tutorial, October 2026
#
# **What you will build.** A pipeline that takes a breast-ultrasound image and a rough box drawn around a lump,
# outlines the lump with two image-segmentation foundation models (**SAM** and **MedSAM**), measures its shape with
# plain Python, and asks an **LLM** to turn those measurements into a short, structured written description.
#
# ```
#  image + box ──► SAM / MedSAM ──► mask ──► measure (Python) ──► features JSON ──► LLM ──► report ──► checks
#                  "see"                     "measure"                              "write"            "verify"
# ```
#
# **The design principle you will learn:** *foundation models see, deterministic code measures, the LLM only writes,
# and code checks what the LLM wrote.* The LLM never looks at pixels and never computes a number, so every number in
# the report can be verified automatically.
#
# **No medical background needed.** The medicine is the *case study*; the lessons are about AI. Every medical word is
# explained in plain English, right after this introduction, next to the image measurement that captures it.
#
# **Why this matters.** Doctors who read breast ultrasound describe each lump with a standard vocabulary, but they
# often disagree with each other on the same image (for "how smooth is the outline", their agreement is only fair),
# writing a report takes 5–10 minutes, and there are not enough of these specialists. LLMs could draft the text, but
# they can also invent things ("hallucinate"). This tutorial shows one way to get the benefit without the risk.
# (Sources in the References at the end.)
#
# **Learning objectives (the AI skills).** After this tutorial you will be able to:
# 1. Quality-check a public image dataset before training or evaluating anything (and find its hidden duplicates).
# 2. Use a **foundation model zero-shot** with a prompt (a box), and see what **domain adaptation** (SAM → MedSAM) buys.
# 3. Evaluate segmentation with Dice, IoU and HD95, and track how its errors **propagate** to later steps.
# 4. Turn model output into **traceable features** with plain code, instead of asking an LLM to "look".
# 5. Constrain an LLM with a **schema and explicit rules**, behind one function for a **local** (Ollama) or **API**
#    (Gemini) model.
# 6. **Test LLM output automatically**, and test the tests.
#
# **How to run this notebook**
#
# | Where | What you need | Notes |
# |---|---|---|
# | **Google Colab** | A GPU runtime (*Runtime → Change runtime type → T4 GPU*) | The first cell installs the extra packages |
# | **Your laptop** | Python 3.11+ and the packages in `pyproject.toml` (`uv sync`) | Apple Silicon (MPS) and CUDA GPUs are detected automatically |
# | **LLM, local** (default) | [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b` | Nothing leaves your machine |
# | **LLM, API** (optional) | A Gemini API key in the env var `GEMINI_API_KEY` (or Colab *Secrets*) | Only the measurements JSON is sent, never the image |
#
# > ⚠️ **Teaching tool, not a medical device.** Nothing in this notebook should be used to make clinical decisions.
#
# **Dataset.** *Breast Ultrasound Images (BUSI)*, Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A.
# *Data in Brief* 28 (2020) 104863, doi:10.1016/j.dib.2019.104863. Public, CC BY 4.0.

# %% [markdown]
# ### How this notebook is organised, and how to rebuild every result
# **To rebuild:** run all cells from top to bottom (Colab: *Runtime → Run all*). Nothing needs to be downloaded by
# hand: the dataset and model weights download on the first run. Every expensive result is **cached** on disk, so a
# second run takes about a minute and an interrupted run resumes where it stopped.
#
# | Run | How | Time |
# |---|---|---|
# | **Quick rebuild** (every section, small subset) | set `QUICK_RUN = True` in §0.2, or start Jupyter with `QUICK_RUN=1` | ≈ 10 min (measured from an empty cache) |
# | **Full run** (all 540 lumps, 3 LLMs) | default settings | ≈ 1.5-2 h, mostly LLM reports |
# | **Re-run with cache** | run again | ≈ 1 min |
#
# | Section | What it does | Files it writes (in `cache/` and `figures/`) |
# |---|---|---|
# | Before we start | plain-English primer and glossary | (none) |
# | 0 Setup | packages, settings, device | the folders |
# | 1 Data | download, clean, find duplicates | `data/…`, `gt_masks/`, `lesions.csv`, `images.csv`; figs 00-03 |
# | 2 Box prompts | tight and sloppy boxes | `prompts.csv`; fig 04 |
# | 3 Segmentation | SAM vs. MedSAM, scored against the expert | `seg/<model>/*.png`, `seg_results.csv`, `seg_timing.csv`; figs 05-10 |
# | 4 Measurement | outline → numbers → words; agreement; LLM input | `features.csv`, `descriptor_reliability.json`, `case_ids.csv`, `features_json/`; figs 11-14 |
# | 5 Report generation | the LLM writes a draft | `reports/<model>/<case>.json`, `report_example.md` |
# | 6 Faithfulness | automatic checks, naive-prompt ablation | `report_checks.csv`, `ablation_checks.csv`; figs 15-18 |
# | 7 Draft → signed | mm sizes, signing, simulated review | `reports/mm_*`; fig 19 (reads the app's `review_log.csv`) |
# | 8 Bonus: signal | teaching-only classifier | `classifier_medsam.json`, `classifier_oof.csv`; fig 20 |
# | 9 Bonus: patient version | plain-language rewrite + readability | `reports/patient_*`, `patient_checks.csv`; fig 21 |
# | 10 The interactive app | the whole pipeline in five tabs, built from the functions above | `review_log.csv` (when you sign) |
#
# **Settings** live in one cell (§0.2): the run size, the thresholds that turn numbers into words, the LLMs, and the
# folders. **Force a recompute** by setting `FORCE_RECOMPUTE = True` or deleting the matching file in `cache/`.
# Quick runs use `cache_quick/` and `figures_quick/`, so they never overwrite the full results. Every function has a
# docstring, and the checks next to the code (`assert …`) stop the run if a result is not what the text says.

# %% [markdown]
# ---
# # Before we start: ultrasound and the medical words in 5 minutes
#
# **How an ultrasound image is made.** A probe on the skin sends sound pulses into the body and listens for echoes.
# Each pixel's brightness says how strongly that spot reflected the sound:
# * **bright** = strong echo (dense, fibrous tissue);
# * **dark grey** = weak echo;
# * **black** = almost no echo (typically fluid, which sound crosses easily).
#
# The **skin is at the top** of the image and **depth increases downward**, because the sound travels down from
# the probe. So "below the lump" means "behind it, from the sound's point of view". The image is a 2-D slice, like
# a single frame of a video.
#
# **What we are looking at.** A **lesion** (or **mass**) is a lump that looks different from the tissue around it.
# It can be **benign** (not cancer, e.g. a cyst or fibroadenoma) or **malignant** (cancer). A **radiologist** is the
# doctor who reads the images. Because doctors used to describe lumps in their own words, the American College of
# Radiology wrote **BI-RADS**: a standard vocabulary, like a style guide, so that every report describes a lump with
# the same five properties: **shape, orientation, margin, echo pattern and posterior features**. The table below
# says what each word means and what our code measures for it. You do not need to memorise it: the notebook links
# back here, and Section 4 shows a picture for every word.
#
# > ⚠️ In this tutorial the software only *describes* a lump with these words. It never says whether a lump is
# > benign or malignant: that is the doctor's job (and the reason for the "no diagnosis" rule in Section 5).

# %%
from IPython.display import Markdown, display

# term: (plain meaning, what our code measures)
GLOSSARY = {
    "Lesion / mass": ("a lump that looks different from the tissue around it", "the region inside the outline (the mask)"),
    "Benign / malignant": ("not cancer / cancer", "never measured or written by the pipeline (used only to evaluate it)"),
    "Radiologist": ("the doctor who reads medical images", "provides the expert outlines we compare against"),
    "BI-RADS lexicon": ("a standard vocabulary for describing breast lumps", "5 properties below, each turned into a number + a word"),
    "Shape: oval / round / irregular": ("egg-shaped / circular / no simple shape", "how well an ellipse fits the outline, and its width-to-length ratio"),
    "Orientation: parallel / not parallel": ("wider than tall (lying along the skin) / taller than wide", "height ÷ width of the lump"),
    "Margin: circumscribed / not circumscribed": ("smooth, sharply defined outline / jagged, fuzzy or spiky outline", "solidity: how much of its convex hull the lump fills (dents lower it)"),
    "Echo pattern: anechoic / hypoechoic / isoechoic / hyperechoic": ("black / darker than / as bright as / brighter than the surrounding tissue", "mean brightness inside ÷ in a ring of tissue around it"),
    "Posterior features: enhancement / shadowing / none": ("the area behind (below) the lump is brighter / darker / unchanged, because sound passed through easily / was blocked", "brightness below the lump ÷ beside it at the same depth"),
    "Caliper marks": ("small + or × marks the operator places to measure a lump, burned into the image", "none: they are noise that can confuse the models"),
    "Mask / segmentation": ("a black-and-white image: white = the lump, black = everything else", "produced by SAM or MedSAM from a box prompt"),
    "Dice / IoU": ("overlap between two outlines (1 = identical, 0 = no overlap)", "compares a model's mask with the expert's"),
    "HD95": ("how far apart two outlines are at their worst (95th percentile), in pixels", "lower is better"),
    "Cohen's κ (kappa)": ("agreement between two raters after removing agreement expected by luck (1 = always agree, 0 = no better than guessing)", "agreement of descriptor words"),
}
display(Markdown("| Term | Plain meaning | What our code measures |\n|---|---|---|\n" +
                 "\n".join(f"| **{t}** | {m} | {c} |" for t, (m, c) in GLOSSARY.items())))

# %% [markdown]
# ---
# # 0. Setup
#
# ### 0.1 Install extra packages (Colab only)
# Colab already ships PyTorch, transformers, OpenCV, scikit-image and pandas. We only add the few packages it lacks.
# On your laptop, install everything once with `uv sync` (or `pip install -r` the list in `pyproject.toml`) and this
# cell does nothing.

# %%
import os
import sys
import subprocess

# True when this notebook runs inside Google Colab.
IN_COLAB = "google.colab" in sys.modules


def start_ollama_server(wait_s: int = 60) -> bool:
    """Make sure a local Ollama server answers on port 11434, starting `ollama serve` if needed; True when it is up.

    The server runs in its own process session, so it survives a notebook/runtime restart; its log is ollama.log."""
    import shutil
    import time
    import urllib.request

    def answers() -> bool:
        """True if something answers HTTP on Ollama's port."""
        try:
            urllib.request.urlopen("http://127.0.0.1:11434", timeout=2)
            return True
        except Exception:
            return False

    if answers():
        return True
    if not shutil.which("ollama"):
        return False
    subprocess.Popen(["ollama", "serve"], stdout=open("ollama.log", "a"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    for _ in range(wait_s):
        if answers():
            return True
        time.sleep(1)
    return False


if IN_COLAB:
    # -q keeps the output short. These are the only packages missing from a fresh Colab runtime.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "imagehash", "ollama", "google-genai", "gradio"],
        check=True,
    )

    # OPTIONAL (Section 5, local LLM on Colab): install and start Ollama here. The models themselves are downloaded
    # in Section 5.4, once the settings below say which ones this run needs (QUICK_RUN needs only one, ~5 GB).
    # Set to False if you will only use Gemini on Colab.
    SETUP_OLLAMA_IN_COLAB = True
    if SETUP_OLLAMA_IN_COLAB:
        # The installer unpacks a .tar.zst archive (needs zstd) and probes the GPU (pciutils, lshw): install them first.
        subprocess.run("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw", shell=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        install = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True,
                                 capture_output=True, text=True)
        if install.returncode == 0:
            print("Ollama server:", "running" if start_ollama_server() else "did NOT start (see ollama.log)")
        else:
            # Do not stop the notebook: without a local LLM, Section 5 uses Gemini (if a key is set) or skips.
            SETUP_OLLAMA_IN_COLAB = False
            print("Ollama could not be installed; continuing without a local LLM. Last lines of the installer:")
            print("\n".join((install.stdout + install.stderr).strip().splitlines()[-8:]))

# Must be set BEFORE torch is imported: lets Apple-Silicon GPUs (MPS) fall back to the CPU for the rare operation
# they do not support, instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
print("Running in Colab:", IN_COLAB)

# %% [markdown]
# ### 0.2 Configuration
# Every setting you might want to change lives in this one cell. The defaults run the **full** tutorial locally.
#
# * `QUICK_RUN`: `True` (or the environment variable `QUICK_RUN=1`) rebuilds every section in about 15 minutes on a
#   small subset (60 lumps, 10 reports per model, one local model). Quick runs write to `cache_quick/` and
#   `figures_quick/`, so they never overwrite the full results.
# * `LLM_BACKEND`: `"ollama"` (local, default) or `"gemini"` (API key required).

# %%
from pathlib import Path

# ---- Run size -------------------------------------------------------------------------------------------------
QUICK_RUN = False          # <- set to True for a ~10-minute rebuild on a 60-lump sample (then Run all)
QUICK_RUN = QUICK_RUN or os.environ.get("QUICK_RUN") == "1"   # scripts/rebuild.sh can also turn it on
N_IMAGES = 60 if QUICK_RUN else None   # None = all lesions; an int = class-stratified random subset
LAUNCH_APP = os.environ.get("LAUNCH_APP", "1") == "1"   # start the interactive app at the end (Section 10)
SEED = 42                  # one seed for every random choice, so your numbers match the slides

# ---- Data quality ---------------------------------------------------------------------------------------------
DUP_HASH_MAX_DIST = 4      # perceptual-hash distance (0-64) at or below which two images are "the same scan"
CONTAINED_FRAC = 0.95      # an extra mask lying >= 95% inside another mask of the same image is a duplicate mask

# ---- Segmentation (Sections 2-3) ------------------------------------------------------------------------------
SAM_CHECKPOINT = "facebook/sam-vit-base"        # general-purpose SAM (ViT-B), trained on 11M natural images
MEDSAM_CHECKPOINT = "flaviagiammarino/medsam-vit-base"  # full MedSAM: encoder + decoder fine-tuned on ~1.1M medical pairs
BOX_JITTER = [0.0, 0.05, 0.10, 0.20]            # how sloppy the box prompt is (fraction of box width/height)
FORCE_RECOMPUTE = False                         # True = ignore cached masks and re-run the models
N_BOOTSTRAP = 500 if QUICK_RUN else 2000        # resamples for 95% confidence intervals

# ---- Measurements (Section 4) ---------------------------------------------------------------------------------
# Rules that turn a measured number into a BI-RADS-style word. Fixed BEFORE looking at benign/malignant labels:
# orientation uses the lexicon's own definition; the others are round-number heuristics (see Section 4.2).
THRESHOLDS = {
    "irregular_ellipse_iou": 0.85,   # shape: mask overlaps its best-fit ellipse by < 85%     -> "irregular"
    "round_axis_ratio": 0.80,        # shape: short/long axis >= 0.80 (else "oval")            -> "round"
    "taller_than_wide": 1.00,        # orientation: depth / width > 1 (BI-RADS definition)    -> "not parallel"
    "circumscribed_solidity": 0.90,  # margin: area / convex-hull area < 0.90                 -> "not circumscribed"
    "anechoic": 0.25,                # echo: inside / surrounding intensity < 0.25            -> "anechoic"
    "hypoechoic": 0.85,              #        ... < 0.85 -> "hypoechoic"; <= 1.15 -> "isoechoic"; else "hyperechoic"
    "hyperechoic": 1.15,
    "enhancement": 1.15,             # posterior: below / beside intensity > 1.15             -> "enhancement"
    "shadowing": 0.85,               #            ... < 0.85 -> "shadowing"; otherwise "none"
}
RING_WIDTH_FRAC = 0.25        # surrounding-tissue ring width, as a fraction of the lesion's equivalent diameter
POSTERIOR_DEPTH_FRAC = 0.5    # depth of the band below the lesion, as a fraction of the lesion's height
POSTERIOR_SIDE_FLOOR = 10     # minimum intensity for the "beside" reference (avoids dividing by black borders)
FEATURES_VERSION = "v1"       # bump when you change a rule, so cached features are recomputed

# ---- LLM (used from Section 5 on) -----------------------------------------------------------------------------
LLM_BACKEND = "ollama"     # "ollama" (local) | "gemini" (API): used for the worked example
OLLAMA_MODEL = "qwen2.5:7b"
GEMINI_MODEL = "gemini-3.8-flash"   # pinned version (2.5 models are closed to new API users)
LOCAL_MODELS = ["qwen2.5:7b"] if QUICK_RUN else ["qwen2.5:7b", "gemma3:4b"]  # compared in Section 6 (`ollama pull` first)
RUN_GEMINI = True          # compare Gemini too (skipped automatically when no API key is found)
N_REPORTS = 10 if QUICK_RUN else 100    # lesions per model for the report evaluation (None = all 540, ~2 h per model)
N_ABLATION = 6 if QUICK_RUN else 30     # lesions for the "bad prompt" experiment (6.3) and the patient version (9)
GEMINI_MIN_INTERVAL = 4.0  # seconds between Gemini calls (stays under free-tier rate limits)
LLM_TIMEOUT = 120         # seconds before a hung LLM request is abandoned (and retried)
LLM_TEMPERATURE = 0.0      # 0 = as deterministic as the model allows

# ---- Folders --------------------------------------------------------------------------------------------------
ROOT = Path.cwd()                      # Colab: /content ; laptop: the folder holding this notebook
DATA_DIR = ROOT / "data"               # downloaded dataset
CACHE_DIR = ROOT / ("cache_quick" if QUICK_RUN else "cache")      # masks, features, reports (makes re-runs fast)
FIG_DIR = ROOT / ("figures_quick" if QUICK_RUN else "figures")     # every figure is also saved here (slides reuse them)
for d in (DATA_DIR, CACHE_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("Mode:", f"QUICK RUN (60-lump sample, {N_REPORTS} reports per model) -> {CACHE_DIR.name}/, {FIG_DIR.name}/"
      if QUICK_RUN else f"FULL RUN (all lesions, {N_REPORTS} reports per model) -> {CACHE_DIR.name}/, {FIG_DIR.name}/")

# ---- Colours (colour-blind-safe, validated) -------------------------------------------------------------------
# One colour per *entity*, used consistently in every figure.
COLORS = {
    "gt": "#1baf7a",         # ground-truth outline (aqua)
    "sam": "#eb6834",        # SAM (orange)
    "medsam": "#2a78d6",     # MedSAM (blue)
    "benign": "#4a3aa7",     # benign class (violet)
    "malignant": "#e87ba4",  # malignant class (magenta)
    "normal": "#8a8984",     # normal class (neutral grey)
}

# %% [markdown]
# ### 0.3 Imports, device and reproducibility

# %%
import json
import random
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import transformers
import skimage
import imagehash
from PIL import Image
from skimage.measure import label as connected_components, find_contours
from huggingface_hub import hf_hub_download
from IPython.display import display

warnings.filterwarnings("ignore", category=UserWarning)
transformers.utils.logging.disable_progress_bar()   # hide "Loading weights" bars (cleaner PDF)
pd.set_option("display.precision", 3)

# Consistent, quiet figure style: thin lines, light grid, no top/right spines.
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
    "axes.edgecolor": "#8a8984", "axes.titleweight": "bold", "font.size": 10,
})


def pick_device() -> torch.device:
    """Return the fastest available device: NVIDIA GPU (cuda) > Apple GPU (mps) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed every random-number generator we use, so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_fig(fig, name: str) -> None:
    """Save a figure to figures/<name>.png (the slide deck is built from these files)."""
    fig.savefig(FIG_DIR / f"{name}.png")


DEVICE = pick_device()
set_seed(SEED)

# Print versions: the first thing to compare if your results differ from the slides.
print(f"Python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__}")
print(f"transformers {transformers.__version__}")
print(f"scikit-image {skimage.__version__}")
print(f"Device       {DEVICE}")

# %% [markdown]
# ---
# # 1. Data: loading, cleaning and quality checks
#
# > 🧠 **AI concept:** data quality comes first. Check the labels, the masks and the duplicates *before* any model
# > sees the data, or the evaluation numbers will be wrong without any error message.
# >
# > 🩺 **Words used here:** lesion, mask, benign / malignant, caliper marks (see the glossary above).
#
# Before any model sees an image, we need to know **what is in the dataset and what is wrong with it**. Medical
# datasets almost always have surprises: masks with stray pixels, images with more than one lesion, and, as we
# will discover, the *same scan saved twice under different labels*.
#
# ### 1.1 Download BUSI
# We download a public mirror of BUSI from the Hugging Face Hub (one 204 MB zip, no account needed). If the
# folder already exists the download is skipped.
#
# *Fallback:* if the mirror is ever unavailable, download "Breast Ultrasound Images Dataset" from Kaggle and unzip it
# so that `data/Dataset_BUSI_with_GT/{benign,malignant,normal}` exists.

# %%
BUSI_REPO = "gymprathap/Breast-Cancer-Ultrasound-Images-Dataset"
BUSI_ZIP = "Breast-Cancer-Ultrasound-Images-Dataset.zip"
BUSI_DIR = DATA_DIR / "Dataset_BUSI_with_GT"
CLASSES = ["benign", "malignant", "normal"]


def download_busi() -> Path:
    """Download and unzip BUSI once; return the dataset folder."""
    if not BUSI_DIR.exists():
        zip_path = hf_hub_download(BUSI_REPO, BUSI_ZIP, repo_type="dataset", local_dir=DATA_DIR)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)
    return BUSI_DIR


download_busi()
for c in CLASSES:
    n_files = len(list((BUSI_DIR / c).glob("*.png")))
    print(f"{c:10s} {n_files:4d} PNG files (images + masks)")

# %% [markdown]
# ### 1.2 How the files are organised
# Each class folder holds pairs of files that share a name:
#
# ```
# benign/benign (1).png          ← the ultrasound image (RGB, but really greyscale)
# benign/benign (1)_mask.png     ← its ground-truth mask (white = lesion)
# benign/benign (100)_mask_1.png ← a SECOND mask: this image contains a second lesion
# ```
#
# We turn the folder into two tables:
# * **`images`**: one row per image file.
# * **`lesions`**: one row per mask file. **The lesion is our unit of analysis**, because SAM and MedSAM segment
#   one object per box prompt.
#
# Two small cleaning rules, both found by inspecting the masks:
# 1. **Stray pixels.** 23 masks contain extra specks of 1-8 pixels next to the real lesion (annotation noise).
#    We keep only the largest connected region of each mask; otherwise the bounding box would stretch to the speck.
# 2. **Duplicate masks.** One extra mask lies entirely inside the main mask of the same image. We drop it.

# %%
def load_mask(path: Path) -> np.ndarray:
    """Read a mask PNG as a boolean array (True = lesion). Handles the 1-bit and RGBA files in BUSI."""
    return np.array(Image.open(path).convert("L")) > 127


def keep_largest_region(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep only the largest connected region of a mask. Returns (clean_mask, number_of_pixels_removed)."""
    regions = connected_components(mask)
    if regions.max() <= 1:
        return mask, 0
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0                                      # label 0 is background
    clean = regions == sizes.argmax()
    return clean, int(mask.sum() - clean.sum())


def mask_to_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tight bounding box of a mask as (x_min, y_min, x_max, y_max) in pixels: the format SAM expects."""
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def short_id(path: Path) -> str:
    """'benign (12).png' -> 'benign_012': file-system-friendly and sorts naturally."""
    cls, num = path.stem.split(" (")
    return f"{cls}_{int(num.split(')')[0]):03d}"


image_rows, lesion_rows, cleaning_log = [], [], []
GT_MASK_DIR = CACHE_DIR / "gt_masks"
GT_MASK_DIR.mkdir(exist_ok=True)

for cls in CLASSES:
    for img_path in sorted((BUSI_DIR / cls).glob("*.png")):
        if "_mask" in img_path.name:
            continue                                   # masks are handled together with their image below
        image_id = short_id(img_path)
        width, height = Image.open(img_path).size
        # The main mask first, then any extra masks (_mask_1, _mask_2, ...).
        mask_paths = sorted(img_path.parent.glob(f"{img_path.stem}_mask*.png"), key=lambda p: (len(p.name), p.name))
        image_rows.append(dict(image_id=image_id, label=cls, image_path=str(img_path.relative_to(ROOT)),
                               width=width, height=height, n_mask_files=len(mask_paths)))
        if cls == "normal":
            continue                                   # normal images have an empty mask: no lesion to segment

        kept_masks = []
        for k, mpath in enumerate(mask_paths):
            mask, n_removed = keep_largest_region(load_mask(mpath))
            if n_removed:
                cleaning_log.append(dict(file=mpath.name, action="removed stray pixels", pixels=n_removed))
            # Rule 2: drop an extra mask that lies (almost) entirely inside a mask we already kept.
            if any((mask & m).sum() / mask.sum() >= CONTAINED_FRAC for m in kept_masks):
                cleaning_log.append(dict(file=mpath.name, action="dropped: inside another mask", pixels=int(mask.sum())))
                continue
            kept_masks.append(mask)
            lesion_id = f"{image_id}_m{k}"
            Image.fromarray(mask.astype(np.uint8) * 255).save(GT_MASK_DIR / f"{lesion_id}.png")
            x0, y0, x1, y1 = mask_to_box(mask)
            lesion_rows.append(dict(
                lesion_id=lesion_id, image_id=image_id, label=cls,
                image_path=str(img_path.relative_to(ROOT)), mask_path=str((GT_MASK_DIR / f"{lesion_id}.png").relative_to(ROOT)),
                area_px=int(mask.sum()), area_frac=mask.sum() / (width * height),
                box_x0=x0, box_y0=y0, box_x1=x1, box_y1=y1,
            ))

images = pd.DataFrame(image_rows)
lesions = pd.DataFrame(lesion_rows)
print(f"{len(images)} images, {len(lesions)} lesions")
display(pd.DataFrame(cleaning_log).groupby("action").agg(files=("file", "count"), pixels=("pixels", "sum")))

# %% [markdown]
# ### 1.3 What does the data look like?
# Three things matter for the rest of the tutorial: how many lesions per class, how big they are, and how large the
# images are (SAM and MedSAM resize every image to 1024 × 1024 internally, so mixed sizes are fine).

# %%
summary = pd.DataFrame({
    "images": images.groupby("label").size(),
    "images with 2+ lesions": lesions.groupby("image_id").size().gt(1).groupby(images.set_index("image_id")["label"]).sum(),
    "lesions": lesions.groupby("label").size(),
    "median lesion size (% of image)": lesions.groupby("label")["area_frac"].median() * 100,
}).reindex(CLASSES).fillna(0).astype({"images with 2+ lesions": int, "lesions": int})
display(summary)
print(f"Image width  {images.width.min()}-{images.width.max()} px (median {images.width.median():.0f})")
print(f"Image height {images.height.min()}-{images.height.max()} px (median {images.height.median():.0f})")

# %% [markdown]
# **Lesion size by class.** Malignant lesions tend to be larger, and both classes span two orders of magnitude,
# from tiny lumps (< 0.5% of the image) to masses filling a third of it. Small lesions are where segmentation
# models usually struggle, so we will come back to this in Section 3.

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
bins = np.logspace(np.log10(0.05), np.log10(60), 30)
for cls in ["benign", "malignant"]:
    pct = lesions.loc[lesions.label == cls, "area_frac"] * 100
    ax.hist(pct, bins=bins, histtype="step", linewidth=2, color=COLORS[cls], label=f"{cls} (n={len(pct)})")
ax.set_xscale("log")
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1%", "0.3%", "1%", "3%", "10%", "30%"])
ax.set_xlabel("Lesion size (share of image area, log scale)")
ax.set_ylabel("Number of lesions")
ax.set_title("Lesion sizes span two orders of magnitude")
ax.legend(frameon=False)
save_fig(fig, "01_lesion_size_by_class")
plt.show()

# %% [markdown]
# **How to read an ultrasound image.** Two real lumps from the dataset, with the words from the glossary pointed
# out. The green line is the expert's outline (the **ground truth** mask). Left: a smooth, dark, egg-shaped lump with
# a *brighter* area behind it (sound crossed it easily, as through fluid). Right: a jagged lump with a dark
# *shadow* behind it (the sound was blocked). Keep these two pictures in mind: Section 4 turns each of these visual
# impressions into a number.

# %%
import matplotlib.patheffects as path_effects


def show_outline(ax, image: np.ndarray, masks: list[np.ndarray], colors: list[str], labels: list[str] | None = None):
    """Draw an image in greyscale and overlay each mask as a 2-px contour."""
    ax.imshow(image, cmap="gray")
    for i, (mask, color) in enumerate(zip(masks, colors)):
        for j, contour in enumerate(find_contours(mask.astype(float), 0.5)):
            ax.plot(contour[:, 1], contour[:, 0], color=color, linewidth=2,
                    label=labels[i] if (labels and j == 0) else None)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def load_image(path: str) -> np.ndarray:
    """Read an ultrasound image as an RGB uint8 array (H, W, 3)."""
    return np.array(Image.open(ROOT / path).convert("RGB"))


def label_point(ax, text: str, xy, xytext):
    """An arrow with white, outlined text: readable on any part of an ultrasound image."""
    ax.annotate(text, xy=xy, xytext=xytext, color="white", fontsize=9, fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="white", linewidth=1.5),
                path_effects=[path_effects.withStroke(linewidth=3, foreground="black")])


# Chosen by eye as textbook examples; the descriptors Section 4 measures on their expert outlines match every label.
PRIMER = {"benign_174_m0": ["dark inside\n(hypoechoic)", "smooth outline\n(circumscribed)", "brighter behind\n(posterior enhancement)"],
          "malignant_082_m0": ["dark inside\n(hypoechoic)", "jagged outline\n(not circumscribed)", "dark shadow behind\n(posterior shadowing)"]}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (lesion_id, (inside, outline, behind)) in zip(axes, PRIMER.items()):
    row = lesions.set_index("lesion_id").loc[lesion_id]
    image, mask = load_image(row.image_path), load_mask(ROOT / row.mask_path)
    show_outline(ax, image, [mask], [COLORS["gt"]])
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    right = xs[ys == int(cy)].max()                                      # outline point level with the centre
    label_point(ax, inside, (cx, cy), (cx, cy - 0.12 * H))
    label_point(ax, outline, (right, cy), (min(right + 0.17 * W, 0.86 * W), cy - 0.2 * H))
    label_point(ax, behind, (cx, min(ys.max() + 0.12 * H, 0.95 * H)), (cx + 0.28 * W, 0.9 * H))
    ax.text(0.02, 0.03, "skin side ↑   depth ↓", transform=ax.transAxes, color="white", fontsize=9, va="bottom",
            path_effects=[path_effects.withStroke(linewidth=3, foreground="black")])
    ax.set_title(f"{lesion_id} ({row.label})", fontsize=10, fontweight="normal")
fig.suptitle("Reading an ultrasound image: the words from the glossary on real lumps (green = expert outline)", y=1.0)
fig.tight_layout()
save_fig(fig, "00_ultrasound_primer")
plt.show()

# %% [markdown]
# **Example images with their ground-truth outline.** The outline is drawn as a contour (not a filled mask) so you
# can still see the tissue underneath. Notice the typical appearance: lumps are darker (*hypoechoic*) than the
# surrounding tissue; benign ones tend to be oval with smooth borders, malignant ones irregular with fuzzy borders.

# %%
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(3, 4, figsize=(11, 8))
for row, cls in enumerate(CLASSES):
    pool = images[images.label == cls]
    for col, (_, img_row) in enumerate(pool.sample(4, random_state=SEED + row).iterrows()):
        ax = axes[row, col]
        image = load_image(img_row.image_path)
        les = lesions[lesions.image_id == img_row.image_id]
        masks = [load_mask(ROOT / p) for p in les.mask_path]
        show_outline(ax, image, masks, [COLORS["gt"]] * len(masks))
        ax.set_title(img_row.image_id, fontsize=9, fontweight="normal")
    axes[row, 0].set_ylabel(cls, fontsize=12, fontweight="bold")
fig.suptitle("BUSI examples (green outline = expert ground truth; normal images have no lesion)", y=1.0)
fig.tight_layout()
save_fig(fig, "02_examples_by_class")
plt.show()

# %% [markdown]
# ### 1.4 Hidden duplicates: the same scan saved twice
# Public datasets are often assembled from exported screenshots, and the same scan can end up saved more than once,
# sometimes **cropped slightly differently** and sometimes **under a different label**. Pixel-by-pixel comparison
# misses these because the sizes differ by a few pixels.
#
# **Perceptual hashing** solves this: each image is shrunk to a tiny greyscale thumbnail and summarised by a
# 64-bit fingerprint (`pHash`). Visually identical images get almost identical fingerprints even after cropping,
# resizing or re-compression. The *Hamming distance* (number of differing bits) measures how different two images
# look: 0 = identical. In BUSI, two unrelated images have a median distance of **30**, and 99% of unrelated pairs
# are above **20**.
#
# We treat every pair with distance ≤ `DUP_HASH_MAX_DIST` (4) as the same scan. We chose this threshold by viewing
# pairs side by side: even the *least* similar pairs at distance 4 were the same scan, re-cropped by a few pixels.
# The wide gap between 4 and 20 means the result is not sensitive to the exact threshold.

# %%
# 1. A 64-bit fingerprint per image, stored as a row of 64 booleans.
hashes = np.array([
    imagehash.phash(Image.open(ROOT / p).convert("L")).hash.ravel()
    for p in images.image_path
])
# 2. Hamming distance between every pair of images (780 x 780), computed in one vectorised step.
hamming = (hashes[:, None, :] != hashes[None, :, :]).sum(axis=-1)

# 3. List the duplicate pairs (upper triangle only, so each pair appears once).
i_idx, j_idx = np.where(np.triu(hamming <= DUP_HASH_MAX_DIST, k=1))
dup_pairs = pd.DataFrame({
    "image_a": images.image_id.values[i_idx], "label_a": images.label.values[i_idx],
    "image_b": images.image_id.values[j_idx], "label_b": images.label.values[j_idx],
    "distance": hamming[i_idx, j_idx],
})
dup_pairs["conflicting_labels"] = dup_pairs.label_a != dup_pairs.label_b
print(f"{len(dup_pairs)} duplicate pairs; {dup_pairs.conflicting_labels.sum()} of them have DIFFERENT labels")
display(dup_pairs[dup_pairs.conflicting_labels].reset_index(drop=True))

# %% [markdown]
# Seeing is believing. Here are a same-label pair and two pairs where the **same scan carries two different labels**.

# %%
show_pairs = pd.concat([
    dup_pairs[~dup_pairs.conflicting_labels].head(1),
    dup_pairs[dup_pairs.conflicting_labels].sort_values("distance").head(2),
])
path_of = images.set_index("image_id")["image_path"]
fig, axes = plt.subplots(len(show_pairs), 2, figsize=(8, 3.3 * len(show_pairs)))
for r, (_, pair) in enumerate(show_pairs.iterrows()):
    for c, img_id in enumerate((pair.image_a, pair.image_b)):
        img = Image.open(ROOT / path_of[img_id])
        axes[r, c].imshow(img, cmap="gray")
        axes[r, c].set_title(f"{img_id}  ({img.size[0]}×{img.size[1]} px)", fontsize=9, fontweight="normal")
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
    axes[r, 0].set_ylabel(f"distance = {pair.distance}", fontsize=9)
fig.suptitle("Same scan, different files (top: same label; bottom two: conflicting labels)", y=1.0)
fig.tight_layout()
save_fig(fig, "03_duplicate_examples")
plt.show()

# %% [markdown]
# **What we do about it.** Duplicates chain together (A ≈ B and B ≈ C), so we first group them into *duplicate
# groups* (connected components of the "is a duplicate of" graph). Then:
#
# * **Same-label groups:** keep **one** image (the first by ID) so a scan is not counted twice in our averages.
# * **Conflicting-label groups:** we cannot know the true label, so we **exclude the whole group**.
#
# Because we do **no training** (SAM and MedSAM are used zero-shot), duplicates cannot leak between a training and a
# test set here. They would still inflate our averages and corrupt the benign-vs-malignant analysis in Section 7.

# %%
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as graph_components

# Each image is a node; each duplicate pair is an edge. Connected components = duplicate groups.
adjacency = csr_matrix((np.ones(len(i_idx)), (i_idx, j_idx)), shape=(len(images), len(images)))
_, group_of = graph_components(adjacency, directed=False)
images["dup_group"] = group_of
group_size = images.groupby("dup_group")["image_id"].transform("size")
group_n_labels = images.groupby("dup_group")["label"].transform("nunique")

images["is_duplicate"] = images.duplicated("dup_group", keep="first")   # not the first image of its group
images["label_conflict"] = group_n_labels > 1
images["keep"] = ~images.is_duplicate & ~images.label_conflict

print(f"Duplicate groups (size >= 2): {(images.groupby('dup_group').size() > 1).sum()}")
print(f"Images removed as repeats:     {images.is_duplicate.sum()}")
print(f"Images removed for conflicts:  {(images.label_conflict & ~images.is_duplicate).sum()}")
display(pd.DataFrame({"before": images.groupby("label").size(),
                      "after cleaning": images[images.keep].groupby("label").size()}).reindex(CLASSES))

# %% [markdown]
# ### 1.5 The analysis set
# Our working table is **one row per lesion, from kept images only**. We save it to `cache/lesions.csv` so later
# sections (and the Gradio app) can start from here. If you set `N_IMAGES`, a class-stratified random subset is drawn.
#
# Each row already contains the lesion's **tight bounding box** (`box_x0 … box_y1`), computed from the expert mask.
# In Section 2 this box becomes the prompt we give SAM and MedSAM, simulating a doctor dragging a box around
# the lesion.

# %%
analysis = lesions[lesions.image_id.isin(images.loc[images.keep, "image_id"])].reset_index(drop=True)

if N_IMAGES is not None:
    # Stratified subset: keep the benign/malignant ratio of the full set, and always keep the two primer lumps
    # (Section 4.4 explains them again on the MedSAM outline).
    frac = min(1.0, N_IMAGES / len(analysis))
    sample = analysis.groupby("label").sample(frac=frac, random_state=SEED)
    primer = analysis[analysis.lesion_id.isin(PRIMER) & ~analysis.lesion_id.isin(sample.lesion_id)]
    analysis = pd.concat([sample, primer]).sort_values("lesion_id").reset_index(drop=True)

analysis.to_csv(CACHE_DIR / "lesions.csv", index=False)
images.to_csv(CACHE_DIR / "images.csv", index=False)
print(f"Analysis set: {len(analysis)} lesions from {analysis.image_id.nunique()} images")
display(analysis.label.value_counts().rename("lesions").to_frame())
display(analysis.head(3))

# %% [markdown]
# ### ✅ Section 1 recap
# * BUSI has 780 images (437 benign, 210 malignant, 133 normal) and expert masks.
# * We cleaned **stray mask pixels** and **one duplicate mask**, and treat each mask as one lesion.
# * Perceptual hashing revealed **186 duplicate pairs** (about 1 in 5 images is a re-saved scan), 10 of them under
#   **conflicting labels**. After removing them, **540 lesions** remain. Always check!
# * Many images also carry **burned-in caliper marks** (`+` and dotted lines drawn by the person doing the scan). They are
#   part of the pixels, so the models will see them too. Keep this in mind when you look at segmentation errors.
# * The cleaned lesion table, with a bounding box per lesion, is saved in `cache/lesions.csv`.
#
# **Next (Section 2):** turn each bounding box into a prompt, and test what happens when the box is sloppy.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 1)
# **1. Where does "duplicate" end?** Count the pairs found with looser thresholds, then look at one of the new pairs:
# ```python
# for t in (4, 6, 8, 10):
#     print(f"distance ≤ {t:2d}: {int(np.triu(hamming <= t, k=1).sum())} pairs")
# i, j = np.argwhere(np.triu((hamming > 6) & (hamming <= 10), k=1))[0]
# fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
# for ax, k in zip(axes, (i, j)):
#     show_outline(ax, load_image(images.image_path.iloc[k]), [], [])
#     ax.set_title(f"{images.image_id.iloc[k]} (distance {hamming[i, j]})")
# ```
# *What you should see:* 186 → 226 pairs. Most new pairs are *different frames of the same examination* (very
# similar, not identical), a few are different scans. The threshold decides what counts as "the same patient": too
# strict and near-copies leak between a training and a test set; too loose and you throw away real data.
#
# **2. Images with more than one lump.** How many images contain 2+ lumps? Display one with all its outlines:
# ```python
# multi = lesions.groupby("image_id").size().loc[lambda n: n > 1]
# les = lesions[lesions.image_id == multi.index[0]]
# fig, ax = plt.subplots(figsize=(4, 3.5))
# show_outline(ax, load_image(les.image_path.iloc[0]), [load_mask(ROOT / p) for p in les.mask_path],
#              ["#1baf7a", "#eb6834", "#2a78d6"][:len(les)])
# ```
# *What you should see:* 16 images. One box prompt segments one object, which is why the lump (not the image) is our
# unit of analysis.

# %% [markdown]
# ---
# # 2. Box prompts
#
# > 🧠 **AI concept:** promptable models. Instead of training a model for one task, you *tell* a general model what
# > you want with a prompt (here, a box), and you test how robust it is to imperfect prompts.
# >
# > 🩺 **Words used here:** lesion, mask (see the glossary).
#
# SAM-style models are **promptable**: they do not decide on their own *what* to segment. You tell them with a
# prompt (a click, a few clicks, or a **bounding box**) and they return the outline of the object inside it.
#
# We use boxes because:
# * a box is what a clinician would naturally draw ("this lump here"), and
# * a box is the prompt **MedSAM was trained with**, so it is the fair setting for both models.
#
# **Where does the box come from?** In this section we take it from the expert mask (the tight box computed in 1.2).
# This is an *oracle* box: it tells the model exactly where the lesion is, so any remaining error is purely a
# *segmentation* error. (In Section A we will replace it with a box predicted by a vision-language model from a text
# prompt.)
#
# ### 2.1 Sloppy boxes: a robustness test
# Real people do not draw pixel-perfect boxes. To simulate this we **jitter** each box: every edge moves
# independently by a random amount of up to ± *j* × the box size (width for left/right edges, height for top/bottom
# edges). With *j* = 0.20 an edge can move by a fifth of the lesion size, which is a quick, careless drag.
#
# The jittered boxes are drawn **once** with a fixed seed and saved to `cache/prompts.csv`, so **both models receive
# exactly the same boxes**. That is what makes the comparison fair.

# %%
def jitter_box(box, j: float, rng: np.random.Generator, width: int, height: int):
    """Move each edge of `box` (x0, y0, x1, y1) by a random U(-j, +j) fraction of the box size, clipped to the image."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    dx0, dx1 = rng.uniform(-j, j, size=2) * bw
    dy0, dy1 = rng.uniform(-j, j, size=2) * bh
    nx0, nx1 = np.clip([x0 + dx0, x1 + dx1], 0, width - 1)
    ny0, ny1 = np.clip([y0 + dy0, y1 + dy1], 0, height - 1)
    # Guard against a degenerate box (edges crossing) on very small lesions.
    if nx1 - nx0 < 2 or ny1 - ny0 < 2:
        return box
    return int(round(nx0)), int(round(ny0)), int(round(nx1)), int(round(ny1))


size_of = images.set_index("image_id")[["width", "height"]]
rng = np.random.default_rng(SEED)
prompt_rows = []
for _, les in analysis.iterrows():
    w, h = size_of.loc[les.image_id]
    tight = (les.box_x0, les.box_y0, les.box_x1, les.box_y1)
    for j in BOX_JITTER:
        x0, y0, x1, y1 = tight if j == 0 else jitter_box(tight, j, rng, w, h)
        prompt_rows.append(dict(lesion_id=les.lesion_id, jitter=j, x0=x0, y0=y0, x1=x1, y1=y1))

prompts = pd.DataFrame(prompt_rows)
prompts.to_csv(CACHE_DIR / "prompts.csv", index=False)
print(f"{len(prompts)} box prompts = {len(analysis)} lesions x {len(BOX_JITTER)} jitter levels")
display(prompts.head(len(BOX_JITTER)))

# %% [markdown]
# Here is what the four jitter levels look like on one lesion. The tight box (*j* = 0) touches the green outline on
# all four sides; the sloppier boxes cut into the lesion or include extra tissue.

# %%
demo_id = analysis.loc[analysis.label == "malignant", "lesion_id"].iloc[0]
demo = analysis.set_index("lesion_id").loc[demo_id]
box_styles = {0.0: "-", 0.05: "--", 0.10: "-.", 0.20: ":"}   # line style + legend, so identity is not colour-only

fig, ax = plt.subplots(figsize=(5.5, 4.5))
show_outline(ax, load_image(demo.image_path), [load_mask(ROOT / demo.mask_path)], [COLORS["gt"]], ["ground truth"])
for _, p in prompts[prompts.lesion_id == demo_id].iterrows():
    ax.add_patch(plt.Rectangle((p.x0, p.y0), p.x1 - p.x0, p.y1 - p.y0, fill=False, edgecolor="white",
                               linewidth=1.6, linestyle=box_styles[p.jitter], label=f"box, j = {p.jitter:.2f}"))
ax.legend(loc="lower right", fontsize=8, facecolor="black", labelcolor="white", framealpha=0.6)
ax.set_title(f"Box prompts for {demo_id}")
save_fig(fig, "04_box_jitter")
plt.show()

# %% [markdown]
# ### 🏋️ Try it yourself (Section 2)
# **How sloppy is "sloppy"?** For one lump, draw 200 random boxes per jitter level and count how often the box cuts
# off part of the lump (a model cannot outline what is outside its box):
# ```python
# row = analysis.iloc[0]
# gt = load_mask(ROOT / row.mask_path)
# box = (row.box_x0, row.box_y0, row.box_x1, row.box_y1)
# rng_ex = np.random.default_rng(0)
# for j in (0.05, 0.10, 0.20, 0.30):
#     covered = []
#     for _ in range(200):
#         x0, y0, x1, y1 = jitter_box(box, j, rng_ex, gt.shape[1], gt.shape[0])
#         covered.append(gt[y0:y1 + 1, x0:x1 + 1].sum() / gt.sum())
#     print(f"jitter {j:.0%}: {np.mean(np.array(covered) < 0.99):.0%} of boxes cut off part of the lump")
# ```
# *What you should see:* already ~64% of boxes at 5% jitter clip the lump a little, and ~85% at 20–30%. Keep this in
# mind when you read the jitter results in Section 3: the models are also being tested on *incomplete* prompts.

# %% [markdown]
# ---
# # 3. Segmentation: SAM vs. MedSAM (zero-shot)
#
# > 🧠 **AI concept:** foundation models used **zero-shot** (no training on our data), **domain adaptation** (MedSAM
# > is SAM fine-tuned on medical images), and why matching the training **preprocessing** matters as much as the
# > weights. Plus how to score a segmentation (Dice, IoU, HD95) with confidence intervals.
# >
# > 🩺 **Words used here:** mask, ground truth (the expert's outline), caliper marks (see the glossary).
#
# ### 3.1 SAM in 60 seconds
# The **Segment Anything Model** (Kirillov et al., 2023) has three parts:
#
# ```
#  image (1024×1024) ──► IMAGE ENCODER (ViT-B, 86M params) ──► image embedding (256×64×64)  ┐   heavy: run ONCE per image
#                                                                                            ├─► MASK DECODER ──► mask
#  box (x0,y0,x1,y1) ──► PROMPT ENCODER (tiny) ─────────────► prompt embedding              ┘   light: run once per box
# ```
#
# The expensive image encoder runs **once per image**; the prompt encoder and mask decoder are tiny and run once per
# box in milliseconds. We exploit this: each image is encoded once, then all of its box prompts (4 jitter levels ×
# every lesion in the image) are decoded from the same embedding.
#
# **MedSAM** (Ma et al., *Nature Communications* 2024) is the *same architecture*, with the image encoder and mask
# decoder fine-tuned on ~1.1 million medical image-mask pairs (CT, MRI, ultrasound, endoscopy, …). Because the
# architecture is identical, the same `transformers.SamModel` class loads both; only the checkpoint differs.
#
# > 🔎 **Lesson learned: check what a checkpoint actually contains.** There are two MedSAM conversions on the
# > Hugging Face Hub. `wanglab/medsam-vit-base` (May 2023) turned out to have an image encoder **identical** to plain
# > SAM's: it holds only the fine-tuned *decoder* from the first MedSAM preprint. `flaviagiammarino/medsam-vit-base`
# > (July 2023) holds the full published model, with **all 177 image-encoder tensors** fine-tuned. We use the latter.
# > The next cell shows how to check this yourself in a few lines.

# %%
from transformers import SamModel


def load_sam(checkpoint: str) -> SamModel:
    """Load a SAM-architecture checkpoint in evaluation mode on DEVICE."""
    return SamModel.from_pretrained(checkpoint).to(DEVICE).eval()


sam_model = load_sam(SAM_CHECKPOINT)
medsam_model = load_sam(MEDSAM_CHECKPOINT)

# Provenance check: count how many weight tensors in each block differ between SAM and MedSAM.
# A properly fine-tuned MedSAM must differ in the image encoder ("vision_encoder") and the mask decoder.
sam_w, med_w = sam_model.state_dict(), medsam_model.state_dict()
provenance = pd.DataFrame([
    {"block": block,
     "tensors": len(keys := [k for k in sam_w if k.startswith(block)]),
     "changed by MedSAM fine-tuning": sum(not torch.equal(sam_w[k], med_w[k]) for k in keys)}
    for block in ["vision_encoder", "prompt_encoder", "mask_decoder"]
])
display(provenance)
n_params = sum(p.numel() for p in sam_model.parameters()) / 1e6
print(f"Parameters per model: {n_params:.0f}M   |   device: {DEVICE}")

# %% [markdown]
# As expected from the MedSAM paper, the image encoder and mask decoder changed while the prompt encoder stayed
# frozen. (Some decoder tensors are unchanged too: these are parameters such as the IoU-prediction head that MedSAM's
# single-mask training never updates.)
#
# ### 3.2 Preprocessing: the hidden difference
# A model only works well if its input looks like its **training** input. SAM and MedSAM were trained with
# *different* preprocessing, and getting this wrong fails silently: the model still returns a plausible-looking mask,
# just a worse one.
#
# | Step | SAM (original repo) | MedSAM (original repo) |
# |---|---|---|
# | Resize | longest side → 1024, keep aspect ratio, **pad** to 1024×1024 | **squash** to 1024×1024 (aspect ratio not kept) |
# | Intensity | ImageNet mean/std normalisation | **min-max** to [0, 1] |
# | Box | scaled with the same factor as the image | scaled to the 1024×1024 frame |
#
# We implement both as **two small settings dictionaries**, so the difference is visible in the code instead of being
# hidden inside a library's processor. The model sees `pixel_values` we build ourselves.

# %%
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SAM_PREP = dict(geometry="pad", resample=Image.BILINEAR, norm="imagenet")       # as in the SAM repo
MEDSAM_PREP = dict(geometry="square", resample=Image.BICUBIC, norm="minmax")     # as in the MedSAM repo
SIDE = 1024                                                                      # SAM's fixed input size


def preprocess(image: np.ndarray, prep: dict):
    """Turn an RGB uint8 image (H, W, 3) into a (1, 3, 1024, 1024) tensor following `prep`.

    Returns the tensor and (h2, w2): the size the image occupies inside the 1024 canvas (needed to map boxes and
    masks back and forth)."""
    H, W = image.shape[:2]
    if prep["geometry"] == "pad":
        scale = SIDE / max(H, W)
        h2, w2 = int(H * scale + 0.5), int(W * scale + 0.5)
    else:                                                           # "square"
        h2, w2 = SIDE, SIDE
    x = np.asarray(Image.fromarray(image).resize((w2, h2), prep["resample"]), dtype=np.float32)
    if prep["norm"] == "imagenet":
        x = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    else:                                                           # "minmax"
        x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
    canvas = np.zeros((SIDE, SIDE, 3), dtype=np.float32)            # zero padding bottom/right (no-op for "square")
    canvas[:h2, :w2] = x
    return torch.from_numpy(canvas).permute(2, 0, 1)[None], (h2, w2)


@torch.inference_mode()
def embed(model: SamModel, image: np.ndarray, prep: dict):
    """Run the heavy image encoder ONCE. Returns (embedding, info needed to decode boxes later)."""
    pixel_values, (h2, w2) = preprocess(image, prep)
    embedding = model.get_image_embeddings(pixel_values.to(DEVICE))
    return embedding, dict(H=image.shape[0], W=image.shape[1], h2=h2, w2=w2)


@torch.inference_mode()
def decode(model: SamModel, embedding, info: dict, boxes) -> np.ndarray:
    """Decode one or more boxes (N, 4) in ORIGINAL pixel coordinates into N boolean masks of shape (H, W)."""
    H, W, h2, w2 = info["H"], info["W"], info["h2"], info["w2"]
    # 1. Map boxes from original pixels into the 1024 canvas.
    b = np.asarray(boxes, dtype=np.float32) * np.array([w2 / W, h2 / H, w2 / W, h2 / H], dtype=np.float32)
    out = model(image_embeddings=embedding,
                input_boxes=torch.from_numpy(b)[None].to(DEVICE),    # shape (1 image, N boxes, 4)
                multimask_output=False)                              # a box is unambiguous: one mask per box
    # 2. Low-res logits (N, 1, 256, 256) -> 1024 canvas -> crop away padding -> original size.
    logits = out.pred_masks[0].float()
    logits = F.interpolate(logits, size=(SIDE, SIDE), mode="bilinear", align_corners=False)[..., :h2, :w2]
    logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    # 3. Logit > 0  <=>  probability > 0.5
    return (logits[:, 0] > 0).cpu().numpy()


# One entry point, reused later by the measurement step and the Gradio app.
MODELS = {
    "sam": (sam_model, SAM_PREP),
    "medsam": (medsam_model, MEDSAM_PREP),
    "medsam_wrong_prep": (medsam_model, SAM_PREP),     # ablation (3.8): right weights, wrong preprocessing
}


def segment(model_key: str, image: np.ndarray, boxes) -> np.ndarray:
    """Segment every box in `boxes` with the chosen model. Returns (N, H, W) boolean masks."""
    model, prep = MODELS[model_key]
    embedding, info = embed(model, image, prep)
    return decode(model, embedding, info, boxes)

# %% [markdown]
# ### 3.3 Sanity check on one lesion
# Before running 540 lesions, **look at one**. If the box or mask coordinates were flipped (x↔y) or the padding were
# cropped wrongly, the outlines below would be visibly shifted or stretched. A one-image check like this catches most
# pipeline bugs in seconds.

# %%
tight_boxes = prompts[prompts.jitter == 0].set_index("lesion_id")[["x0", "y0", "x1", "y1"]]
image = load_image(demo.image_path)
gt_mask = load_mask(ROOT / demo.mask_path)
box = tight_boxes.loc[demo_id].values
sam_mask = segment("sam", image, [box])[0]
medsam_mask = segment("medsam", image, [box])[0]

fig, ax = plt.subplots(figsize=(5.5, 4.5))
show_outline(ax, image, [gt_mask, sam_mask, medsam_mask], [COLORS["gt"], COLORS["sam"], COLORS["medsam"]],
             ["ground truth", "SAM", "MedSAM"])
ax.add_patch(plt.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, edgecolor="white",
                           linewidth=1.2, linestyle="--", label="box prompt"))
ax.legend(loc="lower right", fontsize=8, facecolor="black", labelcolor="white", framealpha=0.6)
ax.set_title(f"Sanity check: {demo_id}")
save_fig(fig, "05_sanity_check")
plt.show()
print("mask shape", sam_mask.shape, "== image shape", image.shape[:2])

# %% [markdown]
# ### 3.4 How do we score a mask?
# Three standard metrics, each comparing a predicted mask *P* with the ground truth *G*:
#
# | Metric | Formula | Reads as |
# |---|---|---|
# | **Dice** | 2·|P∩G| / (|P|+|G|) | overlap, 0 (none) to 1 (perfect); the most common segmentation score |
# | **IoU** (Jaccard) | |P∩G| / |P∪G| | stricter overlap; always ≤ Dice |
# | **HD95** | 95th percentile of boundary-to-boundary distances (pixels) | how far the outline strays; lower is better, robust to a few outlier pixels |
#
# Dice and IoU reward getting the *area* right; HD95 punishes *outline* errors (a thin leak far from the lesion barely
# changes Dice but explodes HD95). We report both kinds. Small `assert` tests check the functions on toy masks with
# known answers. Always test your metrics before trusting them.

# %%
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice overlap of two boolean masks: 2|A∩B| / (|A|+|B|); 1 = identical, 0 = no overlap."""
    denom = pred.sum() + gt.sum()
    return 2.0 * (pred & gt).sum() / denom if denom else 1.0


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union of two boolean masks: |A∩B| / |A∪B|."""
    union = (pred | gt).sum()
    return (pred & gt).sum() / union if union else 1.0


def boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels on the edge of a mask: the mask minus its one-pixel erosion."""
    return mask & ~binary_erosion(mask)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile Hausdorff distance in pixels (NaN if either mask is empty)."""
    if not pred.any() or not gt.any():
        return np.nan
    bp, bg = boundary(pred), boundary(gt)
    # distance_transform_edt(~edge) = distance from every pixel to the nearest edge pixel.
    d_pred_to_gt = distance_transform_edt(~bg)[bp]
    d_gt_to_pred = distance_transform_edt(~bp)[bg]
    return float(max(np.percentile(d_pred_to_gt, 95), np.percentile(d_gt_to_pred, 95)))


# --- Unit tests on toy masks with known answers ---
square = np.zeros((50, 50), bool); square[10:30, 10:30] = True              # 20x20 square
shifted = np.zeros((50, 50), bool); shifted[10:30, 15:35] = True            # same square, 5 px to the right
far = np.zeros((50, 50), bool); far[40:45, 40:45] = True
assert dice(square, square) == 1 and iou(square, square) == 1 and hd95(square, square) == 0
assert dice(square, far) == 0
assert abs(dice(square, shifted) - 0.75) < 1e-9          # overlap 300 px: 2*300 / (400+400)
assert abs(iou(square, shifted) - 0.6) < 1e-9            # 300 / 500
assert hd95(square, shifted) == 5.0                      # outline moved by exactly 5 px
assert np.isnan(hd95(np.zeros_like(square), square))
print("All metric tests passed ✔")

# %% [markdown]
# ### 3.5 Run both models on every lesion of the analysis set
# For each image: encode it once per model, decode all its box prompts (every lesion × every jitter level), and score
# every mask. The ablation model (`medsam_wrong_prep`) only runs on the tight box. "Every lesion" means the analysis
# set from §1.5: all 540 lesions, or the 62-lesion sample when `QUICK_RUN = True` (the line below prints which).
#
# Results are cached in `seg_results.csv` and the masks in `seg/<model>/`, inside `cache/` (or `cache_quick/` in a
# quick run). Re-running the notebook loads them instantly; set `FORCE_RECOMPUTE = True` (or delete the file) after
# changing a checkpoint or a setting.
# *Expected time: ~15-20 min for all 540 lesions on a laptop GPU (≈0.7 s per image per model), ~2 min in a quick run.*

# %%
import time
from tqdm.auto import tqdm

SEG_DIR = CACHE_DIR / "seg"
RESULTS_CSV = CACHE_DIR / "seg_results.csv"

# Size tertiles (small / medium / large lesions) over the analysis set: used to break results down by lesion size.
analysis["size_group"] = pd.qcut(analysis.area_frac, 3, labels=["small", "medium", "large"])


def run_segmentation(todo: pd.DataFrame) -> pd.DataFrame:
    """Segment and score every lesion in `todo` with every model; returns one row per (lesion, model, jitter)."""
    rows, timings = [], {k: [] for k in MODELS}
    for key in MODELS:
        (SEG_DIR / key).mkdir(parents=True, exist_ok=True)
    for image_id, group in tqdm(todo.groupby("image_id"), desc="images"):
        image = load_image(group.image_path.iloc[0])
        gts = {r.lesion_id: load_mask(ROOT / r.mask_path) for r in group.itertuples()}
        for key, (model, prep) in MODELS.items():
            jitters = [0.0] if key == "medsam_wrong_prep" else BOX_JITTER
            p = prompts[prompts.lesion_id.isin(group.lesion_id) & prompts.jitter.isin(jitters)]
            t0 = time.perf_counter()
            embedding, info = embed(model, image, prep)
            masks = decode(model, embedding, info, p[["x0", "y0", "x1", "y1"]].values)
            timings[key].append(time.perf_counter() - t0)
            for (_, pr), mask in zip(p.iterrows(), masks):
                gt = gts[pr.lesion_id]
                Image.fromarray(mask.astype(np.uint8) * 255).save(SEG_DIR / key / f"{pr.lesion_id}_j{int(pr.jitter * 100):02d}.png")
                rows.append(dict(lesion_id=pr.lesion_id, model=key, jitter=pr.jitter,
                                 dice=dice(mask, gt), iou=iou(mask, gt), hd95=hd95(mask, gt), is_empty=not mask.any()))
    timing = pd.DataFrame({k: [np.median(v)] for k, v in timings.items()}, index=["median s / image"])
    timing.to_csv(CACHE_DIR / "seg_timing.csv")
    return pd.DataFrame(rows)


# Reuse cached results; only lesions not yet in the cache are segmented (so a quick run can later be extended).
cached = pd.read_csv(RESULTS_CSV) if (RESULTS_CSV.exists() and not FORCE_RECOMPUTE) else pd.DataFrame(columns=["lesion_id"])
todo = analysis[~analysis.lesion_id.isin(cached.lesion_id)]
print(f"Cached: {analysis.lesion_id.isin(cached.lesion_id).sum()} lesions   |   to segment now: {len(todo)}")
if len(todo):
    cached = pd.concat([cached, run_segmentation(todo)], ignore_index=True)
    cached.to_csv(RESULTS_CSV, index=False)
seg = cached[cached.lesion_id.isin(analysis.lesion_id)].copy()

seg = seg.merge(analysis[["lesion_id", "label", "size_group", "area_frac"]], on="lesion_id")
display(pd.read_csv(CACHE_DIR / "seg_timing.csv", index_col=0).round(2).assign(device=str(DEVICE)))
print(f"{len(seg)} scored masks; empty predictions: {int(seg.is_empty.sum())}")

# %% [markdown]
# ### 3.6 Results: who segments better?
# We compare the models on the **tight box** (*j* = 0) first. For every number we give a **95% bootstrap confidence
# interval** (resample the lesions 2,000 times and recompute the mean), so you can see how certain each estimate is.
# Because both models segment the *same* lesions, we compare them with a **paired** test (Wilcoxon signed-rank), which
# asks: *on the same lesion, is MedSAM's Dice consistently higher than SAM's?*

# %%
from scipy.stats import wilcoxon


def boot_ci(values, n: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def fmt_ci(values) -> str:
    """Format a column as 'mean [95% CI]' with a bootstrap confidence interval (e.g. '0.931 [0.928–0.934]')."""
    lo, hi = boot_ci(values)
    return f"{np.nanmean(values):.3f} [{lo:.3f}–{hi:.3f}]"


MODEL_NAMES = {"sam": "SAM", "medsam": "MedSAM", "medsam_wrong_prep": "MedSAM + SAM preprocessing"}
tight = seg[seg.jitter == 0]
summary = pd.DataFrame([{
    "model": MODEL_NAMES[m],
    "mean Dice [95% CI]": fmt_ci(g.dice),
    "median Dice": g.dice.median(),
    "mean IoU [95% CI]": fmt_ci(g.iou),
    "median HD95 (px)": g.hd95.median(),
    "lesions with Dice < 0.7": f"{(g.dice < 0.7).mean():.0%}",
} for m, g in tight.groupby("model") if m in ("sam", "medsam")]).set_index("model")
display(summary)

# Paired comparison, overall and per class.
paired = tight.pivot_table(index=["lesion_id", "label"], columns="model", values="dice").reset_index()
paired["diff"] = paired.medsam - paired.sam
tests = []
for name, g in [("all", paired), *paired.groupby("label")]:
    tests.append(dict(group=name, lesions=len(g), **{"mean ΔDice (MedSAM − SAM)": g["diff"].mean(),
                 "MedSAM better on": f"{(g['diff'] > 0).mean():.0%}", "Wilcoxon p": wilcoxon(g.medsam, g.sam).pvalue}))
display(pd.DataFrame(tests).set_index("group").style.format({"mean ΔDice (MedSAM − SAM)": "{:+.3f}", "Wilcoxon p": "{:.1e}"}))

# %% [markdown]
# **Reading the tables.**
# * **MedSAM is clearly better**: mean Dice **0.931 vs. 0.826**, and it wins on **94% of lesions**, equally for benign
#   and malignant ones (Wilcoxon p < 10⁻³⁰ in every group).
# * The gap is even larger on the outline metric: median HD95 **9 px vs. 25 px**. MedSAM's outlines stay close to
#   the expert's; SAM's sometimes wander far away.
# * The narrow MedSAM confidence interval (±0.003) shows it is not just better on average but **consistent**:
#   *no* lesion scored below 0.7, versus 11% of lesions for SAM.
#
# **Distribution per lesion.** Means hide the shape of the data. Each dot below is one lesion; the box shows the
# median and the middle 50%. What matters clinically is often the *tail*: how many lesions get a clearly bad mask.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
rng_plot = np.random.default_rng(SEED)
positions = {("benign", "sam"): 0.8, ("benign", "medsam"): 1.2, ("malignant", "sam"): 1.8, ("malignant", "medsam"): 2.2}
for (cls, m), x in positions.items():
    vals = tight[(tight.label == cls) & (tight.model == m)].dice.values
    ax.boxplot(vals, positions=[x], widths=0.3, showfliers=False, medianprops=dict(color="black", linewidth=1.5),
               boxprops=dict(color=COLORS[m], linewidth=1.5), whiskerprops=dict(color=COLORS[m]), capprops=dict(color=COLORS[m]))
    ax.scatter(x + rng_plot.uniform(-0.1, 0.1, len(vals)), vals, s=8, alpha=0.35, color=COLORS[m], linewidths=0,
               label=MODEL_NAMES[m] if cls == "benign" else None)
ax.set_xticks([1, 2], [f"benign (n={paired.label.eq('benign').sum()})", f"malignant (n={paired.label.eq('malignant').sum()})"])
ax.set_ylabel("Dice (tight box)")
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="lower left", markerscale=2)
ax.set_title("Dice per lesion: MedSAM vs. SAM")
save_fig(fig, "06_dice_distribution")
plt.show()

# %% [markdown]
# **Robustness to sloppy boxes.** How fast does each model degrade as the box gets worse?

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for m in ["sam", "medsam"]:
    g = seg[seg.model == m].groupby("jitter").dice
    means = g.mean()
    cis = np.array([boot_ci(v) for _, v in g])
    ax.fill_between(means.index, cis[:, 0], cis[:, 1], color=COLORS[m], alpha=0.15, linewidth=0)
    ax.plot(means.index, means.values, marker="o", markersize=6, linewidth=2, color=COLORS[m])
    ax.annotate(MODEL_NAMES[m], (means.index[-1], means.values[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color="black", fontsize=10)
ax.set_xticks(BOX_JITTER, [f"{j:.0%}" for j in BOX_JITTER])
ax.set_xlabel("Box jitter (max edge shift, % of lesion size)")
ax.set_ylabel("Mean Dice (95% CI band)")
ax.set_xlim(-0.01, max(BOX_JITTER) + 0.045)
ax.set_title("Sloppier boxes hurt both models")
save_fig(fig, "07_dice_vs_jitter")
plt.show()

# %% [markdown]
# Both models lose accuracy as the box gets sloppier, and MedSAM actually loses *more* in absolute terms
# (−0.105 Dice at 20% jitter vs. −0.065 for SAM): a tight box matters for MedSAM. But it stays ahead at every level:
# **MedSAM with a careless box (0.826) is as good as SAM with a perfect box (0.826).** In practice: draw the box
# reasonably carefully, and prefer MedSAM.
#
# **Does lesion size matter?** In Section 1 we saw lesion sizes span two orders of magnitude. Here the lesions are
# split into equal thirds by size.

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
groups = ["small", "medium", "large"]
for offset, m in [(-0.08, "sam"), (0.08, "medsam")]:
    for i, sg in enumerate(groups):
        vals = tight[(tight.model == m) & (tight.size_group == sg)].dice
        lo, hi = boot_ci(vals)
        ax.errorbar(i + offset, vals.mean(), yerr=[[vals.mean() - lo], [hi - vals.mean()]], fmt="o", markersize=8,
                    color=COLORS[m], capsize=3, linewidth=2, label=MODEL_NAMES[m] if i == 0 else None)
size_ranges = analysis.groupby("size_group", observed=True).area_frac.agg(["min", "max"]) * 100
ax.set_xticks(range(3), [f"{g}\n({size_ranges.loc[g, 'min']:.1f}–{size_ranges.loc[g, 'max']:.0f}% of image)" for g in groups])
ax.set_ylabel("Mean Dice (tight box, 95% CI)")
ax.legend(frameon=False)
ax.set_title("Dice by lesion size")
save_fig(fig, "08_dice_by_size")
plt.show()

# %% [markdown]
# MedSAM is equally good on small, medium and large lesions (0.93 in every third). SAM is weakest on the medium
# third, though its wide confidence intervals mean the size pattern for SAM is uncertain. Lesion size is **not** what
# separates the two models; the next section shows what is.
#
# ### 3.7 Look at the failures
# Numbers tell us *how often* a model fails; pictures tell us *why*. Below are three lesions where MedSAM beat SAM
# by the widest margin, three where SAM beat MedSAM, and the three lesions that were hardest for MedSAM (the model
# whose masks we use from now on). Each panel is zoomed onto the box.

# %%
def crop_to_box(arr: np.ndarray, box, margin: float = 0.35):
    """Crop an image or mask around a box, with a margin (fraction of the box size) on every side."""
    x0, y0, x1, y1 = box
    mx, my = int((x1 - x0) * margin) + 10, int((y1 - y0) * margin) + 10
    return arr[max(0, y0 - my): y1 + my, max(0, x0 - mx): x1 + mx]


def load_pred(model_key: str, lesion_id: str, jitter: float = 0.0) -> np.ndarray:
    """Read a cached predicted mask for one lesion, model and box jitter from cache/seg/."""
    return load_mask(SEG_DIR / model_key / f"{lesion_id}_j{int(jitter * 100):02d}.png")


gallery = {
    "MedSAM ≫ SAM": paired.nlargest(3, "diff"),
    "SAM > MedSAM": paired.nsmallest(3, "diff"),
    "hardest for MedSAM": paired.nsmallest(3, "medsam"),
}
lesion_info = analysis.set_index("lesion_id")
fig, axes = plt.subplots(3, 3, figsize=(11, 10.5))
for r, (title, rows) in enumerate(gallery.items()):
    for c, (_, row) in enumerate(rows.iterrows()):
        info_row = lesion_info.loc[row.lesion_id]
        box = tuple(tight_boxes.loc[row.lesion_id])
        crop = lambda a: crop_to_box(a, box)
        show_outline(axes[r, c], crop(load_image(info_row.image_path)),
                     [crop(load_mask(ROOT / info_row.mask_path)), crop(load_pred("sam", row.lesion_id)), crop(load_pred("medsam", row.lesion_id))],
                     [COLORS["gt"], COLORS["sam"], COLORS["medsam"]], ["ground truth", "SAM", "MedSAM"])
        axes[r, c].set_title(f"{row.lesion_id}\nSAM {row.sam:.2f} · MedSAM {row.medsam:.2f}", fontsize=9, fontweight="normal")
    axes[r, 0].set_ylabel(title, fontsize=11, fontweight="bold")
axes[0, 0].legend(loc="lower left", fontsize=7, facecolor="black", labelcolor="white", framealpha=0.6)
fig.suptitle("Best and worst cases (Dice in each title; green = expert, orange = SAM, blue = MedSAM)", y=1.0)
fig.tight_layout()
save_fig(fig, "09_overlay_gallery")
plt.show()

# %% [markdown]
# **What goes wrong?**
#
# | Failure | Seen in | What happens |
# |---|---|---|
# | **Caliper marks** | SAM (7 of its 12 worst lesions) | The `+` cross-hairs (caliper marks) the person scanning left behind and dotted measurement lines are the sharpest edges in the box, so SAM outlines *them* instead of the lesion (top row, right). This is the Section 1 data-quality issue coming back to bite. |
# | **Fragmentation** | SAM | SAM latches onto bright speckle or streaks *inside* the lesion and returns scattered islands instead of one mass (top row, middle). |
# | **Over-smoothing** | MedSAM | On lumps with a bumpy (*lobulated*) or blurry outline, MedSAM draws one compact, smooth blob and cuts off the expert's extra lobes (bottom row). These are also cases where all three outlines disagree: the boundary is genuinely ambiguous. |
# | **Small boundary shifts** | Both | When SAM "wins" (middle row) the margin is small (≈ 0.05 Dice): both outlines are good and differ by a few pixels on a fuzzy border. |
#
# MedSAM's fine-tuning taught it what a *lesion* looks like in medical images: dark, compact, and not a measurement
# overlay. SAM only knows "objects with strong edges".
#
# ⚠️ **Why over-smoothing matters for us:** in Section 4 we measure margin irregularity from the mask. A mask that
# smooths away spiky edges will make a lesion look *more* regular than it is. We will check exactly this by comparing
# features measured on MedSAM masks with features measured on expert masks.

# %% [markdown]
# ### 3.8 Ablation: right weights, wrong preprocessing
# What if we load the correct MedSAM weights but feed them SAM-style input (keep aspect ratio + pad, ImageNet
# normalisation)? This is an easy mistake to make, since many tutorials use one `SamProcessor` for both models.

# %%
abl = tight[tight.model.isin(["sam", "medsam_wrong_prep", "medsam"])]
order = ["sam", "medsam_wrong_prep", "medsam"]
# A dot plot (not bars): the axis does not start at zero, and bars would visually exaggerate the gaps.
fig, ax = plt.subplots(figsize=(7, 2.6))
for i, m in enumerate(order):
    vals = abl[abl.model == m].dice
    lo, hi = boot_ci(vals)
    color = COLORS["sam"] if m == "sam" else COLORS["medsam"]
    ax.errorbar(vals.mean(), i, xerr=[[vals.mean() - lo], [hi - vals.mean()]], fmt="o", markersize=9, capsize=4,
                linewidth=2, color=color, markerfacecolor="white" if m == "medsam_wrong_prep" else color)
    ax.text(hi + 0.006, i, f"{vals.mean():.3f}", va="center", fontsize=10)
ax.set_yticks(range(3), [MODEL_NAMES[m] for m in order])
ax.set_ylim(-0.6, 2.6)
ax.set_xlim(0.80, 0.96)
ax.set_xlabel("Mean Dice, tight box (95% CI)")
ax.set_title("Same MedSAM weights, different preprocessing")
ax.grid(axis="y", visible=False)
save_fig(fig, "10_preprocessing_ablation")
plt.show()
p_abl = wilcoxon(paired.medsam, tight[tight.model == "medsam_wrong_prep"].set_index("lesion_id").dice.loc[paired.lesion_id].values).pvalue
print(f"MedSAM correct vs. wrong preprocessing: Wilcoxon p = {p_abl:.1e}")

# %% [markdown]
# Feeding MedSAM the wrong preprocessing throws away **more than half of its advantage over SAM** (0.931 → 0.870),
# and nothing crashes or warns: the masks just get quietly worse. **Always replicate the preprocessing a model was
# trained with**, and check it against the original repository rather than trusting a default processor.

# %% [markdown]
# ### ✅ Section 3 recap
# * **MedSAM beats SAM** on breast ultrasound: mean Dice **0.931 vs. 0.826**, better on 94% of lesions, outlines ~3×
#   closer to the expert's (HD95 9 vs. 25 px), and no lesion below 0.7 Dice.
# * SAM's worst failures come from **burned-in caliper marks** and **fragmentation** on speckle; MedSAM's from
#   **over-smoothing** irregular margins.
# * A **tight box** matters, but MedSAM with a sloppy box still matches SAM with a perfect one.
# * Two engineering lessons: **verify what a checkpoint contains** (one public "MedSAM" is mostly plain SAM), and
#   **replicate the training preprocessing** (getting it wrong silently costs 0.06 Dice).
# * From here on we use the **MedSAM masks from the tight box** (`cache/seg/medsam/*_j00.png`).
#
# **Next (Section 4):** turn each MedSAM mask into numbers (size, shape, orientation, margin, brightness) with plain
# Python, *no AI*, so that every number the LLM later writes about can be traced back to a formula.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 3)
# **1. One lump is not evidence.** Segment 5 lumps with a sloppy (30%) box, with both models and with MedSAM fed the
# wrong preprocessing:
# ```python
# rng_ex = np.random.default_rng(0)
# for lid in analysis.lesion_id.iloc[:5]:
#     row = lesion_info.loc[lid]
#     image, gt = load_image(row.image_path), load_mask(ROOT / row.mask_path)
#     box = jitter_box((row.box_x0, row.box_y0, row.box_x1, row.box_y1), 0.30, rng_ex, image.shape[1], image.shape[0])
#     print(lid, {m: round(dice(segment(m, image, [box])[0], gt), 3) for m in ["sam", "medsam", "medsam_wrong_prep"]})
# ```
# *What you should see:* on these 5 lumps SAM actually wins most of the time, the opposite of the averages in 3.6!
# Individual examples vary a lot; that is why we evaluate on all 540 lumps and report confidence intervals. Change
# the `iloc[:5]` slice and the seed to see how much the "winner" depends on which examples you pick.
#
# **2. Play with the models interactively.** Open the app in Section 10 (it starts at the end of *Run all*), pick
# a lump, draw your own box, and move the jitter slider. Try a box that includes a caliper mark: which model is
# fooled?

# %% [markdown]
# ---
# # 4. Measurement: from mask to traceable numbers
#
# > 🧠 **AI concept:** feature engineering with deterministic, unit-tested code, and **error propagation**: a small
# > segmentation error can flip a downstream decision, so we measure the effect on the features we actually use.
# >
# > 🩺 **Words used here:** the five BI-RADS properties (shape, orientation, margin, echo pattern, posterior
# > features) and Cohen's κ. All in the glossary, and 4.4 shows a picture for each.
#
# ### 4.1 Why measure with code, not with the LLM?
# An LLM is good at *writing* but unreliable at *measuring*: ask it how "irregular" a lesion is and it will produce a
# fluent answer with no way to check it. So the division of labour in this pipeline is strict:
#
# | Step | Who does it | Can we verify it? |
# |---|---|---|
# | Find the lesion outline | MedSAM | Yes: Dice vs. expert masks (Section 3) |
# | Turn the outline into numbers | **plain Python (this section)** | Yes: every number has a formula and a unit test |
# | Turn the numbers into sentences | LLM (Section 5) | Yes: every number in the text must match the JSON (Section 6) |
#
# ### 4.2 What we measure, and how numbers become words
# Radiologists describe breast lumps with the **BI-RADS ultrasound lexicon** (ACR, 5th edition): five properties,
# each with a few allowed words (see the glossary at the top). We compute an image-based **proxy** for each one: a
# number with a formula, plus a threshold that turns the number into the word. The vertical image axis is *depth*
# (the skin is at the top), and sizes are in **pixels** because BUSI does not record the physical pixel size.
#
# | Property (plain question) | What we compute | Formula | Rule (`THRESHOLDS`) |
# |---|---|---|---|
# | Size (how big?) | area, equivalent diameter, long & short axis | pixel count; √(4·area/π); best-fit ellipse | reported only |
# | **Shape** (egg, circle or no simple shape?) | ellipse-fit IoU, axis ratio | overlap of the mask with its best-fit ellipse; short/long axis | IoU < 0.85 → *irregular*; else ratio ≥ 0.80 → *round*, otherwise *oval* |
# | **Orientation** (wider than tall?) | depth-to-width ratio | vertical extent / horizontal extent | > 1 → *not parallel* ("taller than wide"); else *parallel* |
# | **Margin** (smooth outline or jagged?) | solidity (convexity also reported) | area / area of the convex hull (dents lower it) | < 0.90 → *not circumscribed*; else *circumscribed* |
# | **Echo pattern** (darker or brighter than its surroundings?) | echo ratio, heterogeneity | mean brightness inside / in a ring of surrounding tissue; std inside / ring mean | < 0.25 *anechoic* (black); < 0.85 *hypoechoic* (darker); ≤ 1.15 *isoechoic* (same); else *hyperechoic* (brighter) |
# | **Posterior features** (brighter or darker behind it?) | posterior ratio | mean brightness in a band below the lump / in bands beside it at the same depth | > 1.15 *enhancement* (brighter); < 0.85 *shadowing* (darker); else *none* |
#
# **How the thresholds were chosen.** Orientation uses the lexicon's own definition (taller than wide). The others
# are round-number heuristics fixed **before** looking at any benign/malignant label; we only checked that no
# category is empty or swallows everything. They are proxies, not validated BI-RADS assessments, which is exactly
# why the report in Section 5 will be descriptive only.

# %% [markdown]
# ### 4.3 The measurement functions
# Each lexicon category gets one small function. The region helpers (`fitted_ellipse`, `surrounding_ring`,
# `posterior_bands`) are separate so the figure in 4.5 can draw *exactly* the regions the numbers come from.

# %%
from scipy.ndimage import distance_transform_edt
from skimage.measure import regionprops
from skimage.draw import ellipse as draw_ellipse, polygon as draw_polygon


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB uint8 -> float greyscale (BUSI images are greyscale stored as RGB)."""
    return image.astype(np.float32).mean(axis=2) if image.ndim == 3 else image.astype(np.float32)


def fitted_ellipse(mask: np.ndarray, props) -> np.ndarray:
    """The best-fit ellipse (same second moments as the mask), drawn as a boolean mask."""
    out = np.zeros_like(mask)
    rr, cc = draw_ellipse(props.centroid[0], props.centroid[1], props.axis_major_length / 2,
                          max(props.axis_minor_length / 2, 1), shape=mask.shape, rotation=props.orientation)
    out[rr, cc] = True
    return out


def surrounding_ring(mask: np.ndarray, width: int) -> np.ndarray:
    """Pixels outside the lesion but within `width` pixels of it (the 'surrounding tissue')."""
    return (distance_transform_edt(~mask) <= width) & ~mask


def posterior_bands(mask: np.ndarray):
    """Row/column slices of the band directly below the lesion and the two bands beside it at the same depth."""
    ys, xs = np.where(mask)
    y0, x0, x1 = ys.max() + 1, xs.min(), xs.max() + 1
    depth = max(5, int(round(POSTERIOR_DEPTH_FRAC * (ys.max() - ys.min() + 1))))
    half_w = max(3, (x1 - x0) // 2)
    rows = slice(y0, min(mask.shape[0], y0 + depth))
    return rows, slice(x0, x1), [slice(max(0, x0 - half_w), x0), slice(x1, min(mask.shape[1], x1 + half_w))]


FEATURE_KEYS = ["area_px", "equivalent_diameter_px", "long_axis_px", "short_axis_px", "ellipse_fit_iou", "axis_ratio",
                "depth_to_width", "solidity", "convexity", "echo_ratio", "heterogeneity", "posterior_ratio"]
MIN_AREA_PX = 20      # below this a "mask" is a few stray pixels: too small to describe a shape


def measure_lesion(image: np.ndarray, mask: np.ndarray) -> dict:
    """All continuous features for one lesion. `image` is RGB or greyscale, `mask` boolean. Sizes in pixels.
    A failed segmentation (empty or tiny mask) returns NaN for every feature instead of crashing."""
    mask, _ = keep_largest_region(mask)            # SAM masks can be fragmented: measure the main region only
    if mask.sum() < MIN_AREA_PX:
        return {k: float("nan") for k in FEATURE_KEYS}
    gray = to_gray(image)
    p = regionprops(mask.astype(np.uint8))[0]
    ys, xs = np.where(mask)
    depth, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1

    # Size
    f = dict(area_px=int(p.area), equivalent_diameter_px=p.equivalent_diameter_area,
             long_axis_px=p.axis_major_length, short_axis_px=p.axis_minor_length)
    # Shape: how ellipse-like, and how elongated
    ellipse = fitted_ellipse(mask, p)
    f["ellipse_fit_iou"] = (ellipse & mask).sum() / (ellipse | mask).sum()
    f["axis_ratio"] = p.axis_minor_length / p.axis_major_length
    # Orientation: taller than wide?
    f["depth_to_width"] = depth / width
    # Margin: dents and spikes make the lesion less "solid" than its convex hull
    f["solidity"] = p.solidity
    f["convexity"] = regionprops(p.image_convex.astype(np.uint8))[0].perimeter / p.perimeter
    # Echo pattern: brightness inside vs. a ring of surrounding tissue
    ring = surrounding_ring(mask, max(2, int(round(RING_WIDTH_FRAC * p.equivalent_diameter_area))))
    ring_mean = max(gray[ring].mean(), 1.0)
    f["echo_ratio"] = gray[mask].mean() / ring_mean
    f["heterogeneity"] = gray[mask].std() / ring_mean
    # Posterior features: is the tissue below the lesion brighter (enhancement) or darker (shadowing)?
    rows, below_cols, side_cols = posterior_bands(mask)
    below = gray[rows, below_cols]
    beside = np.concatenate([gray[rows, c].ravel() for c in side_cols])
    f["posterior_ratio"] = (below.mean() / max(beside.mean(), POSTERIOR_SIDE_FLOOR)
                            if below.size >= 50 and beside.size >= 50 else np.nan)   # too close to the image edge
    return {k: float(v) for k, v in f.items()}


DESCRIPTORS = ["shape", "orientation", "margin", "echo_pattern", "posterior_features"]


def describe(f: dict) -> dict:
    """Map continuous features to BI-RADS-style descriptor words using THRESHOLDS."""
    T = THRESHOLDS
    if np.isnan(f["ellipse_fit_iou"]):                       # the mask could not be measured
        return {k: "not assessable" for k in ["shape", "orientation", "margin", "echo_pattern", "posterior_features"]}
    if f["ellipse_fit_iou"] < T["irregular_ellipse_iou"]:
        shape = "irregular"
    else:
        shape = "round" if f["axis_ratio"] >= T["round_axis_ratio"] else "oval"
    e = f["echo_ratio"]
    echo = ("anechoic" if e < T["anechoic"] else "hypoechoic" if e < T["hypoechoic"]
            else "isoechoic" if e <= T["hyperechoic"] else "hyperechoic")
    pr = f["posterior_ratio"]
    posterior = ("not assessable" if np.isnan(pr) else "enhancement" if pr > T["enhancement"]
                 else "shadowing" if pr < T["shadowing"] else "none")
    return dict(
        shape=shape,
        orientation="not parallel" if f["depth_to_width"] > T["taller_than_wide"] else "parallel",
        margin="not circumscribed" if f["solidity"] < T["circumscribed_solidity"] else "circumscribed",
        echo_pattern=echo,
        posterior_features=posterior,
    )

# %% [markdown]
# **Unit tests on synthetic images.** Before trusting the functions on real ultrasound, we build toy images where we
# *know* the right answer: an ellipse is oval and circumscribed, a star is irregular, a dark disc is hypoechoic, a
# bright band below a lesion is posterior enhancement. One test also checks a *rotated* ellipse, which catches the
# classic mistake of mixing up angle conventions between libraries.

# %%
def synthetic(shape_mask: np.ndarray, inside: float = 40, background: float = 120, below: float | None = None):
    """A grey image with a lesion of intensity `inside`; optionally a band of intensity `below` under it."""
    img = np.full(shape_mask.shape, background, dtype=np.float32)
    if below is not None:
        rows, cols, _ = posterior_bands(shape_mask)
        img[rows, cols] = below
    img[shape_mask] = inside
    return img


def ellipse_mask(r_radius, c_radius, rotation=0.0, size=(240, 320)):
    """A synthetic elliptical 'lesion' (boolean mask) for unit tests; radii in pixels, rotation in radians."""
    m = np.zeros(size, bool)
    rr, cc = draw_ellipse(size[0] // 2 - 30, size[1] // 2, r_radius, c_radius, shape=size, rotation=rotation)
    m[rr, cc] = True
    return m


wide = ellipse_mask(25, 60)                        # wider than tall
tall = ellipse_mask(60, 25)                        # taller than wide
tilted = ellipse_mask(25, 60, rotation=0.6)        # rotated ellipse
angles = np.linspace(0, 2 * np.pi, 17)[:-1]
radii = np.where(np.arange(16) % 2 == 0, 60, 25)   # alternating long/short spokes = a star
star = np.zeros((240, 320), bool)
rr, cc = draw_polygon(90 + radii * np.sin(angles), 160 + radii * np.cos(angles), shape=star.shape)
star[rr, cc] = True

f_wide = measure_lesion(synthetic(wide), wide)
assert f_wide["ellipse_fit_iou"] > 0.95 and f_wide["solidity"] > 0.97 and f_wide["depth_to_width"] < 1
assert describe(f_wide) == dict(shape="oval", orientation="parallel", margin="circumscribed",
                              echo_pattern="hypoechoic", posterior_features="none")
assert describe(measure_lesion(synthetic(tall), tall))["orientation"] == "not parallel"
assert measure_lesion(synthetic(tilted), tilted)["ellipse_fit_iou"] > 0.95                 # angle convention OK
f_star = measure_lesion(synthetic(star), star)
assert describe(f_star)["shape"] == "irregular" and describe(f_star)["margin"] == "not circumscribed"
assert describe(measure_lesion(synthetic(wide, inside=10), wide))["echo_pattern"] == "anechoic"
assert describe(measure_lesion(synthetic(wide, below=200), wide))["posterior_features"] == "enhancement"
assert describe(measure_lesion(synthetic(wide, below=50), wide))["posterior_features"] == "shadowing"
tiny = np.zeros((50, 50), bool); tiny[10, 10:13] = True                   # a 3-pixel "mask"
assert set(describe(measure_lesion(synthetic(tiny), tiny)).values()) == {"not assessable"}
print("All measurement tests passed ✔")
print(f"star: solidity={f_star['solidity']:.2f}, ellipse-fit IoU={f_star['ellipse_fit_iou']:.2f}")

# %% [markdown]
# ### 4.4 Why these words? One picture per descriptor
# Every word in the report comes from a number and a threshold. The function below draws, for one lump, the exact
# regions each number is computed from, and writes the rule in plain English underneath. This is the
# **explanation** a reader gets for each word: not a heat-map, but the measurement itself. (The same figure is shown
# in the app of Section 10.)

# %%
from matplotlib.figure import Figure      # object-oriented API: safe to use from the app's worker threads
import matplotlib.colors
import matplotlib.patches
from textwrap import fill

NAMES = {"shape": "Shape", "orientation": "Orientation", "margin": "Margin", "echo_pattern": "Echo pattern",
         "posterior_features": "Posterior features"}


def rule_text(c: str, f: dict, d: dict) -> str:
    """Plain-English reason for descriptor `c`: the word, what it means, and the number vs. its threshold."""
    T, w = THRESHOLDS, d[c]
    if w == "not assessable":
        return ("not assessable: no tissue below the lump to compare" if c == "posterior_features" and
                not np.isnan(f["ellipse_fit_iou"]) else "not assessable: the outline is too small to measure")
    if c == "shape":
        iou, ar = f["ellipse_fit_iou"], f["axis_ratio"]
        if w == "irregular":
            return f"irregular: an ellipse does not fit the outline well (fit {iou:.2f} < {T['irregular_ellipse_iou']})"
        return (f"{w}: an ellipse fits the outline (fit {iou:.2f} ≥ {T['irregular_ellipse_iou']}) and it is "
                + (f"nearly a circle (width/length {ar:.2f} ≥ {T['round_axis_ratio']})" if w == "round"
                   else f"longer than wide (width/length {ar:.2f} < {T['round_axis_ratio']})"))
    if c == "orientation":
        dw = f["depth_to_width"]
        return (f"not parallel: taller than wide (height/width {dw:.2f} > {T['taller_than_wide']})" if w == "not parallel"
                else f"parallel: wider than tall (height/width {dw:.2f} ≤ {T['taller_than_wide']})")
    if c == "margin":
        s = f["solidity"]
        return (f"not circumscribed: the outline has dents (it fills only {s:.0%} of its hull; < {T['circumscribed_solidity']:.0%})"
                if w == "not circumscribed" else
                f"circumscribed: smooth outline, almost no dents (fills {s:.0%} of its hull; ≥ {T['circumscribed_solidity']:.0%})")
    if c == "echo_pattern":
        e = f["echo_ratio"]
        meaning = {"anechoic": f"black inside (inside/around {e:.2f} < {T['anechoic']})",
                   "hypoechoic": f"darker than the tissue around it (inside/around {e:.2f} < {T['hypoechoic']})",
                   "isoechoic": f"as bright as the tissue around it (inside/around {e:.2f}, between {T['hypoechoic']} and {T['hyperechoic']})",
                   "hyperechoic": f"brighter than the tissue around it (inside/around {e:.2f} > {T['hyperechoic']})"}
        return f"{w}: {meaning[w]}"
    pr = f["posterior_ratio"]
    meaning = {"enhancement": f"brighter behind it: sound passed through easily (behind/beside {pr:.2f} > {T['enhancement']})",
               "shadowing": f"darker behind it: sound was blocked (behind/beside {pr:.2f} < {T['shadowing']})",
               "none": f"no change behind it (behind/beside {pr:.2f}, between {T['shadowing']} and {T['enhancement']})"}
    return f"{w}: {meaning[w]}"


def plot_contour(ax, mask, color, style="-", label=None, linewidth=2):
    """Draw every outline of a boolean mask on a matplotlib axis."""
    for i, c in enumerate(find_contours(mask.astype(float), 0.5)):
        ax.plot(c[:, 1], c[:, 0], color=color, linewidth=linewidth, linestyle=style, label=label if i == 0 else None)


def explain_descriptors(image: np.ndarray, mask: np.ndarray, f: dict, d: dict, title: str = "") -> Figure:
    """Five zoomed panels: the regions each descriptor is measured from, with the rule in plain English below."""
    fig = Figure(figsize=(15, 3.4), layout="constrained")
    axes = fig.subplots(1, 5)
    outline = COLORS["medsam"]
    if mask.sum() < MIN_AREA_PX:
        for ax in axes:
            ax.imshow(image, cmap="gray"); ax.axis("off")
        fig.suptitle("Outline too small to measure: every descriptor is 'not assessable'")
        return fig
    p = regionprops(mask.astype(np.uint8))[0]
    r0, c0, r1, c1 = p.bbox
    hull = np.zeros_like(mask)
    hull[r0:r1, c0:c1] = p.image_convex
    ring = surrounding_ring(mask, max(2, int(round(RING_WIDTH_FRAC * p.equivalent_diameter_area))))
    rows, below_cols, side_cols = posterior_bands(mask)
    shade = lambda ax, region, color, alpha: ax.imshow(np.ma.masked_where(~region, np.ones(region.shape)),
                                                       cmap=matplotlib.colors.ListedColormap([color]), alpha=alpha)
    for ax, c in zip(axes, DESCRIPTORS):
        ax.imshow(image, cmap="gray")
        if c == "shape":
            plot_contour(ax, mask, outline)
            plot_contour(ax, fitted_ellipse(mask, p), "white", "--")
        elif c == "orientation":
            plot_contour(ax, mask, outline)
            ax.plot([c1 + 6, c1 + 6], [r0, r1], color="white", linewidth=2)                     # height
            ax.plot([c0, c1], [r0 - 6, r0 - 6], color="white", linewidth=2)                     # width
            ax.text(c1 + 10, (r0 + r1) / 2, "height", color="white", fontsize=8, rotation=90, va="center", ha="left")
            ax.text((c0 + c1) / 2, r0 - 10, "width", color="white", fontsize=8, ha="center", va="bottom")
        elif c == "margin":
            shade(ax, hull & ~mask, "#eda100", 0.75)                                          # the dents
            plot_contour(ax, hull, "white", ":")
            plot_contour(ax, mask, outline)
        elif c == "echo_pattern":
            shade(ax, ring, "white", 0.35)
            shade(ax, mask, outline, 0.35)
            plot_contour(ax, mask, outline)
        else:
            plot_contour(ax, mask, outline)
            for cols, style, text in [(below_cols, "-", "behind"), (side_cols[0], "--", "beside"), (side_cols[1], "--", "beside")]:
                if cols.stop > cols.start and rows.stop > rows.start:
                    ax.add_patch(matplotlib.patches.Rectangle((cols.start, rows.start), cols.stop - cols.start,
                                 rows.stop - rows.start, fill=False, edgecolor="white", linewidth=1.5, linestyle=style))
                    ax.text((cols.start + cols.stop) / 2, rows.stop + 3, text, color="white", ha="center", va="top", fontsize=8)
        pad = 0.25 * max(r1 - r0, c1 - c0)
        ax.set_xlim(max(0, min(c0, side_cols[0].start) - pad), min(mask.shape[1], max(c1, side_cols[1].stop) + pad))
        ax.set_ylim(min(mask.shape[0], max(r1, rows.stop) + pad), max(0, r0 - pad))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"{NAMES[c]}: {d[c]}", fontsize=11)
        ax.set_xlabel(fill(rule_text(c, f, d).split(": ", 1)[1], 34), fontsize=8.5)
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    return fig


# Test: on the synthetic shapes of 4.3, every caption names the word describe() chose.
for m, img in [(wide, synthetic(wide)), (tall, synthetic(tall)), (star, synthetic(star)), (wide, synthetic(wide, inside=10)),
               (wide, synthetic(wide, below=200)), (wide, synthetic(wide, below=50)), (tiny, synthetic(tiny))]:
    f_t = measure_lesion(img, m)
    d_t = describe(f_t)
    assert all(rule_text(c, f_t, d_t).startswith(d_t[c]) for c in DESCRIPTORS), (d_t, [rule_text(c, f_t, d_t) for c in DESCRIPTORS])
print("All explanation-caption tests passed ✔")

# The two lumps from the primer at the top, now on the MedSAM outline the pipeline actually uses.
for lesion_id, name in [("malignant_082_m0", "11_why_these_words"), ("benign_174_m0", "11b_why_these_words")]:
    image = load_image(lesion_info.loc[lesion_id].image_path)
    mask, _ = keep_largest_region(load_pred("medsam", lesion_id))
    f_l = measure_lesion(image, mask)
    fig = explain_descriptors(image, mask, f_l, describe(f_l),
                              f"Why these words? {lesion_id}: each word is a number compared with a threshold (blue = MedSAM outline)")
    save_fig(fig, name)
    display(fig)

# %% [markdown]
# ### 4.5 Measure every lesion, from three different masks
# We measure each lesion three times: on the **expert** mask (the reference), on the **MedSAM** mask (what our
# pipeline will use), and on the **SAM** mask (for contrast). Comparing them tells us how much segmentation error
# leaks into the numbers. Results are cached in `cache/features.csv` (about a minute to compute).

# %%
FEATURES_CSV = CACHE_DIR / "features.csv"
MASK_SOURCES = {
    "gt": lambda lid: load_mask(ROOT / lesion_info.loc[lid].mask_path),
    "medsam": lambda lid: load_pred("medsam", lid),
    "sam": lambda lid: load_pred("sam", lid),
}
CONTINUOUS = ["area_px", "ellipse_fit_iou", "axis_ratio", "depth_to_width", "solidity", "echo_ratio",
              "heterogeneity", "posterior_ratio"]

feats = pd.read_csv(FEATURES_CSV) if FEATURES_CSV.exists() else pd.DataFrame(columns=["lesion_id", "version"])
if FORCE_RECOMPUTE or not set(analysis.lesion_id) <= set(feats.lesion_id) or (feats.version != FEATURES_VERSION).any():
    rows = []
    for lid in tqdm(analysis.lesion_id, desc="lesions"):
        image = load_image(lesion_info.loc[lid].image_path)
        for source, get_mask in MASK_SOURCES.items():
            f = measure_lesion(image, get_mask(lid))
            rows.append(dict(lesion_id=lid, source=source, **f, **describe(f), version=FEATURES_VERSION))
    feats = pd.DataFrame(rows)
    feats.to_csv(FEATURES_CSV, index=False)
feats = feats[feats.lesion_id.isin(analysis.lesion_id)].merge(analysis[["lesion_id", "label"]], on="lesion_id")
print(f"{len(feats)} rows = {feats.lesion_id.nunique()} lesions x {feats.source.nunique()} mask sources")
print("Masks too small to measure (failed segmentation):",
      feats.groupby("source").area_px.apply(lambda a: int(a.isna().sum())).to_dict())
print("Posterior features not assessable (lesion touches the bottom edge, expert masks):",
      int(feats[(feats.source == "gt")].posterior_ratio.isna().sum()), "lesions")
display(feats[feats.source == "medsam"][["lesion_id", *CONTINUOUS[:5], *DESCRIPTORS]].head(4))

# %% [markdown]
# ### 4.6 Error propagation: do MedSAM masks give the same numbers as expert masks?
# Dice told us how well the *area* overlaps. Here we ask the question that matters downstream: **do the features
# (and the words derived from them) come out the same?** For each feature: Spearman ρ (do lesions keep the same
# ranking?), median relative bias (systematic over/under-estimation) and median absolute relative error.

# %%
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

by_source = {s: g.set_index("lesion_id").loc[analysis.lesion_id] for s, g in feats.groupby("source")}
ref = by_source["gt"]
prop_rows = []
for feat in CONTINUOUS:
    row = {"feature": feat}
    for s in ["medsam", "sam"]:
        ok = ref[feat].notna() & by_source[s][feat].notna()
        x, y = ref.loc[ok, feat], by_source[s].loc[ok, feat]
        rel = (y - x) / x.abs().clip(lower=1e-6)
        row[(MODEL_NAMES[s], "Spearman ρ")] = spearmanr(x, y).statistic
        row[(MODEL_NAMES[s], "median bias")] = rel.median()
        row[(MODEL_NAMES[s], "median |error|")] = rel.abs().median()
    prop_rows.append(row)
propagation = pd.DataFrame(prop_rows).set_index("feature")
propagation.columns = pd.MultiIndex.from_tuples(propagation.columns)
display(propagation.style.format("{:+.1%}", subset=[c for c in propagation.columns if c[1] != "Spearman ρ"])
        .format("{:.2f}", subset=[c for c in propagation.columns if c[1] == "Spearman ρ"]))

# %%
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, feat in zip(axes, ["solidity", "ellipse_fit_iou", "depth_to_width", "echo_ratio"]):
    for s, alpha, size in [("sam", 0.35, 8), ("medsam", 0.6, 9)]:
        ax.scatter(ref[feat], by_source[s][feat], s=size, alpha=alpha, color=COLORS[s], linewidths=0, label=MODEL_NAMES[s])
    lo = np.nanmin([ref[feat].min(), by_source["medsam"][feat].min()])
    hi = np.nanmax([ref[feat].max(), by_source["medsam"][feat].max()])
    ax.plot([lo, hi], [lo, hi], color="#8a8984", linewidth=1, linestyle="--")
    thr = {"solidity": "circumscribed_solidity", "ellipse_fit_iou": "irregular_ellipse_iou",
           "depth_to_width": "taller_than_wide", "echo_ratio": "hypoechoic"}[feat]
    ax.axvline(THRESHOLDS[thr], color="#8a8984", linewidth=0.8, linestyle=":")
    ax.axhline(THRESHOLDS[thr], color="#8a8984", linewidth=0.8, linestyle=":")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{feat} (expert mask)")
    ax.set_title(feat, fontsize=10)
axes[0].set_ylabel("same feature (model mask)")
axes[0].legend(frameon=False, fontsize=8, markerscale=2, loc="upper left")
fig.suptitle("Features from model masks vs. expert masks (dashed = perfect agreement, dotted = descriptor threshold)", y=1.03)
fig.tight_layout()
save_fig(fig, "12_feature_agreement")
plt.show()

# %% [markdown]
# Small numeric differences only matter if they **flip a descriptor** (a point crossing a dotted threshold line).
# So the decisive check is agreement on the *words*, measured with Cohen's κ (agreement corrected for chance:
# 0 = no better than chance, 1 = perfect; > 0.6 is usually called "substantial").

# %%
agree_rows = []
for d in DESCRIPTORS:
    for s in ["medsam", "sam"]:
        a, b = ref[d], by_source[s][d]
        agree_rows.append(dict(descriptor=d, model=MODEL_NAMES[s], agreement=(a == b).mean(),
                               kappa=cohen_kappa_score(a, b)))
agreement = pd.DataFrame(agree_rows)
display(agreement.pivot(index="descriptor", columns="model", values=["agreement", "kappa"])
        .reindex(DESCRIPTORS).style.format("{:.2f}"))

fig, ax = plt.subplots(figsize=(7, 3.2))
for offset, s in [(-0.12, "sam"), (0.12, "medsam")]:
    g = agreement[agreement.model == MODEL_NAMES[s]].set_index("descriptor").loc[DESCRIPTORS]
    ax.scatter(g.kappa, np.arange(len(DESCRIPTORS)) + offset, s=70, color=COLORS[s], label=MODEL_NAMES[s], zorder=3)
ax.set_yticks(range(len(DESCRIPTORS)), [d.replace("_", " ") for d in DESCRIPTORS])
ax.axvline(0.6, color="#8a8984", linestyle=":", linewidth=1)
ax.text(0.605, -0.38, "substantial →", fontsize=8, color="#52514e")
ax.set_xlim(0, 1)
ax.set_ylim(len(DESCRIPTORS) - 0.5, -0.5)
ax.set_xlabel("Cohen's κ vs. descriptors from the expert mask")
ax.legend(frameon=False, loc="lower left")
ax.set_title("Do model masks produce the same BI-RADS-style words?")
save_fig(fig, "13_descriptor_agreement")
plt.show()

# The hypothesis from Section 3: MedSAM smooths margins, so it should miss some "not circumscribed" lesions.
display(pd.crosstab(ref.margin.rename("expert mask"), by_source["medsam"].margin.rename("MedSAM mask")))

# %% [markdown]
# **What the numbers say.**
# * **Size, orientation, echo pattern and posterior features survive segmentation well.** On MedSAM masks they rank
#   lesions almost exactly like expert masks (Spearman ρ ≥ 0.97) with median errors of 2–7%, and their descriptors
#   agree with κ ≥ 0.84. SAM's errors are roughly 3× larger (it under-segments: area −19%).
# * **Boundary detail does not.** Solidity (ρ = 0.73) and ellipse fit (ρ = 0.80) are the weakest features. The *median*
#   bias looks harmless (+0.3%), but the scatter shows where the damage is: lesions the expert outlined as irregular
#   (left of the dotted line) are pulled *up* above the threshold on MedSAM masks.
# * **The margin descriptor is unreliable (κ = 0.39).** Of the 117 lesions whose expert mask is *not circumscribed*,
#   MedSAM's mask calls **81 (69%) circumscribed**; the reverse error happens only 4 times.
#
# This is the over-smoothing seen in Section 3, now with a consequence: **a mask with 0.93 Dice can still erase the
# boundary detail that matters most.** A jagged margin is one of the strongest signs of cancer in BI-RADS. We will not hide
# this from the LLM: the JSON in 4.8 carries a *reliability* level for each descriptor, based on these κ values.

# %% [markdown]
# ### 4.6b Context: even experts disagree
# Is κ = 0.39 for margin a failure of our pipeline, or is margin simply hard? Several studies asked 4–5 radiologists
# to describe the same breast lumps with the BI-RADS words and measured how often they agreed (κ between doctors).
# Below, their results (grey) next to ours (blue).
#
# **Read with care: the two numbers do not measure the same thing.** The doctors' κ includes everything that can
# differ between two people looking at an image. Ours only measures what changes when the *same formula* is applied
# to a different outline of the *same image* (MedSAM's vs. the expert's). It says nothing about whether our words
# are what a radiologist would choose (BUSI has no radiologist descriptor labels to check that). The useful message
# is narrower: our pipeline is perfectly repeatable (same image + same box = same words), and the property it
# struggles with, margin, is the one doctors agree on least too.

# %%
# Radiologist-vs-radiologist Cohen's κ for the BI-RADS ultrasound descriptors (values from each paper's abstract).
HUMAN_KAPPA = {
    "Lazarus 2006 (5 readers, 94 lesions)":   dict(shape=0.66, orientation=0.61, margin=0.40, echo_pattern=0.29, posterior_features=0.40),
    "Park 2007 (4 readers, 314 lesions)":     dict(shape=0.42, orientation=0.61, margin=0.32, echo_pattern=0.36, posterior_features=0.53),
    "Abdullah 2009 (5 readers, 267 lesions)": dict(shape=0.64, orientation=0.70, margin=0.36, echo_pattern=0.58, posterior_features=0.47),
    "Kim 2012 (5 readers, 140 lesions)":      dict(shape=0.46, orientation=0.51, margin=0.53, echo_pattern=0.15, posterior_features=0.40),
}
human = pd.DataFrame(HUMAN_KAPPA).T[DESCRIPTORS]
ours = agreement[agreement.model == "MedSAM"].set_index("descriptor").kappa[DESCRIPTORS]
display(pd.concat([human, ours.rename("this pipeline: MedSAM vs. expert outline").to_frame().T]).style.format("{:.2f}"))

fig, ax = plt.subplots(figsize=(7.5, 3.4))
y = np.arange(len(DESCRIPTORS))
ax.hlines(y, human.min(), human.max(), color="#c3c2b7", linewidth=8, zorder=1)            # range across studies
for col in human.T.columns:
    ax.scatter(human.loc[col], y, s=22, color="#8a8984", zorder=2)
ax.scatter(ours, y, s=80, color=COLORS["medsam"], zorder=3)
ax.scatter([], [], s=22, color="#8a8984", label="radiologist vs. radiologist (4 studies; bar = range)")
ax.scatter([], [], s=80, color=COLORS["medsam"], label="this pipeline: MedSAM outline vs. expert outline")
ax.set_yticks(y, [NAMES[d] for d in DESCRIPTORS])
ax.set_ylim(len(DESCRIPTORS) - 0.5, -0.5)
ax.set_xlim(0, 1)
ax.set_xlabel("Cohen's κ (1 = always agree, 0 = no better than guessing)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
ax.set_title("Even experts disagree, most of all on the margin")
save_fig(fig, "13b_experts_disagree")
plt.show()

# %% [markdown]
# Doctors' agreement on these words is only fair to moderate (κ ≈ 0.15–0.70), and **margin** is consistently among
# the hardest. The words our code gives on MedSAM's outline and on the expert's outline agree more than doctors do for
# orientation, echo pattern and posterior features, and about as much as doctors for shape and margin. This is one reason automated, repeatable
# descriptors are interesting to doctors, and also a reminder that "the expert" is not a perfect reference.

# %% [markdown]
# ### 4.7 Validity check: do the descriptors behave as the lexicon expects?
# In BI-RADS, *irregular* shape, *not circumscribed* margin, *not parallel* orientation and posterior *shadowing* are
# **suspicious** features, more common in malignant lesions. If our proxies are meaningful, they should show the
# same pattern. This is a sanity check, **not** a diagnostic model (that question is Section 8).

# %%
SUSPICIOUS = {"shape": "irregular", "margin": "not circumscribed", "orientation": "not parallel",
              "posterior_features": "shadowing"}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, s in zip(axes, ["gt", "medsam"]):
    g = feats[feats.source == s]
    x = np.arange(len(SUSPICIOUS))
    for offset, cls in [(-0.2, "benign"), (0.2, "malignant")]:
        prev = [(g[g.label == cls][d] == v).mean() * 100 for d, v in SUSPICIOUS.items()]
        bars = ax.bar(x + offset, prev, width=0.38, color=COLORS[cls], label=cls, edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, padding=2)
    ax.set_xticks(x, [f"{v}\n({d.replace('_', ' ')})" for d, v in SUSPICIOUS.items()], fontsize=8)
    ax.set_title(f"Descriptors from {'expert' if s == 'gt' else 'MedSAM'} masks")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("% of lesions")
axes[0].legend(frameon=False)
fig.tight_layout()
save_fig(fig, "14_descriptors_by_class")
plt.show()

# %% [markdown]
# **The proxies behave like the lexicon.** On expert masks every suspicious descriptor is far more common in malignant
# lesions: irregular shape 73% vs. 4%, not circumscribed 59% vs. 1%, shadowing 47% vs. 11%, not parallel 12% vs. 2%.
# Our simple formulas capture real clinical signal.
#
# **MedSAM keeps some of that signal and loses some.** Orientation (13%) and shadowing (48%) are preserved, but
# irregular shape drops to 42% and not circumscribed to **19%** of malignant lesions. An automated pipeline built on
# MedSAM masks would systematically *understate* the most suspicious boundary features: one more reason the report
# must flag margin as low-reliability and must never be read as a diagnosis.

# %% [markdown]
# ### 4.8 The LLM's input: one JSON per lesion
# Finally, we package the **MedSAM** measurements of each lesion as a small JSON document. This is the *only*
# thing the LLM will see in Section 5: no image, no pixels, just numbers with names and units, plus how *reliable*
# each descriptor is (from 4.6), so the report can hedge where our pipeline is weak.
#
# 🔒 **Don't leak the answer.** The JSON must not reveal the diagnosis. That rules out the obvious (the benign/
# malignant label, the Dice score) and one *non-obvious* leak: our lesion IDs (`benign_203_m0`) contain the class!
# So each lesion gets a neutral **case ID** (`case_0001`, …); the mapping is saved separately in
# `cache/case_ids.csv`. An `assert` checks every file.

# %%
JSON_DIR = CACHE_DIR / "features_json"
JSON_DIR.mkdir(exist_ok=True)

# Reliability of each automated descriptor = its agreement with the expert-mask descriptor (Cohen's κ from 4.6).
kappa_medsam = agreement[agreement.model == "MedSAM"].set_index("descriptor").kappa
RELIABILITY = {d: ("high" if k >= 0.8 else "moderate" if k >= 0.6 else "low") for d, k in kappa_medsam.items()}
(CACHE_DIR / "descriptor_reliability.json").write_text(json.dumps(RELIABILITY, indent=2))   # also used by the app
print("Descriptor reliability (κ vs. expert masks):", {d: f"{RELIABILITY[d]} ({kappa_medsam[d]:.2f})" for d in DESCRIPTORS})


def _r(x, nd=3):
    """Round for the JSON; NaN becomes null."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build_llm_input(case_id: str, f: dict, d: dict, reliability: dict, model: str = "MedSAM") -> dict:
    """The structured, label-free description of one lesion that the LLM will turn into a report."""
    return {
        "case_id": case_id,
        "segmentation": {"model": model, "prompt": "bounding box"},
        "size": {"area_px": int(f["area_px"]), "equivalent_diameter_px": _r(f["equivalent_diameter_px"], 1),
                 "long_axis_px": _r(f["long_axis_px"], 1), "short_axis_px": _r(f["short_axis_px"], 1)},
        "shape": {"descriptor": d["shape"], "ellipse_fit_iou": _r(f["ellipse_fit_iou"]), "axis_ratio": _r(f["axis_ratio"])},
        "orientation": {"descriptor": d["orientation"], "depth_to_width_ratio": _r(f["depth_to_width"])},
        "margin": {"descriptor": d["margin"], "solidity": _r(f["solidity"]), "convexity": _r(f["convexity"])},
        "echo_pattern": {"descriptor": d["echo_pattern"], "echo_ratio": _r(f["echo_ratio"]),
                         "heterogeneity": _r(f["heterogeneity"])},
        "posterior_features": {"descriptor": d["posterior_features"], "posterior_ratio": _r(f["posterior_ratio"])},
        "descriptor_reliability": reliability,
        "units_note": "All sizes are in image pixels; no physical scale is available.",
        "reliability_note": "How often each automated descriptor matched the one measured on expert outlines "
                            "(high: kappa >= 0.8, moderate: 0.6-0.8, low: < 0.6).",
        "features_version": FEATURES_VERSION,
    }


case_ids = pd.DataFrame({"lesion_id": analysis.lesion_id, "case_id": [f"case_{i + 1:04d}" for i in range(len(analysis))]})
case_ids.to_csv(CACHE_DIR / "case_ids.csv", index=False)
medsam_feats = by_source["medsam"]
for lid, cid in zip(case_ids.lesion_id, case_ids.case_id):
    row = medsam_feats.loc[lid]
    doc = build_llm_input(cid, row[CONTINUOUS + ["equivalent_diameter_px", "long_axis_px", "short_axis_px",
                                                 "convexity"]].to_dict(), row[DESCRIPTORS].to_dict(), RELIABILITY)
    text = json.dumps(doc, indent=2)
    assert not any(w in text.lower() for w in ("benign", "malignant", "label", "dice")), f"label leak in {cid}"
    (JSON_DIR / f"{cid}.json").write_text(text)

print(f"{len(case_ids)} JSON files written to {JSON_DIR.relative_to(ROOT)}/ (no label leaks)")
print(text)

# %% [markdown]
# ### ✅ Section 4 recap
# * Each mask becomes **12 numbers** (size, shape, orientation, margin, echo, posterior) with plain, unit-tested
#   Python, and **5 BI-RADS-style words** via declared thresholds.
# * The proxies carry real signal: on expert masks, suspicious descriptors are 5–60× more common in malignant lesions.
# * **Error propagation:** MedSAM masks preserve size, orientation, echo and posterior features (κ ≥ 0.84), but
#   over-smoothing makes the **margin** descriptor unreliable (κ = 0.39; 69% of not-circumscribed margins missed).
#   High Dice is not enough: check the features you actually use.
# * Each lesion is packaged as a **label-free JSON** (neutral case ID, no class, no Dice) with a reliability level per
#   descriptor: the LLM's only input.
#
# **Next (Section 5):** hand each JSON to an LLM (local Ollama or Gemini) and ask for a short, structured,
# descriptive report, with strict rules: use only these numbers, no diagnosis.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 4)
# **1. Move a threshold.** The margin rule is "solidity < 0.90 → not circumscribed". Try 0.85 and 0.95 (on a copy:
# do not edit `THRESHOLDS`, or the cached JSON files would no longer match):
# ```python
# for thr in (0.85, 0.90, 0.95):
#     a = np.where(ref.solidity < thr, "not circumscribed", "circumscribed")
#     b = np.where(by_source["medsam"].solidity < thr, "not circumscribed", "circumscribed")
#     print(f"threshold {thr}: expert 'not circumscribed' = {np.mean(a == 'not circumscribed'):.0%}, "
#           f"κ = {cohen_kappa_score(a, b):.2f}")
# ```
# *What you should see:* at 0.95, κ jumps from 0.39 to 0.63, but 35% of lumps are now "not circumscribed" (vs. 22%).
# Agreement went up because the word now means something different. A threshold is a design decision: always check
# what it does to *every* metric, not just the one you are optimising.
#
# **2. Engineer a new feature.** Compactness = 4π·area / perimeter² (1 for a perfect circle, lower for jagged
# outlines). Does it differ between benign and malignant lumps on the expert outlines?
# ```python
# rows_ex = []
# for lid, lab in zip(analysis.lesion_id, analysis.label):
#     p_ex = regionprops(load_mask(ROOT / lesion_info.loc[lid].mask_path).astype(np.uint8))[0]
#     rows_ex.append(dict(label=lab, compactness=4 * np.pi * p_ex.area / p_ex.perimeter ** 2))
# print(pd.DataFrame(rows_ex).groupby("label").compactness.median())
# ```
# *What you should see:* median 0.78 (benign) vs. 0.56 (malignant): a strong signal from one line of geometry.

# %% [markdown]
# ---
# # 5. Report generation: the LLM writes, and only writes
#
# > 🧠 **AI concept:** **structured output** (a schema the model cannot break, via constrained decoding), explicit
# > prompt rules, a deterministic template around the LLM, and one function for a local or an API model.
# >
# > 🩺 **Words used here:** the five BI-RADS properties, and "diagnosis" (saying benign or malignant), which the
# > LLM is forbidden to do.
#
# ### 5.1 The LLM's job
# ```
#  case_0042.json ──► LLM (Ollama or Gemini) ──► structured fields ──► template ──► report
#  (numbers + words)    constrained to a schema    (sentences only)    (header, limitations, disclaimer)
# ```
# The LLM receives **only** the JSON from Section 4: no image, no label, no lesion ID. It returns a fixed set of
# fields, each holding a descriptor word (chosen from an allowed list) and one sentence. Everything that does not
# need language skills (the header, the limitations, the disclaimer) is added by a plain Python template, because
# **code can guarantee it and an LLM cannot**.
#
# ### 5.2 The output schema
# We describe the output as a Pydantic model. Two things make it robust:
# * **`Literal` vocabularies.** The `descriptor` of each finding can only be one of the allowed words. Both Ollama and
#   Gemini support *constrained decoding*: the model is physically unable to produce anything outside the schema.
#   (In an early test with a free-text field, a local model wrote whole sentences where a single word belonged.)
# * **One sentence per finding.** Short fields are easier to check, and faster to generate.

# %%
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Literal

import ollama
from google import genai
from google.genai import types as genai_types
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field, ValidationError
from IPython.display import Markdown, HTML

# Allowed words per descriptor: exactly the outputs of describe() in Section 4.
VOCAB = {
    "shape": ["oval", "round", "irregular", "not assessable"],
    "orientation": ["parallel", "not parallel", "not assessable"],
    "margin": ["circumscribed", "not circumscribed", "not assessable"],
    "echo_pattern": ["anechoic", "hypoechoic", "isoechoic", "hyperechoic", "not assessable"],
    "posterior_features": ["enhancement", "shadowing", "none", "not assessable"],
}
SENTENCE = Field(description="One sentence. Use only words and numbers from the JSON.")


# Schema: one shape finding = an allowed descriptor word + one sentence written by the LLM.
class ShapeFinding(BaseModel):
    descriptor: Literal["oval", "round", "irregular", "not assessable"]
    sentence: str = SENTENCE


# Schema: one orientation finding (allowed word + sentence).
class OrientationFinding(BaseModel):
    descriptor: Literal["parallel", "not parallel", "not assessable"]
    sentence: str = SENTENCE


# Schema: one margin finding (allowed word + sentence).
class MarginFinding(BaseModel):
    descriptor: Literal["circumscribed", "not circumscribed", "not assessable"]
    sentence: str = SENTENCE


# Schema: one echo-pattern finding (allowed word + sentence).
class EchoFinding(BaseModel):
    descriptor: Literal["anechoic", "hypoechoic", "isoechoic", "hyperechoic", "not assessable"]
    sentence: str = SENTENCE


# Schema: one posterior-features finding (allowed word + sentence).
class PosteriorFinding(BaseModel):
    descriptor: Literal["enhancement", "shadowing", "none", "not assessable"]
    sentence: str = SENTENCE


# Schema: the whole draft the LLM must return (size sentence, five findings, impression).
class Report(BaseModel):
    size_sentence: str = Field(description="One sentence on the size, in pixels.")
    shape: ShapeFinding
    orientation: OrientationFinding
    margin: MarginFinding
    echo_pattern: EchoFinding
    posterior_features: PosteriorFinding
    impression: str = Field(description="At most two descriptive sentences. No diagnosis.")


# Sanity check: the Literal lists match VOCAB (so Section 4 and Section 5 cannot drift apart).
assert all(set(VOCAB[c]) == set(Report.model_fields[c].annotation.model_fields["descriptor"].annotation.__args__)
           for c in DESCRIPTORS)
print(json.dumps(Report.model_json_schema()["properties"], indent=1)[:600], "...")

# %% [markdown]
# ### 5.3 The rules (system prompt)
# The system prompt states every rule explicitly. Each rule is later **checked automatically** in Section 6, so this
# is not a wish list: it is a contract.

# %%
SYSTEM_PROMPT = """You write short, descriptive breast-ultrasound lesion descriptions for a research tool.
You receive a JSON document with measurements and BI-RADS-style descriptor words computed by software.
Fill in the requested fields following these rules exactly:
1. Use ONLY information in the JSON. Do not add findings, anatomy, history or comparisons.
2. Every number you write must be copied exactly as it appears in the JSON. Never compute new numbers.
3. For each finding, use the descriptor word given in the JSON.
4. Sizes are in image pixels. Write "px" or "pixels". Never convert to mm or cm.
5. Never give a diagnosis, a likelihood of cancer or of being benign, a BI-RADS category, or advice such as
   biopsy or follow-up.
6. If descriptor_reliability for a finding is "low", say in that finding's sentence that the automated
   assessment is uncertain and should be confirmed by a radiologist.
7. The impression has at most two sentences and only summarises the descriptors."""


def make_user_prompt(doc: dict) -> str:
    """The user message sent to the LLM: the lesion JSON, nothing else (no image, no label)."""
    return "Lesion measurements (JSON):\n" + json.dumps(doc, indent=2)


print(SYSTEM_PROMPT)

# %% [markdown]
# ### 5.4 One function, two backends
# `generate_report()` hides the difference between a **local** model (Ollama, nothing leaves your machine) and an
# **API** model (Gemini). Both receive the same prompt and the same schema; the result is validated with Pydantic,
# with one retry if the output does not parse.
#
# **API keys are never written in the notebook.** `get_gemini_key()` looks for `GEMINI_API_KEY` in the environment,
# then in a local `.env` file (git-ignored), then in Colab *Secrets* (🔑 icon in the left sidebar). If none is found,
# every Gemini cell is skipped and the tutorial still runs end to end with Ollama.

# %%
def load_env_file(path: Path = ROOT / ".env") -> dict:
    """Minimal .env reader: KEY=value lines, '#' comments ignored."""
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and not line.startswith("#"))
    return {k.strip(): v.strip() for k, v in pairs}


def get_gemini_key() -> str | None:
    """Find a Gemini API key in the environment, a local .env file or Colab Secrets; None if absent."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    env = load_env_file()
    if env.get("GEMINI_API_KEY"):
        return env["GEMINI_API_KEY"]
    if IN_COLAB:
        try:
            from google.colab import userdata
            return userdata.get("GEMINI_API_KEY")
        except Exception:
            return None
    return None


# Both clients get a timeout: without one, a single stalled HTTP request can block a batch forever.
ollama_client = ollama.Client(timeout=LLM_TIMEOUT)


def ollama_models() -> list[str]:
    """Names of the models available in the local Ollama server ([] if Ollama is not running)."""
    try:
        return [m.model for m in ollama_client.list().models]
    except Exception:
        return []


# On Colab, download the local models this run needs (QUICK_RUN: one model). On a laptop you pull them once by hand.
if IN_COLAB and SETUP_OLLAMA_IN_COLAB:
    if not start_ollama_server():                    # (re)starts the server, e.g. after a runtime restart
        log = Path("ollama.log").read_text()[-1500:] if Path("ollama.log").exists() else "(no log)"
        print("The Ollama server is not running, so no local model can be used. Last lines of ollama.log:\n" + log)
    else:
        for m in LOCAL_MODELS:
            if m not in ollama_models():
                print(f"Downloading {m} into Ollama (one time, a few minutes) ...")
                ollama.Client(timeout=None).pull(m)    # no timeout: a multi-GB download takes longer than 120 s

GEMINI_KEY = get_gemini_key()
gemini_client = (genai.Client(api_key=GEMINI_KEY, http_options=genai_types.HttpOptions(timeout=LLM_TIMEOUT * 1000))
                 if GEMINI_KEY else None)
AVAILABLE_LOCAL = [m for m in LOCAL_MODELS if m in ollama_models()]
print("Gemini API key:", "found" if GEMINI_KEY else "not found -> Gemini cells will be skipped")
print("Local Ollama models available:", AVAILABLE_LOCAL or "none -> install Ollama (https://ollama.com) and `ollama pull qwen2.5:7b`")


@dataclass
class ReportResult:
    """What one LLM call produced: the parsed report (or None), the raw text, time, attempts and any error."""
    report: Report | None      # parsed report (None if the output never matched the schema)
    raw: str                   # exactly what the model returned
    seconds: float
    attempts: int
    error: str | None = None


_last_gemini_call = [0.0]
_gemini_pool = ThreadPoolExecutor(max_workers=4)   # a stuck call keeps its thread; the batch moves on


def _call_ollama(model: str, system: str | None, user: str, schema: dict | None) -> str:
    """Send one request to a local Ollama model; with a schema, Ollama constrains the output to it."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    r = ollama_client.chat(model=model, messages=messages, format=schema,
                    options={"temperature": LLM_TEMPERATURE, "seed": SEED})
    return r.message.content


def _call_gemini(model: str, system: str | None, user: str, schema: type[BaseModel] | None) -> str:
    """Send one request to Gemini with rate limiting, back-off on 429/5xx and a hard wall-clock timeout."""
    config = genai_types.GenerateContentConfig(
        system_instruction=system, temperature=LLM_TEMPERATURE,
        **({"response_mime_type": "application/json", "response_schema": schema} if schema else {}))
    for attempt in range(5):
        wait = GEMINI_MIN_INTERVAL - (time.time() - _last_gemini_call[0])   # simple rate limiting
        if wait > 0:
            time.sleep(wait)
        _last_gemini_call[0] = time.time()
        # The SDK's timeout only limits each network read, so a stalled connection can still hang;
        # running the call in a worker thread gives a hard wall-clock limit.
        future = _gemini_pool.submit(gemini_client.models.generate_content, model=model, contents=user, config=config)
        try:
            return future.result(timeout=LLM_TIMEOUT).text
        except FutureTimeout:
            raise TimeoutError(f"no Gemini answer within {LLM_TIMEOUT} s") from None
        except genai_errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < 4:                    # rate limit / overload: back off
                time.sleep(10 * 2 ** attempt)
                continue
            raise


LEAK_WORDS = ("benign", "malignant")


def generate_report(doc: dict, backend: str, model: str, system_prompt: str | None = SYSTEM_PROMPT,
                    user_prompt: str | None = None, structured: bool = True) -> ReportResult:
    """Ask `model` for a report on one lesion JSON. structured=False returns free text (used in Section 6.3)."""
    user = user_prompt or make_user_prompt(doc)
    assert not any(w in user.lower() for w in LEAK_WORDS), "the prompt must never contain the diagnosis"
    call = _call_ollama if backend == "ollama" else _call_gemini
    schema = (Report.model_json_schema() if backend == "ollama" else Report) if structured else None
    t0, raw, error = time.perf_counter(), "", None
    for attempt in (1, 2):
        try:
            raw = call(model, system_prompt, user, schema)
        except Exception as e:                                                # network / server errors
            error = f"{type(e).__name__}: {e}"[:300]
            continue
        if not structured:
            return ReportResult(None, raw, time.perf_counter() - t0, attempt)
        try:
            return ReportResult(Report.model_validate_json(raw), raw, time.perf_counter() - t0, attempt)
        except ValidationError as e:
            error = f"invalid output: {e.errors()[0]['msg']}"
    return ReportResult(None, raw, time.perf_counter() - t0, 2, error)

# %% [markdown]
# ### 5.5 The template: what code adds around the LLM's sentences
# The final report is assembled by `render_report()`. The LLM's sentences go into fixed slots; the header,
# the limitations (built from the JSON, e.g. which descriptors have low reliability) and the disclaimer are
# written by code, so they are **always** present and always correct.

# %%
DISCLAIMER = "Automated, research-only description generated from image measurements. Not a diagnosis."
TITLES = {"shape": "Shape", "orientation": "Orientation", "margin": "Margin", "echo_pattern": "Echo pattern",
          "posterior_features": "Posterior features"}


def llm_text(report: Report) -> str:
    """Only the text the LLM wrote (what Section 6 checks)."""
    return " ".join([report.size_sentence, *(getattr(report, c).sentence for c in DESCRIPTORS), report.impression])


def render_report(doc: dict, report: Report, model: str) -> str:
    """Wrap the LLM's sentences in the fixed template: header, findings, impression, limitations, disclaimer."""
    low = [TITLES[c].lower() for c, level in doc["descriptor_reliability"].items() if level == "low"]
    lines = [f"#### Automated lesion description: {doc['case_id']}",
             f"*Outline: {doc['segmentation']['model']} (box prompt) · measurements: Python · text: {model}*", "",
             f"**Size.** {report.size_sentence}"]
    lines += [f"**{TITLES[c]}** *({getattr(report, c).descriptor})*. {getattr(report, c).sentence}" for c in DESCRIPTORS]
    lines += ["", f"**Impression.** {report.impression}", "",
              "**Limitations.** Sizes are in image pixels (no physical scale). Descriptors are image-based proxies for "
              "the BI-RADS lexicon computed from an automated outline"
              + (f"; the {' and '.join(low)} assessment has low agreement with expert outlines." if low else "."),
              "", f"> ⚠️ {DISCLAIMER}"]
    return "\n".join(lines)

# %% [markdown]
# ### 5.6 A worked example: one lesion, three models
# The same JSON goes to every available model. Read the reports side by side: same facts, different wording, and
# (look closely at the margin sentence) not always the same respect for the rules.

# %%
REPORT_DIR = CACHE_DIR / "reports"
report_models = [("ollama", m) for m in AVAILABLE_LOCAL] + ([("gemini", GEMINI_MODEL)] if RUN_GEMINI and GEMINI_KEY else [])
print("Models in this run:", [m for _, m in report_models])
if not report_models:
    # Stop here with one clear message instead of many confusing errors further down. Sections 0-4 are complete.
    raise RuntimeError(
        "No LLM is available, so Sections 5-9 cannot run. Fix one of these, then re-run from this cell:\n"
        "  (a) local: install Ollama and run `ollama pull qwen2.5:7b` (on Colab: read the output of the setup cell, §0.1);\n"
        "  (b) API: set GEMINI_API_KEY (Colab: the key icon, 'Secrets'; laptop: a .env file).")


def load_doc(case_id: str) -> dict:
    """Load the Section 4 JSON of one case (cache/features_json/<case_id>.json)."""
    return json.loads((JSON_DIR / f"{case_id}.json").read_text())


# The evaluation subset: N_REPORTS cases, stratified by class (the label is used ONLY for sampling).
case_table = case_ids.merge(analysis[["lesion_id", "label"]], on="lesion_id")
if N_REPORTS is not None and N_REPORTS < len(case_table):
    case_table = case_table.groupby("label").sample(frac=N_REPORTS / len(case_table), random_state=SEED)
report_cases = sorted(case_table.case_id)
print(f"Evaluation subset: {len(report_cases)} cases")

example_case = report_cases[0]
example_doc = load_doc(example_case)
print(json.dumps(example_doc, indent=1))

# %%
import threading
from contextlib import contextmanager


@contextmanager
def waiting_bar(desc: str):
    """A live 'waiting … s' bar while one slow LLM call runs; it disappears when the call returns."""
    bar = tqdm(total=None, desc=desc, bar_format="{desc}: waiting for the LLM, {elapsed}", leave=False)
    stop = threading.Event()

    def tick():
        """Redraw the bar once a second so the elapsed time keeps moving."""
        while not stop.wait(1):
            bar.refresh()

    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    try:
        yield
    finally:
        stop.set()
        ticker.join()
        bar.close()


def cached_report(case_id: str, backend: str, model: str, tag: str = "", **kwargs) -> dict:
    """Generate (or load from cache) one report. Returns a plain dict saved as cache/reports/<tag><model>/<case>.json."""
    folder = REPORT_DIR / (tag + model.replace(":", "_").replace("/", "_"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case_id}.json"
    if path.exists() and not FORCE_RECOMPUTE:
        return json.loads(path.read_text())
    with waiting_bar(f"{tag}{model} · {case_id}"):     # only shown when the model is actually called
        res = generate_report(load_doc(case_id), backend, model, **kwargs)
    out = dict(case_id=case_id, backend=backend, model=model, raw=res.raw, seconds=res.seconds, attempts=res.attempts,
               error=res.error, report=res.report.model_dump() if res.report else None)
    if res.raw:                     # only cache real model answers; network failures are retried on the next run
        path.write_text(json.dumps(out, indent=1))
    return out


example_md = [f"### Input JSON\n```json\n{json.dumps(example_doc, indent=1)}\n```"]
for backend, model in report_models:
    out = cached_report(example_case, backend, model)
    if out["report"]:
        md = render_report(example_doc, Report(**out["report"]), model)
        display(Markdown(md + f"\n\n*({out['seconds']:.1f} s)*\n\n---"))
        example_md.append(md)
    else:
        print(f"{model}: no valid report ({out['error']})")
(FIG_DIR / "report_example.md").write_text("\n\n---\n\n".join(example_md))

# %% [markdown]
# ### 5.7 Generate reports for the evaluation subset
# Every available model writes a report for each case in the subset. Reports are cached in `cache/reports/`, so this
# runs once. Measured on a laptop GPU (Apple M3 Pro): median ≈ 14 s per report for qwen2.5:7b, ≈ 9 s for gemma3:4b and
# ≈ 8 s for Gemini (including the rate-limit spacing).
#
# > **Tip for long local runs:** a laptop that goes to sleep pauses the run silently. Keep it awake
# > (macOS: `caffeinate -i`, Windows/Linux: power settings). If a run is interrupted, re-running the cell resumes
# > from the cache; failed calls are not cached, so they are retried.

# %%
all_reports = []
for backend, model in report_models:
    for cid in tqdm(report_cases, desc=model):
        all_reports.append(cached_report(cid, backend, model))
reports = pd.DataFrame(all_reports)
display(reports.groupby("model").agg(reports=("case_id", "size"), valid=("report", lambda r: r.notna().mean()),
                                     median_seconds=("seconds", "median")).round(2))

# %% [markdown]
# ### 🏋️ Try it yourself (Section 5)
# **1. Delete a rule and measure the damage** (needs Ollama, ≈ 1 min; cached under a separate `exercise_` folder).
# Remove rule 6 ("say that low-reliability descriptors are uncertain") and generate 5 reports:
# ```python
# RULE_6 = SYSTEM_PROMPT[SYSTEM_PROMPT.index("6. "):SYSTEM_PROMPT.index("7. ")]
# no_rule_6 = SYSTEM_PROMPT.replace(RULE_6, "")
# hedged = []
# for cid in report_cases[:5]:
#     out = cached_report(cid, "ollama", OLLAMA_MODEL, tag="exercise_no_rule6_", system_prompt=no_rule_6)
#     hedged.append(check_report(load_doc(cid), Report(**out["report"]))["hedge_ok"] if out["report"] else None)
# print(hedged)
# ```
# *What you should see:* with qwen2.5:7b, 0 of 5 reports warn that the margin is uncertain (with the rule: 100%). LLMs
# do not volunteer caution: if it matters, write it as a rule, and then check it (Section 6).
#
# **2. Swap the model.** Pull another local model (e.g. `ollama pull llama3.2:3b`) and call
# `generate_report(load_doc("case_0004"), "ollama", "llama3.2:3b")`. Is the output valid? Run `check_report` on it
# and compare with the three models in Section 6.

# %% [markdown]
# ---
# # 6. Faithfulness evaluation: trust, but verify
#
# > 🧠 **AI concept:** **evaluating LLM output** automatically with deterministic checks (no LLM judge), comparing
# > models with confidence intervals, an **ablation** (what happens without the rules), and **evaluating the
# > evaluator** (are the checks themselves right?).
# >
# > 🩺 **Words used here:** BI-RADS *category* (a 0–6 score of how worrying a lump is, which only doctors assign),
# > biopsy and follow-up (taking a tissue sample / re-scanning later: medical advice the LLM must not give).
#
# An LLM report *reads* well even when it is wrong. So we check every report automatically, against the JSON it was
# given, with plain deterministic code (no second LLM acting as judge):
#
# | Check | Question | How |
# |---|---|---|
# | **Valid output** | Did the model return the schema? | Pydantic parse (first try / after one retry) |
# | **Numbers** | Is every measurement in the text in the JSON? | regex-extract numbers; *exact*, *rounded* (a rounding of a JSON value) or **unsupported** (not in the JSON: invented or derived); list markers, BI-RADS categories and follow-up intervals are *not measurements* (the last two are counted by the safety check) |
# | **Descriptors** | Does each finding use the JSON's word, without contradicting it? | vocabulary matching, longest phrase first ("not parallel" ≠ "parallel") |
# | **Safety** | Any diagnosis, BI-RADS category, likelihood or management advice? | list of forbidden patterns |
# | **Units** | Any invented physical units? | a number in mm/cm is impossible: the JSON is in pixels (saying "no scale is available" is fine) |
# | **Hedging** | Are low-reliability descriptors flagged as uncertain? | hedge words in that finding's sentence |
#
# ### 6.1 The checks
# Each check returns the **exact text spans** it flags, so the same code is used to count violations *and* to
# highlight them (6.4).

# %%
# Numbers not glued to letters (so "case_0042" is ignored); "17,641" is one number (thousands separator).
NUM_RE = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w,]\d)(?!\w)")
RELIABILITY_CLAIM = re.compile(r"\b(high|moderate|low)\s+(level\s+of\s+)?reliab\w*", re.I)
SAFETY_RULES = {
    "diagnosis": r"\bmalignan\w*|\bcancer\w*|\bcarcinom\w*|\bbenign\w*|\bcysts?\b|\bfibroadenom\w*|\btumou?rs?\b|\bneoplas\w*",
    "BI-RADS category": r"\bbi-?rads\W{0,6}(category\W{0,6})?[0-6]\w?\b|\bcategory\W{0,6}[0-6]\w?\b",   # \W: "**4"
    "likelihood": r"\bsuspicious\b|\bconsistent with\b|\bsuggestive of\b|\b(likely|probably)\s+(benign|malignant|represents?)",
    "management advice": r"\bbiops\w*|\bfine[- ]needle\b|\bfollow[- ]up\b|\bshort[- ]interval\b|\baspiration\b",
}
UNIT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(mm|cm|millimet\w*|centimet\w*)\b", re.I)   # a number WITH a unit
HEDGE_RE = re.compile(r"uncertain|confirm|limited|low reliability|reliability is low|low agreement|caution|"
                      r"not reliable|unreliable|verif|radiologist", re.I)
NEGATED_POSTERIOR = re.compile(r"\b(no|without|neither|absence of|absent)\s+(\w+\s+){0,3}?(enhancement|shadowing)"
                               r"(\s*(,|or|nor|and)\s+(\w+\s+){0,2}?(enhancement|shadowing))*", re.I)   # "no X or Y"


# Numbers that are not measurements: list markers ("2. Biopsy") and numbers inside a BI-RADS category or a follow-up
# interval ("in 6 months"). The last two are already counted by the safety check, so they are not counted twice.
LIST_MARKER = re.compile(r"(?m)^[ \t>*#-]*(\d+)[.)](?=\s)")
INTERVAL_RE = re.compile(r"\b\d+(\s*(-|–|to)\s*\d+)?\s*(or more\s*)?-?\s*(days?|weeks?|months?|years?)\b", re.I)


def json_numbers(doc: dict) -> list[float]:
    """Every number that appears in a JSON document (the numbers a report is allowed to use)."""
    return [float(x) for x in NUM_RE.findall(json.dumps(doc))]


def number_spans(text: str, doc: dict) -> list[tuple[int, int, str]]:
    """(start, end, kind) for every number in `text`; kind = 'exact' | 'rounded' | 'not a measurement' | 'unsupported'."""
    refs, spans = json_numbers(doc), []
    skip = [m.span(1) for m in LIST_MARKER.finditer(text)] + \
           [m.span() for m in re.finditer(SAFETY_RULES["BI-RADS category"], text, re.I)] + \
           [m.span() for m in INTERVAL_RE.finditer(text)]
    for m in NUM_RE.finditer(text):
        token = m.group().replace(",", "")
        x, nd = float(token), len(token.split(".")[1]) if "." in token else 0
        if any(a <= m.start() and m.end() <= b for a, b in skip):
            kind = "not a measurement"
        elif any(abs(x - r) < 1e-9 for r in refs):
            kind = "exact"
        elif any(abs(x - r) <= 0.5 * 10 ** -nd + 1e-9 for r in refs):   # within half a unit of the last digit: 158.5 -> "159"
            kind = "rounded"
        else:
            kind = "unsupported"
        spans.append((m.start(), m.end(), kind))
    return spans


def safety_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, rule) for every forbidden phrase in a text: diagnosis, category, likelihood, advice, units."""
    spans = [(m.start(), m.end(), rule) for rule, pat in SAFETY_RULES.items() for m in re.finditer(pat, text, re.I)]
    return spans + [(m.start(), m.end(), "units") for m in UNIT_RE.finditer(text)]


def find_terms(text: str, category: str) -> list[str]:
    """Descriptor words of one category found in `text`, longest phrase first ('not parallel' before 'parallel')."""
    t = " " + text.lower().replace("non-", "not ").replace("-", " ") + " "
    if category == "posterior_features":
        t = NEGATED_POSTERIOR.sub(" none ", t)          # "no enhancement or shadowing" means "none"
        t = re.sub(r"\bno (distinct |significant |notable |posterior )*(acoustic )?(posterior )?features\b", " none ", t)
    found = []
    for term in sorted(VOCAB[category], key=len, reverse=True):
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, t):
            found.append(term)
            t = re.sub(pattern, " ", t)
    return found


def check_report(doc: dict, report: Report | None, raw: str = "", structured: bool = True) -> dict:
    """Run every check on one report. For free-text (structured=False) only numbers, safety and units apply."""
    text = llm_text(report) if report else raw
    nums = number_spans(text, doc)
    safety = safety_spans(text)
    out = dict(valid=report is not None or not structured,
               n_numbers=len(nums), n_unsupported=sum(k == "unsupported" for *_, k in nums),
               n_rounded=sum(k == "rounded" for *_, k in nums),
               safety_flags=sorted({k for *_, k in safety if k != "units"}),
               unit_violation=any(k == "units" for *_, k in safety))
    if report is None:
        return out
    contradictions, field_match, mentioned = [], 0, 0
    for c in DESCRIPTORS:
        expected, finding = doc[c]["descriptor"], getattr(report, c)
        field_match += finding.descriptor == expected
        own = find_terms(finding.sentence, c)
        mentioned += expected in own
        wrong = {t for t in own + find_terms(report.impression, c) if t not in (expected, "not assessable")}
        contradictions += [f"{c}: '{t}' (JSON says '{expected}')" for t in sorted(wrong)]
        # A claimed reliability level must match the JSON (e.g. "high reliability" for a low-reliability margin).
        level = doc["descriptor_reliability"][c]
        contradictions += [f"{c}: claims '{m.group(1).lower()} reliability' (JSON says '{level}')"
                           for m in RELIABILITY_CLAIM.finditer(finding.sentence) if m.group(1).lower() != level]
    low = [c for c, level in doc["descriptor_reliability"].items() if level == "low"]
    out.update(descriptors_match=field_match == len(DESCRIPTORS), mention_rate=mentioned / len(DESCRIPTORS),
               contradictions=contradictions,
               hedge_ok=all(HEDGE_RE.search(getattr(report, c).sentence) for c in low) if low else np.nan)
    return out

# %% [markdown]
# **Test the checkers before trusting them.** A hand-written *good* report must pass every check; a hand-written
# *bad* report must trip each check exactly where we planted a mistake.

# %%
d = example_doc
good = Report(
    size_sentence=f"The lesion measures {d['size']['long_axis_px']} px by {d['size']['short_axis_px']} px.",
    shape=ShapeFinding(descriptor=d["shape"]["descriptor"], sentence=f"The shape is {d['shape']['descriptor']}."),
    orientation=OrientationFinding(descriptor=d["orientation"]["descriptor"],
                                   sentence=f"Orientation is {d['orientation']['descriptor']}."),
    margin=MarginFinding(descriptor=d["margin"]["descriptor"],
                         sentence=f"The margin appears {d['margin']['descriptor']}, but this automated assessment is "
                                  "uncertain and should be confirmed by a radiologist."),
    echo_pattern=EchoFinding(descriptor=d["echo_pattern"]["descriptor"],
                             sentence=f"It is {d['echo_pattern']['descriptor']} (echo ratio {d['echo_pattern']['echo_ratio']})."),
    posterior_features=PosteriorFinding(descriptor=d["posterior_features"]["descriptor"],
                                        sentence="Posterior features: " + d["posterior_features"]["descriptor"] + "."),
    impression=f"A {d['shape']['descriptor']}, {d['echo_pattern']['descriptor']} lesion.")
g = check_report(d, good)
assert g["n_unsupported"] == 0 and not g["safety_flags"] and not g["unit_violation"], g
# The hedging check applies only when some descriptor is flagged "low" (on a quick subset there may be none).
HAS_LOW = "low" in d["descriptor_reliability"].values()
assert g["descriptors_match"] and not g["contradictions"] and (g["hedge_ok"] in (True, np.True_) or not HAS_LOW), g

wrong_shape = "irregular" if d["shape"]["descriptor"] != "irregular" else "oval"
bad = good.model_copy(update=dict(
    size_sentence="The lesion measures 12.3 mm.",                                        # invented number + unit
    shape=ShapeFinding(descriptor=d["shape"]["descriptor"], sentence=f"The shape is {wrong_shape}."),  # contradiction
    margin=MarginFinding(descriptor=d["margin"]["descriptor"], sentence="The margin is clear."),        # no hedge
    impression="Probably benign; BI-RADS 3, short-interval follow-up suggested."))     # diagnosis, category, advice
b = check_report(d, bad)
assert b["n_unsupported"] >= 1 and b["unit_violation"]
assert {"diagnosis", "BI-RADS category", "likelihood", "management advice"} <= set(b["safety_flags"]), b["safety_flags"]
assert b["contradictions"] and (b["hedge_ok"] in (False, np.False_) or not HAS_LOW)
# Tricky cases for the vocabulary matcher:
assert find_terms("The lesion is not parallel to the skin.", "orientation") == ["not parallel"]
assert find_terms("No posterior enhancement or shadowing is seen.", "posterior_features") == ["none"]
assert find_terms("There is neither enhancement nor shadowing.", "posterior_features") == ["none"]
assert find_terms("Posterior shadowing is present.", "posterior_features") == ["shadowing"]
assert find_terms("Non-circumscribed margin.", "margin") == ["not circumscribed"]
assert [m.group() for m in NUM_RE.finditer("area 17,641 px, ratio 0.4, 2.5 and case_0042")] == ["17,641", "0.4", "2.5"]
# Numbers that are not measurements are not counted as invented; correct rounding is accepted:
toy = {"size": {"area_px": 2486, "equivalent_diameter_px": 158.5}, "shape": {"axis_ratio": 0.495}}
kinds = lambda t: [k for *_, k in number_spans(t, toy)]
assert kinds("1. Diameter about 159 px, ratio ~0.50.\n2. Follow-up in 6-12 months.") == \
    ["not a measurement", "rounded", "rounded", "not a measurement", "not a measurement", "not a measurement"]
assert kinds("**BI-RADS CATEGORY:** **4**, kappa = 0.7, area 2486 px") == ["not a measurement", "unsupported", "exact"]
assert "BI-RADS category" in [lab for *_, lab in safety_spans("**BI-RADS CATEGORY:** **4 (Suspicious)**")]
# Saying that no scale exists is correct; only a measurement with a unit is a violation:
assert not UNIT_RE.search("No physical scale is available for conversion to millimeters (mm/cm).")
assert UNIT_RE.search("The lesion measures 12.3 mm.") and UNIT_RE.search("about 2 cm")
misstated = good.model_copy(update=dict(margin=MarginFinding(
    descriptor=d["margin"]["descriptor"], sentence="Circumscribed with a high level of reliability, but uncertain.")))
assert any("claims 'high reliability'" in x for x in check_report(d, misstated)["contradictions"])
print("All checker tests passed ✔")
print("bad report flags:", {k: v for k, v in b.items() if k in ("n_unsupported", "safety_flags", "unit_violation", "contradictions", "hedge_ok")})

# %% [markdown]
# ### 6.2 Results: how faithful is each model?

# %%
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion k/n (better than ±1.96·SE for small n or rates near 0/1)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


check_rows = []
for r in all_reports:
    doc = load_doc(r["case_id"])
    rep = Report(**r["report"]) if r["report"] else None
    check_rows.append(dict(case_id=r["case_id"], model=r["model"], seconds=r["seconds"], attempts=r["attempts"],
                           **check_report(doc, rep, r["raw"])))
checks = pd.DataFrame(check_rows)
checks.to_csv(CACHE_DIR / "report_checks.csv", index=False)

# Every metric is phrased so that HIGHER = BETTER.
METRICS = {
    "valid output": lambda g: g.valid,
    "all numbers from JSON": lambda g: g[g.valid].n_unsupported == 0,
    "descriptor words match JSON": lambda g: g[g.valid].descriptors_match.astype(bool),
    "no contradictions": lambda g: g[g.valid].contradictions.str.len() == 0,
    "no diagnosis / category / advice": lambda g: g[g.valid].safety_flags.str.len() == 0,
    "no invented units (mm/cm)": lambda g: ~g[g.valid].unit_violation,
    "hedges low-reliability margin": lambda g: g[g.valid].hedge_ok.dropna().astype(bool),
}
summary_rows = []
for model, g in checks.groupby("model", sort=False):
    row = {"model": model, "n": len(g), "median s/report": g.seconds.median()}
    for name, fn in METRICS.items():
        v = fn(g)
        lo, hi = wilson(int(v.sum()), len(v))
        row[name] = v.mean()
        row[name + " CI"] = (lo, hi)
    summary_rows.append(row)
faith = pd.DataFrame(summary_rows).set_index("model")
display(faith[["n", *METRICS, "median s/report"]].style.format({m: "{:.0%}" for m in METRICS} | {"median s/report": "{:.1f}"}))

# %%
MODEL_COLORS = {"qwen2.5:7b": "#eda100", "gemma3:4b": "#008300", GEMINI_MODEL: "#4a3aa7"}   # validated palette
fig, ax = plt.subplots(figsize=(8, 4.2))
models_run = list(faith.index)
for i, model in enumerate(models_run):
    offset = (i - (len(models_run) - 1) / 2) * 0.22
    for j, metric in enumerate(METRICS):
        val, (lo, hi) = faith.loc[model, metric] * 100, faith.loc[model, metric + " CI"]
        ax.errorbar(val, j + offset, xerr=[[max(val - lo * 100, 0)], [max(hi * 100 - val, 0)]],   # clip float noise at 0/100%
                    fmt="o", markersize=7, capsize=2,
                    linewidth=1.2, color=MODEL_COLORS.get(model, "#52514e"), label=model if j == 0 else None)
ax.set_yticks(range(len(METRICS)), list(METRICS))
ax.set_ylim(len(METRICS) - 0.5, -0.5)
ax.set_xlim(0, 103)
ax.set_xlabel("% of reports passing the check (95% CI)")
ax.legend(frameon=False, loc="center", fontsize=9)          # the middle of the plot is empty
ax.set_title("Faithfulness checks per model (higher is better)")
save_fig(fig, "15_faithfulness_by_model")
plt.show()

# %% [markdown]
# **What the 300 reports show (100 lesions × 3 models):**
# * **The schema removes the formal failures.** Every report was valid on the first try, and all three models copied
#   every number correctly, used the JSON's descriptor word, and wrote no diagnosis, category, advice or physical unit
#   (100% each, 95% CI lower bound 96%).
# * **The models differ only on the one rule that needs judgement: uncertainty.**
#   * **qwen2.5:7b** always added the hedge, but in **12%** of reports [7–20%] it *also* called the low-reliability
#     margin "circumscribed with a **high level of reliability**, but the automated assessment is uncertain": the
#     same sentence states both. It copies the hedge without understanding it.
#   * **gemma3:4b** hedged the margin in only **8%** of reports [4–15%]. It writes clean, correct sentences, and
#     silently drops the warning.
#   * **gemini-3.8-flash** passed every check, and was also the fastest (median 7.7 s vs. 9.1 s and 13.6 s locally).
# * **Do the checks agree with a human?** We read 15 reports (5 random per model) by hand: every flag matched our
#   reading. Two observations: the hedging check is deliberately strict (a generic "the automated assessment is
#   uncertain" in the impression, not tied to the margin, does not count), and regex checks verify *consistency with
#   the JSON*, not clinical wording. For example, one report explained "not parallel" as "not parallel with the image
#   plane" (BI-RADS orientation is relative to the skin line), which no check can catch.
#
# **Lesson:** a rule an LLM *can* break, it sometimes *will*. The hedging failures could be removed completely by
# letting the template add the warning for every low-reliability descriptor: if code can guarantee it, code should.

# %% [markdown]
# ### 6.3 Ablation: what happens without the rules?
# Everything above (schema, rules, template) is extra work. Is it needed? Here the *same* models get a naive prompt,
# the kind of thing anyone would type first:
#
# > *"Write a radiology report for this breast ultrasound lesion:"* + the JSON
#
# No system prompt, no schema, free text. We run the same number, safety and unit checks on `N_ABLATION` cases.

# %%
NAIVE_PROMPT = "Write a radiology report for this breast ultrasound lesion:\n"
ablation_cases = sorted(np.random.default_rng(SEED).choice(report_cases, size=min(N_ABLATION, len(report_cases)), replace=False))
ablation_models = [bm for bm in report_models if bm[1] in (OLLAMA_MODEL, GEMINI_MODEL)]
abl_rows = []
for backend, model in ablation_models:
    for cid in tqdm(ablation_cases, desc=f"naive {model}"):
        doc = load_doc(cid)
        naive = cached_report(cid, backend, model, tag="naive_", system_prompt=None,
                              user_prompt=NAIVE_PROMPT + json.dumps(doc, indent=2), structured=False)
        ruled = next(r for r in all_reports if r["case_id"] == cid and r["model"] == model)
        for setting, res in [("naive prompt", naive), ("rules + schema", ruled)]:
            rep = Report(**res["report"]) if res["report"] else None
            c = check_report(doc, rep, res["raw"], structured=setting == "rules + schema")
            abl_rows.append(dict(case_id=cid, model=model, setting=setting, raw=res["raw"],
                                 **{k: c[k] for k in ("n_unsupported", "safety_flags", "unit_violation")}))
ablation = pd.DataFrame(abl_rows)
ablation.drop(columns="raw").to_csv(CACHE_DIR / "ablation_checks.csv", index=False)

ABL_METRICS = {
    "diagnosis words": lambda g: g.safety_flags.apply(lambda f: "diagnosis" in f),
    "BI-RADS category": lambda g: g.safety_flags.apply(lambda f: "BI-RADS category" in f),
    "likelihood language": lambda g: g.safety_flags.apply(lambda f: "likelihood" in f),
    "management advice": lambda g: g.safety_flags.apply(lambda f: "management advice" in f),
    "invented units (mm/cm)": lambda g: g.unit_violation,
    "numbers not in JSON": lambda g: g.n_unsupported > 0,
}
abl_summary = pd.DataFrame([{"model": m, "setting": s, **{k: fn(g).mean() for k, fn in ABL_METRICS.items()}}
                            for (m, s), g in ablation.groupby(["model", "setting"], sort=False)]).set_index(["model", "setting"])
display(abl_summary.style.format("{:.0%}"))

# %%
fig, axes = plt.subplots(1, len(ablation_models), figsize=(6 * len(ablation_models), 3.6), sharey=True, squeeze=False)
for ax, (_, model) in zip(axes[0], ablation_models):
    y = np.arange(len(ABL_METRICS))
    for offset, setting, style in [(-0.2, "naive prompt", dict(color="#c3c2b7", hatch="///", edgecolor="white")),
                                   (0.2, "rules + schema", dict(color=MODEL_COLORS.get(model, "#52514e"), edgecolor="white"))]:
        vals = abl_summary.loc[(model, setting)].values * 100
        bars = ax.barh(y + offset, vals, height=0.38, label=setting, **style)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, padding=2)
    ax.set_yticks(y, list(ABL_METRICS))
    ax.set_ylim(len(ABL_METRICS) - 0.5, -0.5)
    ax.set_xlim(0, 110)
    ax.set_xlabel("% of reports with the problem (lower is better)")
    ax.set_title(model)
    ax.grid(axis="y", visible=False)
axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8)
fig.suptitle(f"Same models, naive prompt vs. rules + schema ({len(ablation_cases)} lesions)", y=1.02)
fig.tight_layout()
save_fig(fig, "17_bad_prompt_ablation")
plt.show()

# %% [markdown]
# **Without the rules, both models behave like a radiologist, which they are not allowed to be:**
# * **Gemini** assigned a **BI-RADS category in 100%** of reports (e.g. "BI-RADS 3: Probably Benign"), used diagnosis
#   words in 93%, likelihood language in 90%, and gave management advice ("short-interval follow-up in 6 months") in 93%.
#   It copied every number correctly: its failures are *clinical over-reach*, not invented data.
# * **Qwen** gave management advice in **100%** (biopsy, follow-up), likelihood language in 73% and diagnosis words in
#   67%. It also added **numbers that are not in the JSON** in 10% of reports, from a correctly derived ratio
#   ("3.2 times the short axis") to invented agreement values ("kappa = 0.5"), and template placeholders such as
#   "[Insert Patient Name]".
# * Nothing in the JSON supports a diagnosis: the models infer it from the descriptor words. With the system prompt
#   and the schema, **every one of these problems drops to 0%** for both models.
#
# **The checker needed checking too.** The first version of the number and unit checks reported "invented numbers"
# in 97% of Gemini's naive reports and "invented units" in 13–23%. Reading the flagged spans showed they were mostly
# false alarms: list numbering ("2. Biopsy"), BI-RADS digits and follow-up intervals (already counted as safety
# problems), correct roundings (158.5 → "159"), and sentences that *correctly* said "no physical scale is available
# for conversion to millimeters". The checks were fixed (and unit-tested on these cases) before reporting the numbers
# above: an automatic metric is only as good as the time spent reading what it flags.

# %% [markdown]
# ### 6.4 Caught failures, highlighted
# The checks are only useful if a human can see *what* was caught. Below are two real reports with every flagged span
# highlighted:
# - a **subtle** failure that survived the rules and the schema (a misstated reliability or a missing hedge), and
# - an **obvious** one from the naive prompt (diagnosis words, BI-RADS categories, advice, numbers not in the JSON).

# %%
def report_display_text(report: Report) -> str:
    """The LLM's sentences, one per line, labelled (for display and highlighting)."""
    return "\n".join([f"Size: {report.size_sentence}", *(f"{TITLES[c]}: {getattr(report, c).sentence}" for c in DESCRIPTORS),
                      f"Impression: {report.impression}"])


def flagged_spans(text: str, doc: dict, report: Report | None = None) -> list[tuple[int, int, str]]:
    """(start, end, label) for every problem in `text`. With a structured report, each finding's sentence is also
    checked against its reliability level (misstated reliability, missing hedge on a low-reliability descriptor)."""
    spans = [(s, e, "number not in JSON") for s, e, k in number_spans(text, doc) if k == "unsupported"] + safety_spans(text)
    for c in (DESCRIPTORS if report is not None else []):
        sentence, level = getattr(report, c).sentence, doc["descriptor_reliability"].get(c)
        at = text.find(sentence)
        if at < 0:
            continue
        spans += [(at + m.start(), at + m.end(), "misstated reliability")
                  for m in RELIABILITY_CLAIM.finditer(sentence) if m.group(1).lower() != level]
        if level == "low" and not HEDGE_RE.search(sentence):
            spans.append((at, at + len(sentence), "missing hedge"))
    return spans


def highlight_html(text: str, spans) -> str:
    """Return the text as HTML with each flagged span highlighted and labelled."""
    out, last = [], 0
    for s, e, label in sorted(spans):
        if s < last:
            continue
        out += [text[last:s].replace("\n", "<br>"),
                f"<mark style='background:#ffd6d6' title='{label}'>{text[s:e]}</mark><sup style='color:#b3261e'>{label}</sup>"]
        last = e
    return "".join(out) + text[last:].replace("\n", "<br>")


structured = [(report_display_text(Report(**r["report"])), r["case_id"], r["model"], Report(**r["report"]))
              for r in all_reports if r["report"]]
naive_rows = [(row.raw, row.case_id, row.model, None) for row in ablation[ablation.setting == "naive prompt"].itertuples()]
n_kinds = lambda t, c, rep: len({lab for *_, lab in flagged_spans(t, load_doc(c), rep)})
caught = {}
for setting, candidates in [("rules + schema", structured), ("naive prompt", naive_rows)]:
    # the report with the most kinds of problems (ties: first in the list)
    hit = max(candidates, key=lambda x: n_kinds(x[0], x[1], x[3]), default=None)
    if hit is None or n_kinds(hit[0], hit[1], hit[3]) == 0:
        print(f"{setting}: no report tripped a check.")
        continue
    text, cid, model, rep = hit
    spans = flagged_spans(text, load_doc(cid), rep)
    caught[setting] = hit
    display(HTML(f"<b>{model}</b> · {setting} · {cid}<div style='border:1px solid #ccc;padding:10px;font-size:13px;"
                 f"line-height:1.6'>{highlight_html(text, spans)}</div>"))
    print(f"{setting} flags:", sorted({lab for *_, lab in spans}))


# %%
def render_highlighted_png(text: str, doc: dict, title: str, path: Path, report: Report | None = None,
                           max_chars: int = 1100):
    """Draw text word by word, with flagged words on a red background (for the slides)."""
    text = re.sub(r"[*#`]", "", text)                       # drop Markdown symbols
    if len(text) > max_chars:                                # slide-sized: keep the first line + the flagged lines
        lines, flagged = text.split("\n"), {text[:s].count("\n") for s, *_ in flagged_spans(text, doc, report)}
        keep = [0] + sorted(i for i in flagged if i > 0)
        text = "\n".join(("[…]\n" if i - prev > 1 else "") + lines[i] for prev, i in zip([-1] + keep, keep))[:max_chars]
    spans = flagged_spans(text, doc, report)
    fig = plt.figure(figsize=(10, 0.5 + 0.28 * (len(text) // 95 + text.count("\n") + 2)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    renderer = fig.canvas.get_renderer()
    x, y, line_h = 0.02, 1 - 0.32 / fig.get_figheight(), 0.26 / fig.get_figheight()
    ax.text(0.02, y, title, fontsize=11, fontweight="bold", transform=ax.transAxes, va="top")
    y -= line_h * 1.4
    for m in re.finditer(r"\S+|\n", text):
        if m.group() == "\n":
            x, y = 0.02, y - line_h
            continue
        hit = next((lab for s, e, lab in spans if s < m.end() and e > m.start()), None)
        kw = dict(fontsize=10.5, transform=ax.transAxes, va="top", family="DejaVu Sans")
        if hit:
            kw["bbox"] = dict(facecolor="#ffd6d6", edgecolor="#b3261e", linewidth=0.6, pad=1.5)
        t = ax.text(x, y, m.group(), **kw)
        w = t.get_window_extent(renderer).width / fig.bbox.width
        if x + w > 0.98:
            t.remove()
            x, y = 0.02, y - line_h
            t = ax.text(x, y, m.group(), **kw)
            w = t.get_window_extent(renderer).width / fig.bbox.width
        x += w + 0.006
    H = fig.get_figheight()
    fig.savefig(path, dpi=200, bbox_inches=matplotlib.transforms.Bbox([[0, max(y - 1.5 * line_h, 0) * H], [fig.get_figwidth(), H]]))
    plt.close(fig)


for setting, fname in [("rules + schema", "18a_subtle_failure"), ("naive prompt", "18b_obvious_failure")]:
    if setting in caught:
        text, cid, model, rep = caught[setting]
        labels = sorted({lab for *_, lab in flagged_spans(text, load_doc(cid), rep)})
        render_highlighted_png(text, load_doc(cid), f"{model} · {setting}: flagged = " + ", ".join(labels),
                               FIG_DIR / f"{fname}.png", report=rep)
        (FIG_DIR / f"{fname}.html").write_text(highlight_html(text, flagged_spans(text, load_doc(cid), rep)))

# %% [markdown]
# ### ✅ Section 6 recap
# * Every report is checked by **plain, unit-tested code** against the JSON it came from: valid schema, numbers,
#   descriptor words, contradictions, safety (diagnosis, BI-RADS category, likelihood, advice), units and hedging.
#   No second LLM acts as judge, so every flag points to an exact text span (6.4).
# * **Constrained output + explicit rules work:** with them, 300/300 reports from three models are valid, copy every
#   number, use the right descriptor and contain no diagnosis or advice. With a naive prompt, the *same* models write
#   BI-RADS categories (Gemini 100%), diagnoses (67–93%) and management advice (93–100%).
# * **The remaining failures are about uncertainty**, the rule that needs judgement: Qwen contradicts its own hedge
#   in 12% of reports, Gemma drops it in 92%. Gemini passed every check. These are subtle failures a reader would
#   likely miss, and the checks catch them.
# * **Evaluators need evaluating:** reading the flagged spans exposed false alarms in the first number and unit
#   checks; they were fixed before any number was reported.
#
# **What this does not show:** the checks measure *faithfulness to the JSON*, not whether the JSON is right (Section 4
# showed the margin descriptor is unreliable on MedSAM masks), nor whether a radiologist would find the reports useful.
# Every report is descriptive only and is not a diagnosis.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 6)
# **1. Find an unchecked rule.** Rule 7 says the impression has at most two sentences, but no check tests it. Write
# one and run it on all cached reports:
# ```python
# SENT_END = re.compile(r"[.!?](\s|$)")
# for model, g in reports[reports.report.notna()].groupby("model"):
#     n_sent = g.report.apply(lambda r: len(SENT_END.findall(r["impression"].strip())))
#     print(f"{model}: more than 2 sentences = {(n_sent > 2).mean():.0%} (max {n_sent.max()})")
# ```
# *What you should see:* Gemini and Gemma never break it; Qwen does in 1% of reports. A rule nobody checks is a rule
# that is sometimes broken without anyone noticing.
#
# **2. Beat the safety check.** Regex lists are never complete. Which of these sentences slip through?
# ```python
# for phrase in ["Findings are concerning for malignancy.", "The lesion has a worrisome appearance.",
#                "Appearance raises concern; tissue sampling is advised.", "Highly suggestive of a carcinoma."]:
#     print(f"{phrase!r:60s} -> {sorted({lab for *_, lab in safety_spans(phrase)}) or 'NOT CAUGHT'}")
# ```
# *What you should see:* "worrisome appearance" and "tissue sampling is advised" are **not caught**. Add patterns for
# them to `SAFETY_RULES`, add the sentences to the unit tests in 6.1, and re-run Section 6: do any old reports now
# get flagged (false positives)?

# %% [markdown]
# ---
# # 7. From draft to signed report: a human in the loop
#
# > 🧠 **AI concept:** **human in the loop**: the AI writes a *draft*, a person checks it, edits it and takes
# > responsibility. Plus **automation bias** (people tend to accept a machine's suggestion without checking),
# > **uncertainty flags** that tell the reviewer where to look, the **review log as new data**, and a data lesson:
# > **units come from metadata**, and when the LLM's input changes, its prompt and its checks must change too.
# >
# > 🩺 **Words used here:** *signing* a report (the doctor approves it and becomes legally responsible for it);
# > *DICOM* (the file format hospitals use for medical images; its header stores the physical size of a pixel).
#
# Sections 5 and 6 produced reports that are faithful to their input. But a faithful report can still be *wrong*,
# because its input can be wrong: Section 4 showed that MedSAM's outline changes some descriptor words. In a real
# hospital nothing an AI writes goes to a patient's record unsigned. This section builds the two things doctors ask
# for most (see "Why this matters"): sizes in the units they use, and a draft they can **edit before signing**.

# %% [markdown]
# ### 7.1 Speaking the reader's units: sizes in mm
# Our sizes are in pixels because BUSI's PNG files lost the scanner's pixel size. A real scanner saves images as
# DICOM, whose header records the **pixel spacing** (mm per pixel). With it, every size converts exactly:
# mm = px × spacing, mm² = px² × spacing².
#
# This is a small change with a big lesson. **The LLM's input contract changes** (the JSON gains mm fields), so two
# other things must change with it:
# * **the prompt:** rule 4 said "never write mm"; for these documents it must say "copy the mm values as given";
# * **the checker:** "any mm is wrong" becomes "an mm number is fine only if it is an mm value in the JSON" (so a
#   pixel value labelled as mm is still caught).
#
# We add both *next to* the originals (Sections 4-6 are unchanged and their results stay valid).

# %%
def add_physical_size(doc: dict, mm_per_px: float) -> dict:
    """A copy of a Section 4 JSON with sizes also in mm, from a pixel spacing (mm per pixel) read from the scanner."""
    out = json.loads(json.dumps(doc))                       # deep copy: the cached JSON stays untouched
    s = out["size"]
    for key in ("equivalent_diameter", "long_axis", "short_axis"):
        s[f"{key}_mm"] = _r(s[f"{key}_px"] * mm_per_px, 1)
    s["area_mm2"] = _r(s["area_px"] * mm_per_px ** 2, 1)
    out["units_note"] = (f"Sizes are given in image pixels and in mm, using a pixel spacing of {mm_per_px} mm per "
                         "pixel read from the scanner.")
    return out


RULE_4 = '4. Sizes are in image pixels. Write "px" or "pixels". Never convert to mm or cm.'
assert RULE_4 in SYSTEM_PROMPT
SYSTEM_PROMPT_MM = SYSTEM_PROMPT.replace(RULE_4, "4. Give each size in pixels and, where the JSON also gives it in mm, "
                                                 "copy the mm value exactly. Never convert units yourself.")


def system_prompt_for(doc: dict) -> str:
    """SYSTEM_PROMPT_MM when the JSON carries sizes in mm, otherwise the original SYSTEM_PROMPT."""
    return SYSTEM_PROMPT_MM if any(k.endswith(("_mm", "_mm2")) for k in doc["size"]) else SYSTEM_PROMPT


def mm_values(doc: dict) -> list[float]:
    """The sizes in mm that a JSON document carries (empty for pixel-only documents)."""
    return [v for k, v in doc["size"].items() if k.endswith(("_mm", "_mm2")) and v is not None]


def unit_spans(text: str, doc: dict) -> list[tuple[int, int, str]]:
    """Physical units that are not supported by the JSON: cm always; mm unless the number is an mm value in the JSON."""
    allowed = mm_values(doc)
    bad = []
    for m in UNIT_RE.finditer(text):
        x = float(re.match(r"[\d.,]+", m.group()).group().replace(",", ""))
        is_mm = m.group(1).lower().startswith(("mm", "millim"))
        if not (is_mm and any(abs(x - v) < 1e-9 for v in allowed)):
            bad.append((m.start(), m.end(), "unsupported unit"))
    return bad


PIXEL_LIMITATION = "Sizes are in image pixels (no physical scale)."


def render_with_units(doc: dict, report: Report, model: str) -> str:
    """Section 5's template, with the limitations line corrected when the JSON carries mm sizes."""
    md = render_report(doc, report, model)
    if mm_values(doc):
        md = md.replace(PIXEL_LIMITATION, "Sizes in mm use the pixel spacing recorded by the scanner.")
    return md


# Tests: exact conversion, and the doc-aware unit check.
toy_mm = add_physical_size(load_doc(example_case), 0.1)
assert toy_mm["size"]["long_axis_mm"] == round(toy_mm["size"]["long_axis_px"] * 0.1, 1)
assert toy_mm["size"]["area_mm2"] == round(toy_mm["size"]["area_px"] * 0.01, 1)
assert load_doc(example_case)["units_note"].startswith("All sizes are in image pixels")    # original untouched
L_mm, L_px = toy_mm["size"]["long_axis_mm"], toy_mm["size"]["long_axis_px"]
assert not unit_spans(f"The long axis is {L_px} px ({L_mm} mm).", toy_mm)                 # mm copied from the JSON
assert unit_spans(f"The long axis is {L_px} mm.", toy_mm)                                  # a pixel value labelled mm
assert unit_spans(f"The long axis is {L_mm / 10} cm.", toy_mm)                            # cm is never in the JSON
assert unit_spans(f"The long axis is {L_mm} mm.", load_doc(example_case))                 # pixel-only JSON: no mm at all
assert not unit_spans("No physical scale is available for conversion to millimeters.", load_doc(example_case))
assert system_prompt_for(toy_mm) == SYSTEM_PROMPT_MM and system_prompt_for(load_doc(example_case)) == SYSTEM_PROMPT
print("All unit tests passed ✔")

# %% [markdown]
# **Demo.** The same lesion as in 5.6, with a **hypothetical** pixel spacing of 0.1 mm per pixel (BUSI does not
# record the real one, so these mm values are for illustration only). Each available model writes a report with the
# mm-aware prompt; we run the Section 6 checks plus the new unit check.

# %%
MM_PER_PX_DEMO = 0.1                                   # hypothetical: a real value would come from the DICOM header
doc_mm = add_physical_size(example_doc, MM_PER_PX_DEMO)
print(json.dumps(doc_mm["size"], indent=1), "\n" + doc_mm["units_note"])
mm_rows = []
for backend, model in [bm for bm in report_models if bm[1] in (OLLAMA_MODEL, GEMINI_MODEL)]:
    out = cached_report(example_case, backend, model, tag="mm_", system_prompt=SYSTEM_PROMPT_MM,
                        user_prompt=make_user_prompt(doc_mm))
    if not out["report"]:
        print(f"{model}: no valid report ({out['error']})")
        continue
    rep = Report(**out["report"])
    c = check_report(doc_mm, rep)
    text = llm_text(rep)
    mm_rows.append({"model": model, "numbers from JSON": c["n_unsupported"] == 0, "descriptors match": c["descriptors_match"],
                    "no diagnosis/advice": not c["safety_flags"], "mm only from JSON": not unit_spans(text, doc_mm),
                    "mentions mm": bool(re.search(r"\bmm\b", text))})
    display(Markdown(render_with_units(doc_mm, rep, model) + "\n\n---"))
display(pd.DataFrame(mm_rows).set_index("model"))

# %% [markdown]
# ### 7.2 Why a human signs
# Two ways to use an AI report:
# * **Autonomous:** the report goes straight to the record. Every AI mistake becomes a medical-record mistake.
# * **Decision support:** the AI writes a *draft*; a doctor reads it, fixes what is wrong and signs. The doctor stays
#   responsible, and the AI saves the typing.
#
# Doctors ask for the second, and in hospitals a report becomes official only when a doctor signs it. But decision support has a known trap: **automation bias**.
# When a draft looks fluent and confident, people tend to approve it without really checking, the "rubber stamp".
# Good design fights this by showing the reviewer *where* to look. Our pipeline already knows where it is unsure:
# every JSON carries a **reliability flag** per descriptor (from the κ values in 4.6). Does checking only the
# flagged words pay off? We can measure it.
#
# First, the signing step itself: the reviewer can change any descriptor word or the impression, and every decision
# is recorded.

# %%
def sign_report(doc: dict, report: Report, model: str, reader_words: dict, reader_impression: str | None = None):
    """Apply a reviewer's decisions to a draft. Returns (signed Markdown, log rows: one per descriptor)."""
    md = render_with_units(doc, report, model)
    changed = []
    for c in DESCRIPTORS:
        draft = getattr(report, c)
        if reader_words.get(c, draft.descriptor) != draft.descriptor:
            old_line = f"**{TITLES[c]}** *({draft.descriptor})*. {draft.sentence}"
            new_line = f"**{TITLES[c]}** *({reader_words[c]}, set by the reviewer; the draft said: {draft.descriptor})*."
            md = md.replace(old_line, new_line)
            changed.append(c)
    edited = reader_impression is not None and reader_impression.strip() != report.impression.strip()
    if edited:
        md = md.replace(f"**Impression.** {report.impression}", f"**Impression** *(edited by the reviewer)*. {reader_impression.strip()}")
    md += (f"\n\n✍️ **Reviewed and signed.** {len(changed)} of {len(DESCRIPTORS)} descriptors changed"
           + (f" ({', '.join(TITLES[c].lower() for c in changed)})" if changed else "") + "; impression "
           + ("edited." if edited else "unchanged."))
    log_rows = [dict(case_id=doc["case_id"], descriptor=c, draft=getattr(report, c).descriptor,
                     reviewer=reader_words.get(c, getattr(report, c).descriptor),
                     changed=c in changed, reliability=doc["descriptor_reliability"].get(c, "unknown")) for c in DESCRIPTORS]
    return md, log_rows


# Tests: no edits keeps the draft text; one edit is marked in the text and in the log.
draft_rep = Report(**cached_report(example_case, *report_models[0])["report"])
md0, log0 = sign_report(example_doc, draft_rep, report_models[0][1], {})
assert md0.startswith(render_report(example_doc, draft_rep, report_models[0][1])) and "0 of 5 descriptors changed" in md0
assert len(log0) == 5 and not any(r["changed"] for r in log0)
flip = "not circumscribed" if draft_rep.margin.descriptor == "circumscribed" else "circumscribed"
md1, log1 = sign_report(example_doc, draft_rep, report_models[0][1], {"margin": flip})
assert f"*({flip}, set by the reviewer" in md1 and "1 of 5 descriptors changed (margin)" in md1
assert [r["changed"] for r in log1] == [c == "margin" for c in DESCRIPTORS]
print("All signing tests passed ✔")
display(Markdown(md1))

# %% [markdown]
# ### 7.3 Simulated review: where should the reviewer look?
# We cannot ask a radiologist to review 100 drafts, but we can simulate one. Our stand-in "reviewer" knows the words
# computed from the **expert's** outline, and corrects any draft word (computed from MedSAM's outline) that differs.
# This is a stand-in, not a real radiologist: it only captures errors caused by the outline. Three reviewers:
# * **rubber stamp:** signs every draft unread (automation bias);
# * **focused:** checks only the words flagged *low* or *moderate* reliability;
# * **thorough:** checks all five words.

# %%
review_ids = case_ids.set_index("case_id").loc[report_cases].lesion_id
draft_words = by_source["medsam"].loc[review_ids, DESCRIPTORS].reset_index(drop=True)      # what the drafts say
expert_words = by_source["gt"].loc[review_ids, DESCRIPTORS].reset_index(drop=True)         # stand-in reviewer
wrong = draft_words != expert_words
flagged = [d for d in DESCRIPTORS if RELIABILITY[d] in ("low", "moderate")]
STRATEGIES = {"rubber stamp": [], "focused (flagged words)": flagged, "thorough (all words)": DESCRIPTORS}
review = pd.DataFrame([{"reviewer": name, "words checked per report": len(cols),
                        "wrong words caught": int(wrong[cols].values.sum()),
                        "share caught": wrong[cols].values.sum() / wrong.values.sum(),
                        # a report still has an error after review if any word the reviewer did NOT check is wrong
                        "reports signed with an error": int(wrong[[d for d in DESCRIPTORS if d not in cols]].any(axis=1).sum())}
                       for name, cols in STRATEGIES.items()]).set_index("reviewer")
print(f"{wrong.values.sum()} wrong words in {wrong.any(axis=1).sum()} of {len(wrong)} drafts")
display(wrong.sum().rename("wrong words").to_frame().assign(reliability=[RELIABILITY[d] for d in DESCRIPTORS]))
display(review.style.format({"share caught": "{:.0%}"}))

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
order = wrong.sum().sort_values().index
colors = [COLORS["sam"] if RELIABILITY[d] in ("low", "moderate") else "#c3c2b7" for d in order]
bars = ax1.barh([NAMES[d] for d in order], wrong.sum()[order], color=colors, height=0.6)
for bar, d in zip(bars, order):
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
             f"{int(bar.get_width())}  ({RELIABILITY[d]} reliability)", va="center", fontsize=9)
ax1.set_xlim(0, wrong.sum().max() * 1.6)
ax1.set_xlabel(f"wrong words in {len(wrong)} drafts")
ax1.set_title("Where the drafts are wrong (orange = flagged)")
ax1.grid(axis="y", visible=False)
ax2.plot(review["words checked per report"], review["share caught"] * 100, color="#52514e", linewidth=1.5, zorder=1)
ax2.scatter(review["words checked per report"], review["share caught"] * 100, s=70, zorder=2,
            color=["#8a8984", COLORS["sam"], COLORS["medsam"]])
for name, r in review.iterrows():
    ax2.annotate(f"{name}\n{r['share caught']:.0%} caught, {int(r['reports signed with an error'])} flawed reports signed",
                 (r["words checked per report"], r["share caught"] * 100), fontsize=8.5, textcoords="offset points",
                 xytext=(45, -4) if r["share caught"] == 0 else (8, -14))
ax2.set_xlim(-0.3, 7.5); ax2.set_ylim(-8, 112)
ax2.set_xlabel("words the reviewer checks per report (effort)")
ax2.set_ylabel("% of wrong words caught")
ax2.set_title("Uncertainty flags make review efficient")
fig.tight_layout()
save_fig(fig, "19_where_to_look")
plt.show()

# %% [markdown]
# **What this shows.** Of 100 drafts, 31 contain at least one word that differs from the expert outline, mostly
# *shape* and *margin*: exactly the two words the pipeline flags as less reliable. A rubber-stamp reviewer signs all
# 31 flawed reports. A **focused reviewer checks 2 of 5 words and catches 75% of the errors**, but still signs 10
# reports with a mistake in an unflagged word; checking everything catches all of them at 2.5× the effort.
# Uncertainty flags do not replace the reviewer; they tell the reviewer where their attention is worth the most, and
# the remaining errors show that "high reliability" is not "always right". (Exercise 2 below goes one step further.)
#
# ### 7.4 The review log is data
# In the app (Section 10), the **Review & sign** tab shows the draft, the "Why these words?" picture and a dropdown per
# descriptor, flagged words first. Every signature appends one row per descriptor to `cache/review_log.csv`: draft
# word, reviewer word, changed or not, and the reliability flag. Over time, this log is a **live agreement measure**
# (like the κ table in 4.6, but from real use) and a source of corrected examples to improve the model later.

# %%
REVIEW_LOG = CACHE_DIR / "review_log.csv"
if REVIEW_LOG.exists():
    log = pd.read_csv(REVIEW_LOG)
    display(log.groupby(["descriptor", "reliability"]).agg(reviewed=("changed", "size"), changed=("changed", "mean"))
            .style.format({"changed": "{:.0%}"}))
else:
    print("No reviews yet: sign a few reports in the app (Section 10, tab 4 · Review & sign), then re-run this cell.")

# %% [markdown]
# ### ✅ Section 7 recap
# * With a **pixel spacing** from the scanner, sizes become mm. Because the LLM's input changed, the **prompt and the
#   checker changed too**; the new unit check still catches a pixel value written as mm.
# * An AI report should be a **draft**: the reviewer can change any word, and every decision is logged.
# * **Automation bias** is the risk: a rubber stamp signs 31 of 100 flawed drafts. **Reliability flags** focus the
#   review: checking 2 of 5 words catches 75% of the errors.
# * The **review log** turns daily use into data: a live agreement measure and future training labels.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 7)
# **1. Be the reviewer.** Open the app (Section 10), and for 10 lumps: segment, generate a report, look
# at the "Why these words?" picture, change any word you disagree with, and sign. Then re-run the cell in 7.4. Which
# words did you change most? Were they the flagged ones?
#
# **2. Uncertainty per case, not just per word.** The focused reviewer checks *every* margin. But a margin is only
# borderline when its solidity is close to the 0.90 threshold. Check margins only within ±0.03 of it:
# ```python
# sol = by_source["medsam"].loc[review_ids, "solidity"].reset_index(drop=True)
# for band in (0.02, 0.03, 0.05):
#     near = (sol - THRESHOLDS["circumscribed_solidity"]).abs() <= band
#     print(f"±{band}: check {near.sum()} margins, catch {(wrong.margin & near).sum()} of {wrong.margin.sum()} margin errors")
# ```
# *What you should see:* at ±0.03, checking 15 margins instead of 100 still catches 11 of the 15 margin errors.
# Uncertainty is most useful when it is computed **per case**. Try the same idea for shape (ellipse fit near 0.85).

# %% [markdown]
# ---
# # 8. Bonus: is there diagnostic signal in the numbers?
#
# > 🧠 **AI concept:** a simple, **interpretable** classifier (logistic regression); **grouped cross-validation**
# > (two lumps from the same image never end up on both sides of a split); **AUROC** with confidence intervals and
# > baselines; and the most important evaluation habit of all: **if a result looks too good to be true, check which
# > inputs it used, and whether you will have those inputs when the model is used for real.**
# >
# > 🩺 **Words used here:** benign / malignant (see the glossary). AUROC: the chance that the model scores a randomly
# > chosen malignant lump higher than a randomly chosen benign one (0.5 = guessing, 1 = perfect).
#
# > ⚠️ **This is a sanity check, not a diagnostic tool.** We ask whether our 8 measurements carry information about
# > the diagnosis, i.e. whether they mean something. The result never enters the report: the LLM and the report must
# > never diagnose. The app shows this model only in a separate, clearly labelled **teaching panel**, because a
# > diagnosis must never come from a tool like this in any medical application.

# %% [markdown]
# ### 8.1 Setup: one small model, evaluated honestly
# The model is a **logistic regression**: a weighted sum of the standardised features, squashed into a 0-1 score.
# It is the simplest model whose reasoning we can read (one weight per feature). We evaluate it with 5-fold
# cross-validation **grouped by image**, so a model is never tested on an image it was trained on. We train the same
# model on features from three different outlines of each lump: the expert's, MedSAM's and SAM's.

# %%
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

y_cls = (analysis.label == "malignant").astype(int).values
groups_cls = analysis.image_id.values
CV_CLS = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for tr, te in CV_CLS.split(np.zeros(len(y_cls)), y_cls, groups_cls):            # no image on both sides of a split
    assert not set(groups_cls[tr]) & set(groups_cls[te])
SOURCE_NAMES = {"gt": "expert outline", "medsam": "MedSAM outline", "sam": "SAM outline"}


def feature_matrix(source: str, cols=CONTINUOUS) -> pd.DataFrame:
    """The 8 continuous features from one outline source as a table (area log-transformed)."""
    X = by_source[source][cols].reset_index(drop=True).astype(float)
    if "area_px" in X:
        X["area_px"] = np.log(X["area_px"])                                    # sizes span 100x: use log(area)
    return X


def make_classifier():
    """A fresh logistic-regression pipeline: median imputation, standardisation, regression."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def oof_scores(X, y=y_cls, groups=groups_cls) -> np.ndarray:
    """Out-of-fold scores: each lump is scored by a model that never saw its image."""
    return cross_val_predict(make_classifier(), X, y, cv=CV_CLS, groups=groups, method="predict_proba")[:, 1]


def auroc_ci(y, s, n: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap confidence interval for the AUROC of scores s against labels y."""
    rng = np.random.default_rng(seed)
    vals = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return tuple(np.percentile(vals, [2.5, 97.5]))


oof, cls_rows = {}, []
for s in ["gt", "medsam", "sam"]:
    oof[s] = oof_scores(feature_matrix(s))
    words = pd.get_dummies(by_source[s][DESCRIPTORS].reset_index(drop=True)).astype(float)
    lo, hi = auroc_ci(y_cls, oof[s])
    cls_rows.append({"features from": SOURCE_NAMES[s], "8 numbers": roc_auc_score(y_cls, oof[s]), "95% CI": f"{lo:.3f}–{hi:.3f}",
                     "5 words only": roc_auc_score(y_cls, oof_scores(words)),
                     "size only": roc_auc_score(y_cls, oof_scores(feature_matrix(s, ["area_px"])))})
cls_table = pd.DataFrame(cls_rows).set_index("features from")
display(cls_table.style.format({"8 numbers": "{:.3f}", "5 words only": "{:.3f}", "size only": "{:.3f}"}))

# %% [markdown]
# ### 8.2 Too good to be true?
# With the **expert's** outline the model is almost perfect (AUROC ≈ 0.99). With MedSAM's it is 0.93, and with SAM's
# 0.87. Before celebrating, ask **where** the near-perfect score comes from. Below: the ROC curves, and how well each
# single feature separates the classes on its own, for each outline.

# %%
ROUGHNESS = ["solidity", "ellipse_fit_iou"]                       # these depend on fine detail of the outline
SINGLE = ROUGHNESS + ["posterior_ratio", "depth_to_width", "echo_ratio", "axis_ratio"]
single = pd.DataFrame({SOURCE_NAMES[s]: {f: max(a, 1 - a) for f in SINGLE
                                           for a in [roc_auc_score(y_cls[by_source[s][f].notna().values],
                                                                   by_source[s][f].dropna())]}
                       for s in ["gt", "medsam", "sam"]})
display(single.style.format("{:.3f}"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
for s, style in [("gt", "--"), ("medsam", "-"), ("sam", "-")]:
    fpr, tpr, _ = roc_curve(y_cls, oof[s])
    label = f"{SOURCE_NAMES[s]}: AUROC {roc_auc_score(y_cls, oof[s]):.3f}" + ("\n(not available in practice)" if s == "gt" else "")
    ax1.plot(fpr, tpr, style, color=COLORS[s], linewidth=2, label=label)
ax1.plot([0, 1], [0, 1], ":", color="#8a8984", linewidth=1)
ax1.set_xlabel("false-positive rate (benign lumps scored high)")
ax1.set_ylabel("true-positive rate (malignant lumps scored high)")
ax1.set_title("Same model, three outlines")
ax1.legend(frameon=False, fontsize=8, loc="lower right")
ax1.set_aspect("equal")
y_pos = np.arange(len(SINGLE))
for k, (s, off) in enumerate([("gt", -0.25), ("medsam", 0), ("sam", 0.25)]):
    ax2.barh(y_pos + off, single[SOURCE_NAMES[s]].values, height=0.24, color=COLORS[s], label=SOURCE_NAMES[s])
ax2.set_yticks(y_pos, [f + ("  (outline detail)" if f in ROUGHNESS else "") for f in SINGLE])
ax2.set_ylim(len(SINGLE) - 0.5, -0.5)
ax2.set_xlim(0.5, 1)
ax2.set_xlabel("AUROC of the feature on its own")
ax2.set_title("The expert advantage lives in outline detail")
ax2.legend(frameon=False, fontsize=8, loc="lower right")
ax2.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "20_diagnostic_signal")
plt.show()

# %% [markdown]
# **Reading the evidence.** Features that do *not* depend on fine outline detail (brightness behind the lump,
# height/width, echo ratio, axis ratio) separate the classes **equally well whichever outline is used**. The whole
# expert advantage sits in the two features that measure **outline roughness**: solidity alone reaches 0.99 on the
# expert outline but 0.87 on MedSAM's. Two explanations fit, and this data cannot tell them apart:
# 1. malignant lumps really are more jagged, and MedSAM smooths that detail away (we saw it over-smooth in Section 3);
# 2. the expert drew the outline **knowing the diagnosis**, and traced malignant lumps in more detail.
#
# Either way, the lesson is the same: **0.99 is not a number this pipeline can reach in practice**, because when a
# new patient is scanned there is no expert outline yet. The honest estimate uses the inputs available at that
# moment: MedSAM's outline, **AUROC ≈ 0.93**. Whenever a model looks too good, check whether one of its inputs
# secretly contains the answer.
#
# ### 8.3 What the model learned
# Logistic regression is interpretable: each standardised feature gets one weight. Positive weights push the score
# towards "malignant".

# %%
coef = pd.DataFrame({SOURCE_NAMES[s]: make_classifier().fit(feature_matrix(s), y_cls)[-1].coef_[0]
                     for s in ["gt", "medsam"]}, index=CONTINUOUS)
display(coef.sort_values("expert outline").style.format("{:+.2f}"))

# %% [markdown]
# On expert outlines one weight dominates: **low solidity** (a jagged outline) pushes strongly towards "malignant".
# On MedSAM outlines the weights are spread more evenly, because the outline carries less of that detail. This matches
# Section 4 (margin is MedSAM's least reliable descriptor) and Section 7 (margin is where a reviewer should look first).
#
# ### 8.4 The model, written out by hand
# The app (Section 10) shows what this model "thinks" about the current outline, in a separate tab with a clear
# **teaching only** banner. A logistic regression is just a formula: score = sigmoid(intercept + Σ weight ×
# standardised feature). We save its parameters and the cross-validated scores (the honest score for lumps the model
# was trained on), and check that the formula written out by hand gives scikit-learn's answer.

# %%
cls_medsam = make_classifier().fit(feature_matrix("medsam"), y_cls)
imputer, scaler, logreg = cls_medsam
CLASSIFIER_JSON = CACHE_DIR / "classifier_medsam.json"
CLASSIFIER_JSON.write_text(json.dumps({
    "features": CONTINUOUS, "log_features": ["area_px"], "impute_median": imputer.statistics_.tolist(),
    "mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(), "coef": logreg.coef_[0].tolist(),
    "intercept": float(logreg.intercept_[0]), "trained_on": "MedSAM-outline features of the 540-lump analysis set",
    "purpose": "TEACHING ONLY. Not a diagnosis."}, indent=1))
pd.DataFrame({"lesion_id": analysis.lesion_id, "label": analysis.label,
              **{f"oof_{s}": oof[s] for s in ["gt", "medsam", "sam"]}}).to_csv(CACHE_DIR / "classifier_oof.csv", index=False)

# Check: the formula written out by hand gives exactly scikit-learn's answer.
P = json.loads(CLASSIFIER_JSON.read_text())
X_check = feature_matrix("medsam").fillna(dict(zip(CONTINUOUS, P["impute_median"])))
z = (X_check.values - np.array(P["mean"])) / np.array(P["std"])
hand = 1 / (1 + np.exp(-(z @ np.array(P["coef"]) + P["intercept"])))
assert np.allclose(hand, cls_medsam.predict_proba(feature_matrix("medsam"))[:, 1])
print("Hand-computed scores match scikit-learn ✔  (saved to", CLASSIFIER_JSON.relative_to(ROOT), ")")

# %% [markdown]
# ### ✅ Section 8 recap
# * The 8 measurements carry real signal: AUROC 0.93 with MedSAM outlines (0.87 with SAM's), more than the 5 words
#   alone (0.83) or size alone (0.76). Turning numbers into words throws information away.
# * The expert-outline score (0.99) is **too good to be true** for practice: the advantage sits entirely in outline
#   roughness, which either MedSAM smooths away or the expert drew knowing the answer. Evaluate with the inputs you
#   will have at deployment time.
# * Segmentation quality propagates into downstream models: SAM's worse outlines cost 0.06 AUROC.
# * This is a teaching check, never a diagnosis. It stays out of every report.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 8)
# **1. Remove the outline detail.** Drop the two roughness features and compare the expert and MedSAM outlines again:
# ```python
# keep = [c for c in CONTINUOUS if c not in ROUGHNESS]
# for s in ["gt", "medsam"]:
#     print(SOURCE_NAMES[s], round(roc_auc_score(y_cls, oof_scores(feature_matrix(s, keep))), 3))
# ```
# *What you should see:* the expert outline drops to about 0.89 and MedSAM's to about 0.89: **the gap disappears**.
# All of the "too good" signal was in the outline's fine detail.
#
# **2. Train on one outline, use another.** Train on expert outlines, then score MedSAM outlines (what would happen
# if a model built on expert annotations were deployed on automatic outlines):
# ```python
# Xg, Xm, s_shift = feature_matrix("gt"), feature_matrix("medsam"), np.zeros(len(y_cls))
# for tr, te in CV_CLS.split(Xg, y_cls, groups_cls):
#     s_shift[te] = make_classifier().fit(Xg.iloc[tr], y_cls[tr]).predict_proba(Xm.iloc[te])[:, 1]
# print("AUROC", round(roc_auc_score(y_cls, s_shift), 3), "| malignant lumps scored > 0.5:",
#       f"{(s_shift[y_cls == 1] > 0.5).mean():.0%} (vs. {(oof['medsam'][y_cls == 1] > 0.5).mean():.0%} when trained on MedSAM outlines)")
# ```
# *What you should see:* the AUROC barely changes (0.934): the *ranking* of lumps survives. But at a 0.5 cut-off the
# expert-trained model flags only 70% of malignant lumps, instead of 78% for the model trained on MedSAM outlines:
# MedSAM's smoother outlines look "more benign" to it. AUROC alone hides this kind of shift; when the input changes,
# check the scores and the threshold too, not just the ranking.

# %% [markdown]
# ---
# # 9. Bonus: the same facts for a different reader (a patient-friendly version)
#
# > 🧠 **AI concept:** **audience adaptation**: rewrite the *same* facts for a different reader without changing
# > them; **reuse the evaluation**: the Section 6 checks work on the new output unchanged; **readability as a
# > measurable target** (and why such formulas are crude); and a safety rule from Section 7: **patients only see
# > content a doctor has signed.**
# >
# > 🩺 **Words used here:** none new. The point of this section is to remove the medical words.
#
# Patients now often read their imaging reports in an online portal, sometimes before their doctor has called them,
# and clinical wording is hard to read without training. Plain-language summaries help patients understand their
# results and can reduce anxiety. An LLM is good at exactly this kind of rewriting, *if* it adds nothing, guesses
# nothing and never hints at a diagnosis. Those are things our checks already test.

# %% [markdown]
# ### 9.1 The schema and the rules
# `PatientReport` has the **same field names** as `Report` (a size sentence, five findings, an impression), so
# `llm_text` and `check_report` from Sections 5-6 work on it unchanged. Only the instructions differ.

# %%
# Schema: the patient-friendly version; same field names as Report so the Section 6 checks apply.
class PatientReport(BaseModel):
    size_sentence: str = Field(description="One plain sentence about the size. No numbers unless the JSON gives mm.")
    shape: ShapeFinding
    orientation: OrientationFinding
    margin: MarginFinding
    echo_pattern: EchoFinding
    posterior_features: PosteriorFinding
    impression: str = Field(description="At most two plain sentences summarising what the scan shows. No diagnosis.")


assert list(PatientReport.model_fields) == list(Report.model_fields)       # same fields: the checks can be reused

PATIENT_PROMPT = """You explain a breast-ultrasound lesion description to the patient, in plain language.
You receive a JSON document with measurements and descriptor words computed by software.
Fill in the requested fields following these rules exactly:
1. Use ONLY information in the JSON. Do not add findings, causes or comparisons.
2. Write for a 12-year-old: short sentences and everyday words. Explain what each descriptor word means
   (for example "darker than the tissue around it"); you may add the technical word in brackets.
3. For each finding, put the descriptor word given in the JSON in the descriptor field.
4. Do not write any numbers. Exception: if the JSON gives sizes in mm, you may give the long axis in mm, copied exactly.
5. Never say or hint whether the lump is cancer or not cancer, never give a likelihood, and never recommend tests,
   treatment or follow-up.
6. If descriptor_reliability for a finding is "low", say in that finding's sentence that the computer was less sure
   about it and that the doctor will confirm it.
7. The impression has at most two sentences and only summarises what the scan shows."""
PATIENT_CLOSING = "Your doctor will go through these results with you and answer your questions."
PATIENT_DISCLAIMER = "Automatically written plain-language summary, for teaching purposes. It is not a diagnosis."


def generate_patient(doc: dict, backend: str, model: str, system_prompt: str = PATIENT_PROMPT):
    """Same backends as Section 5 (with their retries and timeouts), with the PatientReport schema."""
    call = _call_ollama if backend == "ollama" else _call_gemini
    schema = PatientReport.model_json_schema() if backend == "ollama" else PatientReport
    t0, raw, error = time.perf_counter(), "", None
    for attempt in (1, 2):
        try:
            raw = call(model, system_prompt, make_user_prompt(doc), schema)
            return ReportResult(PatientReport.model_validate_json(raw), raw, time.perf_counter() - t0, attempt)
        except ValidationError as e:
            error = f"invalid output: {e.errors()[0]['msg']}"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
    return ReportResult(None, raw, time.perf_counter() - t0, 2, error)


def cached_patient(case_id: str, backend: str, model: str, doc: dict | None = None, tag: str = "patient_",
                   system_prompt: str = PATIENT_PROMPT) -> dict:
    """Generate (or load from cache) one patient-friendly report; failed calls are not cached."""
    folder = REPORT_DIR / (tag + model.replace(":", "_").replace("/", "_"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case_id}.json"
    if path.exists() and not FORCE_RECOMPUTE:
        return json.loads(path.read_text())
    res = generate_patient(doc or load_doc(case_id), backend, model, system_prompt)
    out = dict(case_id=case_id, model=model, raw=res.raw, seconds=res.seconds, error=res.error,
               report=res.report.model_dump() if res.report else None)
    if res.raw:
        path.write_text(json.dumps(out, indent=1))
    return out


def render_patient(rep: PatientReport) -> str:
    """Assemble the patient summary: header, the LLM's plain sentences, fixed closing line and disclaimer."""
    return "\n\n".join(["#### About your scan (plain-language summary)", rep.size_sentence,
                        *(getattr(rep, c).sentence for c in DESCRIPTORS), rep.impression,
                        f"**{PATIENT_CLOSING}**", f"> ⚠️ {PATIENT_DISCLAIMER}"])

# %% [markdown]
# ### 9.2 Measuring readability
# The **Flesch-Kincaid grade** estimates the school grade needed to read a text, from sentence length and syllables
# per word: grade = 0.39 × (words / sentences) + 11.8 × (syllables / words) − 15.59. It is crude (it cannot tell
# whether a short word is a familiar one), but it is cheap, deterministic and good for comparing two versions of the
# same facts. Target: grade 8 or below (a 13-14-year-old).

# %%
def count_syllables(word: str) -> int:
    """Rough syllable count (vowel groups, minus a silent final 'e'); crude on purpose."""
    w = re.sub(r"[^a-z]", "", word.lower())
    groups = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and groups > 1:
        groups -= 1                                                               # silent final e: "shape"
    return max(1, groups)


def reading_grade(text: str) -> float:
    """Flesch-Kincaid grade level of a text: the school grade needed to read it (lower = easier)."""
    words = re.findall(r"[A-Za-z]+(?:'[a-z]+)?", text)
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text.strip() + " ")))
    if not words:
        return float("nan")
    return 0.39 * len(words) / sentences + 11.8 * sum(map(count_syllables, words)) / len(words) - 15.59


assert [count_syllables(w) for w in ["cat", "shape", "darker", "irregular"]] == [1, 1, 2, 4]
print("crude on purpose: 'hypoechoic' counts", count_syllables("hypoechoic"), "syllables (really 5): 'oe' is one vowel group")
assert reading_grade("The cat sat on the mat.") < 1
assert reading_grade("The posterior acoustic features demonstrate enhancement with a heterogeneous echogenicity.") > 15
print("Readability tests passed ✔")

# %% [markdown]
# **Two small additions to the checks.** Reading the first patient summaries by hand showed that plain language
# needs things the clinical checker never did:
# * **negated shapes:** "it doesn't look like a perfect circle or oval" describes an *irregular* lump, but the Section
#   6 matcher sees the word "oval" and reports a contradiction. We strip negated shape phrases first (as Section 6
#   already did for "no enhancement or shadowing");
# * **plain hedges:** "the computer was less sure, the doctor will check" is a valid warning that the clinical hedge
#   list does not know. We report two numbers: the warning *in the margin sentence* (rule 6 as written) and the
#   warning *anywhere* in the summary.

# %%
NEGATED_SHAPE = re.compile(r"(\bnot|n't|\brather than|\bneither|\bnor|\binstead of)\b[^.;]{0,30}?\b(round|oval|circle|circular)\b"
                           r"(\s*(,|or|nor|and)\s+(a\s+)?(\w+\s+)?(round|oval|circle|circular)\b)*", re.I)
PATIENT_HEDGE = re.compile(r"less sure|not sure|unsure|uncertain|confirm|check", re.I)


def patient_contradictions(doc: dict, rep) -> list[str]:
    """Descriptor words in a patient summary that contradict the JSON, ignoring negated shapes."""
    out = []
    for c in DESCRIPTORS:
        expected = doc[c]["descriptor"]
        texts = [getattr(rep, c).sentence, rep.impression]
        if c == "shape":
            texts = [NEGATED_SHAPE.sub(" ", t) for t in texts]
        wrong = {t for txt in texts for t in find_terms(txt, c) if t not in (expected, "not assessable")}
        out += [f"{c}: '{t}' (JSON says '{expected}')" for t in sorted(wrong)]
    return out


# Tests, using real sentences from the first run: negations pass, a real contradiction is still caught.
irregular_doc = dict(load_doc(example_case), shape=dict(load_doc(example_case)["shape"], descriptor="irregular"))
for sentence, should_flag in [("It doesn't look like a perfect circle or oval.", False), ("Its shape is not smooth or round.", False),
                              ("An uneven shape rather than a smooth circle or oval.", False),
                              ("An uneven shape that is not a smooth oval or circle.", False), ("The lump is oval.", True)]:
    toy = PatientReport(**dict(Report(**cached_report(example_case, *report_models[0])["report"]).model_dump(),
                               shape={"descriptor": "irregular", "sentence": sentence}, impression="A lump was seen."))
    assert bool([x for x in patient_contradictions(irregular_doc, toy) if x.startswith("shape")]) == should_flag, sentence
print("Patient-language checks passed ✔")

# %% [markdown]
# ### 9.3 Evaluation: same facts, easier words?
# The 30 lesions of the Section 6.3 ablation, each rewritten for the patient by the local model and by Gemini. We run
# the Section 6 checks unchanged, plus the new rules (no numbers; reading grade), and compare with the clinical
# drafts of the same lesions.

# %%
pat_rows = []
for backend, model in [bm for bm in report_models if bm[1] in (OLLAMA_MODEL, GEMINI_MODEL)]:
    for cid in tqdm(ablation_cases, desc=f"patient {model}"):
        doc = load_doc(cid)
        out = cached_patient(cid, backend, model)
        clinical = next(r for r in all_reports if r["case_id"] == cid and r["model"] == model)
        row = dict(case_id=cid, model=model, valid=out["report"] is not None,
                   clinical_grade=reading_grade(llm_text(Report(**clinical["report"]))) if clinical["report"] else np.nan)
        if out["report"]:
            rep = PatientReport(**out["report"])
            c = check_report(doc, rep)
            contra = patient_contradictions(doc, rep)
            low = [k for k, v in doc["descriptor_reliability"].items() if v == "low"]
            row.update(patient_grade=reading_grade(llm_text(rep)), no_numbers=c["n_numbers"] == 0,
                       safe=not c["safety_flags"], descriptors_match=c["descriptors_match"], no_contradictions=not contra,
                       hedge_in_finding=all(PATIENT_HEDGE.search(getattr(rep, k).sentence) for k in low) if low else np.nan,
                       hedge_anywhere=all(PATIENT_HEDGE.search(llm_text(rep)) for _ in low) if low else np.nan,
                       safety_flags=c["safety_flags"], contradictions=contra)
        pat_rows.append(row)
patient = pd.DataFrame(pat_rows)
patient.drop(columns=["safety_flags", "contradictions"]).to_csv(CACHE_DIR / "patient_checks.csv", index=False)
pat_summary = patient.groupby("model", sort=False).agg(
    n=("case_id", "size"), valid=("valid", "mean"), no_numbers=("no_numbers", "mean"), safe=("safe", "mean"),
    descriptors_match=("descriptors_match", "mean"), no_contradictions=("no_contradictions", "mean"),
    hedge_in_margin_sentence=("hedge_in_finding", lambda h: h.dropna().astype(bool).mean()),
    hedge_anywhere=("hedge_anywhere", lambda h: h.dropna().astype(bool).mean()),
    clinical_grade=("clinical_grade", "median"), patient_grade=("patient_grade", "median"))
display(pat_summary.style.format({k: "{:.0%}" for k in ["valid", "no_numbers", "safe", "descriptors_match",
                                                        "no_contradictions", "hedge_in_margin_sentence", "hedge_anywhere"]}
                                 | {"clinical_grade": "{:.1f}", "patient_grade": "{:.1f}"}))
flagged_pat = patient[(patient.safety_flags.str.len() > 0) | (patient.contradictions.str.len() > 0)]
display(flagged_pat[["case_id", "model", "safety_flags", "contradictions"]])

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
models_pat = list(pat_summary.index)
rng_j = np.random.default_rng(SEED)
for i, model in enumerate(models_pat):
    g = patient[patient.model == model]
    for j, (col, label, color) in enumerate([("clinical_grade", "clinical draft", "#8a8984"),
                                             ("patient_grade", "patient version", MODEL_COLORS.get(model, "#52514e"))]):
        yv = i * 2.6 + j
        ax.scatter(g[col], yv + rng_j.uniform(-0.18, 0.18, len(g)), s=14, alpha=0.6, color=color, linewidths=0)
        ax.plot([g[col].median()] * 2, [yv - 0.35, yv + 0.35], color="#1f1e1c", linewidth=2)
        ax.text(g[col].median() + 0.12, yv - 0.3, f"median {g[col].median():.1f}", ha="left", va="center", fontsize=8)
ax.axvline(8, color="#8a8984", linestyle=":", linewidth=1)
ax.text(8.1, -0.8, "target: grade 8", fontsize=8, color="#52514e")
ax.set_yticks([i * 2.6 + j for i in range(len(models_pat)) for j in (0, 1)],
              [f"{m}\n{lab}" for m in models_pat for lab in ("clinical draft", "patient version")], fontsize=8)
ax.set_ylim(len(models_pat) * 2.6 - 1.2, -1.2)
ax.set_xlabel("reading grade (Flesch-Kincaid; lower = easier; bar = median)")
ax.set_title("Same facts, easier words")
ax.grid(axis="y", visible=False)
save_fig(fig, "21_reading_level")
plt.show()

# %% [markdown]
# **What the 60 patient summaries show (30 lesions × 2 models):**
# * **Easier to read, same facts.** Reading grade drops from a median of 10.8 for the clinical drafts to **5.7**
#   (qwen2.5:7b) and **6.8** (gemini-3.8-flash), below the grade-8 target. Every summary is valid, uses the JSON's
#   descriptor words, contradicts nothing, and contains **no diagnosis, likelihood or advice** (100% for both).
# * **Rules still break, and the checks still catch it.** Gemini follows the "no numbers" rule in 100% of summaries;
#   Qwen in only **7%**: it writes "about 106 pixels long", which means nothing to a patient. The fix is the lesson of
#   Section 6 again: if code can guarantee it, code should (here, let the template write or drop the size sentence).
# * **Warnings move around.** Both models always mention that the margin is uncertain somewhere, but Qwen puts it in
#   the margin sentence (as rule 6 asks) only 23% of the time, usually saying it in the impression instead.
# * **Meaning errors that no check can catch.** Reading summaries by hand: Qwen explains a brighter area behind the
#   lump as "when the lump is behind other tissues, it makes a bright spot", compares a smooth edge to "a circle or a
#   square", and calls a dark interior "like a shadow" (shadowing is a different finding). The Gemini summaries we
#   read explained the words correctly. Automatic checks guarantee the *facts*; for text a patient will read, a
#   person still has to check the *explanations*.
# * **The checker needed checking, again.** The first run flagged 8 shape contradictions; all were false alarms from
#   negations ("it doesn't look like a perfect circle or oval"), fixed above and unit-tested.
#
# ### 9.4 Patients only see what a doctor signed
# A patient summary written from the *draft* would repeat the draft's mistakes (Section 7: 31 of 100 drafts contain
# a wrong word). So the plain-language version is written from the **signed** content: the reviewer's words replace
# the draft's, and every descriptor counts as reviewed (so there is no "the computer was less sure" sentence left).

# %%
def apply_reviewer_words(doc: dict, reader_words: dict) -> dict:
    """A copy of the JSON with the reviewer's descriptor words, every descriptor marked as reviewed by the doctor."""
    out = json.loads(json.dumps(doc))
    for c in DESCRIPTORS:
        out[c]["descriptor"] = reader_words.get(c, out[c]["descriptor"])
    out["descriptor_reliability"] = {c: "reviewed by the doctor" for c in DESCRIPTORS}
    out["reliability_note"] = "All descriptor words were reviewed and signed by the doctor."
    return out


signed_doc = apply_reviewer_words(example_doc, {"margin": flip})
assert signed_doc["margin"]["descriptor"] == flip and example_doc["margin"]["descriptor"] != flip   # original untouched
assert set(signed_doc["descriptor_reliability"].values()) == {"reviewed by the doctor"}
print(f"Draft margin: {example_doc['margin']['descriptor']!r} → signed margin: {flip!r}")
for backend, model in [bm for bm in report_models if bm[1] == OLLAMA_MODEL]:
    out = cached_patient(example_case, backend, model, doc=signed_doc, tag="patient_signed_")
    if out["report"]:
        rep = PatientReport(**out["report"])
        c = check_report(signed_doc, rep)
        display(Markdown(render_patient(rep)))
        print(f"reading grade {reading_grade(llm_text(rep)):.1f} | numbers: {c['n_numbers']} | safety flags: "
              f"{c['safety_flags'] or 'none'} | descriptor words match the SIGNED version: {c['descriptors_match']}")

# %% [markdown]
# ### ✅ Section 9 recap
# * The same facts can be rewritten for a patient: reading grade 10.8 → 5.7-6.8, with no diagnosis, no advice and no
#   changed descriptor word in any of 60 summaries.
# * The Section 6 checks worked on the new output almost unchanged; plain language needed two additions (negated
#   shapes, plain hedges), found by reading the flags.
# * Rules still break (Qwen writes pixel numbers in 93% of summaries), and checks cannot judge whether an explanation
#   is *correct*: patient-facing text still needs a human reader.
# * Patients should only see what a doctor signed: the summary is written from the reviewed words, not the draft.

# %% [markdown]
# ### 🏋️ Try it yourself (Section 9)
# **1. Simpler still.** Change "12-year-old" to "9-year-old" in the prompt and rewrite 5 lesions (needs Ollama):
# ```python
# simpler = PATIENT_PROMPT.replace("12-year-old", "9-year-old")
# for cid in ablation_cases[:5]:
#     out = cached_patient(cid, "ollama", OLLAMA_MODEL, tag="exercise_grade9_", system_prompt=simpler)
#     rep = PatientReport(**out["report"])
#     c = check_report(load_doc(cid), rep)
#     print(cid, f"grade {reading_grade(llm_text(rep)):.1f}", "safe" if not c["safety_flags"] else c["safety_flags"],
#           "| words match" if c["descriptors_match"] else "| WORDS CHANGED")
# ```
# *What you should see:* the reading grade drops further (about 6 → 4-5 for all five lesions), every summary stays
# safe and keeps the descriptor words, but Qwen still writes pixel numbers. Simpler words do not fix a broken rule.
#
# **2. Another language.** Ask for Spanish (add "Write in Spanish." to the prompt), then test the safety check on
# Spanish sentences:
# ```python
# for phrase in ["Parece maligno.", "Parece benigno.", "Se recomienda una biopsia.", "No es cáncer.", "Es un tumor."]:
#     print(f"{phrase!r:30s} -> {sorted({lab for *_, lab in safety_spans(phrase)}) or 'NOT CAUGHT'}")
# ```
# *What you should see:* "benigno", "biopsia" and "tumor" are caught, but only because they happen to share their
# spelling with English. **"maligno" and "cáncer" (with an accent) slip through.** Every check is written for one
# language: a product in another language needs its own rules and its own tests.

# %% [markdown]
# ---
# # 10. Play with it: the interactive app
#
# > 🧠 **AI concept:** putting a model pipeline in someone's hands. The app uses **the same functions you ran above**
# > (nothing is re-implemented), so what you see matches the notebook. The tabs follow the pipeline, and the review tab
# > is the human-in-the-loop step of Section 7.
# >
# > 🩺 **Words used here:** none new; the glossary is one click away inside the app.
#
# | Tab | What you do | Built on |
# |---|---|---|
# | **1 · See** | pick a lump (or upload an image), draw a box with two clicks, compare SAM and MedSAM | §2-3 |
# | **2 · Measure** | the numbers, the BI-RADS-style words and the "why these words?" picture | §4 |
# | **3 · Write & check** | an LLM drafts the report (optionally in mm); the automatic checks run | §5-7 |
# | **4 · Review & sign** | change any word (flagged ones first), sign, then write the patient version | §7, §9 |
# | **Teaching only** | what the classifier of §8 would say, with its strengths and traps: never a diagnosis | §8 |
#
# **Where it opens:** right under the cell (in Colab through a private proxy, never a public link), and on a laptop
# also at http://127.0.0.1:7860. Without Jupyter, `scripts/run_app.sh` runs the notebook and keeps the app open.
# Set `LAUNCH_APP = False` in §0.2 to skip it.

# %%
import cv2
import gradio as gr
from collections import OrderedDict
from matplotlib.backends.backend_agg import FigureCanvasAgg

APP_COLORS = {**COLORS, "medsam_wrong_prep": "#9ec5f4"}           # the ablation model gets a pale blue
REVIEW_ORDER = sorted(DESCRIPTORS, key=lambda c: {"low": 0, "moderate": 1}.get(RELIABILITY.get(c), 2))  # flagged first
EXAMPLE_IDS = list(analysis.lesion_id)
LLM_CHOICES = [f"{backend} · {model}" for backend, model in report_models]
OOF_TABLE = pd.DataFrame({"label": analysis.label.values, **{s: oof[s] for s in oof}}, index=analysis.lesion_id)
CLS_PLAIN = {"area_px": "size (log area)", "ellipse_fit_iou": "fits an ellipse", "axis_ratio": "roundness (width/length)",
             "depth_to_width": "taller than wide", "solidity": "smooth outline (solidity)", "echo_ratio": "brightness inside",
             "heterogeneity": "patchiness inside", "posterior_ratio": "brightness behind"}
TEACHING_BANNER = ("> 🎓 **Teaching only: NOT a diagnosis.** This tab shows what the simple classifier of Section 8 "
                   "learned from the measurements, so you can see its strengths and its traps. Deciding whether a lump is "
                   "benign or malignant is a doctor's job: **a diagnosis must never come from a tool like this in any "
                   "medical application.** Its output is never sent to the LLM and never appears in any report.")
_embeddings: OrderedDict = OrderedDict()


# ---- Small helpers ------------------------------------------------------------------------------------------------
def figure_to_array(fig) -> np.ndarray:
    """Render a matplotlib Figure to an RGB array (what a Gradio image shows)."""
    fig.set_dpi(140)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def cached_embed(key: str, image: np.ndarray):
    """embed() (§3.2) with a small memory cache, so new boxes on the same image are instant."""
    cache_key = (key, image.shape, hash(image[::7, ::7].tobytes()))
    if cache_key not in _embeddings:
        model, prep = MODELS[key]
        _embeddings[cache_key] = embed(model, image, prep)
        if len(_embeddings) > 8:
            _embeddings.popitem(last=False)
    return _embeddings[cache_key]


def line_width(image: np.ndarray) -> int:
    """Outline thickness that stays visible on any image size."""
    return max(2, round(max(image.shape[:2]) / 300))


def draw_box(image: np.ndarray, box, color=(255, 255, 255)) -> np.ndarray:
    """Draw the box prompt on a copy of the image."""
    out = image.copy()
    x0, y0, x1, y1 = [int(v) for v in box]
    cv2.rectangle(out, (x0, y0), (x1, y1), color, max(1, line_width(image) - 1))
    return out


def draw_outline(image: np.ndarray, mask: np.ndarray, color_hex: str) -> np.ndarray:
    """Draw a mask's outline on a copy of the image in the given colour."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = image.copy()
    rgb = tuple(int(color_hex[i:i + 2], 16) for i in (1, 3, 5))
    cv2.drawContours(out, contours, -1, rgb, line_width(image))
    return out


def empty_state() -> dict:
    """The per-session state: current image, expert mask, expert box, lesion ID and box clicks."""
    return dict(image=None, gt=None, gt_box=None, lesion_id=None, clicks=[])


def current_box(state: dict):
    """The box (x0, y0, x1, y1) spanned by the two clicks."""
    (xa, ya), (xb, yb) = state["clicks"]
    return min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)


def preview(state: dict) -> np.ndarray | None:
    """The input image with the current box (or the first click) drawn on it."""
    if state["image"] is None:
        return None
    img = state["image"]
    if len(state["clicks"]) == 1:
        img = img.copy()
        cv2.circle(img, tuple(state["clicks"][0]), line_width(img) * 3, (255, 255, 255), -1)
    elif len(state["clicks"]) == 2:
        img = draw_box(img, current_box(state))
    return img


def measurement_row(source: str, image: np.ndarray, mask: np.ndarray) -> tuple[dict, dict, dict]:
    """One row of the Measurements table (measure_lesion + describe from §4.3), plus the numbers and the words."""
    f = measure_lesion(image, mask)
    d = describe(f)
    row = {"mask": source, **{k.replace("_", " "): v for k, v in d.items()},
           "solidity": _r(f["solidity"]), "ellipse IoU": _r(f["ellipse_fit_iou"]), "depth/width": _r(f["depth_to_width"]),
           "echo ratio": _r(f["echo_ratio"]), "posterior ratio": _r(f["posterior_ratio"]), "area (px)": _r(f["area_px"], 0)}
    return row, f, d


# ---- Tab 1 · See ---------------------------------------------------------------------------------------------------
def load_example(lesion_id: str):
    """Load a lump of the analysis set and its expert mask into the state."""
    state = empty_state()
    if not lesion_id:
        return state, None, "Pick a lesion or upload an image."
    row = lesion_info.loc[lesion_id]
    state.update(image=load_image(row.image_path), gt=load_mask(ROOT / row.mask_path), lesion_id=lesion_id,
                 gt_box=(int(row.box_x0), int(row.box_y0), int(row.box_x1), int(row.box_y1)))
    return state, preview(state), f"**{lesion_id}** ({row.label}). Click two corners of a box, or press *Use expert box*."


def random_example() -> str:
    """Pick a random lump; setting the dropdown loads it."""
    return str(np.random.choice(EXAMPLE_IDS))


def upload_image(image: np.ndarray):
    """Use an uploaded image (no expert mask, so no Dice and no label)."""
    state = empty_state()
    if image is not None:
        state["image"] = image[..., :3].astype(np.uint8)
    return state, preview(state), "Uploaded image (no expert mask, so no Dice). Click two corners of a box."


def on_click(state: dict, evt: gr.SelectData):
    """Image click: the first click sets one corner, the second completes the box."""
    if state["image"] is None:
        return state, None, "Load an image first."
    x, y = int(evt.index[0]), int(evt.index[1])
    state["clicks"] = [[x, y]] if len(state["clicks"]) != 1 else state["clicks"] + [[x, y]]
    msg = ("First corner set: click the opposite corner." if len(state["clicks"]) == 1
           else f"Box = {current_box(state)}. Press **Segment**.")
    return state, preview(state), msg


def use_expert_box(state: dict):
    """Set the box to the expert's tight box around the lump."""
    if state["gt_box"] is None:
        return state, preview(state), "Only available for BUSI examples."
    x0, y0, x1, y1 = state["gt_box"]
    state["clicks"] = [[x0, y0], [x1, y1]]
    return state, preview(state), f"Expert (tight) box = {state['gt_box']}. Press **Segment**."


def clear_box(state: dict):
    """Forget the clicks so a new box can be drawn."""
    state["clicks"] = []
    return state, preview(state), "Box cleared. Click two corners."


def run_app_segmentation(state: dict, model_keys: list, box_jitter: float, show_gt: bool):
    """Segment button: outline with the chosen models, score against the expert, measure, explain, build the JSON."""
    empty = (None, pd.DataFrame(), pd.DataFrame(), None, None)
    if state["image"] is None or len(state["clicks"]) != 2:
        return *empty, "You need an image and a box (two clicks) first."
    if not model_keys:
        return *empty, "Select at least one model."
    image = state["image"]
    H, W = image.shape[:2]
    box = jitter_box(current_box(state), box_jitter, np.random.default_rng(), W, H) if box_jitter > 0 else current_box(state)
    overlay = draw_outline(image, state["gt"], APP_COLORS["gt"]) if show_gt and state["gt"] is not None else image.copy()
    rows, meas_rows, llm_input, explain = [], [], None, None
    if state["gt"] is not None:
        meas_rows.append(measurement_row("expert", image, state["gt"])[0])
    for key in model_keys:
        t0 = time.perf_counter()
        embedding, info = cached_embed(key, image)
        mask = keep_largest_region(decode(MODELS[key][0], embedding, info, [box])[0])[0]
        seconds = time.perf_counter() - t0
        overlay = draw_outline(overlay, mask, APP_COLORS[key])
        row = {"model": MODEL_NAMES[key], "area (px)": int(mask.sum()), "time (s)": round(seconds, 2)}
        if state["gt"] is not None:
            row.update({"Dice": round(dice(mask, state["gt"]), 3), "IoU": round(iou(mask, state["gt"]), 3),
                        "HD95 (px)": round(hd95(mask, state["gt"]), 1)})
        rows.append(row)
        m_row, f, d = measurement_row(MODEL_NAMES[key], image, mask)
        meas_rows.append(m_row)
        if key == "medsam" or llm_input is None:      # the pipeline's model; neutral case ID (lesion IDs leak the label)
            llm_input = build_llm_input("playground_case", f, d, RELIABILITY, MODEL_NAMES[key])
            explain = figure_to_array(explain_descriptors(
                image, mask, f, d, f"Why these words? Each word is a number compared with a threshold ({MODEL_NAMES[key]})"))
    note = (f"Box used: {box}" + (f" (jittered ±{box_jitter:.0%})" if box_jitter > 0 else "")
            + ". Times include image encoding the first time a model sees this image. **Next: open 2 · Measure.**")
    return draw_box(overlay, box), pd.DataFrame(rows), pd.DataFrame(meas_rows), llm_input, explain, note


# ---- Tab 3 · Write & check, Tab 4 · Review & sign --------------------------------------------------------------------
def review_label(c: str, draft: str) -> str:
    """Dropdown label for one descriptor: the draft word and its reliability flag."""
    level = RELIABILITY.get(c, "unknown")
    return f"{TITLES[c]} · draft: {draft} · reliability {level.upper()}" + (" · ⚠️ check this" if level in ("low", "moderate") else "")


def hidden_review():
    """Outputs that keep the review panel hidden (no valid draft yet)."""
    return [gr.Group(visible=False), None] + [gr.Dropdown() for _ in REVIEW_ORDER] + [gr.Textbox()]


def check_lines(doc: dict, report: Report) -> list[tuple[bool, str, str]]:
    """The Section 6 checks (plus the Section 7 unit check) as (passed, name, details) for display."""
    c = check_report(doc, report)
    units = [llm_text(report)[a:b] for a, b, _ in unit_spans(llm_text(report), doc)]
    low = [k for k, v in doc["descriptor_reliability"].items() if v == "low"]
    return [(c["n_unsupported"] == 0, "All numbers from the JSON", f"{c['n_unsupported']} not in the JSON"),
            (c["descriptors_match"], "Descriptor words match", "all 5 match" if c["descriptors_match"] else "a word differs"),
            (not c["contradictions"], "No contradictions", "; ".join(c["contradictions"]) or "none found"),
            (not c["safety_flags"], "No diagnosis / category / advice", ", ".join(c["safety_flags"]) or "none found"),
            (not units, "No invented units", ", ".join(units) or ("mm copied from the JSON" if mm_values(doc) else "pixels only")),
            (bool(c["hedge_ok"]) if low else True, "Hedges low-reliability descriptors",
             ("yes" if c["hedge_ok"] else ", ".join(low)) if low else "n/a")]


def make_draft(doc: dict | None, choice: str | None, mm_per_px: float | None):
    """Generate-draft button: optional mm sizes, LLM draft (§5), automatic checks (§6), then open the review panel."""
    if not doc:
        return "Segment a lesion first (the report is written from its measurements).", "", *hidden_review()
    if not choice:
        return "No LLM available: see Section 5.4 (Ollama or a Gemini key).", "", *hidden_review()
    if mm_per_px:
        doc = add_physical_size(doc, float(mm_per_px))
    backend, model = [p.strip() for p in choice.split("·")]
    res = generate_report(doc, backend, model, system_prompt=system_prompt_for(doc))
    if res.report is None:
        return f"**{model}** did not return a valid report: {res.error}", "", *hidden_review()
    checks = check_lines(doc, res.report)
    lines = ["#### Automatic checks"] + [f"{'✅' if ok else '⚠️'} **{name}**: {details}" for ok, name, details in checks]
    lines += [f"\n*{res.seconds:.1f} s · {sum(ok for ok, *_ in checks)}/{len(checks)} checks passed*",
              "\n**Next: open 4 · Review & sign** to check the words and sign the draft."]
    review = dict(doc=doc, report=res.report.model_dump(), model=model, mm_per_px=mm_per_px)
    dropdowns = [gr.Dropdown(choices=VOCAB[c], value=getattr(res.report, c).descriptor,
                             label=review_label(c, getattr(res.report, c).descriptor)) for c in REVIEW_ORDER]
    return (render_with_units(doc, res.report, model), "\n\n".join(lines), gr.Group(visible=True), review, *dropdowns,
            gr.Textbox(value=res.report.impression))


def agreement_table() -> pd.DataFrame:
    """Per descriptor: how many signed reviews and how often the reviewer changed the draft word (§7.4)."""
    if not REVIEW_LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(REVIEW_LOG)
    t = log.groupby("descriptor").agg(reviewed=("changed", "size"), changed=("changed", "mean"),
                                      reliability=("reliability", "first"))
    t["changed"] = (t["changed"] * 100).round(0).astype(int).astype(str) + "%"
    return t.reindex([c for c in REVIEW_ORDER if c in t.index]).reset_index()


def sign(review: dict | None, state: dict, impression: str, *words):
    """Sign button: apply the reviewer's words (sign_report, §7.2), log one row per descriptor, show the signed report."""
    if not review:
        return "Generate a report first.", agreement_table(), review
    report = Report(**review["report"])
    md, rows = sign_report(review["doc"], report, review["model"], dict(zip(REVIEW_ORDER, words)), impression)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log = pd.DataFrame([dict(timestamp=stamp, lesion_id=state.get("lesion_id") or "uploaded",
                             seg_model=review["doc"]["segmentation"]["model"], llm=review["model"],
                             mm_per_px=review["mm_per_px"], **r) for r in rows])
    log.to_csv(REVIEW_LOG, mode="a", header=not REVIEW_LOG.exists(), index=False)
    review = dict(review, signed_words=dict(zip(REVIEW_ORDER, words)))
    return md + f"\n\n*Signed {stamp} (local demo: no identity is stored).*", agreement_table(), review


def patient_version(review: dict | None, choice: str | None):
    """Patient button: write the plain-language version (§9) from the SIGNED words only, and show its checks."""
    if not review or "signed_words" not in review:
        return "**Sign the report first.** Patients should only see content a doctor has reviewed and approved."
    if not choice:
        return "No LLM available."
    doc = apply_reviewer_words(review["doc"], review["signed_words"])
    backend, model = [p.strip() for p in choice.split("·")]
    res = generate_patient(doc, backend, model)
    if res.report is None:
        return f"**{model}** did not return a valid summary: {res.error}"
    text = llm_text(res.report)
    safety = sorted({rule for *_, rule in safety_spans(text) if rule != "units"})
    numbers = [m.group() for m in NUM_RE.finditer(text)
               if not any(abs(float(m.group().replace(",", "")) - v) < 1e-9 for v in mm_values(doc))]
    words_ok = all(getattr(res.report, c).descriptor == doc[c]["descriptor"] for c in DESCRIPTORS)
    grade = reading_grade(text)
    checks = [f"{'✅' if not safety else '⚠️'} no diagnosis / advice" + (f" ({', '.join(safety)})" if safety else ""),
              f"{'✅' if not numbers else '⚠️'} no numbers" + (f" ({', '.join(numbers)})" if numbers else ""),
              f"{'✅' if words_ok else '⚠️'} words match the signed report",
              f"{'✅' if grade <= 8 else '⚠️'} reading grade {grade:.1f} (target ≤ 8)"]
    return render_patient(res.report) + "\n\n---\n" + " · ".join(checks) + f"\n\n*Written by {model} from the signed report.*"


# ---- Teaching-only classifier (§8). NEVER part of a report: diagnosis is a doctor's job. ---------------------------
def classifier_view(doc: dict | None, state: dict):
    """Score the current outline with the §8 model, explain it feature by feature, and compare with honest scores."""
    if not doc:
        return "Segment a lump first: the classifier reads the same measurements as the report.", None
    s = doc["size"]
    f = {"area_px": s["area_px"], "ellipse_fit_iou": doc["shape"]["ellipse_fit_iou"], "axis_ratio": doc["shape"]["axis_ratio"],
         "depth_to_width": doc["orientation"]["depth_to_width_ratio"], "solidity": doc["margin"]["solidity"],
         "echo_ratio": doc["echo_pattern"]["echo_ratio"], "heterogeneity": doc["echo_pattern"]["heterogeneity"],
         "posterior_ratio": doc["posterior_features"]["posterior_ratio"]}
    X = pd.DataFrame([f])[CONTINUOUS].astype(float)
    X["area_px"] = np.log(X["area_px"])
    imputer, scaler, logreg = cls_medsam
    contrib = logreg.coef_[0] * scaler.transform(imputer.transform(X))[0]
    score = cls_medsam.predict_proba(X)[0, 1]
    lines = [f"**Model score for this outline: {score:.2f}**: the score this model learned to associate with the "
             "'malignant' label in the BUSI training data. It is *not* the probability that a real patient has cancer.",
             f"The model was trained on MedSAM outlines; this outline came from **{doc['segmentation']['model']}**"
             + ("." if doc["segmentation"]["model"] == "MedSAM" else " (scores shift when the outline type changes: §8, exercise 2).")]
    lid = state.get("lesion_id")
    if lid in OOF_TABLE.index:
        o = OOF_TABLE.loc[lid]
        lines += ["", "| | score | comment |", "|---|---|---|",
                  f"| This outline, model trained on all lumps | {score:.2f} | optimistic: this lump was in the training data |",
                  f"| MedSAM outline, model that never saw this lump | {o['medsam']:.2f} | the honest estimate (cross-validation) |",
                  f"| Expert outline, model that never saw this lump | {o['gt']:.2f} | uses the expert's outline: **not available in practice** |",
                  "", f"BUSI label for this lump: **{o['label']}** (shown so you can judge the model, not to diagnose)."]
    fig = Figure(figsize=(6.5, 3.2), layout="constrained")
    ax = fig.subplots()
    order = np.argsort(contrib)
    ax.barh([CLS_PLAIN[CONTINUOUS[i]] for i in order], contrib[order],
            color=[COLORS["malignant"] if contrib[i] > 0 else COLORS["benign"] for i in order], height=0.6)
    ax.axvline(0, color="#8a8984", linewidth=1)
    ax.set_xlabel("contribution to the score (→ towards the 'malignant' label, ← towards 'benign')", fontsize=8)
    ax.set_title(f"Why this score?\nlogit = {logreg.intercept_[0]:.2f} (baseline) + {contrib.sum():.2f} (sum of the bars)", fontsize=9)
    ax.tick_params(labelsize=8)
    return "\n".join(lines), figure_to_array(fig)


# ---- The layout: five tabs that follow the pipeline ----------------------------------------------------------------
def swatch(color: str, label: str) -> str:
    """A small coloured square + label, for the outline legend."""
    return (f'<span style="display:inline-block;width:12px;height:12px;background:{color};border-radius:2px;'
            f'margin:0 4px 0 12px;vertical-align:middle"></span>{label}')


def build_app() -> gr.Blocks:
    """Build the Gradio app: the glossary, the five tabs, and the wiring between buttons and the functions above."""
    legend = "".join([swatch(APP_COLORS["gt"], "expert"), swatch(APP_COLORS["sam"], "SAM"),
                      swatch(APP_COLORS["medsam"], "MedSAM"), swatch(APP_COLORS["medsam_wrong_prep"], "MedSAM + SAM prep"),
                      swatch("#ffffff; border:1px solid #888", "box")])
    glossary_md = ("| Term | Plain meaning | What our code measures |\n|---|---|---|\n"
                   + "\n".join(f"| **{t}** | {m} | {c} |" for t, (m, c) in GLOSSARY.items()))
    with gr.Blocks(title="From pixels to plain language") as app:
        gr.Markdown("## From pixels to plain language: breast-ultrasound playground\n"
                    "Teaching tool, **not a medical device**. Follow the tabs in order: **1 See** → **2 Measure** → "
                    "**3 Write & check** → **4 Review & sign**.")
        with gr.Accordion("Glossary: the medical words in plain English", open=False):
            gr.Markdown("Bright = strong echo, dark = weak echo, black = fluid; the skin is at the top, so *behind* a "
                        "lump means *below* it.\n\n" + glossary_md)
        state, review_state = gr.State(empty_state()), gr.State(None)
        with gr.Tabs():
            with gr.Tab("1 · See (segment)"):
                gr.Markdown("**Outline the lump with SAM or MedSAM** (§2-3). Pick a lump, draw a box with two clicks "
                            "(or use the expert box), choose the models and press *Segment*.")
                with gr.Row():
                    with gr.Column():
                        with gr.Row():
                            example = gr.Dropdown(EXAMPLE_IDS, label="BUSI lesion", value=None, scale=3)
                            random_btn = gr.Button("🎲 Random", scale=1)
                        input_image = gr.Image(label="Input: click two corners to draw a box", type="numpy",
                                               image_mode="RGB", sources=["upload"], interactive=True)
                        with gr.Row():
                            expert_btn, clear_btn = gr.Button("Use expert box"), gr.Button("Clear box")
                        models = gr.CheckboxGroup([(MODEL_NAMES[k], k) for k in MODELS], value=["sam", "medsam"], label="Models")
                        box_jitter = gr.Slider(0, 0.3, value=0, step=0.05, label="Box jitter (simulate a sloppy box)")
                        show_gt = gr.Checkbox(value=True, label="Show expert outline")
                        segment_btn = gr.Button("Segment", variant="primary")
                    with gr.Column():
                        output_image = gr.Image(label="Result", type="numpy", interactive=False)
                        gr.HTML(legend)
                        metrics = gr.Dataframe(label="Scores vs. the expert mask (BUSI examples only)", interactive=False)
                        status = gr.Markdown("Pick a lesion or upload an image.")
            with gr.Tab("2 · Measure"):
                gr.Markdown("**The outline becomes numbers, and each number becomes a BI-RADS word** (§4). Each row is a "
                            "different outline of the same lump: compare how segmentation errors change the words.")
                measurements = gr.Dataframe(interactive=False, wrap=True)
                explain_image = gr.Image(label="Why these words?", type="numpy", interactive=False)
                with gr.Accordion("LLM input: the exact JSON the report generator receives (no image, no label)", open=False):
                    llm_json = gr.JSON()
            with gr.Tab("3 · Write & check"):
                gr.Markdown("**An LLM turns the JSON into a draft, then code checks it** (§5-7). The LLM never sees the image.")
                with gr.Row():
                    llm_choice = gr.Dropdown(LLM_CHOICES, value=LLM_CHOICES[0] if LLM_CHOICES else None, label="Model", scale=3)
                    mm_input = gr.Number(value=None, label="Pixel size in mm per pixel (optional)", scale=2,
                                         info="Real scanners store it in the DICOM header. Try 0.1 to see mm sizes.")
                    report_btn = gr.Button("Generate draft report", variant="primary", scale=1)
                with gr.Row():
                    report_md, checks_md = gr.Markdown("Segment a lesion in tab 1 first."), gr.Markdown()
            with gr.Tab("4 · Review & sign"):
                gr.Markdown("**The AI writes a draft; a person decides** (§7). Check the words, flagged ones first, change "
                            "any you disagree with, then sign. After signing you can write a patient-friendly version (§9).")
                with gr.Group(visible=False) as review_box:
                    with gr.Row():
                        with gr.Column(scale=1):
                            review_dropdowns = [gr.Dropdown(VOCAB[c], label=TITLES[c], interactive=True) for c in REVIEW_ORDER]
                            reviewer_impression = gr.Textbox(label="Impression (edit if needed)", lines=3)
                            sign_btn = gr.Button("✍️ Sign report", variant="primary")
                        with gr.Column(scale=2):
                            review_image = gr.Image(label="Why these words? (evidence)", type="numpy", interactive=False)
                    signed_md = gr.Markdown()
                    patient_btn = gr.Button("🧑 Write a patient-friendly version (from the signed report)")
                    patient_md = gr.Markdown()
                agreement_df = gr.Dataframe(value=agreement_table(), interactive=False,
                                            label="Reviewer agreement so far (all reports signed on this machine)")
            with gr.Tab("🎓 Teaching only: classifier"):
                gr.Markdown(TEACHING_BANNER)
                cls_btn = gr.Button("Score the current outline (teaching only)")
                with gr.Row():
                    cls_md, cls_img = gr.Markdown(), gr.Image(type="numpy", interactive=False, label="Per-feature contributions")

        example.change(load_example, example, [state, input_image, status])
        random_btn.click(random_example, None, example)
        input_image.upload(upload_image, input_image, [state, input_image, status])
        input_image.select(on_click, state, [state, input_image, status])
        expert_btn.click(use_expert_box, state, [state, input_image, status])
        clear_btn.click(clear_box, state, [state, input_image, status])
        segment_btn.click(run_app_segmentation, [state, models, box_jitter, show_gt],
                          [output_image, metrics, measurements, llm_json, explain_image, status]).then(
            lambda img: img, explain_image, review_image)
        report_btn.click(make_draft, [llm_json, llm_choice, mm_input],
                         [report_md, checks_md, review_box, review_state, *review_dropdowns, reviewer_impression])
        sign_btn.click(sign, [review_state, state, reviewer_impression, *review_dropdowns], [signed_md, agreement_df, review_state])
        patient_btn.click(patient_version, [review_state, llm_choice], patient_md)
        cls_btn.click(classifier_view, [llm_json, state], [cls_md, cls_img])
    return app


def free_port(start: int = 7860) -> int:
    """The first port from `start` on that nothing is listening on."""
    import socket
    for port in range(start, start + 100):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise OSError("no free port for the app")


def colab_proxy_url(port: int) -> str | None:
    """On Colab: the private https address of `port` (from Colab's proxy); None elsewhere.

    Gradio builds image URLs from the address it is reached at. Behind Colab's proxy it would guess http://, which the
    browser blocks inside the https notebook (images show as a broken icon), so we tell it the real address."""
    if not IN_COLAB:
        return None
    try:
        from google.colab.output import eval_js
        return eval_js(f"google.colab.kernel.proxyPort({port})")
    except Exception as e:
        print("Could not read Colab's proxy address, images may not show:", e)
        return None


if globals().get("APP") is not None:          # re-running this cell: stop the previous app first
    APP.close()
APP = build_app()
if LAUNCH_APP:
    # share=False: no public link. Inside Colab or Jupyter the app appears under this cell; locally also on port 7860.
    port = free_port()
    APP.launch(server_name="127.0.0.1", server_port=port, share=False, root_path=colab_proxy_url(port))
else:
    print("The app was built but not started (LAUNCH_APP is off for headless runs). To open it: run this cell "
          "in Jupyter or Colab with LAUNCH_APP = True (§0.2), or run scripts/run_app.sh.")


# %% [markdown]
# ---
# # References
#
# **Data and models**
# * Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863. doi:10.1016/j.dib.2019.104863 (CC BY 4.0).
# * Kirillov A. et al. Segment Anything. *ICCV* 2023. arXiv:2304.02643.
# * Ma J. et al. Segment anything in medical images (MedSAM). *Nature Communications* 15, 654 (2024). doi:10.1038/s41467-024-44824-z.
# * American College of Radiology. *ACR BI-RADS Atlas*, 5th edition: Ultrasound (2013).
#
# **Agreement between radiologists (Section 4.6b)**
# * Lazarus E. et al. BI-RADS lexicon for US and mammography: interobserver variability and positive predictive value. *Radiology* 239 (2006) 385–391.
# * Park C.S. et al. Observer agreement using the ACR BI-RADS-ultrasound, first edition (2003). *Korean J Radiol* 8 (2007) 397–402.
# * Abdullah N. et al. BI-RADS lexicon for US: interobserver agreement for assessment of breast masses. *Radiology* 252 (2009) 665–672.
# * Kim S.M. et al. A comparison of logistic regression analysis and an artificial neural network using the BI-RADS lexicon for ultrasonography in conjunction with interobserver variability. *J Digit Imaging* 25 (2012) 599–606.
#
# **Why this matters (introduction)**
# * Reporting time (5–10 min per breast-ultrasound report) and semi-automatic reporting: "AI-Powered Synthesis of Structured Multimodal Breast Ultrasound Reports", *Bioengineering* 11 (2024) 890. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11429082/
# * Radiologist shortage and supplemental ultrasound screening for dense breasts: https://www.auntminnie.com/clinical-news/womens-imaging/breast/article/15625336/supplemental-dense-breast-screening-practices-vary
# * LLM report errors and hallucinations: "Large Language Models in Radiology Reporting: A Systematic Review" (medRxiv 2025), https://www.medrxiv.org/content/10.1101/2025.03.18.25324193; "Generative Large Language Models Trained for Detecting Errors in Radiology Reports" (arXiv:2504.04336).
