"""
Interactive playground for the tutorial: from pixels to plain language.

    uv run python app.py            # then open http://127.0.0.1:7860

Run the notebook once first (full mode): the app reads cache/lesions.csv, the expert masks, the descriptor
reliability levels and the teaching classifier from cache/.

The page has five tabs that follow the pipeline:
    1 See              outline the lump with SAM / MedSAM from a box (notebook Sections 2-3)
    2 Measure          numbers, BI-RADS-style words and the "why these words?" picture (Section 4)
    3 Write & check    an LLM drafts the report, code checks it (Sections 5-7)
    4 Review & sign    a person changes words and signs; then a patient-friendly version (Sections 7, 9)
    Teaching only      what a classifier would say, clearly labelled: never a diagnosis (Section 8)

How this file is organised: every block between "# ---- ... ----" headers mirrors one notebook section with the same
code, so the app shows exactly the notebook's numbers. The code is copied rather than imported because the notebook
must stay self-contained (it runs alone on Colab and is printed as the PDF of the code).
scripts/check_consistency.py verifies that the copies have not drifted apart.
"""
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
import re
from typing import Literal

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.draw import ellipse as draw_ellipse
from skimage.measure import label as connected_components, regionprops, find_contours
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patches
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from textwrap import fill
from google import genai
from google.genai import types as genai_types
import ollama
from pydantic import BaseModel, Field, ValidationError
from transformers import SamModel
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()

# ---- Settings (same as the notebook) ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
# The notebook's results: the full run's cache/, or cache_quick/ when only a quick rebuild (QUICK_RUN=1) was run.
CACHE_DIR = ROOT / "cache" if (ROOT / "cache" / "lesions.csv").exists() else ROOT / "cache_quick"
SAM_CHECKPOINT = "facebook/sam-vit-base"
MEDSAM_CHECKPOINT = "flaviagiammarino/medsam-vit-base"
COLORS = {"gt": "#1baf7a", "sam": "#eb6834", "medsam": "#2a78d6", "medsam_wrong_prep": "#9ec5f4"}
MODEL_LABELS = {"sam": "SAM", "medsam": "MedSAM", "medsam_wrong_prep": "MedSAM + wrong preprocessing"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SAM_PREP = dict(geometry="pad", resample=Image.BILINEAR, norm="imagenet")
MEDSAM_PREP = dict(geometry="square", resample=Image.BICUBIC, norm="minmax")
SIDE = 1024


def pick_device() -> torch.device:
    """Fastest available device: NVIDIA GPU (cuda), then Apple GPU (mps), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()
print(f"Loading SAM and MedSAM on {DEVICE} ...")
_sam = SamModel.from_pretrained(SAM_CHECKPOINT).to(DEVICE).eval()
_medsam = SamModel.from_pretrained(MEDSAM_CHECKPOINT).to(DEVICE).eval()
MODELS = {"sam": (_sam, SAM_PREP), "medsam": (_medsam, MEDSAM_PREP), "medsam_wrong_prep": (_medsam, SAM_PREP)}


# ---- Segmentation core (identical to notebook Section 3.2) -----------------------------------------------------
def preprocess(image: np.ndarray, prep: dict):
    """Resize and normalise an image exactly as the model was trained (SAM: pad + ImageNet; MedSAM: squash + min-max)."""
    H, W = image.shape[:2]
    if prep["geometry"] == "pad":
        scale = SIDE / max(H, W)
        h2, w2 = int(H * scale + 0.5), int(W * scale + 0.5)
    else:
        h2, w2 = SIDE, SIDE
    x = np.asarray(Image.fromarray(image).resize((w2, h2), prep["resample"]), dtype=np.float32)
    if prep["norm"] == "imagenet":
        x = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    else:
        x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
    canvas = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    canvas[:h2, :w2] = x
    return torch.from_numpy(canvas).permute(2, 0, 1)[None], (h2, w2)


@torch.inference_mode()
def embed(model, image, prep):
    """Run the heavy image encoder once; returns the image embedding and the resize info needed to decode."""
    pixel_values, (h2, w2) = preprocess(image, prep)
    return model.get_image_embeddings(pixel_values.to(DEVICE)), dict(H=image.shape[0], W=image.shape[1], h2=h2, w2=w2)


@torch.inference_mode()
def decode(model, embedding, info, boxes) -> np.ndarray:
    """Run the light mask decoder for each box on a precomputed embedding; returns boolean masks (N, H, W)."""
    H, W, h2, w2 = info["H"], info["W"], info["h2"], info["w2"]
    b = np.asarray(boxes, dtype=np.float32) * np.array([w2 / W, h2 / H, w2 / W, h2 / H], dtype=np.float32)
    out = model(image_embeddings=embedding, input_boxes=torch.from_numpy(b)[None].to(DEVICE), multimask_output=False)
    logits = out.pred_masks[0].float()
    logits = F.interpolate(logits, size=(SIDE, SIDE), mode="bilinear", align_corners=False)[..., :h2, :w2]
    logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    return (logits[:, 0] > 0).cpu().numpy()


# Image embeddings are the slow part (~0.7 s); cache the last few so trying new boxes on the same image is instant.
_EMB_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()


def cached_embed(key: str, image: np.ndarray):
    """embed() with a small in-memory cache, so new boxes on the same image are instant."""
    cache_key = (key, image.shape, hash(image[::7, ::7].tobytes()))
    if cache_key not in _EMB_CACHE:
        model, prep = MODELS[key]
        _EMB_CACHE[cache_key] = embed(model, image, prep)
        if len(_EMB_CACHE) > 8:
            _EMB_CACHE.popitem(last=False)
    return _EMB_CACHE[cache_key]


# ---- Metrics (identical to notebook Section 3.4) ---------------------------------------------------------------
def dice(p, g):
    """Dice overlap of two boolean masks: 2|A∩B| / (|A|+|B|); 1 = identical, 0 = no overlap."""
    d = p.sum() + g.sum()
    return 2.0 * (p & g).sum() / d if d else 1.0


def iou(p, g):
    """Intersection over union of two boolean masks: |A∩B| / |A∪B|."""
    u = (p | g).sum()
    return (p & g).sum() / u if u else 1.0


def hd95(p, g):
    """95th-percentile Hausdorff distance between two mask outlines, in pixels (lower = closer)."""
    if not p.any() or not g.any():
        return np.nan
    bp, bg = p & ~binary_erosion(p), g & ~binary_erosion(g)
    return float(max(np.percentile(distance_transform_edt(~bg)[bp], 95), np.percentile(distance_transform_edt(~bp)[bg], 95)))


# ---- Measurements (identical to notebook Section 4.3) -----------------------------------------------------------
THRESHOLDS = {
    "irregular_ellipse_iou": 0.85, "round_axis_ratio": 0.80, "taller_than_wide": 1.00, "circumscribed_solidity": 0.90,
    "anechoic": 0.25, "hypoechoic": 0.85, "hyperechoic": 1.15, "enhancement": 1.15, "shadowing": 0.85,
}
RING_WIDTH_FRAC, POSTERIOR_DEPTH_FRAC, POSTERIOR_SIDE_FLOOR, FEATURES_VERSION = 0.25, 0.5, 10, "v1"
FEATURE_KEYS = ["area_px", "equivalent_diameter_px", "long_axis_px", "short_axis_px", "ellipse_fit_iou", "axis_ratio",
                "depth_to_width", "solidity", "convexity", "echo_ratio", "heterogeneity", "posterior_ratio"]
DESCRIPTORS = ["shape", "orientation", "margin", "echo_pattern", "posterior_features"]
MIN_AREA_PX = 20
_rel_path = CACHE_DIR / "descriptor_reliability.json"
RELIABILITY = json.loads(_rel_path.read_text()) if _rel_path.exists() else {d: "unknown" for d in DESCRIPTORS}


def keep_largest_region(mask):
    """Keep only the largest connected region of a mask (drops stray specks)."""
    regions = connected_components(mask)
    if regions.max() <= 1:
        return mask
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    return regions == sizes.argmax()


def fitted_ellipse(mask, p):
    """The best-fit ellipse of a mask (same second moments), drawn as a boolean mask."""
    out = np.zeros_like(mask)
    rr, cc = draw_ellipse(p.centroid[0], p.centroid[1], p.axis_major_length / 2, max(p.axis_minor_length / 2, 1),
                          shape=mask.shape, rotation=p.orientation)
    out[rr, cc] = True
    return out


def surrounding_ring(mask, width):
    """Pixels outside the mask but within `width` pixels of it: the 'surrounding tissue'."""
    return (distance_transform_edt(~mask) <= width) & ~mask


def posterior_bands(mask):
    """Row/column slices of the band below the lump and the two bands beside it at the same depth."""
    ys, xs = np.where(mask)
    y0, x0, x1 = ys.max() + 1, xs.min(), xs.max() + 1
    depth = max(5, int(round(POSTERIOR_DEPTH_FRAC * (ys.max() - ys.min() + 1))))
    half_w = max(3, (x1 - x0) // 2)
    rows = slice(y0, min(mask.shape[0], y0 + depth))
    return rows, slice(x0, x1), [slice(max(0, x0 - half_w), x0), slice(x1, min(mask.shape[1], x1 + half_w))]


def measure_lesion(image, mask) -> dict:
    """The 12 numbers of notebook Section 4.3 for one mask (NaN when the mask is too small)."""
    mask = keep_largest_region(mask)
    if mask.sum() < MIN_AREA_PX:
        return {k: float("nan") for k in FEATURE_KEYS}
    gray = image.astype(np.float32).mean(axis=2)
    p = regionprops(mask.astype(np.uint8))[0]
    ys, xs = np.where(mask)
    depth, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    f = dict(area_px=int(p.area), equivalent_diameter_px=p.equivalent_diameter_area,
             long_axis_px=p.axis_major_length, short_axis_px=p.axis_minor_length)
    ellipse = fitted_ellipse(mask, p)
    f["ellipse_fit_iou"] = (ellipse & mask).sum() / (ellipse | mask).sum()
    f["axis_ratio"] = p.axis_minor_length / p.axis_major_length
    f["depth_to_width"] = depth / width
    f["solidity"] = p.solidity
    f["convexity"] = regionprops(p.image_convex.astype(np.uint8))[0].perimeter / p.perimeter
    ring = surrounding_ring(mask, max(2, int(round(RING_WIDTH_FRAC * p.equivalent_diameter_area))))
    ring_mean = max(gray[ring].mean(), 1.0)
    f["echo_ratio"] = gray[mask].mean() / ring_mean
    f["heterogeneity"] = gray[mask].std() / ring_mean
    rows, below_cols, side_cols = posterior_bands(mask)
    below = gray[rows, below_cols]
    beside = np.concatenate([gray[rows, c].ravel() for c in side_cols])
    f["posterior_ratio"] = (below.mean() / max(beside.mean(), POSTERIOR_SIDE_FLOOR)
                            if below.size >= 50 and beside.size >= 50 else np.nan)
    return {k: float(v) for k, v in f.items()}


def describe(f: dict) -> dict:
    """Turn the numbers into the five BI-RADS-style words using THRESHOLDS (notebook Section 4.3)."""
    T = THRESHOLDS
    if np.isnan(f["ellipse_fit_iou"]):
        return {k: "not assessable" for k in DESCRIPTORS}
    shape = "irregular" if f["ellipse_fit_iou"] < T["irregular_ellipse_iou"] else (
        "round" if f["axis_ratio"] >= T["round_axis_ratio"] else "oval")
    e = f["echo_ratio"]
    echo = ("anechoic" if e < T["anechoic"] else "hypoechoic" if e < T["hypoechoic"]
            else "isoechoic" if e <= T["hyperechoic"] else "hyperechoic")
    pr = f["posterior_ratio"]
    posterior = ("not assessable" if np.isnan(pr) else "enhancement" if pr > T["enhancement"]
                 else "shadowing" if pr < T["shadowing"] else "none")
    return dict(shape=shape, orientation="not parallel" if f["depth_to_width"] > T["taller_than_wide"] else "parallel",
                margin="not circumscribed" if f["solidity"] < T["circumscribed_solidity"] else "circumscribed",
                echo_pattern=echo, posterior_features=posterior)


def _r(x, nd=3):
    """Round for the JSON; NaN becomes null."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build_llm_input(case_id: str, f: dict, d: dict, reliability: dict, model: str = "MedSAM") -> dict:
    """Identical to notebook Section 4.8: the label-free JSON the LLM receives."""
    return {
        "case_id": case_id,
        "segmentation": {"model": model, "prompt": "bounding box"},
        "size": {"area_px": None if np.isnan(f["area_px"]) else int(f["area_px"]),
                 "equivalent_diameter_px": _r(f["equivalent_diameter_px"], 1),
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


def measurement_row(source: str, image, mask) -> tuple[dict, dict, dict]:
    """One row of the Measurements table for an outline, plus its numbers and words."""
    f = measure_lesion(image, mask)
    d = describe(f)
    row = {"mask": source, **{k.replace("_", " "): v for k, v in d.items()},
           "solidity": _r(f["solidity"]), "ellipse IoU": _r(f["ellipse_fit_iou"]),
           "depth/width": _r(f["depth_to_width"]), "echo ratio": _r(f["echo_ratio"]),
           "posterior ratio": _r(f["posterior_ratio"]), "area (px)": _r(f["area_px"], 0)}
    return row, f, d


# ---- Plain-language explanations (identical to notebook primer and Section 4.4) ---------------------------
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


def figure_to_array(fig: Figure) -> np.ndarray:
    """Render a matplotlib Figure to an RGB numpy array (for a Gradio image)."""
    fig.set_dpi(140)                               # sharper in the browser
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


# ---- LLM report (identical to notebook Sections 5-6) ------------------------------------------------------------
OLLAMA_MODELS_WANTED = ["qwen2.5:7b", "gemma3:4b"]
GEMINI_MODEL = "gemini-3.8-flash"
LLM_TEMPERATURE, SEED = 0.0, 42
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
DISCLAIMER = "Automated, research-only description generated from image measurements. Not a diagnosis."
TITLES = {"shape": "Shape", "orientation": "Orientation", "margin": "Margin", "echo_pattern": "Echo pattern",
          "posterior_features": "Posterior features"}


def get_gemini_key():
    """Environment first, then the local git-ignored .env file. The key is never displayed."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None


OLLAMA_CLIENT = ollama.Client(timeout=120)


def available_llms() -> list[str]:
    """Dropdown choices: the local Ollama models that are installed, plus Gemini if a key exists."""
    try:
        local = [m.model for m in OLLAMA_CLIENT.list().models]
    except Exception:
        local = []
    choices = [f"ollama · {m}" for m in OLLAMA_MODELS_WANTED if m in local]
    if GEMINI_CLIENT:
        choices.append(f"gemini · {GEMINI_MODEL}")
    return choices


_key = get_gemini_key()
GEMINI_CLIENT = genai.Client(api_key=_key, http_options=genai_types.HttpOptions(timeout=120_000)) if _key else None
del _key
GEMINI_POOL = ThreadPoolExecutor(max_workers=2)   # hard wall-clock limit (the SDK timeout is per network read)


def generate_report(doc: dict, backend: str, model: str):
    """Ask one model for a draft (schema-constrained), with one retry; returns (report, seconds, error)."""
    user = "Lesion measurements (JSON):\n" + json.dumps(doc, indent=2)
    assert not any(w in user.lower() for w in ("benign", "malignant")), "the prompt must never contain the diagnosis"
    t0, raw, error = time.perf_counter(), "", None
    for _ in range(2):
        try:
            if backend == "ollama":
                raw = OLLAMA_CLIENT.chat(model=model, messages=[{"role": "system", "content": system_prompt_for(doc)},
                                                         {"role": "user", "content": user}],
                                  format=Report.model_json_schema(),
                                  options={"temperature": LLM_TEMPERATURE, "seed": SEED}).message.content
            else:
                raw = GEMINI_POOL.submit(GEMINI_CLIENT.models.generate_content, model=model, contents=user,
                                         config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt_for(doc), temperature=LLM_TEMPERATURE,
                    response_mime_type="application/json", response_schema=Report)).result(timeout=120).text
            return Report.model_validate_json(raw), time.perf_counter() - t0, None
        except ValidationError as e:
            error = f"invalid output: {e.errors()[0]['msg']}"
        except Exception as e:                          # network errors, API errors, timeouts
            error = f"{type(e).__name__}: {str(e)[:200]}"
    return None, time.perf_counter() - t0, error


def llm_text(report: Report) -> str:
    """Only the text the LLM wrote (what the checks look at)."""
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


NUM_RE = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w,]\d)(?!\w)")
RELIABILITY_CLAIM = re.compile(r"\b(high|moderate|low)\s+(level\s+of\s+)?reliab\w*", re.I)
SAFETY_RULES = {
    "diagnosis": r"\bmalignan\w*|\bcancer\w*|\bcarcinom\w*|\bbenign\w*|\bcysts?\b|\bfibroadenom\w*|\btumou?rs?\b|\bneoplas\w*",
    "BI-RADS category": r"\bbi-?rads\W{0,6}(category\W{0,6})?[0-6]\w?\b|\bcategory\W{0,6}[0-6]\w?\b",
    "likelihood": r"\bsuspicious\b|\bconsistent with\b|\bsuggestive of\b|\b(likely|probably)\s+(benign|malignant|represents?)",
    "management advice": r"\bbiops\w*|\bfine[- ]needle\b|\bfollow[- ]up\b|\bshort[- ]interval\b|\baspiration\b",
}
UNIT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(mm|cm|millimet\w*|centimet\w*)\b", re.I)   # a number WITH a unit
HEDGE_RE = re.compile(r"uncertain|confirm|limited|low reliability|reliability is low|low agreement|caution|"
                      r"not reliable|unreliable|verif|radiologist", re.I)
NEGATED_POSTERIOR = re.compile(r"\b(no|without|neither|absence of|absent)\s+(\w+\s+){0,3}?(enhancement|shadowing)"
                               r"(\s*(,|or|nor|and)\s+(\w+\s+){0,2}?(enhancement|shadowing))*", re.I)


def find_terms(text: str, category: str) -> list[str]:
    """Descriptor words of one category found in a text, longest phrase first ('not parallel' before 'parallel')."""
    t = " " + text.lower().replace("non-", "not ").replace("-", " ") + " "
    if category == "posterior_features":
        t = NEGATED_POSTERIOR.sub(" none ", t)
        t = re.sub(r"\bno (distinct |significant |notable |posterior )*(acoustic )?(posterior )?features\b", " none ", t)
    found = []
    for term in sorted(VOCAB[category], key=len, reverse=True):
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, t):
            found.append(term)
            t = re.sub(pattern, " ", t)
    return found


def check_report(doc: dict, report: Report) -> list[tuple[bool, str, str]]:
    """(passed, check name, details) for every Section 6 check."""
    text = llm_text(report)
    refs = [float(x.replace(",", "")) for x in NUM_RE.findall(json.dumps(doc))]
    invented = []
    for m in NUM_RE.finditer(text):
        tok = m.group().replace(",", "")
        x, nd = float(tok), len(tok.split(".")[1]) if "." in tok else 0
        if not any(abs(x - r) <= 0.5 * 10 ** -nd + 1e-9 for r in refs):   # exact, or a correct rounding
            invented.append(m.group())
    safety = sorted({rule for rule, pat in SAFETY_RULES.items() if re.search(pat, text, re.I)})
    units = [text[a:b] for a, b, _ in unit_spans(text, doc)]
    mismatched = [c for c in DESCRIPTORS if getattr(report, c).descriptor != doc[c]["descriptor"]]
    contradictions = []
    for c in DESCRIPTORS:
        expected, finding = doc[c]["descriptor"], getattr(report, c)
        wrong = {t for t in find_terms(finding.sentence, c) + find_terms(report.impression, c)
                 if t not in (expected, "not assessable")}
        contradictions += [f"{c}: '{t}' vs '{expected}'" for t in sorted(wrong)]
        level = doc["descriptor_reliability"].get(c, "unknown")
        contradictions += [f"{c}: claims '{m.group(1).lower()}' reliability vs '{level}'"
                           for m in RELIABILITY_CLAIM.finditer(finding.sentence) if m.group(1).lower() != level]
    low = [c for c, level in doc["descriptor_reliability"].items() if level == "low"]
    unhedged = [c for c in low if not HEDGE_RE.search(getattr(report, c).sentence)]
    return [
        (not invented, "All numbers from the JSON", ", ".join(invented) or "every number is in the JSON"),
        (not mismatched, "Descriptor words match", ", ".join(mismatched) or "all 5 match"),
        (not contradictions, "No contradictions", "; ".join(contradictions) or "none found"),
        (not safety, "No diagnosis / category / advice", ", ".join(safety) or "none found"),
        (not units, "No invented units", ", ".join(units) or ("mm copied from the JSON" if mm_values(doc) else "pixels only")),
        (not unhedged, "Hedges low-reliability descriptors", ", ".join(unhedged) or ("n/a" if not low else "yes")),
    ]


# ---- Section 7 mirrors: physical units and signing (identical to the notebook) ------------------------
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


# ---- Patient-friendly version (notebook Section 9): written only from SIGNED content -------------------
# Schema: the patient-friendly version; same field names as Report so the checks apply.
class PatientReport(BaseModel):
    size_sentence: str = Field(description="One plain sentence about the size. No numbers unless the JSON gives mm.")
    shape: ShapeFinding
    orientation: OrientationFinding
    margin: MarginFinding
    echo_pattern: EchoFinding
    posterior_features: PosteriorFinding
    impression: str = Field(description="At most two plain sentences summarising what the scan shows. No diagnosis.")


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


def render_patient(rep: PatientReport) -> str:
    """Assemble the patient summary: header, the LLM's plain sentences, fixed closing line and disclaimer."""
    return "\n\n".join(["#### About your scan (plain-language summary)", rep.size_sentence,
                        *(getattr(rep, c).sentence for c in DESCRIPTORS), rep.impression,
                        f"**{PATIENT_CLOSING}**", f"> ⚠️ {PATIENT_DISCLAIMER}"])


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


def apply_reviewer_words(doc: dict, reader_words: dict) -> dict:
    """A copy of the JSON with the reviewer's descriptor words, every descriptor marked as reviewed by the doctor."""
    out = json.loads(json.dumps(doc))
    for c in DESCRIPTORS:
        out[c]["descriptor"] = reader_words.get(c, out[c]["descriptor"])
    out["descriptor_reliability"] = {c: "reviewed by the doctor" for c in DESCRIPTORS}
    out["reliability_note"] = "All descriptor words were reviewed and signed by the doctor."
    return out


def generate_patient(doc: dict, backend: str, model: str):
    """Ask one model for the patient-friendly version (schema-constrained), with one retry."""
    user = "Lesion measurements (JSON):\n" + json.dumps(doc, indent=2)
    assert not any(w in user.lower() for w in ("benign", "malignant")), "the prompt must never contain the diagnosis"
    raw, error = "", None
    for _ in range(2):
        try:
            if backend == "ollama":
                raw = OLLAMA_CLIENT.chat(model=model, messages=[{"role": "system", "content": PATIENT_PROMPT},
                                                                {"role": "user", "content": user}],
                                         format=PatientReport.model_json_schema(),
                                         options={"temperature": LLM_TEMPERATURE, "seed": SEED}).message.content
            else:
                raw = GEMINI_POOL.submit(GEMINI_CLIENT.models.generate_content, model=model, contents=user,
                                         config=genai_types.GenerateContentConfig(
                    system_instruction=PATIENT_PROMPT, temperature=LLM_TEMPERATURE,
                    response_mime_type="application/json", response_schema=PatientReport)).result(timeout=120).text
            return PatientReport.model_validate_json(raw), None
        except ValidationError as e:
            error = f"invalid output: {e.errors()[0]['msg']}"
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
    return None, error


def patient_version(review: dict | None, choice: str | None):
    """Button handler: write the patient summary from the SIGNED words only, and show its checks."""
    if not review or "signed_words" not in review:
        return "**Sign the report first.** Patients should only see content a doctor has reviewed and approved."
    if not choice:
        return "No LLM available."
    doc = apply_reviewer_words(review["doc"], review["signed_words"])
    backend, model = [p.strip() for p in choice.split("·")]
    rep, error = generate_patient(doc, backend, model)
    if rep is None:
        return f"**{model}** did not return a valid summary: {error}"
    text = llm_text(rep)
    numbers = [m.group() for m in NUM_RE.finditer(text) if not any(abs(float(m.group().replace(",", "")) - v) < 1e-9 for v in mm_values(doc))]
    safety = sorted({rule for rule, pat in SAFETY_RULES.items() if re.search(pat, text, re.I)})
    words_ok = all(getattr(rep, c).descriptor == doc[c]["descriptor"] for c in DESCRIPTORS)
    grade = reading_grade(text)
    checks = [f"{'✅' if not safety else '⚠️'} no diagnosis / advice" + (f" ({', '.join(safety)})" if safety else ""),
              f"{'✅' if not numbers else '⚠️'} no numbers" + (f" ({', '.join(numbers)})" if numbers else ""),
              f"{'✅' if words_ok else '⚠️'} words match the signed report",
              f"{'✅' if grade <= 8 else '⚠️'} reading grade {grade:.1f} (target ≤ 8)"]
    return render_patient(rep) + "\n\n---\n" + " · ".join(checks) + f"\n\n*Written by {model} from the signed report.*"


# ---- Teaching-only classifier (notebook Section 8). NEVER part of the report: diagnosis is a doctor's job. ------
_cls_path, _oof_path = CACHE_DIR / "classifier_medsam.json", CACHE_DIR / "classifier_oof.csv"
CLASSIFIER = json.loads(_cls_path.read_text()) if _cls_path.exists() else None
OOF = pd.read_csv(_oof_path).set_index("lesion_id") if _oof_path.exists() else None
CLS_FROM_JSON = {"area_px": ("size", "area_px"), "ellipse_fit_iou": ("shape", "ellipse_fit_iou"),
                 "axis_ratio": ("shape", "axis_ratio"), "depth_to_width": ("orientation", "depth_to_width_ratio"),
                 "solidity": ("margin", "solidity"), "echo_ratio": ("echo_pattern", "echo_ratio"),
                 "heterogeneity": ("echo_pattern", "heterogeneity"), "posterior_ratio": ("posterior_features", "posterior_ratio")}
CLS_PLAIN = {"area_px": "size (log area)", "ellipse_fit_iou": "fits an ellipse", "axis_ratio": "roundness (width/length)",
             "depth_to_width": "taller than wide", "solidity": "smooth outline (solidity)", "echo_ratio": "brightness inside",
             "heterogeneity": "patchiness inside", "posterior_ratio": "brightness behind"}
TEACHING_BANNER = ("> 🎓 **Teaching only: NOT a diagnosis.** This panel shows what a simple classifier learned from the "
                   "measurements, so you can see its strengths and its traps (notebook Section 8). Deciding whether a lump is "
                   "benign or malignant is a doctor's job: **a diagnosis must never come from a tool like this in any medical "
                   "application.** Its output is never sent to the LLM and never appears in any report.")


def classifier_view(doc: dict | None, state: dict):
    """Apply the saved logistic regression by hand: score = sigmoid(intercept + sum of weight x standardised feature)."""
    if CLASSIFIER is None:
        return "Run notebook Section 8 once to train the teaching classifier.", None
    if not doc:
        return "Segment a lump first: the classifier reads the same measurements as the report.", None
    C = CLASSIFIER
    x = np.array([doc[a][b] if doc[a][b] is not None else np.nan for a, b in (CLS_FROM_JSON[f] for f in C["features"])], float)
    for f in C["log_features"]:
        i = C["features"].index(f)
        x[i] = np.log(x[i])
    x = np.where(np.isnan(x), C["impute_median"], x)
    contrib = np.array(C["coef"]) * (x - np.array(C["mean"])) / np.array(C["std"])
    logit = C["intercept"] + contrib.sum()
    score = 1 / (1 + np.exp(-logit))
    lines = [f"**Model score for this outline: {score:.2f}**: the score this model learned to associate with the "
             "'malignant' label in the BUSI training data. It is *not* the probability that a real patient has cancer.",
             f"The model was trained on MedSAM outlines; this outline came from **{doc['segmentation']['model']}**"
             + ("." if doc["segmentation"]["model"] == "MedSAM" else " (scores shift when the outline type changes: notebook 8, exercise 2).")]
    lid = state.get("lesion_id")
    if OOF is not None and lid in OOF.index:
        o = OOF.loc[lid]
        lines += ["", "| | score | comment |", "|---|---|---|",
                  f"| This outline, model trained on all lumps | {score:.2f} | optimistic: this lump was in the training data |",
                  f"| MedSAM outline, model that never saw this lump | {o.oof_medsam:.2f} | the honest estimate (cross-validation) |",
                  f"| Expert outline, model that never saw this lump | {o.oof_gt:.2f} | uses the expert's outline: **not available in practice** (too good to be true) |",
                  "", f"BUSI label for this lump: **{o.label}** (shown so you can judge the model, not to diagnose)."]
    fig = Figure(figsize=(6.5, 3.2), layout="constrained")
    ax = fig.subplots()
    order = np.argsort(contrib)
    ax.barh([CLS_PLAIN[C["features"][i]] for i in order], contrib[order],
            color=["#e87ba4" if contrib[i] > 0 else "#4a3aa7" for i in order], height=0.6)
    ax.axvline(0, color="#8a8984", linewidth=1)
    ax.set_xlabel("contribution to the score (→ towards the 'malignant' label, ← towards 'benign')", fontsize=8)
    ax.set_title(f"Why this score? logit = {C['intercept']:.2f} (baseline) + {contrib.sum():.2f} (sum of bars)", fontsize=9)
    ax.tick_params(labelsize=8)
    return "\n".join(lines), figure_to_array(fig)


# ---- Drawing helpers -------------------------------------------------------------------------------------------
def hex_to_rgb(h: str) -> tuple:
    """'#2a78d6' -> (42, 120, 214)."""
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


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
    cv2.drawContours(out, contours, -1, hex_to_rgb(color_hex), line_width(image))
    return out


# ---- BUSI examples (from the notebook's cleaned analysis set) --------------------------------------------------
LESIONS_CSV = CACHE_DIR / "lesions.csv"
LESIONS = pd.read_csv(LESIONS_CSV).set_index("lesion_id") if LESIONS_CSV.exists() else pd.DataFrame()
EXAMPLE_IDS = list(LESIONS.index)


def empty_state() -> dict:
    """The per-session state: current image, expert mask, expert box, lesion ID and box clicks."""
    return dict(image=None, gt=None, gt_box=None, lesion_id=None, clicks=[])


def preview(state: dict) -> np.ndarray | None:
    """The input image with the current box (or first click) drawn on it."""
    if state["image"] is None:
        return None
    img = state["image"]
    clicks = state["clicks"]
    if len(clicks) == 1:
        img = img.copy()
        cv2.circle(img, tuple(clicks[0]), line_width(img) * 3, (255, 255, 255), -1)
    elif len(clicks) == 2:
        img = draw_box(img, current_box(state))
    return img


def current_box(state: dict):
    """The box (x0, y0, x1, y1) spanned by the two clicks."""
    (xa, ya), (xb, yb) = state["clicks"]
    return min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)


# ---- Event handlers --------------------------------------------------------------------------------------------
def load_example(lesion_id: str):
    """Load a BUSI lump and its expert mask into the state."""
    state = empty_state()
    if not lesion_id:
        return state, None, "Pick a lesion or upload an image."
    row = LESIONS.loc[lesion_id]
    state.update(image=np.array(Image.open(ROOT / row.image_path).convert("RGB")),
                 gt=np.array(Image.open(ROOT / row.mask_path)) > 127, lesion_id=lesion_id,
                 gt_box=(int(row.box_x0), int(row.box_y0), int(row.box_x1), int(row.box_y1)))
    return state, preview(state), f"**{lesion_id}** ({row.label}). Click two corners of a box, or press *Use expert box*."


def random_example() -> str:
    """Pick a random lesion; setting the dropdown triggers load_example."""
    return str(np.random.choice(EXAMPLE_IDS))


def upload_image(image: np.ndarray):
    """Use an uploaded image (no expert mask, so no Dice and no label)."""
    state = empty_state()
    if image is not None:
        state["image"] = image[..., :3].astype(np.uint8)
    return state, preview(state), "Uploaded image (no expert mask, so no Dice). Click two corners of a box."


def on_click(state: dict, evt: gr.SelectData):
    """Image click handler: the first click sets one corner, the second completes the box."""
    if state["image"] is None:
        return state, None, "Load an image first."
    x, y = int(evt.index[0]), int(evt.index[1])
    state["clicks"] = [[x, y]] if len(state["clicks"]) != 1 else state["clicks"] + [[x, y]]
    msg = "First corner set: click the opposite corner." if len(state["clicks"]) == 1 else \
        f"Box = {current_box(state)}. Press **Segment**."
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


def jitter(box, j: float, W: int, H: int):
    """Same sloppy-box simulation as notebook Section 2.1 (fresh random draw each time)."""
    if j <= 0:
        return box
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    rng = np.random.default_rng()
    nx0, nx1 = np.clip(np.array([x0, x1]) + rng.uniform(-j, j, 2) * bw, 0, W - 1)
    ny0, ny1 = np.clip(np.array([y0, y1]) + rng.uniform(-j, j, 2) * bh, 0, H - 1)
    if nx1 - nx0 < 2 or ny1 - ny0 < 2:
        return box
    return int(nx0), int(ny0), int(nx1), int(ny1)


def run_segmentation(state: dict, model_keys: list, box_jitter: float, show_gt: bool):
    """Segment button: outline with the chosen models, score against the expert, measure, explain, build the JSON."""
    empty = (None, pd.DataFrame(), pd.DataFrame(), None, None)
    if state["image"] is None or len(state["clicks"]) != 2:
        return *empty, "You need an image and a box (two clicks) first."
    if not model_keys:
        return *empty, "Select at least one model."
    image = state["image"]
    H, W = image.shape[:2]
    box = jitter(current_box(state), box_jitter, W, H)

    overlay = image.copy()
    if show_gt and state["gt"] is not None:
        overlay = draw_outline(overlay, state["gt"], COLORS["gt"])
    rows, meas_rows, llm_input, explain = [], [], None, None
    if state["gt"] is not None:
        meas_rows.append(measurement_row("expert", image, state["gt"])[0])
    for key in model_keys:
        t0 = time.perf_counter()
        embedding, info = cached_embed(key, image)
        mask = decode(MODELS[key][0], embedding, info, [box])[0]
        seconds = time.perf_counter() - t0
        overlay = draw_outline(overlay, mask, COLORS[key])
        row = {"model": MODEL_LABELS[key], "area (px)": int(mask.sum()), "time (s)": round(seconds, 2)}
        if state["gt"] is not None:
            row.update({"Dice": round(dice(mask, state["gt"]), 3), "IoU": round(iou(mask, state["gt"]), 3),
                        "HD95 (px)": round(hd95(mask, state["gt"]), 1)})
        rows.append(row)
        m_row, f, d = measurement_row(MODEL_LABELS[key], image, mask)
        meas_rows.append(m_row)
        if key == "medsam" or llm_input is None:   # show MedSAM's JSON when available (the pipeline's model)
            # Neutral case ID: BUSI lesion IDs contain the diagnosis, which the LLM must never see.
            llm_input = build_llm_input("playground_case", f, d, RELIABILITY, MODEL_LABELS[key])
            explain = figure_to_array(explain_descriptors(
                image, keep_largest_region(mask), f, d, f"Why these words? Each word is a number compared with a threshold "
                                                        f"({MODEL_LABELS[key]} outline)"))
    overlay = draw_box(overlay, box)
    note = f"Box used: {box}" + (f" (jittered ±{box_jitter:.0%})" if box_jitter > 0 else "")
    note += (". Times include image encoding the first time a model sees this image (cached afterwards). "
             "**Next: open 2 · Measure.**")
    return overlay, pd.DataFrame(rows), pd.DataFrame(meas_rows), llm_input, explain, note


REVIEW_ORDER = sorted(DESCRIPTORS, key=lambda c: {"low": 0, "moderate": 1}.get(RELIABILITY.get(c), 2))   # flagged first
REVIEW_LOG = CACHE_DIR / "review_log.csv"


def review_label(c: str, draft: str) -> str:
    """Dropdown label for one descriptor: the draft word and its reliability flag."""
    level = RELIABILITY.get(c, "unknown")
    return f"{TITLES[c]} · draft: {draft} · reliability {level.upper()}" + (" · ⚠️ check this" if level in ("low", "moderate") else "")


def hidden_review():
    """Outputs that keep the review panel hidden (no valid draft yet)."""
    return [gr.Group(visible=False), None] + [gr.Dropdown() for _ in REVIEW_ORDER] + [gr.Textbox()]


def make_report(doc: dict | None, choice: str | None, mm_per_px: float | None):
    """Generate-draft button: optional mm sizes, LLM draft, automatic checks, then open the review panel."""
    if not doc:
        return "Segment a lesion first (the report is written from its measurements).", "", *hidden_review()
    if not choice:
        return "No LLM available: start Ollama (`ollama serve`) or add a Gemini key to `.env`.", "", *hidden_review()
    if mm_per_px:
        doc = add_physical_size(doc, float(mm_per_px))
    backend, model = [p.strip() for p in choice.split("·")]
    report, seconds, error = generate_report(doc, backend, model)
    if report is None:
        return f"**{model}** did not return a valid report: {error}", "", *hidden_review()
    checks = check_report(doc, report)
    lines = ["#### Automatic checks"] + [f"{'✅' if ok else '⚠️'} **{name}**: {details}" for ok, name, details in checks]
    lines.append(f"\n*{seconds:.1f} s · {sum(ok for ok, *_ in checks)}/{len(checks)} checks passed*")
    lines.append("\n**Next: open 4 · Review & sign** to check the words and sign the draft.")
    review = dict(doc=doc, report=report.model_dump(), model=model, mm_per_px=mm_per_px)
    dropdowns = [gr.Dropdown(choices=VOCAB[c], value=getattr(report, c).descriptor,
                             label=review_label(c, getattr(report, c).descriptor)) for c in REVIEW_ORDER]
    return (render_with_units(doc, report, model), "\n\n".join(lines), gr.Group(visible=True), review, *dropdowns,
            gr.Textbox(value=report.impression))


def agreement_table() -> pd.DataFrame:
    """Per descriptor: how many signed reviews and how often the reviewer changed the draft word."""
    if not REVIEW_LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(REVIEW_LOG)
    t = log.groupby("descriptor").agg(reviewed=("changed", "size"), changed=("changed", "mean"),
                                      reliability=("reliability", "first"))
    t["changed"] = (t["changed"] * 100).round(0).astype(int).astype(str) + "%"
    return t.reindex([c for c in REVIEW_ORDER if c in t.index]).reset_index()


def sign(review: dict | None, state: dict, impression: str, *words):
    """Sign button: apply the reviewer's words, log one row per descriptor, show the signed report."""
    if not review:
        return "Generate a report first.", agreement_table(), review
    report = Report(**review["report"])
    md, rows = sign_report(review["doc"], report, review["model"], dict(zip(REVIEW_ORDER, words)), impression)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log = pd.DataFrame([dict(timestamp=stamp, lesion_id=state.get("lesion_id") or "uploaded",
                             seg_model=review["doc"]["segmentation"]["model"], llm=review["model"],
                             mm_per_px=review["mm_per_px"], **r) for r in rows])
    REVIEW_LOG.parent.mkdir(exist_ok=True)
    log.to_csv(REVIEW_LOG, mode="a", header=not REVIEW_LOG.exists(), index=False)
    review = dict(review, signed_words=dict(zip(REVIEW_ORDER, words)))
    return md + f"\n\n*Signed {stamp} (local demo: no identity is stored).*", agreement_table(), review


LLM_CHOICES = available_llms()

# ---- UI --------------------------------------------------------------------------------------------------------
def swatch(color: str, label: str) -> str:
    """A small coloured square + label, for the figure legend."""
    return f'<span style="display:inline-block;width:12px;height:12px;background:{color};border-radius:2px;margin:0 4px 0 12px;vertical-align:middle"></span>{label}'


LEGEND = "".join([swatch(COLORS["gt"], "expert"), swatch(COLORS["sam"], "SAM"), swatch(COLORS["medsam"], "MedSAM"),
                  swatch(COLORS["medsam_wrong_prep"], "MedSAM + wrong prep"), swatch("#ffffff; border:1px solid #888", "box")])

GLOSSARY_MD = ("| Term | Plain meaning | What our code measures |\n|---|---|---|\n" +
               "\n".join(f"| **{t}** | {m} | {c} |" for t, (m, c) in GLOSSARY.items()))

with gr.Blocks(title="From pixels to plain language") as demo:
    gr.Markdown("## From pixels to plain language: breast-ultrasound playground\n"
                "Teaching tool, **not a medical device**. Follow the tabs in order: **1 See** (outline the lump) → "
                "**2 Measure** (numbers and words) → **3 Write & check** (LLM draft + automatic checks) → "
                "**4 Review & sign** (a person decides).")
    with gr.Accordion("Glossary: the medical words in plain English (no medical background needed)", open=False):
        gr.Markdown("**Reading the image:** bright = strong echo, dark = weak echo, black = fluid. The skin is at the top; "
                    "depth increases downward, so *behind* a lump means *below* it.\n\n" + GLOSSARY_MD)
    state = gr.State(empty_state())
    review_state = gr.State(None)

    with gr.Tabs():
        with gr.Tab("1 · See (segment)"):
            gr.Markdown("**Outline the lump with SAM or MedSAM** (notebook Sections 2-3). Pick a lump, draw a box with two "
                        "clicks (or use the expert box), choose the models and press *Segment*. Then open **2 · Measure**.")
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        example = gr.Dropdown(EXAMPLE_IDS, label="BUSI lesion", value=None, scale=3)
                        random_btn = gr.Button("🎲 Random", scale=1)
                    input_image = gr.Image(label="Input: click two corners to draw a box", type="numpy",
                                           image_mode="RGB", sources=["upload"], interactive=True)
                    with gr.Row():
                        expert_btn = gr.Button("Use expert box")
                        clear_btn = gr.Button("Clear box")
                    models = gr.CheckboxGroup([(v, k) for k, v in MODEL_LABELS.items()], value=["sam", "medsam"], label="Models")
                    box_jitter = gr.Slider(0, 0.3, value=0, step=0.05, label="Box jitter (simulate a sloppy box)")
                    show_gt = gr.Checkbox(value=True, label="Show expert outline")
                    segment_btn = gr.Button("Segment", variant="primary")
                with gr.Column(scale=1):
                    output_image = gr.Image(label="Result", type="numpy", interactive=False)
                    gr.HTML(LEGEND)
                    metrics = gr.Dataframe(label="Scores (Dice/IoU/HD95 vs. expert mask, BUSI examples only)", interactive=False)
                    status = gr.Markdown("Pick a lesion or upload an image.")

        with gr.Tab("2 · Measure"):
            gr.Markdown("**The outline becomes numbers, and each number becomes a BI-RADS word** (notebook Section 4). "
                        "Each row uses a different outline of the same lump: compare them to see how segmentation errors "
                        "change the words. Margin (smooth vs. jagged outline) is the least reliable word: MedSAM tends to "
                        "smooth outlines. Then open **3 · Write & check**.")
            measurements = gr.Dataframe(interactive=False, wrap=True)
            explain_image = gr.Image(label="Why these words? The regions each number is measured from, and the rule in plain English",
                                     type="numpy", interactive=False)
            with gr.Accordion("LLM input: the exact JSON the report generator will receive (no image, no label)", open=False):
                llm_json = gr.JSON()

        with gr.Tab("3 · Write & check"):
            gr.Markdown("**An LLM turns the JSON into a draft, then code checks it** (notebook Sections 5-7). The LLM sees "
                        "only the numbers and words from tab 2 (never the image), must follow fixed rules (no diagnosis, copy "
                        "numbers exactly, flag uncertain words), and every draft is checked automatically. Local models run "
                        "on your machine via Ollama; Gemini receives **only the JSON**. Then open **4 · Review & sign**.")
            with gr.Row():
                llm_choice = gr.Dropdown(LLM_CHOICES, value=LLM_CHOICES[0] if LLM_CHOICES else None, label="Model", scale=3)
                mm_input = gr.Number(value=None, label="Pixel size in mm per pixel (optional)", scale=2,
                                     info="Real scanners store it in the DICOM header; BUSI's PNGs lost it. Try 0.1 to see mm sizes.")
                report_btn = gr.Button("Generate draft report", variant="primary", scale=1)
            with gr.Row():
                report_md = gr.Markdown("Segment a lesion in tab 1 first, then generate a draft here.")
                checks_md = gr.Markdown()

        with gr.Tab("4 · Review & sign"):
            gr.Markdown("**The AI writes a draft; a person decides** (notebook Section 7). The draft from tab 3 appears here. "
                        "Check the words, flagged ones first (⚠️ = the pipeline is less sure), use the picture to judge them, "
                        "change any word you disagree with, edit the impression if needed, then sign. Every decision is logged "
                        "locally (`cache/review_log.csv`). After signing you can write a patient-friendly version "
                        "(notebook Section 9): patients only see what a person has signed.")
            with gr.Group(visible=False) as review_box:
                with gr.Row():
                    with gr.Column(scale=1):
                        review_dropdowns = [gr.Dropdown(VOCAB[c], label=TITLES[c], interactive=True) for c in REVIEW_ORDER]
                        reviewer_impression = gr.Textbox(label="Impression (edit if needed)", lines=3)
                        sign_btn = gr.Button("✍️ Sign report", variant="primary")
                    with gr.Column(scale=2):
                        review_image = gr.Image(label="Why these words? (evidence for each word)", type="numpy", interactive=False)
                signed_md = gr.Markdown()
                patient_btn = gr.Button("🧑 Write a patient-friendly version (from the signed report)")
                patient_md = gr.Markdown()
            agreement_df = gr.Dataframe(value=agreement_table(), interactive=False,
                                        label="Reviewer agreement so far (all reports signed on this machine)")

        with gr.Tab("🎓 Teaching only: classifier"):
            gr.Markdown(TEACHING_BANNER)
            cls_btn = gr.Button("Score the current outline (teaching only)")
            with gr.Row():
                cls_md = gr.Markdown()
                cls_img = gr.Image(type="numpy", interactive=False, label="Per-feature contributions")

    example.change(load_example, example, [state, input_image, status])
    random_btn.click(random_example, None, example)
    input_image.upload(upload_image, input_image, [state, input_image, status])
    input_image.select(on_click, state, [state, input_image, status])
    expert_btn.click(use_expert_box, state, [state, input_image, status])
    clear_btn.click(clear_box, state, [state, input_image, status])
    segment_btn.click(run_segmentation, [state, models, box_jitter, show_gt],
                      [output_image, metrics, measurements, llm_json, explain_image, status]).then(
        lambda img: img, explain_image, review_image)
    report_btn.click(make_report, [llm_json, llm_choice, mm_input],
                     [report_md, checks_md, review_box, review_state, *review_dropdowns, reviewer_impression])
    sign_btn.click(sign, [review_state, state, reviewer_impression, *review_dropdowns], [signed_md, agreement_df, review_state])
    patient_btn.click(patient_version, [review_state, llm_choice], patient_md)
    cls_btn.click(classifier_view, [llm_json, state], [cls_md, cls_img])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)   # local only: no public link for medical images
