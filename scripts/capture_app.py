"""
Take one screenshot per app tab for the slides (figures/app_*.png).

Start the app first (`scripts/run_app.sh`, or Section 10 of the notebook), then run:
    uv run python scripts/capture_app.py

Uses the installed Google Chrome through Playwright (no browser download). The script signs one demo report, which
appends rows to cache/review_log.csv; it removes exactly those rows afterwards (earlier reviews are kept).
"""
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
URL = "http://127.0.0.1:7860"
LESION = "malignant_082_m0"          # the jagged lump from the notebook primer
LLM = "gemini · gemini-3.8-flash"    # fastest model for the demo; any available model works
REVIEW_LOG = ROOT / "cache" / "review_log.csv"


def pick(page, label: str, value: str, typed: str | None = None):
    """Choose `value` in the Gradio dropdown whose label is `label` (typing `typed`, default `value`, to filter)."""
    box = page.get_by_label(label, exact=True)
    box.click()
    box.fill("")                                     # clear (Control+A only moves the cursor on macOS)
    box.press_sequentially(typed or value, delay=15)  # typing (not fill) triggers Gradio's filter
    exact = page.locator(f'[role=option][aria-label="{value}"]')
    (exact if exact.count() else page.locator("[role=option]").filter(has_text=typed or value)).first.click()


def shot(page, name: str):
    """Wait for images to paint, then save a full-page screenshot as figures/app_<name>.png."""
    page.wait_for_timeout(800)                       # let images finish painting
    page.screenshot(path=str(FIG / f"app_{name}.png"), full_page=True)
    print("saved", FIG / f"app_{name}.png")


# The demo signature must not pollute real review data: remember how many log lines exist, restore afterwards.
log_before = REVIEW_LOG.read_text().splitlines(keepends=True) if REVIEW_LOG.exists() else None
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 950}, device_scale_factor=1.5)
    page.goto(URL)
    page.wait_for_selector("text=1 · See (segment)")

    # 1 · See: load a lump, use the expert box, segment with SAM + MedSAM.
    pick(page, "BUSI lesion", LESION)
    page.wait_for_selector("text=Click two corners of a box")
    page.get_by_role("button", name="Use expert box").click()
    page.wait_for_selector("text=Expert (tight) box")
    page.get_by_role("button", name="Segment", exact=True).click()
    page.wait_for_selector("text=Next: open 2 · Measure", timeout=180_000)
    shot(page, "1_see")

    # 2 · Measure: the table and the "why these words?" picture.
    page.get_by_role("tab", name="2 · Measure").click()
    page.wait_for_selector("text=Why these words?")
    shot(page, "2_measure")

    # 3 · Write & check: one draft report and its automatic checks.
    page.get_by_role("tab", name="3 · Write & check").click()
    pick(page, "Model", LLM, typed="gemini")
    page.get_by_role("button", name="Generate draft report").click()
    page.wait_for_selector("text=checks passed", timeout=180_000)
    shot(page, "3_write")

    # 4 · Review & sign: change the low-reliability margin word, sign, write the patient version.
    page.get_by_role("tab", name="4 · Review & sign").click()
    margin = page.get_by_label(re.compile(r"^Margin · draft"))
    new_word = "circumscribed" if margin.input_value() == "not circumscribed" else "not circumscribed"
    margin.click()
    margin.fill("")
    margin.press_sequentially(new_word, delay=15)
    page.locator(f'[role=option][aria-label="{new_word}"]').first.click()
    page.get_by_role("button", name="✍️ Sign report").click()
    page.wait_for_selector("text=Reviewed and signed", timeout=60_000)
    page.get_by_role("button", name="🧑 Write a patient-friendly version (from the signed report)").click()
    page.wait_for_selector("text=About your scan", timeout=180_000)
    shot(page, "4_review")

    # 🎓 Teaching-only classifier.
    page.get_by_role("tab", name="🎓 Teaching only: classifier").click()
    page.get_by_role("button", name="Score the current outline (teaching only)").click()
    page.wait_for_selector("text=Model score for this outline", timeout=60_000)
    shot(page, "5_classifier")
    browser.close()

if log_before is None:
    REVIEW_LOG.unlink(missing_ok=True)               # the demo signature is not real review data
else:
    REVIEW_LOG.write_text("".join(log_before))       # keep earlier (real) reviews, drop the demo rows
