"""
Export the PDF of the code: deliverables/MedSAM_LLM_Pipeline.pdf

    uv run python scripts/export_pdf.py

Contents: the executed notebook (code, comments and outputs), then an appendix with the build scripts.
(Optional: not part of scripts/rebuild.sh.)
The notebook is converted to HTML with nbconvert, the appendix is syntax-highlighted with pygments, and the result is
printed to PDF by the installed Google Chrome through Playwright (no LaTeX needed). The PDF has no author field.
"""
import re
import tempfile
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import BashLexer, PythonLexer

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "MedSAM_LLM_Pipeline.ipynb"
OUT = ROOT / "deliverables" / "MedSAM_LLM_Pipeline.pdf"
APPENDIX = ["scripts/rebuild.sh", "scripts/run_app.sh", "scripts/check_consistency.py", "scripts/build_deck.py",
            "scripts/capture_app.py", "scripts/export_pdf.py"]
PROGRESS = re.compile(r"\d+%\|.*\|")               # tqdm progress bars: noise on paper

PRINT_CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font-size: 10.5pt; }
.jp-Notebook, .jp-Cell { padding: 0 !important; }
pre, code, .highlight pre { white-space: pre-wrap !important; word-break: break-word; font-size: 8.6pt; }
.jp-RenderedMarkdown pre, .jp-RenderedMarkdown pre code { font-size: 6.4pt; }   /* wide ASCII diagrams */
img { max-width: 100% !important; height: auto; page-break-inside: avoid; }
table { font-size: 8.8pt; }
h1 { break-before: page; }
h1:first-of-type { break-before: avoid; }
.jp-InputArea, .jp-OutputArea-child { page-break-inside: auto; }
.appendix h1 { font-size: 16pt; }
.appendix .highlight { border: 1px solid #ddd; padding: 6px; }
"""


def clean_notebook(nb):
    """Drop progress bars (tqdm text on stderr and progress widgets) so the paper version stays readable."""
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for out in cell.get("outputs", []):
            if "application/vnd.jupyter.widget-view+json" in out.get("data", {}):
                continue                                         # an interactive progress widget
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                text = "".join(out.get("text", ""))
                lines = [l for l in text.splitlines() if not PROGRESS.search(l) and l.strip()]
                if not lines:
                    continue
                out["text"] = "\n".join(lines) + "\n"
            kept.append(out)
        cell["outputs"] = kept
    return nb


def appendix_html() -> str:
    """The build scripts, syntax-highlighted, each under its own heading."""
    parts = ['<div class="appendix">']
    for i, rel in enumerate(APPENDIX):
        lexer = BashLexer() if rel.endswith(".sh") else PythonLexer()
        code = highlight((ROOT / rel).read_text(), lexer, HtmlFormatter(nowrap=False))
        parts.append(f"<h1>Appendix {chr(65 + i)}: {rel}</h1>{code}")
    parts.append("</div>")
    return "\n".join(parts)


def main() -> None:
    """Build the HTML, print it to PDF with Chrome, and report the page count."""
    nb = clean_notebook(nbformat.read(NOTEBOOK, as_version=4))
    exporter = HTMLExporter(template_name="lab")
    exporter.exclude_input_prompt = exporter.exclude_output_prompt = True
    html, _ = exporter.from_notebook_node(nb)
    style = f"<style>{PRINT_CSS}\n{HtmlFormatter().get_style_defs('.highlight')}</style>"
    html = re.sub(r"<title>.*?</title>", "<title>From Pixels to Plain Language: code</title>", html, flags=re.S)
    html = html.replace("</head>", style + "</head>").replace("</body>", appendix_html() + "</body>")
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page_file = Path(tmp) / "notebook.html"
        page_file.write_text(html)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.goto(page_file.as_uri(), wait_until="load")
            page.wait_for_timeout(1500)                         # let MathJax / images settle
            page.pdf(path=str(OUT), format="A4", print_background=True, display_header_footer=True,
                     header_template="<span></span>",
                     footer_template='<div style="font-size:8px;width:100%;text-align:center;">'
                                     '<span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                     margin={"top": "14mm", "bottom": "16mm", "left": "12mm", "right": "12mm"})
            browser.close()
    print(f"Saved {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
