"""
Rebuild-safety checks. Run after the notebook (scripts/rebuild.sh does it for you):

    uv run python scripts/check_consistency.py

1. Mirrors: app.py copies code from the notebook (so the notebook stays self-contained). Every shared constant and
   copied function must be identical in both files, and the app's measurements must equal the notebook's cached ones.
2. Docstrings: every function and class has one (Pydantic schema classes get a comment line instead, because a
   docstring would become part of the JSON schema sent to the LLM).
3. Anonymity: no user name, home path, git identity or API-key fragment in any file that would be shared.

Exits with an error message on the first group of failures.
"""
import ast
import getpass
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK, APP = ROOT / "MedSAM_LLM_Pipeline.py", ROOT / "app.py"
SHARED_CONSTANTS = ["THRESHOLDS", "VOCAB", "SYSTEM_PROMPT", "PATIENT_PROMPT", "GLOSSARY", "SAFETY_RULES", "RULE_4",
                    "SYSTEM_PROMPT_MM", "PIXEL_LIMITATION", "PATIENT_CLOSING", "PATIENT_DISCLAIMER", "DESCRIPTORS"]
COPIED_FUNCTIONS = ["rule_text", "explain_descriptors", "add_physical_size", "system_prompt_for", "mm_values",
                    "unit_spans", "render_with_units", "sign_report", "apply_reviewer_words", "count_syllables",
                    "reading_grade", "render_patient"]
failures: list[str] = []


def definitions(path: Path) -> tuple[str, dict, dict]:
    """Source text, top-level assignments (name -> source of the value) and functions (name -> source)."""
    src = path.read_text()
    tree = ast.parse(src)
    assigns, funcs = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigns[node.targets[0].id] = ast.get_source_segment(src, node.value)
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = ast.get_source_segment(src, node)
    return src, assigns, funcs


def same_value(source: str):
    """A literal's value (so comments and line breaks do not matter); the source text for expressions."""
    try:
        return ast.literal_eval(source)
    except (ValueError, SyntaxError):
        return source


def check_mirrors() -> None:
    """Shared constants and copied functions must be character-for-character identical in notebook and app."""
    _, nb_assign, nb_funcs = definitions(NOTEBOOK)
    _, app_assign, app_funcs = definitions(APP)
    for name in SHARED_CONSTANTS:
        if name not in nb_assign or name not in app_assign:
            failures.append(f"mirror: {name} missing in {'notebook' if name not in nb_assign else 'app.py'}")
        elif same_value(nb_assign[name]) != same_value(app_assign[name]):
            failures.append(f"mirror: {name} differs between the notebook and app.py")
    for name in COPIED_FUNCTIONS:
        if name not in nb_funcs or name not in app_funcs:
            failures.append(f"mirror: function {name} missing in {'notebook' if name not in nb_funcs else 'app.py'}")
        elif nb_funcs[name] != app_funcs[name]:
            failures.append(f"mirror: function {name} differs between the notebook and app.py")


def check_measurements(n_lumps: int = 3) -> None:
    """The app's measure_lesion() and describe() must reproduce the notebook's cached features on real lumps."""
    features = ROOT / "cache" / "features.csv"
    if not features.exists():
        print("  (skipped: no full-run cache/features.csv yet)")
        return
    import numpy as np
    import pandas as pd
    from PIL import Image
    sys.path.insert(0, str(ROOT))
    import app                                                     # loads the models; takes ~20 s
    cached = pd.read_csv(features).query("source == 'gt'").set_index("lesion_id")
    lesions = pd.read_csv(ROOT / "cache" / "lesions.csv").set_index("lesion_id")
    for lid in list(cached.index[:n_lumps]):
        row = lesions.loc[lid]
        image = np.array(Image.open(ROOT / row.image_path).convert("RGB"))
        mask = np.array(Image.open(ROOT / row.mask_path)) > 127
        f = app.measure_lesion(image, mask)
        for key, value in f.items():
            if not np.isclose(value, cached.loc[lid, key], rtol=1e-6, equal_nan=True):
                failures.append(f"measurement: {lid} {key}: app {value:.6g} vs notebook {cached.loc[lid, key]:.6g}")
        words = app.describe(f)
        failures.extend(f"descriptor: {lid} {d}: app {w!r} vs notebook {cached.loc[lid, d]!r}"
                        for d, w in words.items() if w != cached.loc[lid, d])


def check_docstrings() -> None:
    """Every function and class documents itself; Pydantic schema classes carry a comment line instead."""
    for path in [NOTEBOOK, APP, *sorted((ROOT / "scripts").glob("*.py"))]:
        src = path.read_text()
        lines = src.split("\n")
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or ast.get_docstring(node):
                continue
            is_schema = isinstance(node, ast.ClassDef) and any(getattr(b, "id", "") == "BaseModel" for b in node.bases)
            if not (is_schema and lines[node.lineno - 2].lstrip().startswith("#")):
                failures.append(f"docstring: {path.relative_to(ROOT)}:{node.lineno} {node.name}")


def shared_files() -> list[Path]:
    """Files a reviewer receives: everything git would share, plus the deliverables."""
    git = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True)
    if git.returncode == 0:
        files = [ROOT / f for f in git.stdout.split("\n") if f]
    else:                                                          # not a git checkout (e.g. a downloaded zip)
        skip = {".venv", "data", "cache", "cache_quick", "figures_quick", "deliverables", "__pycache__", ".git"}
        files = [f for f in ROOT.rglob("*") if f.is_file() and not skip & set(f.relative_to(ROOT).parts)
                 and f.name != ".env"]
    return files + sorted((ROOT / "deliverables").glob("*.pptx"))


def check_anonymity() -> None:
    """No identifying string (taken from this machine at run time, never written into the repo) in shared files."""
    patterns = {getpass.getuser(), str(Path.home())}
    for key in ("user.name", "user.email"):
        value = subprocess.run(["git", "config", "--get", key], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if value:
            patterns.add(value)
    env = ROOT / ".env"
    if env.exists():
        patterns |= {line.split("=", 1)[1].strip()[:8] for line in env.read_text().splitlines()
                     if "=" in line and line.split("=", 1)[1].strip()}
    patterns = {p.lower() for p in patterns if len(p) >= 4}
    for path in shared_files():
        if path.suffix == ".pptx":
            with zipfile.ZipFile(path) as z:
                text = " ".join(z.read(n).decode("utf8", "ignore") for n in z.namelist() if n.endswith(".xml"))
        elif path.suffix in {".py", ".ipynb", ".md", ".toml", ".sh", ".txt", ".html", ".json", ".csv", ".lock"}:
            text = path.read_text(errors="ignore")
        else:
            continue
        lowered = text.lower()
        if any(p in lowered for p in patterns):
            failures.append(f"anonymity: {path.relative_to(ROOT)} contains an identifying string")


if __name__ == "__main__":
    for name, check in [("mirrors", check_mirrors), ("measurements", check_measurements),
                        ("docstrings", check_docstrings), ("anonymity", check_anonymity)]:
        before = len(failures)
        print(f"- {name} ...")
        check()
        print(f"  {'OK' if len(failures) == before else f'{len(failures) - before} problem(s)'}")
    if failures:
        print("\nFAILED:\n" + "\n".join(f"  {f}" for f in failures))
        sys.exit(1)
    print("\nAll consistency checks passed ✔")
