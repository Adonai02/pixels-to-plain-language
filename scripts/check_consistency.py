"""
Rebuild-safety checks. Run after the notebook (scripts/rebuild.sh does it for you):

    uv run python scripts/check_consistency.py

1. Docstrings: every function and class has one (Pydantic schema classes get a comment line instead, because a
   docstring would become part of the JSON schema sent to the LLM).
2. Privacy: no home path, git e-mail or API-key fragment in any file that would be shared. (The author's name is
   public in the README, so names are not checked.)

(The interactive app lives inside the notebook, Section 10, and calls the notebook's own functions, so there are no
copies to keep in sync.) Exits with an error message listing every failure.
"""
import ast
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "MedSAM_LLM_Pipeline.py"
failures: list[str] = []


def check_docstrings() -> None:
    """Every function and class documents itself; Pydantic schema classes carry a comment line instead."""
    for path in [NOTEBOOK, *sorted((ROOT / "scripts").glob("*.py"))]:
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


def check_privacy() -> None:
    """No private string (taken from this machine at run time, never written into the repo) in shared files."""
    patterns = {str(Path.home())}
    git_email = subprocess.run(["git", "config", "--get", "user.email"], cwd=ROOT, capture_output=True, text=True)
    email = git_email.stdout.strip()
    if email:
        patterns.add(email)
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
            failures.append(f"privacy: {path.relative_to(ROOT)} contains a home path, e-mail or API-key fragment")


if __name__ == "__main__":
    for name, check in [("docstrings", check_docstrings), ("privacy", check_privacy)]:
        before = len(failures)
        print(f"- {name} ...")
        check()
        print(f"  {'OK' if len(failures) == before else f'{len(failures) - before} problem(s)'}")
    if failures:
        print("\nFAILED:\n" + "\n".join(f"  {f}" for f in failures))
        sys.exit(1)
    print("\nAll consistency checks passed ✔")
