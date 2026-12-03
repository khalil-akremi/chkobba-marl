"""Repository hygiene: no source file is hidden from git by .gitignore.

Regression test: `.gitignore` once contained `models/`, which also matched
the source package `marl/models/`, so a fresh clone could not import any
RL algorithm.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["game", "agents", "environment", "evaluation", "marl", "api", "tests", "scripts", "configs"]


def _is_git_repo() -> bool:
    return shutil.which("git") is not None and (ROOT / ".git").exists()


@pytest.mark.skipif(not _is_git_repo(), reason="needs git and a git checkout")
def test_no_source_file_is_gitignored():
    files = [str(p.relative_to(ROOT)) for pkg in PACKAGES for p in (ROOT / pkg).rglob("*")
             if p.is_file() and p.suffix in {".py", ".yaml", ".md", ".txt"} and "__pycache__" not in p.parts]
    assert files
    res = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=ROOT,
                         input="\n".join(files), capture_output=True, text=True)
    ignored = [line for line in res.stdout.splitlines() if line.strip()]
    assert ignored == [], f"source files ignored by .gitignore: {ignored}"
