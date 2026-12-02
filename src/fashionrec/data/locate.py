"""Find the raw H&M files (articles.csv, customers.csv, transactions_train.csv, images/).

Kaggle has moved competition data before: it used to be at /kaggle/input/<competition>/ and in
2026 it is at /kaggle/input/competitions/<competition>/. So on Kaggle the configured folder is a
first guess, and the whole of /kaggle/input is searched when the files aren't there.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

REQUIRED = ("articles.csv", "customers.csv", "transactions_train.csv")
KAGGLE_INPUT = "/kaggle/input"
COMPETITION = "h-and-m-personalized-fashion-recommendations"


def has_data(folder: Path) -> bool:
    return all((folder / f).is_file() for f in REQUIRED)


def _search(root: Path, max_depth: int = 4) -> list[Path]:
    found = []
    for here, dirs, _ in os.walk(root, followlinks=True):
        p = Path(here)
        depth = len(p.relative_to(root).parts)
        if has_data(p):
            found.append(p)
        # never walk the 105,000 product pictures, and don't go deeper than input/<kind>/<owner>/<name>
        dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d != "images")
    return found


def _listing(root: Path, depth: int = 2) -> str:
    if not root.is_dir():
        return f"{root} does not exist"
    lines = []
    for here, dirs, files in os.walk(root, followlinks=True):
        p = Path(here)
        level = len(p.relative_to(root).parts)
        if level >= depth:
            dirs[:] = []
        dirs[:] = sorted(d for d in dirs if d != "images")
        if p != root:
            lines.append("  " * (level - 1) + f"{p.name}/  ({len(files)} files)")
        if len(lines) >= 30:
            lines.append("  ...")
            break
    return "\n".join(lines) if lines else f"{root} is empty: no data is attached"


@lru_cache(maxsize=8)
def find_raw_dir(configured: str, kaggle_input: str | None = None) -> Path:
    """Return the folder that holds the H&M CSV files, or stop with a message that says what to do."""
    kaggle_input = kaggle_input or KAGGLE_INPUT
    want = Path(configured)
    if has_data(want):
        return want
    root = Path(kaggle_input)
    on_kaggle = str(want).startswith(kaggle_input) or root.is_dir()
    if not on_kaggle:
        raise FileNotFoundError(
            f"The data files ({', '.join(REQUIRED)}) are not in {want.resolve()}. "
            "For the laptop sample, run .\\fr sample first (make sample on macOS/Linux).")

    slug = want.name or COMPETITION
    for guess in (root / "competitions" / slug, root / slug, root / "competitions" / COMPETITION, root / COMPETITION):
        if has_data(guess):
            print(f"data found at {guess}")
            return guess
    hits = _search(root) if root.is_dir() else []
    if hits:
        best = min(hits, key=lambda p: (p.name != slug, len(p.parts), str(p)))
        print(f"data found at {best}")
        return best
    raise FileNotFoundError(
        "The H&M competition data is not attached to this notebook "
        f"(no folder under {root} has {', '.join(REQUIRED)}).\n"
        f"What {root} contains:\n{_listing(root)}\n"
        "To fix it:\n"
        f"  1. Accept the competition rules: https://www.kaggle.com/competitions/{COMPETITION}/rules (guide Part 4 step 3).\n"
        "  2. Open the notebook for editing. In the right-hand panel: Input > Add Input > Competitions >\n"
        "     H&M Personalized Fashion Recommendations > + (guide Part 7.1 step 5).\n"
        "  3. Save Version > Save & Run All again.")
