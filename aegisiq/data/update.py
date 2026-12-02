"""Fetch the latest Cricsheet IPL zip before seeding, so a rebuild picks up new matches.

    python -m aegisiq.data.update        # then: python -m aegisiq.data.seed

The download replaces ``data_raw/ipl_csv.zip`` only if it is a valid zip with at least as many matches
as the copy we already have. Any failure (no network, site down, bad file) keeps the bundled copy and
exits successfully, so a deploy never breaks because Cricsheet was unreachable.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from aegisiq.config import Settings

DEFAULT_URL = "https://cricsheet.org/downloads/ipl_csv.zip"


def match_count(path: Path) -> int:
    """Number of match files in a Cricsheet CSV zip (each match is one ``<id>.csv``; ``_info.csv`` files excluded)."""
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise zipfile.BadZipFile("corrupt member")
        return sum(1 for n in z.namelist() if n.endswith(".csv") and not n.endswith("_info.csv"))


def accept(candidate: Path, current: Path) -> tuple[bool, str]:
    """Decide whether ``candidate`` should replace ``current``."""
    try:
        new = match_count(candidate)
    except (zipfile.BadZipFile, OSError) as exc:
        return False, f"downloaded file is not a valid zip ({exc})"
    old = match_count(current) if current.exists() else 0
    if new == 0:
        return False, "downloaded zip contains no matches"
    if new < old:
        return False, f"downloaded zip has fewer matches ({new}) than the current one ({old})"
    return True, f"{new} matches (was {old})"


def update(settings: Settings | None = None, url: str | None = None, timeout: int = 60) -> bool:
    settings = settings or Settings.from_env()
    url = url or os.environ.get("AEGIS_DATA_URL", DEFAULT_URL)
    target = Path(settings.raw_data)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_zip = Path(tmp) / "ipl_csv.zip"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AegisIQ data refresh"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp_zip, "wb") as f:
                shutil.copyfileobj(r, f)
        except Exception as exc:  # network errors of any kind: keep the bundled data
            print(f"[update] could not download {url}: {exc}. Keeping the bundled data.")
            return False
        ok, why = accept(tmp_zip, target)
        if not ok:
            print(f"[update] {why}. Keeping the bundled data.")
            return False
        shutil.move(str(tmp_zip), target)
        print(f"[update] updated {target.name}: {why}")
        return True


if __name__ == "__main__":
    update()
    sys.exit(0)
