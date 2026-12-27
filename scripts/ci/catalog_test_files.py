#!/usr/bin/env python3
"""Print the test files the ``catalog`` CI lane runs (catalog-tests.yml).

Every ``tests/**/test_*.py`` outside ``tests/e2e/`` whose source names the
plugin catalog or the contributor email maps. Discovery instead of a list, so a
new test that reads ``plugin-catalog/`` joins the lane without anyone editing
CI. Over-selection only costs seconds; a missed file is a test a catalog-only
PR never runs.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG_MARKERS = (
    "plugin-catalog",
    "plugin_catalog",
    "load_catalog",
    "get_catalog_dir",
    "extract-plugins",
    "fetch-plugin-stars",
    "shared_metrics_catalog",
)
CONTRIBUTOR_EMAILS = re.compile(r"contributors[/\"' ,]+emails")


def catalog_test_files(repo: Path = REPO) -> list[str]:
    out = []
    for path in sorted((repo / "tests").rglob("test_*.py")):
        rel = path.relative_to(repo).as_posix()
        if rel.startswith("tests/e2e/"):
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        # Most files mention none of these. Reserve regex scans for email maps.
        if any(marker in text for marker in CATALOG_MARKERS) or (
            "contributors" in text and CONTRIBUTOR_EMAILS.search(text)
        ):
            out.append(rel)
    return out


if __name__ == "__main__":
    print("\n".join(catalog_test_files()))
