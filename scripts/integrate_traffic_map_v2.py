
"""Integrate Traffic Map 2.0 into the existing Streamlit dashboard.

Run from the project root:
    python scripts/integrate_traffic_map_v2.py

Changes only the st.Page entry titled "Traffic Map".
Keeps all other pages and the original map code untouched.
"""

from __future__ import annotations

import ast
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MAIN_FILE = ROOT / "app/main.py"
MAP_FILE = ROOT / "app/pages/traffic_map_v2.py"
WRAPPER_FILE = ROOT / "app/pages/nav_traffic_map_v2.py"

PAGE_TITLE = "Traffic Map"
NEW_PAGE_PATH = "pages/nav_traffic_map_v2.py"


# =====================================================
# 1. NAVIGATION WRAPPER
# =====================================================

WRAPPER_CODE = '''"""Traffic Map 2.0 dashboard navigation entry."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pages.traffic_map_v2 import render

render()
'''


# =====================================================
# 2. FIND EXISTING TRAFFIC MAP NAVIGATION
# =====================================================

def find_traffic_map_page(source: str):
    tree = ast.parse(source, filename=str(MAIN_FILE))

    matches = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "st"
            and node.func.attr == "Page"
        ):
            continue

        for keyword in node.keywords:
            if (
                keyword.arg == "title"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == PAGE_TITLE
            ):
                matches.append(node)
                break

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one st.Page entry with "
            'title="Traffic Map", '
            f"but found {len(matches)}. "
            "No files were modified."
        )

    page_call = matches[0]

    if page_call.args:
        return page_call.args[0]

    page_keywords = [
        kw.value
        for kw in page_call.keywords
        if kw.arg == "page"
    ]

    if len(page_keywords) == 1:
        return page_keywords[0]

    raise RuntimeError(
        "Traffic Map page argument not found."
    )


# =====================================================
# 3. REPLACE PAGE ARGUMENT
# =====================================================

def byte_offset(
    lines: list[str],
    lineno: int,
    column: int,
) -> int:
    previous_lines = sum(
        len(line.encode("utf-8"))
        for line in lines[:lineno - 1]
    )

    return previous_lines + column


def update_navigation(source: str) -> str:
    old_page = find_traffic_map_page(source)

    lines = source.splitlines(keepends=True)

    start = byte_offset(
        lines,
        old_page.lineno,
        old_page.col_offset,
    )

    end = byte_offset(
        lines,
        old_page.end_lineno,
        old_page.end_col_offset,
    )

    original_bytes = source.encode("utf-8")

    new_bytes = (
        original_bytes[:start]
        + repr(NEW_PAGE_PATH).encode("utf-8")
        + original_bytes[end:]
    )

    updated = new_bytes.decode("utf-8")

    # Verify the updated file still contains valid Python.
    ast.parse(updated, filename=str(MAIN_FILE))

    return updated


# =====================================================
# 4. WRITE FILE SAFELY
# =====================================================

def atomic_write(path: Path, content: str):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(
        path.name + ".tmp"
    )

    temp.write_text(
        content,
        encoding="utf-8",
    )

    os.replace(temp, path)


# =====================================================
# 5. MAIN
# =====================================================

def main():
    if not MAIN_FILE.is_file():
        raise FileNotFoundError(
            f"Main dashboard not found: {MAIN_FILE}"
        )

    if not MAP_FILE.is_file():
        raise FileNotFoundError(
            f"Traffic Map 2.0 not found: {MAP_FILE}"
        )

    # Do not overwrite custom navigation wrappers.
    if WRAPPER_FILE.exists():
        existing = WRAPPER_FILE.read_text(
            encoding="utf-8"
        )

        if existing != WRAPPER_CODE:
            raise RuntimeError(
                "Existing wrapper contains different code. "
                "No files were modified."
            )

    # Validate the new navigation wrapper.
    ast.parse(
        WRAPPER_CODE,
        filename=str(WRAPPER_FILE),
    )

    source = MAIN_FILE.read_text(
        encoding="utf-8"
    )

    updated = update_navigation(source)

    if updated == source:
        print("Traffic Map 2.0 is already connected.")

    else:
        backup_dir = ROOT / "app/_backups"

        backup_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = (
            datetime.now(timezone.utc)
            .strftime("%Y%m%d_%H%M%S_%f")
        )

        backup_file = (
            backup_dir / f"main_before_map_v2_{timestamp}.py"
        )

        shutil.copy2(
            MAIN_FILE,
            backup_file,
        )

        print(
            "Backup saved:",
            backup_file.relative_to(ROOT),
        )

    # Create wrapper first, then update the main app.
    atomic_write(
        WRAPPER_FILE,
        WRAPPER_CODE,
    )

    if updated != source:
        atomic_write(
            MAIN_FILE,
            updated,
        )

    print("\nTRAFFIC MAP 2.0 INTEGRATION COMPLETE")
    print(f"Route: {PAGE_TITLE}")
    print(f"Page: {NEW_PAGE_PATH}")
    print("Other navigation entries unchanged.")
    print("Original Traffic Map code preserved.")
    print("\nRun: streamlit run app/main.py")


if __name__ == "__main__":
    main()
