
"""Connect the finished Data & Methodology page to the main Streamlit app.

Run from project root:
    python scripts/integrate_methodology.py
"""

from __future__ import annotations

import ast
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_FILE = ROOT / "app/main.py"
PAGE_FILE = ROOT / "app/pages/data_methodology.py"
WRAPPER_FILE = ROOT / "app/pages/nav_data_methodology.py"

PAGE_TITLE = "Data & Methodology"
NAV_PATH = "pages/nav_data_methodology.py"

WRAPPER_CODE = '''"""Streamlit navigation entry for Data & Methodology."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pages.data_methodology import render

render()
'''


def find_page_argument(source: str) -> ast.expr:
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

        title = next(
            (
                keyword.value
                for keyword in node.keywords
                if keyword.arg == "title"
            ),
            None,
        )

        if (
            isinstance(title, ast.Constant)
            and title.value == PAGE_TITLE
        ):
            matches.append(node)

    if len(matches) != 1:
        raise RuntimeError(
            f'Expected one st.Page(title="{PAGE_TITLE}") '
            f"entry, found {len(matches)}. "
            "No files changed."
        )

    call = matches[0]

    if call.args:
        return call.args[0]

    keyword_page = [
        item.value
        for item in call.keywords
        if item.arg == "page"
    ]

    if len(keyword_page) == 1:
        return keyword_page[0]

    raise RuntimeError(
        "Cannot identify the current page argument."
    )


def replace_page_argument(source: str) -> str:
    node = find_page_argument(source)
    lines = source.splitlines(keepends=True)

    def offset(line_number: int, byte_column: int) -> int:
        return (
            sum(
                len(line.encode("utf-8"))
                for line in lines[:line_number - 1]
            )
            + byte_column
        )

    start = offset(node.lineno, node.col_offset)
    end = offset(node.end_lineno, node.end_col_offset)

    raw = source.encode("utf-8")

    replaced = (
        raw[:start]
        + repr(NAV_PATH).encode("utf-8")
        + raw[end:]
    ).decode("utf-8")

    ast.parse(replaced, filename=str(MAIN_FILE))

    return replaced


def atomic_write(path: Path, content: str) -> None:
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(content, encoding="utf-8")
    os.replace(temp_path, path)


def main() -> None:
    for path in (MAIN_FILE, PAGE_FILE):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    ast.parse(
        PAGE_FILE.read_text(encoding="utf-8"),
        filename=str(PAGE_FILE),
    )

    ast.parse(
        WRAPPER_CODE,
        filename=str(WRAPPER_FILE),
    )

    if WRAPPER_FILE.exists():
        existing = WRAPPER_FILE.read_text(
            encoding="utf-8"
        )

        if existing != WRAPPER_CODE:
            raise RuntimeError(
                "Existing wrapper has custom content. "
                "No files changed: "
                f"{WRAPPER_FILE}"
            )

    original = MAIN_FILE.read_text(encoding="utf-8")
    modified = replace_page_argument(original)

    if original != modified:
        backup_dir = ROOT / "app/_backups"
        backup_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        stamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        backup = (
            backup_dir
            / f"main_before_methodology_{stamp}.py"
        )

        shutil.copy2(MAIN_FILE, backup)

        print(
            f"Backup: {backup.relative_to(ROOT)}"
        )
    else:
        print(
            "Navigation already points to the new page."
        )

    atomic_write(
        WRAPPER_FILE,
        WRAPPER_CODE,
    )

    if original != modified:
        atomic_write(
            MAIN_FILE,
            modified,
        )

    print(
        "\nDATA & METHODOLOGY INTEGRATION COMPLETE"
    )
    print("Other pages unchanged.")
    print("Run: streamlit run app/main.py")


if __name__ == "__main__":
    main()
