
"""Connect completed analytics pages to the existing Streamlit dashboard.

Run from project root:
    python scripts/integrate_dashboard_pages.py

Only replaces the page arguments of the Overview,
Congestion Factors, and Congestion Dynamics navigation entries.

Preserves existing Traffic Map and CCTV Explorer code.
"""

from __future__ import annotations

import ast
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "app/main.py"
PAGES = ROOT / "app/pages"

ROUTES = {
    "Overview": (
        "nav_overview.py",
        "overview",
    ),
    "Congestion Factors": (
        "nav_congestion_factors.py",
        "congestion_factors",
    ),
    "Congestion Dynamics": (
        "nav_congestion_dynamics.py",
        "congestion_dynamics",
    ),
}


# =====================================================
# 1. CREATE NAVIGATION WRAPPERS
# =====================================================

def wrapper_text(module: str) -> str:
    """Create an entry point that calls a page's render()."""

    return (
        '"""Dashboard navigation entry point."""\n'
        "from pathlib import Path\n"
        "import sys\n\n"
        "PROJECT_ROOT = Path(__file__).resolve().parents[2]\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        f"from app.pages.{module} import render\n\n"
        "render()\n"
    )


# =====================================================
# 2. LOCATE EXISTING st.Page() CALLS
# =====================================================

def absolute_offset(
    lines: list[str],
    line: int,
    byte_column: int,
) -> int:

    prefix = sum(
        len(value)
        for value in lines[:line - 1]
    )

    preceding = (
        lines[line - 1]
        .encode("utf-8")[:byte_column]
    )

    return prefix + len(
        preceding.decode("utf-8")
    )


def selected_title(
    call: ast.Call,
) -> str | None:

    for keyword in call.keywords:

        if (
            keyword.arg == "title"
            and isinstance(
                keyword.value,
                ast.Constant,
            )
            and isinstance(
                keyword.value.value,
                str,
            )
        ):
            return keyword.value.value

    return None


# =====================================================
# 3. PLAN SAFE NAVIGATION EDITS
# =====================================================

def plan_edits(
    source: str,
) -> tuple[str, list[str]]:

    tree = ast.parse(
        source,
        filename=str(MAIN),
    )

    lines = source.splitlines(
        keepends=True
    )

    found = {
        title: []
        for title in ROUTES
    }

    visible_titles = []

    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        if not (
            isinstance(
                node.func,
                ast.Attribute,
            )
            and node.func.attr == "Page"
            and isinstance(
                node.func.value,
                ast.Name,
            )
            and node.func.value.id == "st"
        ):
            continue

        title = selected_title(node)

        if title:
            visible_titles.append(title)

        if title in found:
            found[title].append(node)

    invalid = [
        title
        for title, matches in found.items()
        if len(matches) != 1
    ]

    if invalid:
        raise RuntimeError(
            "Cannot safely update navigation. "
            f"Missing or duplicate page titles: {invalid}. "
            f"Found titles: {visible_titles}. "
            "No files changed."
        )

    edits = []

    for title, (wrapper, _) in ROUTES.items():

        call = found[title][0]

        if call.args:
            old_page = call.args[0]

        else:
            page_keywords = [
                kw
                for kw in call.keywords
                if kw.arg == "page"
            ]

            if len(page_keywords) != 1:
                raise RuntimeError(
                    f"Cannot locate page argument: {title}"
                )

            old_page = page_keywords[0].value

        start = absolute_offset(
            lines,
            old_page.lineno,
            old_page.col_offset,
        )

        end = absolute_offset(
            lines,
            old_page.end_lineno,
            old_page.end_col_offset,
        )

        replacement = repr(
            f"pages/{wrapper}"
        )

        edits.append(
            (start, end, replacement)
        )

    revised = source

    # Apply changes backwards to preserve offsets.
    for start, end, replacement in sorted(
        edits,
        reverse=True,
    ):

        revised = (
            revised[:start]
            + replacement
            + revised[end:]
        )

    # Ensure patched main.py remains valid Python.
    ast.parse(
        revised,
        filename=str(MAIN),
    )

    return revised, list(ROUTES)


# =====================================================
# 4. INTEGRATE PAGES
# =====================================================

def main():

    if not MAIN.is_file():
        raise FileNotFoundError(
            f"Missing main dashboard: {MAIN}"
        )

    # Check that all standalone pages exist.
    for title, (_, module) in ROUTES.items():

        target = PAGES / f"{module}.py"

        if not target.is_file():
            raise FileNotFoundError(
                f"Missing {target}. "
                f"Required for {title}."
            )

    source = MAIN.read_text(
        encoding="utf-8"
    )

    revised, updated_titles = (
        plan_edits(source)
    )

    # Never overwrite customized wrapper files.
    for _, (wrapper, module) in ROUTES.items():

        path = PAGES / wrapper

        if (
            path.exists()
            and path.read_text(encoding="utf-8")
            != wrapper_text(module)
        ):
            raise RuntimeError(
                f"Refusing to overwrite custom file: {path}"
            )

    # Validate wrappers before writing.
    for _, (_, module) in ROUTES.items():
        ast.parse(
            wrapper_text(module)
        )

    # Create lightweight page entry points.
    PAGES.mkdir(
        parents=True,
        exist_ok=True,
    )

    for _, (wrapper, module) in ROUTES.items():

        path = PAGES / wrapper

        path.write_text(
            wrapper_text(module),
            encoding="utf-8",
        )

    # Back up and modify main.py only when needed.
    if revised != source:

        backup_dir = ROOT / "app/_backups"

        backup_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        stamp = (
            datetime.now(timezone.utc)
            .strftime("%Y%m%d_%H%M%S_%f")
        )

        backup = (
            backup_dir / f"main_{stamp}.py"
        )

        shutil.copy2(
            MAIN,
            backup,
        )

        MAIN.write_text(
            revised,
            encoding="utf-8",
        )

        print(
            "Backup:",
            backup.relative_to(ROOT),
        )

    else:
        print(
            "Navigation already configured."
        )

    print("\nDASHBOARD INTEGRATION COMPLETED")

    for title in updated_titles:
        print(f"Connected: {title}")

    print(
        "\nTraffic Map, CCTV Explorer "
        "and Methodology routes preserved."
    )

    print(
        "\nRun: streamlit run app/main.py"
    )


if __name__ == "__main__":
    main()
