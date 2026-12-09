
"""CCTV Explorer entry point for the main Streamlit dashboard.

Delegates rendering to the YOLO26m Detection Explorer.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import streamlit as st


EXPLORER_FILE = (
    Path(__file__).resolve().parent
    / "detection_explorer.py"
)


def load_explorer():
    if not EXPLORER_FILE.is_file():
        raise FileNotFoundError(
            f"Detection Explorer not found: {EXPLORER_FILE}"
        )

    spec = importlib.util.spec_from_file_location(
        "bangkok_detection_explorer",
        EXPLORER_FILE,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to load detection_explorer.py"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not callable(getattr(module, "render", None)):
        raise AttributeError(
            "Detection Explorer must define render()."
        )

    return module.render


def render():
    load_explorer()()


# Compatible entry points for the existing main app.
def render_page():
    render()


def render_cctv_explorer():
    render()


def main():
    render()


if __name__ in {"__main__", "__page__"}:
    if __name__ == "__main__":
        st.set_page_config(
            page_title="Bangkok CCTV | Explorer",
            layout="wide",
        )

    render()
