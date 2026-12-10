
"""YOLO26m CCTV Explorer with local and cloud-demo support."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]

ACTIVITY = (
    ROOT / "data/processed/analytics/image_activity.parquet"
)

DETECTIONS = (
    ROOT
    / "data/processed/vehicle_detection_yolo26m/detections.parquet"
)

IMAGE_ROOT = ROOT / "data/raw/cctv_images"
DEMO_ROOT = ROOT / "data/demo"
DEMO_INDEX = DEMO_ROOT / "demo_index.csv"

VEHICLE_CLASSES = (
    "Car", "Motorcycle", "Bus", "Truck"
)

COLORS = {
    "Car": "#22c55e",
    "Motorcycle": "#f97316",
    "Bus": "#38bdf8",
    "Truck": "#e879f9",
    "Vehicle": "#facc15",
}


def demo_mode():
    return (
        os.environ.get("BANGKOK_DEMO_MODE") == "1"
        or not IMAGE_ROOT.is_dir()
    )


def choose_column(columns, *names):
    available = {
        str(column).lower(): column
        for column in columns
    }

    for name in names:
        if name.lower() in available:
            return available[name.lower()]

    return None


def vehicle_label(value):
    if pd.isna(value):
        return "Vehicle"

    label = str(value).strip().lower()

    try:
        number = float(label)
        if number.is_integer():
            label = str(int(number))
    except ValueError:
        pass

    coco = {
        "2": "Car",
        "3": "Motorcycle",
        "5": "Bus",
        "7": "Truck",
    }

    names = {
        "car": "Car",
        "motorcycle": "Motorcycle",
        "motorbike": "Motorcycle",
        "bus": "Bus",
        "truck": "Truck",
    }

    return coco.get(
        label,
        names.get(label, "Vehicle"),
    )


def extract_boxes(df):
    formats = [
        ("x1", "y1", "x2", "y2"),
        ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("x_min", "y_min", "x_max", "y_max"),
        ("left", "top", "right", "bottom"),
    ]

    for names in formats:
        columns = [
            choose_column(df.columns, name)
            for name in names
        ]

        if all(column is not None for column in columns):
            result = df[columns].copy()
            result.columns = ["x1", "y1", "x2", "y2"]
            return result

    column = choose_column(
        df.columns,
        "bbox_xyxy", "xyxy", "bbox", "box",
    )

    if column is None:
        raise ValueError(
            "Unknown bounding box format: "
            f"{df.columns.tolist()}"
        )

    def parse(value):
        if isinstance(value, str):
            value = ast.literal_eval(value)

        if value is None or len(value) != 4:
            return [float("nan")] * 4

        return list(value)

    return pd.DataFrame(
        df[column].map(parse).tolist(),
        columns=["x1", "y1", "x2", "y2"],
        index=df.index,
    )


@st.cache_data(show_spinner="Loading CCTV metadata...")
def load_images():
    df = pd.read_parquet(ACTIVITY)

    required = {
        "image_id",
        "camera_id",
        "timestamp",
        "file_path",
        "district_th",
        "car_count",
        "motorcycle_count",
        "bus_count",
        "truck_count",
        "total_vehicle_count",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = df[list(required)].copy()

    df["image_id"] = df["image_id"].astype("string")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if (
        df["timestamp"].isna().any()
        or df["image_id"].duplicated().any()
    ):
        raise ValueError("Invalid image metadata")

    if demo_mode():
        if not DEMO_INDEX.is_file():
            raise FileNotFoundError(
                "Missing data/demo/demo_index.csv. "
                "Run prepare_deploy_images.py."
            )

        index = pd.read_csv(
            DEMO_INDEX,
            usecols=["image_id"],
            dtype={"image_id": "string"},
        )

        df = df.loc[
            df["image_id"].isin(index["image_id"])
        ].copy()

        if df.empty:
            raise ValueError(
                "No matching demo image IDs found"
            )

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour

    return df


@st.cache_data(show_spinner="Loading YOLO detections...")
def load_detections():
    df = pd.read_parquet(DETECTIONS)

    image_col = choose_column(df.columns, "image_id")

    class_col = choose_column(
        df.columns,
        "class_name",
        "vehicle_class",
        "class_label",
        "label",
        "class",
        "class_id",
        "cls",
        "name",
    )

    confidence_col = choose_column(
        df.columns,
        "confidence", "conf", "score",
    )

    if image_col is None or class_col is None:
        raise ValueError(
            f"Unknown detection schema: {df.columns.tolist()}"
        )

    coords = extract_boxes(df)

    result = pd.DataFrame({
        "image_id": df[image_col].astype("string"),
        "vehicle_class": df[class_col].map(vehicle_label),
        "confidence": (
            pd.to_numeric(
                df[confidence_col],
                errors="coerce",
            )
            if confidence_col is not None
            else 1.0
        ),
    })

    for column in ["x1", "y1", "x2", "y2"]:
        result[column] = pd.to_numeric(
            coords[column],
            errors="coerce",
        )

    result["confidence"] = (
        result["confidence"].fillna(0.0)
    )

    if (
        result["confidence"].max() > 1
        and result["confidence"].max() <= 100
    ):
        result["confidence"] /= 100.0

    result = result.dropna(
        subset=[
            "image_id", "x1", "y1", "x2", "y2"
        ]
    )

    return result, confidence_col is not None


def resolve_image_path(file_path, camera_id):
    raw = Path(str(file_path)).expanduser()

    candidates = [
        raw,
        ROOT / raw,
        ROOT / "data/raw" / raw,
        IMAGE_ROOT / raw,
        IMAGE_ROOT / str(camera_id) / raw.name,
        (
            DEMO_ROOT / "cctv_images"
            / str(camera_id) / raw.name
        ),
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


def draw_boxes(image, boxes, show_confidence=True):
    result = image.copy()
    draw = ImageDraw.Draw(result)

    width, height = result.size

    for item in boxes.itertuples(index=False):
        x1, y1, x2, y2 = (
            float(item.x1),
            float(item.y1),
            float(item.x2),
            float(item.y2),
        )

        if all(
            0 <= value <= 1.0001
            for value in [x1, y1, x2, y2]
        ):
            x1 *= width
            x2 *= width
            y1 *= height
            y2 *= height

        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        label = item.vehicle_class

        color = COLORS.get(
            label,
            COLORS["Vehicle"],
        )

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=max(2, width // 450),
        )

        text = (
            f"{label} {item.confidence:.2f}"
            if show_confidence
            else label
        )

        bounds = draw.textbbox(
            (x1, y1),
            text,
        )

        label_width = bounds[2] - bounds[0] + 8
        label_height = bounds[3] - bounds[1] + 6

        label_y = (
            y1 - label_height
            if y1 >= label_height
            else y1
        )

        draw.rectangle(
            [
                x1,
                label_y,
                x1 + label_width,
                label_y + label_height,
            ],
            fill=color,
        )

        draw.text(
            (x1 + 4, label_y + 3),
            text,
            fill="black",
        )

    return result


def render():
    st.title("CCTV Explorer")

    st.caption(
        "Explore CCTV snapshots with "
        "YOLO26m vehicle detections."
    )

    if demo_mode():
        st.info(
            "Online demo: a representative subset "
            "of CCTV images is available for browsing. "
            "All analytics still use the complete "
            "61,319-image dataset."
        )

    try:
        images = load_images()
        detections, has_scores = load_detections()

    except (
        FileNotFoundError,
        ValueError,
    ) as exc:
        st.error(str(exc))
        return

    camera_info = (
        images.groupby("camera_id")["district_th"]
        .first()
        .to_dict()
    )

    c1, c2, c3 = st.columns([2, 2, 1])

    with c1:
        camera = st.selectbox(
            "Camera",
            sorted(camera_info),
            format_func=lambda ident: (
                f"Camera #{ident} · {camera_info[ident]}"
            ),
        )

    camera_images = images.loc[
        images["camera_id"].eq(camera)
    ]

    with c2:
        date = st.selectbox(
            "Date",
            sorted(camera_images["date"].unique()),
            format_func=lambda value: (
                value.strftime("%d %b %Y")
            ),
        )

    camera_day = camera_images.loc[
        camera_images["date"].eq(date)
    ]

    with c3:
        hour = st.selectbox(
            "Hour",
            ["All"] + sorted(
                camera_day["hour"].unique().tolist()
            ),
            format_func=lambda value: (
                "All hours"
                if value == "All"
                else f"{value:02d}:00"
            ),
        )

    frames = (
        camera_day
        if hour == "All"
        else camera_day.loc[
            camera_day["hour"].eq(hour)
        ]
    )

    frames = (
        frames.sort_values(["timestamp", "image_id"])
        .reset_index(drop=True)
    )

    if frames.empty:
        st.info("No images for this selection.")
        return

    scope = f"{camera}|{date}|{hour}"

    if (
        st.session_state.get("explorer_scope") != scope
        or "explorer_frame" not in st.session_state
    ):
        st.session_state["explorer_scope"] = scope
        st.session_state["explorer_frame"] = 1

    previous, next_button, position = st.columns(
        [1, 1, 3]
    )

    with previous:
        if st.button(
            "← Previous",
            disabled=st.session_state["explorer_frame"] <= 1,
        ):
            st.session_state["explorer_frame"] -= 1

    with next_button:
        if st.button(
            "Next →",
            disabled=(
                st.session_state["explorer_frame"]
                >= len(frames)
            ),
        ):
            st.session_state["explorer_frame"] += 1

    with position:
        if len(frames) == 1:
            st.caption("Snapshot 1 of 1")
        else:
            st.slider(
                "Snapshot",
                min_value=1,
                max_value=len(frames),
                key="explorer_frame",
            )

    selected = frames.iloc[
        st.session_state["explorer_frame"] - 1
    ]

    st.subheader(
        f"Camera #{camera} · "
        f"{selected['timestamp']:%d %b %Y, %H:%M:%S}"
    )

    show_boxes = st.checkbox(
        "Show bounding boxes",
        value=True,
    )

    left_filter, right_filter = st.columns([3, 1])

    with left_filter:
        allowed = st.multiselect(
            "Vehicle classes",
            VEHICLE_CLASSES,
            default=list(VEHICLE_CLASSES),
        )

    with right_filter:
        threshold = st.slider(
            "Minimum confidence",
            0.0,
            1.0,
            0.25,
            0.05,
            disabled=not has_scores,
        )

    current = detections.loc[
        detections["image_id"].eq(
            selected["image_id"]
        )
    ]

    filtered = current.loc[
        current["vehicle_class"].isin(allowed)
    ]

    if has_scores:
        filtered = filtered.loc[
            filtered["confidence"] >= threshold
        ]

    file_path = resolve_image_path(
        selected["file_path"],
        camera,
    )

    if file_path is None:
        st.error(
            "Image not found: "
            f"{selected['file_path']}"
        )
        return

    with Image.open(file_path) as source:
        original = source.convert("RGB")

    display = (
        draw_boxes(
            original,
            filtered,
            show_confidence=has_scores,
        )
        if show_boxes
        else original
    )

    image_col, stats_col = st.columns(
        [3, 1],
        gap="large",
    )

    with image_col:
        st.image(
            display,
            caption=file_path.name,
            use_container_width=True,
        )

    with stats_col:
        st.markdown("**Model predictions**")

        st.metric(
            "Total vehicles",
            int(selected["total_vehicle_count"]),
        )

        for name, column in [
            ("Cars", "car_count"),
            ("Motorcycles", "motorcycle_count"),
            ("Buses", "bus_count"),
            ("Trucks", "truck_count"),
        ]:
            st.metric(
                name,
                int(selected[column]),
            )

        st.caption(
            f"Boxes after display filters: {len(filtered)}"
        )

    with st.expander("Detection details"):
        st.dataframe(
            filtered[
                [
                    "vehicle_class",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                ]
            ].round(3),
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "Detections are predictions, not "
        "ground-truth annotations. Saved counts "
        "are calculated before display filters."
    )


if __name__ == "__main__":
    st.set_page_config(
        page_title="CCTV Explorer",
        layout="wide",
    )

    render()
