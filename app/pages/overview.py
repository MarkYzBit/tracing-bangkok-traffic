
"""Overview page for Tracing Bangkok's Traffic.

Standalone preview:
    streamlit run app/pages/overview.py

Later, import render() into the existing main app.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data/processed/analytics/image_activity.parquet"
)

VEHICLE_TYPES = {
    "Cars": "car_count",
    "Motorcycles": "motorcycle_count",
    "Buses": "bus_count",
    "Trucks": "truck_count",
}

REQUIRED = [
    "image_id",
    "camera_id",
    "timestamp",
    "district_th",
    "place_context",
    "day_type",
    "relative_activity_index",
    "total_vehicle_count",
    *VEHICLE_TYPES.values(),
]


# =====================================================
# 1. DATA LOADING
# =====================================================

@st.cache_data(
    show_spinner="Loading CCTV observations..."
)
def load_observations() -> pd.DataFrame:

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DATA_FILE}. "
            "Run: python scripts/build_analysis_dataset.py"
        )

    data = pd.read_parquet(DATA_FILE)

    missing = sorted(
        set(REQUIRED) - set(data.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = data[REQUIRED].copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    if data["timestamp"].isna().any():
        raise ValueError(
            "Invalid CCTV timestamps."
        )

    if (
        data["image_id"].isna().any()
        or data["image_id"].duplicated().any()
    ):
        raise ValueError(
            "Image IDs must be unique and complete."
        )

    data["date"] = (
        data["timestamp"].dt.date
    )

    data["hour"] = (
        data["timestamp"].dt.hour
    )

    return data


# =====================================================
# 2. FILTERS
# =====================================================

def filter_observations(
    data: pd.DataFrame,
) -> pd.DataFrame:

    with st.expander(
        "Filter observations",
        expanded=False,
    ):

        col1, col2, col3 = st.columns(
            [2, 2, 1]
        )

        with col1:

            districts = st.multiselect(
                "Districts",
                sorted(
                    data["district_th"]
                    .dropna()
                    .unique()
                ),
                default=[],
                placeholder="All districts",
                key="overview_districts",
            )

        with col2:

            contexts = st.multiselect(
                "Nearby places",
                sorted(
                    data["place_context"]
                    .dropna()
                    .unique()
                ),
                default=[],
                placeholder="All area types",
                key="overview_contexts",
            )

        with col3:

            day_type = st.selectbox(
                "Days",
                [
                    "All days",
                    "Weekday",
                    "Weekend",
                ],
                key="overview_day_type",
            )

        st.caption(
            "Leave location filters empty "
            "to include all locations."
        )

    if districts:
        data = data[
            data["district_th"].isin(districts)
        ]

    if contexts:
        data = data[
            data["place_context"].isin(contexts)
        ]

    if day_type != "All days":
        data = data[
            data["day_type"].eq(day_type)
        ]

    return data


# =====================================================
# 3. VEHICLE COMPOSITION
# =====================================================

def vehicle_chart(data):

    totals = data[
        list(VEHICLE_TYPES.values())
    ].sum()

    total_count = int(totals.sum())

    rows = []

    for label, column in VEHICLE_TYPES.items():

        count = int(totals[column])

        rows.append({
            "Vehicle": label,
            "Detections": count,
            "Share": (
                count / total_count * 100
                if total_count else 0
            ),
        })

    chart_data = pd.DataFrame(rows)

    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Detections:Q",
                title="Detections across snapshots",
            ),
            y=alt.Y(
                "Vehicle:N",
                sort="-x",
                title=None,
            ),
            tooltip=[
                alt.Tooltip("Vehicle:N"),
                alt.Tooltip(
                    "Detections:Q",
                    format=",",
                ),
                alt.Tooltip(
                    "Share:Q",
                    format=".1f",
                    title="Share (%)",
                ),
            ],
        )
        .properties(height=240)
    )

    return chart


# =====================================================
# 4. DAILY VEHICLE ACTIVITY
# =====================================================

def daily_chart(data):

    # Average within each camera/day first.
    # This gives each camera equal weight.

    camera_day = (
        data.groupby(
            ["camera_id", "date"],
            as_index=False,
        )
        .agg(
            mean_visible=(
                "total_vehicle_count",
                "mean",
            )
        )
    )

    daily = (
        camera_day.groupby(
            "date",
            as_index=False,
        )
        .agg(
            mean_visible=(
                "mean_visible",
                "mean",
            ),
            cameras=(
                "camera_id",
                "nunique",
            ),
        )
    )

    chart = (
        alt.Chart(daily)
        .mark_line(
            point=True,
            strokeWidth=2.5,
        )
        .encode(
            x=alt.X(
                "date:T",
                title="Capture date",
                axis=alt.Axis(
                    format="%d %b",
                ),
            ),
            y=alt.Y(
                "mean_visible:Q",
                title="Mean visible vehicles / image",
                scale=alt.Scale(zero=False),
            ),
            tooltip=[
                alt.Tooltip(
                    "date:T",
                    title="Date",
                ),
                alt.Tooltip(
                    "mean_visible:Q",
                    title="Mean / image",
                    format=".2f",
                ),
                alt.Tooltip(
                    "cameras:Q",
                    title="Cameras",
                ),
            ],
        )
        .properties(height=240)
    )

    return chart


# =====================================================
# 5. HOURLY ACTIVITY
# =====================================================

def hourly_chart(data):

    # First: Average observations within
    # each camera/day/hour.

    camera_day_hour = (
        data.groupby(
            [
                "camera_id",
                "date",
                "hour",
                "day_type",
            ],
            as_index=False,
        )
        .agg(
            activity=(
                "relative_activity_index",
                "mean",
            )
        )
    )

    # Second: Average across dates for each camera.

    typical_camera_hour = (
        camera_day_hour.groupby(
            [
                "camera_id",
                "hour",
                "day_type",
            ],
            as_index=False,
        )
        .agg(
            activity=(
                "activity",
                "mean",
            )
        )
    )

    # Third: Compare hourly patterns
    # with equal camera weighting.

    hourly = (
        typical_camera_hour.groupby(
            ["hour", "day_type"],
            as_index=False,
        )
        .agg(
            activity=(
                "activity",
                "mean",
            ),
            cameras=(
                "camera_id",
                "nunique",
            ),
        )
    )

    chart = (
        alt.Chart(hourly)
        .mark_line(
            point=True,
            strokeWidth=2.5,
        )
        .encode(
            x=alt.X(
                "hour:O",
                title="Hour of day",
                sort=list(range(24)),
            ),
            y=alt.Y(
                "activity:Q",
                title="Relative vehicle activity (0–100)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "day_type:N",
                title="Day type",
            ),
            tooltip=[
                alt.Tooltip(
                    "day_type:N",
                    title="Day",
                ),
                alt.Tooltip(
                    "hour:O",
                    title="Hour",
                ),
                alt.Tooltip(
                    "activity:Q",
                    title="Activity index",
                    format=".1f",
                ),
                alt.Tooltip(
                    "cameras:Q",
                    title="Cameras",
                ),
            ],
        )
        .properties(height=310)
    )

    return chart


# =====================================================
# 6. URBAN CONTEXT
# =====================================================

def context_chart(data):

    cameras = (
        data[
            ["camera_id", "place_context"]
        ]
        .drop_duplicates()
    )

    counts = (
        cameras.groupby(
            "place_context",
            as_index=False,
        )
        .agg(
            cameras=(
                "camera_id",
                "nunique",
            )
        )
    )

    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "cameras:Q",
                title="Cameras",
            ),
            y=alt.Y(
                "place_context:N",
                title=None,
                sort="-x",
            ),
            tooltip=[
                alt.Tooltip(
                    "place_context:N",
                    title="Area type",
                ),
                alt.Tooltip(
                    "cameras:Q",
                    title="Cameras",
                ),
            ],
        )
        .properties(height=210)
    )

    return chart


# =====================================================
# 7. OVERVIEW PAGE
# =====================================================

def render():

    st.title(
        "A Week on Bangkok's Roads"
    )

    st.caption(
        "Tracing Bangkok's Traffic · "
        "CCTV snapshots enriched with nearby "
        "places and public transport"
    )

    try:
        data = load_observations()

    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    filtered = filter_observations(data)

    if filtered.empty:
        st.warning(
            "No observations match the current filters."
        )
        return

    start = (
        filtered["date"]
        .min()
        .strftime("%d %b %Y")
    )

    end = (
        filtered["date"]
        .max()
        .strftime("%d %b %Y")
    )

    st.caption(
        f"Observations: {start} – {end} · "
        f"{filtered['district_th'].nunique()} "
        "districts represented"
    )

    # -------------------------------------------------
    # KPI CARDS
    # -------------------------------------------------

    total_detections = int(
        filtered["total_vehicle_count"].sum()
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "CCTV images",
        f"{len(filtered):,}",
    )

    k2.metric(
        "Cameras",
        f"{filtered['camera_id'].nunique():,}",
    )

    k3.metric(
        "Vehicle detections",
        f"{total_detections:,}",
    )

    k4.metric(
        "Average per image",
        f"{filtered['total_vehicle_count'].mean():.2f}",
    )

    st.caption(
        "Vehicle detections are object counts "
        "across repeated CCTV snapshots, "
        "not unique vehicles or a congestion measurement."
    )

    st.divider()

    # -------------------------------------------------
    # COMPOSITION & DAILY PATTERNS
    # -------------------------------------------------

    left, right = st.columns(
        2,
        gap="large",
    )

    with left:

        st.subheader(
            "What's on the road?"
        )

        st.altair_chart(
            vehicle_chart(filtered),
            use_container_width=True,
        )

        st.caption(
            "Predicted vehicle classes. "
            "Bus and truck labels require visual QA."
        )

    with right:

        st.subheader(
            "Day by day"
        )

        st.altair_chart(
            daily_chart(filtered),
            use_container_width=True,
        )

        st.caption(
            "Each camera is weighted equally "
            "within each day."
        )

    st.divider()

    # -------------------------------------------------
    # HOURLY PATTERNS
    # -------------------------------------------------

    st.subheader(
        "The rhythm of the day"
    )

    st.altair_chart(
        hourly_chart(filtered),
        use_container_width=True,
    )

    st.caption(
        "Within-camera standardized vehicle activity, "
        "averaged by hour. The index shows relative "
        "activity, not vehicle speed or congestion."
    )

    st.divider()

    # -------------------------------------------------
    # PLACE CONTEXT & CAMERA COVERAGE
    # -------------------------------------------------

    left, right = st.columns(
        2,
        gap="large",
    )

    with left:

        st.subheader(
            "What's nearby?"
        )

        st.altair_chart(
            context_chart(filtered),
            use_container_width=True,
        )

        st.caption(
            "POI categories refer to features "
            "within 500 m of each camera."
        )

    with right:

        st.subheader(
            "Camera coverage"
        )

        coverage = (
            filtered.groupby(
                ["camera_id", "district_th"],
                as_index=False,
            )
            .agg(
                images=(
                    "image_id",
                    "size",
                ),
                mean_vehicles=(
                    "total_vehicle_count",
                    "mean",
                ),
            )
            .sort_values("camera_id")
        )

        coverage = coverage.rename(
            columns={
                "camera_id": "Camera ID",
                "district_th": "District",
                "images": "Images",
                "mean_vehicles": "Mean vehicles / image",
            }
        )

        coverage["Mean vehicles / image"] = (
            coverage["Mean vehicles / image"].round(2)
        )

        st.dataframe(
            coverage,
            use_container_width=True,
            hide_index=True,
            height=240,
        )

        st.caption(
            "Different camera viewpoints can affect "
            "visible vehicle counts."
        )

    # -------------------------------------------------
    # FOOTER
    # -------------------------------------------------

    st.divider()

    st.caption(
        "Data: Course CCTV dataset (25–31 Aug 2026) · "
        "YOLO26m vehicle detections · "
        "BMA GIS, OpenStreetMap Overpass, "
        "OTP Namtang GTFS. "
        "The sample represents monitored cameras, "
        "not every road in Bangkok."
    )


# =====================================================
# 8. STANDALONE PREVIEW
# =====================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Bangkok CCTV | Overview",
        layout="wide",
    )

    render()
