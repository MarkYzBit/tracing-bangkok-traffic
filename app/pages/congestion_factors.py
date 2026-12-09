
"""Explore associations between urban context and CCTV vehicle activity.

Standalone preview from project root:
    streamlit run app/pages/congestion_factors.py

For integration into the dashboard, call render() from the main app.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_FILE = ROOT / "data/processed/analytics/camera_activity_summary.csv"
HOUR_FILE = ROOT / "data/processed/analytics/camera_hour_activity.csv"

METRICS = {
    "Mean visible vehicles / image": "avg_visible_vehicles",
    "Weekday − weekend difference": "weekday_weekend_gap",
}

FACTORS = {
    "Educational POIs within 500 m": "education_pois_500m",
    "Retail POIs within 500 m": "retail_500m",
    "Transit stops within 500 m": "gtfs_stops_500m",
    "Distance to nearest transit stop (m)": "gtfs_nearest_stop_m",
}

CONTEXT_ORDER = [
    "Education only",
    "Retail only",
    "Mixed-use",
    "No nearby POI",
]


# =====================================================
# 1. LOAD DATA
# =====================================================

def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    name: str,
) -> None:
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{sorted(missing)}"
        )


@st.cache_data(
    show_spinner="Loading camera and hourly analysis..."
)
def load_data() -> pd.DataFrame:

    if not SUMMARY_FILE.exists() or not HOUR_FILE.exists():
        raise FileNotFoundError(
            "Analysis outputs not found. Run: "
            "python scripts/build_analysis_dataset.py"
        )

    camera = pd.read_csv(SUMMARY_FILE)
    hourly = pd.read_csv(HOUR_FILE)

    require_columns(
        camera,
        {
            "camera_id",
            "district_th",
            "place_context",
            "images",
            "avg_visible_vehicles",
            "school_500m",
            "higher_education_500m",
            "retail_500m",
            "gtfs_stops_500m",
            "gtfs_nearest_stop_m",
        },
        SUMMARY_FILE.name,
    )

    require_columns(
        hourly,
        {
            "camera_id",
            "date",
            "day_type",
            "images_in_hour",
            "avg_visible_vehicles",
        },
        HOUR_FILE.name,
    )

    for df, name in [
        (camera, "camera summary"),
        (hourly, "hourly activity"),
    ]:
        df["camera_id"] = pd.to_numeric(
            df["camera_id"],
            errors="raise",
        )

        if (
            df["camera_id"].isna().any()
            or (df["camera_id"] % 1 != 0).any()
        ):
            raise ValueError(
                f"Invalid camera IDs in {name}"
            )

        df["camera_id"] = df["camera_id"].astype(int)

    if camera.camera_id.duplicated().any():
        raise ValueError(
            "Camera summary contains duplicate camera IDs"
        )

    if len(camera) != 100:
        raise ValueError(
            f"Expected 100 cameras; found {len(camera)}"
        )

    if not set(hourly.camera_id).issubset(
        set(camera.camera_id)
    ):
        raise ValueError(
            "Hourly dataset contains unknown cameras"
        )

    numeric_cols = [
        "images",
        "avg_visible_vehicles",
        "school_500m",
        "higher_education_500m",
        "retail_500m",
        "gtfs_stops_500m",
        "gtfs_nearest_stop_m",
    ]

    for col in numeric_cols:
        camera[col] = pd.to_numeric(
            camera[col],
            errors="raise",
        )

        if (
            camera[col].isna().any()
            or (camera[col] < 0).any()
        ):
            raise ValueError(
                f"Invalid values in {col}"
            )

    hourly["images_in_hour"] = pd.to_numeric(
        hourly["images_in_hour"],
        errors="raise",
    )

    hourly["avg_visible_vehicles"] = pd.to_numeric(
        hourly["avg_visible_vehicles"],
        errors="raise",
    )

    if (
        hourly[
            ["images_in_hour", "avg_visible_vehicles"]
        ].isna().any().any()
        or (hourly["images_in_hour"] <= 0).any()
        or (hourly["avg_visible_vehicles"] < 0).any()
    ):
        raise ValueError(
            "Invalid hourly activity values"
        )

    if not hourly["day_type"].isin(
        ["Weekday", "Weekend"]
    ).all():
        raise ValueError(
            "Unexpected day_type in hourly dataset"
        )

    # Reconstruct daily means, weighting hourly averages
    # by their number of images.
    hourly["estimated_vehicle_sum"] = (
        hourly["avg_visible_vehicles"]
        * hourly["images_in_hour"]
    )

    daily = (
        hourly.groupby(
            ["camera_id", "date", "day_type"],
            as_index=False,
        )
        .agg(
            estimated_vehicle_sum=(
                "estimated_vehicle_sum",
                "sum",
            ),
            image_count=("images_in_hour", "sum"),
        )
    )

    daily["mean_visible"] = (
        daily["estimated_vehicle_sum"]
        / daily["image_count"]
    )

    # Give each observed day equal weight within a camera.
    camera_by_day = (
        daily.groupby(
            ["camera_id", "day_type"],
            as_index=False,
        )
        .agg(mean_visible=("mean_visible", "mean"))
    )

    wide = (
        camera_by_day.pivot(
            index="camera_id",
            columns="day_type",
            values="mean_visible",
        )
        .rename(
            columns={
                "Weekday": "weekday_mean",
                "Weekend": "weekend_mean",
            }
        )
    )

    camera = camera.merge(
        wide,
        on="camera_id",
        how="left",
        validate="one_to_one",
    )

    for col in ["weekday_mean", "weekend_mean"]:
        if col not in camera.columns:
            camera[col] = np.nan

    camera["weekday_weekend_gap"] = (
        camera["weekday_mean"]
        - camera["weekend_mean"]
    )

    camera["education_pois_500m"] = (
        camera["school_500m"]
        + camera["higher_education_500m"]
    )

    camera["has_education_500m"] = (
        camera["education_pois_500m"] > 0
    )

    camera["has_retail_500m"] = (
        camera["retail_500m"] > 0
    )

    return camera


# =====================================================
# 2. CONTEXT COMPARISON CHART
# =====================================================

def group_summary(
    data: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:

    return (
        data.dropna(subset=[metric])
        .groupby("place_context", as_index=False)
        .agg(
            cameras=("camera_id", "nunique"),
            mean_value=(metric, "mean"),
            median_value=(metric, "median"),
        )
        .round(3)
    )


def context_plot(
    data: pd.DataFrame,
    metric: str,
    title: str,
):

    grouped = group_summary(data, metric)

    return (
        alt.Chart(grouped)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "place_context:N",
                title=None,
                sort=CONTEXT_ORDER,
            ),
            x=alt.X(
                "mean_value:Q",
                title=title,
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
                alt.Tooltip(
                    "mean_value:Q",
                    title="Mean",
                    format=".2f",
                ),
                alt.Tooltip(
                    "median_value:Q",
                    title="Median",
                    format=".2f",
                ),
            ],
        )
        .properties(height=230)
    )


# =====================================================
# 3. FACTOR ASSOCIATION CHART
# =====================================================

def scatter_plot(
    data: pd.DataFrame,
    factor: str,
    metric: str,
    x_title: str,
    y_title: str,
):

    points = data.dropna(
        subset=[factor, metric]
    ).copy()

    return (
        alt.Chart(points)
        .mark_circle(
            size=95,
            opacity=0.72,
        )
        .encode(
            x=alt.X(
                f"{factor}:Q",
                title=x_title,
            ),
            y=alt.Y(
                f"{metric}:Q",
                title=y_title,
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "place_context:N",
                title="Nearby places",
            ),
            tooltip=[
                alt.Tooltip(
                    "camera_id:Q",
                    title="Camera",
                ),
                alt.Tooltip(
                    "district_th:N",
                    title="District",
                ),
                alt.Tooltip(
                    "place_context:N",
                    title="Area type",
                ),
                alt.Tooltip(
                    f"{factor}:Q",
                    title=x_title,
                    format=".1f",
                ),
                alt.Tooltip(
                    f"{metric}:Q",
                    title=y_title,
                    format=".2f",
                ),
            ],
        )
        .properties(height=310)
        .interactive()
    )


def spearman(
    data: pd.DataFrame,
    x: str,
    y: str,
) -> tuple[float | None, int]:

    paired = (
        data[[x, y]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if (
        len(paired) < 3
        or paired[x].nunique() < 2
        or paired[y].nunique() < 2
    ):
        return None, len(paired)

    correlation = paired[x].corr(
        paired[y],
        method="spearman",
    )

    return float(correlation), len(paired)


# =====================================================
# 4. STREAMLIT PAGE
# =====================================================

def render():

    st.title("What's Around a Busy Road?")

    st.caption(
        "Congestion Factors · Exploring how nearby "
        "places and transit access relate to "
        "observed vehicle activity across Bangkok."
    )

    try:
        camera = load_data()

    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    # ---------------------------------------------
    # FILTERS
    # ---------------------------------------------

    with st.expander(
        "Explore by area",
        expanded=False,
    ):

        c1, c2 = st.columns(2)

        with c1:
            district_selection = st.multiselect(
                "Districts",
                sorted(
                    camera.district_th.dropna().unique()
                ),
                placeholder="All districts",
                key="factors_districts",
            )

        with c2:
            context_selection = st.multiselect(
                "Nearby place types",
                sorted(
                    camera.place_context.dropna().unique()
                ),
                placeholder="All area types",
                key="factors_contexts",
            )

    filtered = camera.copy()

    if district_selection:
        filtered = filtered[
            filtered.district_th.isin(
                district_selection
            )
        ]

    if context_selection:
        filtered = filtered[
            filtered.place_context.isin(
                context_selection
            )
        ]

    if filtered.empty:
        st.info(
            "No cameras match these filters."
        )
        return

    # ---------------------------------------------
    # KPI CARDS
    # ---------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Cameras",
        f"{filtered.camera_id.nunique():,}",
    )

    c2.metric(
        "Districts",
        f"{filtered.district_th.nunique():,}",
    )

    c3.metric(
        "Near education",
        f"{filtered.has_education_500m.sum():,}",
    )

    c4.metric(
        "Near retail",
        f"{filtered.has_retail_500m.sum():,}",
    )

    st.caption(
        "Near = at least one selected OpenStreetMap "
        "POI within a 500 m straight-line radius."
    )

    st.divider()

    # ---------------------------------------------
    # COMPARISON BY URBAN CONTEXT
    # ---------------------------------------------

    st.subheader(
        "Do different places show different vehicle activity?"
    )

    metric_label = st.radio(
        "Compare cameras using",
        list(METRICS),
        horizontal=True,
        key="factors_metric",
    )

    metric = METRICS[metric_label]

    valid = filtered.dropna(
        subset=[metric]
    )

    if valid.empty:
        st.info(
            "Insufficient data for this metric "
            "and selection."
        )
        return

    st.altair_chart(
        context_plot(
            valid,
            metric,
            metric_label,
        ),
        use_container_width=True,
    )

    if metric == "weekday_weekend_gap":
        st.caption(
            "Positive values indicate more visible "
            "vehicles per image on weekdays. "
            "Daily means are calculated before "
            "averaging weekday and weekend values "
            "within each camera."
        )

    else:
        st.caption(
            "Each camera contributes one mean "
            "to its area's average. "
            "Camera viewpoints and road sizes "
            "are not controlled."
        )

    st.divider()

    # ---------------------------------------------
    # FACTOR ASSOCIATIONS
    # ---------------------------------------------

    st.subheader(
        "Which nearby features are associated with activity?"
    )

    factor_label = st.selectbox(
        "Choose an urban feature",
        list(FACTORS),
        key="factors_feature",
    )

    factor = FACTORS[factor_label]

    correlation, n = spearman(
        valid,
        factor,
        metric,
    )

    left, right = st.columns(
        [3, 1],
        gap="large",
    )

    with left:

        st.altair_chart(
            scatter_plot(
                valid,
                factor,
                metric,
                factor_label,
                metric_label,
            ),
            use_container_width=True,
        )

    with right:

        st.markdown(
            "**Camera-level association**"
        )

        st.metric(
            "Cameras compared",
            f"{n:,}",
        )

        st.metric(
            "Spearman ρ",
            (
                "N/A"
                if correlation is None
                else f"{correlation:+.2f}"
            ),
        )

        st.caption(
            "Spearman correlation describes "
            "a monotonic association. "
            "It does not establish causation "
            "or statistical significance."
        )

    st.divider()

    # ---------------------------------------------
    # CAMERA-LEVEL DATA EXPLORATION
    # ---------------------------------------------

    st.subheader(
        "Explore the camera-level data"
    )

    columns = [
        "camera_id",
        "district_th",
        "place_context",
        "images",
        "avg_visible_vehicles",
        "weekday_mean",
        "weekend_mean",
        "weekday_weekend_gap",
        "education_pois_500m",
        "retail_500m",
        "gtfs_stops_500m",
        "gtfs_nearest_stop_m",
    ]

    view = (
        filtered[columns]
        .sort_values("camera_id")
        .copy()
    )

    numeric = (
        view.select_dtypes(include="number")
        .columns.difference(["camera_id", "images"])
    )

    view[numeric] = view[numeric].round(2)

    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True,
        height=290,
    )

    # ---------------------------------------------
    # METHODOLOGY NOTE
    # ---------------------------------------------

    st.caption(
        "Sources: YOLO26m CCTV observations "
        "(25–31 Aug 2026), BMA GIS REST API, "
        "OpenStreetMap Overpass API, "
        "and OTP Namtang GTFS. "
        "Vehicle detections are not unique vehicles, "
        "traffic speed, or a validated congestion index. "
        "Observed relationships may reflect camera "
        "placement, time coverage, and other factors."
    )


# =====================================================
# 5. STANDALONE PREVIEW
# =====================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Bangkok CCTV | Congestion Factors",
        layout="wide",
    )

    render()
