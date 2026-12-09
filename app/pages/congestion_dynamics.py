
"""Explore temporal variation in YOLO26m CCTV vehicle activity.

Standalone preview (run from project root):
    streamlit run app/pages/congestion_dynamics.py

After preview, call render() from the existing app/main.py.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
HOURLY_FILE = ROOT / "data/processed/analytics/camera_hour_activity.csv"

MEASURES = {
    "All vehicles": "avg_visible_vehicles",
    "Cars": "avg_cars",
    "Motorcycles": "avg_motorcycles",
    "Buses": "avg_buses",
    "Trucks": "avg_trucks",
}

REQUIRED = {
    "camera_id", "district_th", "place_context", "date", "hour",
    "day_type", "images_in_hour", "avg_visible_vehicles",
    "avg_relative_activity", "avg_cars", "avg_motorcycles",
    "avg_buses", "avg_trucks",
}


# =====================================================
# 1. LOAD AND VALIDATE DATA
# =====================================================

@st.cache_data(show_spinner="Loading camera-hour observations...")
def load_data() -> pd.DataFrame:
    if not HOURLY_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {HOURLY_FILE}. "
            "Run: python scripts/build_analysis_dataset.py"
        )

    data = pd.read_csv(HOURLY_FILE)

    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(
            f"Camera-hour dataset missing: {sorted(missing)}"
        )

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    if data["date"].isna().any():
        raise ValueError("Invalid capture dates")

    for col in ["camera_id", "hour", "images_in_hour"]:
        data[col] = pd.to_numeric(data[col], errors="raise")

        if (
            data[col].isna().any()
            or not (data[col] % 1 == 0).all()
        ):
            raise ValueError(f"Invalid integer data in {col}")

        data[col] = data[col].astype(int)

    for col in [*MEASURES.values(), "avg_relative_activity"]:
        data[col] = pd.to_numeric(
            data[col], errors="raise"
        )

        if (
            data[col].isna().any()
            or (data[col] < 0).any()
        ):
            raise ValueError(f"Invalid values in {col}")

    if not data["hour"].between(0, 23).all():
        raise ValueError("Capture hour must be 0–23")

    if not (data["images_in_hour"] > 0).all():
        raise ValueError("Invalid image counts")

    if not data["day_type"].isin(
        ["Weekday", "Weekend"]
    ).all():
        raise ValueError("Unexpected day_type values")

    if data[["district_th", "place_context"]].isna().any().any():
        raise ValueError("Missing camera spatial context")

    if not data["avg_relative_activity"].between(0, 100).all():
        raise ValueError("Relative activity outside 0–100")

    keys = ["camera_id", "date", "hour"]

    if data.duplicated(keys).any():
        raise ValueError("Duplicate camera/date/hour records")

    return data.sort_values(keys).reset_index(drop=True)


# =====================================================
# 2. HOURLY PATTERNS
# =====================================================

def mean_per_camera_hour(
    data: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    """
    Average available dates within each camera first.
    This prevents cameras with more snapshots from
    automatically receiving greater weight.
    """
    return (
        data.groupby(
            [
                "camera_id",
                "district_th",
                "place_context",
                "day_type",
                "hour",
            ],
            as_index=False,
        )
        .agg(
            value=(metric, "mean"),
            observed_days=("date", "nunique"),
        )
    )


def hourly_profiles(
    data: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    camera = mean_per_camera_hour(data, metric)

    return (
        camera.groupby(
            ["day_type", "hour"],
            as_index=False,
        )
        .agg(
            value=("value", "mean"),
            cameras=("camera_id", "nunique"),
        )
    )


# =====================================================
# 3. DAILY PATTERNS
# =====================================================

def daily_profiles(
    data: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    """
    Calculate per-camera daily means using the
    number of available images, then give cameras
    equal weight in the daily comparison.
    """
    work = data.assign(
        weighted_value=(
            data[metric] * data["images_in_hour"]
        )
    )

    camera_day = (
        work.groupby(
            ["camera_id", "date", "day_type"],
            as_index=False,
        )
        .agg(
            weighted_value=("weighted_value", "sum"),
            images=("images_in_hour", "sum"),
        )
    )

    camera_day["value"] = (
        camera_day["weighted_value"] / camera_day["images"]
    )

    return (
        camera_day.groupby(
            ["date", "day_type"],
            as_index=False,
        )
        .agg(
            value=("value", "mean"),
            cameras=("camera_id", "nunique"),
        )
        .sort_values("date")
    )


# =====================================================
# 4. SPATIAL HEATMAP
# =====================================================

def spatial_heatmap_data(
    data: pd.DataFrame,
    metric: str,
    group_column: str,
    day_filter: str,
) -> pd.DataFrame:

    subset = (
        data
        if day_filter == "All days"
        else data.loc[data["day_type"].eq(day_filter)]
    )

    # First average each camera's available days.
    by_camera = (
        subset.groupby(
            ["camera_id", group_column, "hour"],
            as_index=False,
        )
        .agg(value=(metric, "mean"))
    )

    # Then average cameras within each area.
    return (
        by_camera.groupby(
            [group_column, "hour"],
            as_index=False,
        )
        .agg(
            value=("value", "mean"),
            cameras=("camera_id", "nunique"),
        )
    )


# =====================================================
# 5. CAMERA COMPARISON
# =====================================================

def camera_comparison_data(
    data: pd.DataFrame,
    metric: str,
    ids: list[int],
    day_filter: str,
) -> pd.DataFrame:

    subset = data.loc[
        data["camera_id"].isin(ids)
    ].copy()

    if day_filter != "All days":
        subset = subset.loc[
            subset["day_type"].eq(day_filter)
        ]

    typical = (
        subset.groupby(
            ["camera_id", "district_th", "hour"],
            as_index=False,
        )
        .agg(
            value=(metric, "mean"),
            days=("date", "nunique"),
        )
    )

    typical["Camera"] = (
        "#" + typical["camera_id"].astype(str)
        + " · " + typical["district_th"].astype(str)
    )

    return typical


# =====================================================
# 6. DASHBOARD
# =====================================================

def render() -> None:

    st.title("How Bangkok Moves Through the Day")

    st.caption(
        "Congestion Dynamics · Explore when and where "
        "vehicle activity changes across monitored "
        "CCTV locations."
    )

    try:
        data = load_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    # ---------------------------------------------
    # FILTERS
    # ---------------------------------------------

    with st.expander(
        "Filter observations",
        expanded=False,
    ):

        col1, col2, col3 = st.columns(3)

        with col1:
            districts = st.multiselect(
                "Districts",
                sorted(data["district_th"].unique()),
                placeholder="All districts",
                key="dynamics_districts",
            )

        with col2:
            contexts = st.multiselect(
                "Nearby place types",
                sorted(data["place_context"].unique()),
                placeholder="All area types",
                key="dynamics_contexts",
            )

        with col3:
            days = st.selectbox(
                "Day type",
                ["All days", "Weekday", "Weekend"],
                key="dynamics_days",
            )

    if districts:
        data = data.loc[
            data["district_th"].isin(districts)
        ]

    if contexts:
        data = data.loc[
            data["place_context"].isin(contexts)
        ]

    if days != "All days":
        data = data.loc[
            data["day_type"].eq(days)
        ]

    if data.empty:
        st.info(
            "No observations match these filters."
        )
        return

    # ---------------------------------------------
    # ACTIVITY MEASURE
    # ---------------------------------------------

    m1, m2 = st.columns([2, 2])

    with m1:
        metric_mode = st.radio(
            "Activity measure",
            [
                "Vehicles per image",
                "Relative activity index",
            ],
            horizontal=True,
            key="dynamics_metric_mode",
        )

    with m2:
        vehicle_type = st.selectbox(
            "Vehicle type",
            list(MEASURES),
            disabled=(
                metric_mode == "Relative activity index"
            ),
            key="dynamics_vehicle_type",
        )

    if metric_mode == "Relative activity index":
        metric = "avg_relative_activity"
        axis_title = "Relative activity index (0–100)"

    else:
        metric = MEASURES[vehicle_type]
        axis_title = (
            f"Mean {vehicle_type.lower()} per image"
        )

    weighted_mean = (
        (data[metric] * data["images_in_hour"]).sum()
        / data["images_in_hour"].sum()
    )

    # ---------------------------------------------
    # KPI CARDS
    # ---------------------------------------------

    a, b, c, d = st.columns(4)

    a.metric(
        "Cameras",
        f"{data['camera_id'].nunique():,}",
    )

    b.metric(
        "Days observed",
        f"{data['date'].nunique():,}",
    )

    c.metric(
        "CCTV snapshots",
        f"{int(data['images_in_hour'].sum()):,}",
    )

    d.metric(
        "Average activity",
        f"{weighted_mean:.2f}",
    )

    st.caption(
        "The displayed average is weighted by image "
        "coverage. Comparative charts give each "
        "camera equal weight."
    )

    st.divider()

    # =================================================
    # SECTION 1 — HOURLY RHYTHM
    # =================================================

    st.subheader("The daily rhythm")

    st.caption(
        "Weekday and weekend profiles, "
        "averaged per camera and hour."
    )

    profile = hourly_profiles(data, metric)

    chart = (
        alt.Chart(profile)
        .mark_line(
            point=True,
            strokeWidth=2.5,
        )
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour of day",
                scale=alt.Scale(domain=[0, 23]),
            ),
            y=alt.Y(
                "value:Q",
                title=axis_title,
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "day_type:N",
                title="Day",
            ),
            tooltip=[
                alt.Tooltip(
                    "day_type:N",
                    title="Day",
                ),
                alt.Tooltip(
                    "hour:Q",
                    title="Hour",
                    format="d",
                ),
                alt.Tooltip(
                    "value:Q",
                    title=axis_title,
                    format=".2f",
                ),
                alt.Tooltip(
                    "cameras:Q",
                    title="Cameras",
                ),
            ],
        )
        .properties(height=310)
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )

    st.divider()

    # =================================================
    # SECTION 2 — DAILY TRENDS
    # =================================================

    st.subheader("One week, day by day")

    daily = daily_profiles(data, metric)

    day_chart = (
        alt.Chart(daily)
        .mark_line(
            point=True,
            strokeWidth=2.5,
        )
        .encode(
            x=alt.X(
                "date:T",
                title="Capture date",
                axis=alt.Axis(format="%d %b"),
            ),
            y=alt.Y(
                "value:Q",
                title=axis_title,
                scale=alt.Scale(zero=False),
            ),
            tooltip=[
                alt.Tooltip(
                    "date:T",
                    title="Date",
                    format="%d %b %Y",
                ),
                alt.Tooltip(
                    "day_type:N",
                    title="Day type",
                ),
                alt.Tooltip(
                    "value:Q",
                    title=axis_title,
                    format=".2f",
                ),
                alt.Tooltip(
                    "cameras:Q",
                    title="Cameras",
                ),
            ],
        )
        .properties(height=250)
    )

    st.altair_chart(
        day_chart,
        use_container_width=True,
    )

    st.caption(
        "Each camera's daily average is calculated "
        "from its available snapshots; the plotted "
        "value then averages cameras equally."
    )

    st.divider()

    # =================================================
    # SECTION 3 — SPATIAL HEATMAP
    # =================================================

    st.subheader(
        "How do patterns differ across the city?"
    )

    g1, g2 = st.columns(2)

    with g1:
        group_label = st.selectbox(
            "Compare by",
            ["District", "Nearby place type"],
            key="dynamics_heatmap_group",
        )

    with g2:
        heatmap_day = st.selectbox(
            "Compare days",
            ["All days", "Weekday", "Weekend"],
            key="dynamics_heatmap_day",
        )

    group_col = (
        "district_th"
        if group_label == "District"
        else "place_context"
    )

    heat = spatial_heatmap_data(
        data,
        metric,
        group_col,
        heatmap_day,
    )

    if heat.empty:
        st.info(
            "There are no observations for "
            "this heatmap selection."
        )

    else:
        heat = heat.rename(
            columns={group_col: "Area"}
        )

        heat_chart = (
            alt.Chart(heat)
            .mark_rect(
                stroke="white",
                strokeWidth=0.35,
            )
            .encode(
                x=alt.X(
                    "hour:O",
                    title="Hour of day",
                    sort=list(range(24)),
                ),
                y=alt.Y(
                    "Area:N",
                    title=None,
                    sort="ascending",
                ),
                color=alt.Color(
                    "value:Q",
                    title=axis_title,
                ),
                tooltip=[
                    alt.Tooltip(
                        "Area:N",
                        title=group_label,
                    ),
                    alt.Tooltip(
                        "hour:O",
                        title="Hour",
                    ),
                    alt.Tooltip(
                        "value:Q",
                        title=axis_title,
                        format=".2f",
                    ),
                    alt.Tooltip(
                        "cameras:Q",
                        title="Cameras",
                    ),
                ],
            )
            .properties(
                height=max(
                    180,
                    28 * heat["Area"].nunique(),
                )
            )
        )

        st.altair_chart(
            heat_chart,
            use_container_width=True,
        )

    st.caption(
        "Cells are based on recorded hours only. "
        "A high reading in one district does not "
        "imply traffic spread to another district."
    )

    st.divider()

    # =================================================
    # SECTION 4 — CAMERA COMPARISON
    # =================================================

    st.subheader(
        "Compare individual cameras"
    )

    camera_ids = sorted(
        data["camera_id"].unique().tolist()
    )

    selected_ids = st.multiselect(
        "Choose up to 4 cameras",
        camera_ids,
        default=camera_ids[:min(2, len(camera_ids))],
        max_selections=4,
        format_func=lambda x: f"Camera #{x}",
        key="dynamics_compare_cameras",
    )

    if selected_ids:

        compare = camera_comparison_data(
            data,
            metric,
            selected_ids,
            heatmap_day,
        )

        if compare.empty:
            st.info(
                "No camera records for this "
                "day selection."
            )

        else:
            compare_chart = (
                alt.Chart(compare)
                .mark_line(
                    point=True,
                    strokeWidth=2,
                )
                .encode(
                    x=alt.X(
                        "hour:Q",
                        title="Hour of day",
                        scale=alt.Scale(
                            domain=[0, 23]
                        ),
                    ),
                    y=alt.Y(
                        "value:Q",
                        title=axis_title,
                        scale=alt.Scale(
                            zero=False
                        ),
                    ),
                    color=alt.Color(
                        "Camera:N",
                        title="Camera",
                    ),
                    tooltip=[
                        alt.Tooltip("Camera:N"),
                        alt.Tooltip(
                            "hour:Q",
                            title="Hour",
                        ),
                        alt.Tooltip(
                            "value:Q",
                            title=axis_title,
                            format=".2f",
                        ),
                        alt.Tooltip(
                            "days:Q",
                            title="Days observed",
                        ),
                    ],
                )
                .properties(height=310)
            )

            st.altair_chart(
                compare_chart,
                use_container_width=True,
            )

    # =================================================
    # SECTION 5 — DATA COVERAGE
    # =================================================

    with st.expander(
        "Data coverage and methodological notes"
    ):

        coverage = (
            data.groupby(
                "hour",
                as_index=False,
            )
            .agg(
                images=("images_in_hour", "sum"),
                cameras=("camera_id", "nunique"),
            )
        )

        coverage_chart = (
            alt.Chart(coverage)
            .mark_bar()
            .encode(
                x=alt.X(
                    "hour:O",
                    title="Hour",
                    sort=list(range(24)),
                ),
                y=alt.Y(
                    "images:Q",
                    title="CCTV snapshots",
                ),
                tooltip=[
                    alt.Tooltip(
                        "hour:O",
                        title="Hour",
                    ),
                    alt.Tooltip(
                        "images:Q",
                        title="Snapshots",
                        format=",",
                    ),
                    alt.Tooltip(
                        "cameras:Q",
                        title="Cameras",
                    ),
                ],
            )
            .properties(height=210)
        )

        st.altair_chart(
            coverage_chart,
            use_container_width=True,
        )

        st.caption(
            "Hourly sampling coverage can differ. "
            "This is an observational analysis of "
            "static-camera snapshots, not vehicle tracking."
        )

        st.download_button(
            "Download filtered camera-hour data",
            data=data.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name=(
                "camera_hour_activity_filtered.csv"
            ),
            mime="text/csv",
        )

    # =================================================
    # METHODOLOGY FOOTER
    # =================================================

    st.divider()

    st.caption(
        "Data: CCTV images, 25–31 Aug 2026 · "
        "YOLO26m detections · BMA GIS / "
        "OpenStreetMap / OTP Namtang context. "
        "Vehicle activity is not a validated "
        "congestion index, and differences may "
        "reflect camera viewpoint and sampling coverage."
    )


# =====================================================
# 7. STANDALONE PREVIEW
# =====================================================

if __name__ == "__main__":
    st.set_page_config(
        page_title="Bangkok CCTV | Dynamics",
        layout="wide",
    )

    render()
