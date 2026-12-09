
"""Data & Methodology dashboard.

Preview:
    streamlit run app/pages/data_methodology.py

Main dashboard:
    streamlit run app/main.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from zipfile import ZipFile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
EXTERNAL = PROCESSED / "external"
ANALYTICS = PROCESSED / "analytics"

ACTIVITY_FILE = ANALYTICS / "image_activity.parquet"
HOURLY_FILE = ANALYTICS / "camera_hour_activity.csv"
CONTEXT_FILE = EXTERNAL / "camera_context.csv"
QUALITY_FILE = ANALYTICS / "traffic_analysis_quality.json"

GEOJSON_FILE = (
    DATA / "external/raw/bangkok_districts.geojson"
)
POI_FILE = DATA / "external/raw/bangkok_pois.csv"
GTFS_FILE = DATA / "external/raw/namtang-gtfs.zip"

CLASS_COLUMNS = {
    "Cars": "car_count",
    "Motorcycles": "motorcycle_count",
    "Buses": "bus_count",
    "Trucks": "truck_count",
}

SOURCES = [
    {
        "name": "BMA GIS",
        "title": "District boundaries",
        "url": (
            "https://bmagis.bangkok.go.th/arcgis/rest/"
            "services/Hosted/BMA_district/FeatureServer/0"
        ),
        "method": "ArcGIS REST API · GeoJSON",
        "purpose": (
            "Identify the district of every CCTV camera."
        ),
        "report": (
            EXTERNAL / "bma_api_collection_report.json"
        ),
    },
    {
        "name": "OpenStreetMap",
        "title": "Schools and shopping areas",
        "url": "https://overpass-api.de/api/interpreter",
        "method": "Overpass API · JSON",
        "purpose": (
            "Describe nearby educational and "
            "retail locations."
        ),
        "report": (
            EXTERNAL / "osm_poi_collection_report.json"
        ),
    },
    {
        "name": "OTP Namtang",
        "title": "Public transport stops",
        "url": (
            "https://namtang-api.otp.go.th/download/"
            "namtang-gtfs.zip"
        ),
        "method": "HTTP download · GTFS ZIP",
        "purpose": (
            "Measure the number of nearby transit "
            "stops and distance to the nearest stop."
        ),
        "report": (
            EXTERNAL / "namtang_collection_report.json"
        ),
    },
]


# =====================================================
# 1. DATA LOADING
# =====================================================

def read_json(path):
    if not path.is_file():
        return {}

    with path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    return result if isinstance(result, dict) else {}


@st.cache_data(show_spinner="Loading project data...")
def load_datasets():

    for path in (
        ACTIVITY_FILE,
        HOURLY_FILE,
        CONTEXT_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing: {path.relative_to(ROOT)}. "
                "Run scripts/build_analysis_dataset.py."
            )

    columns = [
        "image_id",
        "camera_id",
        "timestamp",
        "total_vehicle_count",
        "relative_activity_index",
        *CLASS_COLUMNS.values(),
    ]

    activity = pd.read_parquet(
        ACTIVITY_FILE,
        columns=columns,
    )

    hourly = pd.read_csv(
        HOURLY_FILE,
        usecols=[
            "camera_id",
            "date",
            "hour",
            "images_in_hour",
        ],
    )

    context = pd.read_csv(CONTEXT_FILE)

    required_context = {
        "camera_id",
        "district_th",
        "place_context",
        "school_500m",
        "higher_education_500m",
        "retail_500m",
        "gtfs_stops_500m",
        "gtfs_nearest_stop_m",
    }

    missing = required_context - set(context.columns)

    if missing:
        raise ValueError(
            f"Missing context columns: {sorted(missing)}"
        )

    activity["timestamp"] = pd.to_datetime(
        activity["timestamp"],
        errors="coerce",
    )

    if activity["timestamp"].isna().any():
        raise ValueError(
            "Invalid image timestamps."
        )

    return activity, hourly, context


@st.cache_data(show_spinner=False)
def source_counts():

    districts = None
    pois = None
    stops = None

    if GEOJSON_FILE.is_file():
        geojson = read_json(GEOJSON_FILE)
        districts = len(geojson.get("features", []))

    if POI_FILE.is_file():
        pois = len(pd.read_csv(POI_FILE))

    if GTFS_FILE.is_file():

        with ZipFile(GTFS_FILE) as archive:

            if "stops.txt" in archive.namelist():

                with archive.open("stops.txt") as f:
                    stops_df = pd.read_csv(
                        f,
                        usecols=["stop_lat", "stop_lon"],
                    )

                lat = pd.to_numeric(
                    stops_df["stop_lat"],
                    errors="coerce",
                )

                lon = pd.to_numeric(
                    stops_df["stop_lon"],
                    errors="coerce",
                )

                stops = int(
                    (
                        lat.between(-90, 90)
                        & lon.between(-180, 180)
                    ).sum()
                )

    return districts, pois, stops


# =====================================================
# 2. DATA SOURCES
# =====================================================

def render_sources(context):

    st.subheader("Looking beyond the camera")

    st.write(
        "CCTV images show the vehicles on the road. "
        "Our three additional data sources help describe "
        "the surrounding urban environment."
    )

    counts = source_counts()

    descriptions = [
        "District polygons",
        "Selected points of interest",
        "GTFS stops with valid coordinates",
    ]

    for col, source, value, label in zip(
        st.columns(3),
        SOURCES,
        counts,
        descriptions,
    ):

        with col:
            with st.container(border=True):

                st.markdown(
                    f"**{source['name']}**"
                )

                st.markdown(
                    f"#### {source['title']}"
                )

                st.metric(
                    label,
                    (
                        f"{value:,}"
                        if value is not None
                        else "N/A"
                    ),
                )

                st.caption(source["method"])

                st.write(source["purpose"])

                st.markdown(
                    f"[View data source]({source['url']})"
                )

                st.caption(
                    "Collection evidence: "
                    + (
                        "Available"
                        if source["report"].is_file()
                        else "Not found"
                    )
                )

    st.divider()

    st.subheader("How we describe each location")

    distribution = (
        context["place_context"]
        .value_counts()
        .rename_axis("Area type")
        .reset_index(name="Cameras")
    )

    st.dataframe(
        distribution,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Area types are based on selected education "
        "and retail POIs within 500 meters. "
        "GTFS stops come from a downloaded dataset; "
        "BMA and OSM data were queried through APIs."
    )


# =====================================================
# 3. FEATURE ENGINEERING — SIMPLE EXPLANATION
# =====================================================

def render_feature_cards():

    st.subheader("What information did we create?")

    st.write(
        "Instead of analyzing 61,319 images one by one, "
        "we turn them into numerical features that "
        "can be compared across time and locations."
    )

    features = [
        {
            "title": "01 · Vehicle Counts",
            "source": "From YOLO26m",
            "description": (
                "How many cars, motorcycles, buses, "
                "and trucks appear in each snapshot?"
            ),
            "example": (
                "Example: 5 cars + 2 motorcycles = "
                "7 detected vehicles."
            ),
            "use": "Overview · CCTV Explorer",
        },
        {
            "title": "02 · Relative Activity Index",
            "source": "From vehicle counts",
            "description": (
                "Does this snapshot show more or fewer "
                "vehicles than this camera usually sees?"
            ),
            "example": (
                "50 = usual activity; above 50 = "
                "more than usual."
            ),
            "use": "Congestion Dynamics · Traffic Map",
        },
        {
            "title": "03 · Nearby Places",
            "source": "From OpenStreetMap",
            "description": (
                "How many selected schools, universities, "
                "and shopping areas are within 500 meters?"
            ),
            "example": (
                "Example: 3 educational POIs and "
                "2 retail POIs nearby."
            ),
            "use": "Congestion Factors",
        },
        {
            "title": "04 · Transit Accessibility",
            "source": "From Namtang GTFS",
            "description": (
                "How many public transport stops are "
                "nearby, and how far is the closest one?"
            ),
            "example": (
                "Example: 8 stops within 500 meters; "
                "nearest stop 120 meters away."
            ),
            "use": "Congestion Factors",
        },
        {
            "title": "05 · Camera-Hour Activity",
            "source": "From CCTV timestamps + YOLO26m",
            "description": (
                "What is the average number of visible "
                "vehicles in snapshots taken during "
                "a particular hour?"
            ),
            "example": (
                "Example: Camera #11, 08:00–08:59, "
                "12.5 vehicles per image."
            ),
            "use": "Congestion Dynamics",
        },
    ]

    left, right = st.columns(2, gap="medium")

    for index, feature in enumerate(features):

        column = left if index % 2 == 0 else right

        with column:
            with st.container(border=True):

                st.markdown(
                    f"**{feature['title']}**"
                )

                st.caption(feature["source"])

                st.write(feature["description"])

                st.caption(feature["example"])

                st.markdown(
                    f"**Used in:** {feature['use']}"
                )


# =====================================================
# 4. ACTIVITY INDEX — INTERACTIVE EXPLANATION
# =====================================================

def calculate_activity_index(
    visible_count,
    mean,
    std,
):
    if not math.isfinite(std) or std <= 0:
        return 50.0

    score = (
        50
        + 15 * (visible_count - mean) / std
    )

    return float(np.clip(score, 0, 100))


def render_activity_explorer(activity, context):

    st.divider()

    st.subheader("Understanding the Activity Index")

    st.write(
        "Different cameras capture different amounts "
        "of road. Rather than comparing raw vehicle "
        "counts directly, the index compares each "
        "snapshot with the camera's own usual level."
    )

    a, b, c = st.columns(3)

    with a:
        with st.container(border=True):
            st.metric("Below 50", "Lower")
            st.caption(
                "Fewer vehicles than the camera's average."
            )

    with b:
        with st.container(border=True):
            st.metric("At 50", "Usual")
            st.caption(
                "Approximately the camera's average."
            )

    with c:
        with st.container(border=True):
            st.metric("Above 50", "Higher")
            st.caption(
                "More vehicles than the camera's average."
            )

    st.markdown("#### Try it with a real CCTV camera")

    st.caption(
        "The camera baseline is calculated from "
        "actual YOLO26m results. Move the slider "
        "to simulate a snapshot with a different "
        "number of visible vehicles."
    )

    camera_info = (
        context[
            ["camera_id", "district_th"]
        ]
        .drop_duplicates("camera_id")
        .set_index("camera_id")["district_th"]
        .to_dict()
    )

    cameras = sorted(
        int(camera_id)
        for camera_id in activity["camera_id"].unique()
    )

    camera_id = st.selectbox(
        "Select a camera",
        cameras,
        format_func=lambda camera: (
            f"Camera #{camera} · "
            f"{camera_info.get(camera, 'Unknown district')}"
        ),
        key="methodology_camera",
    )

    sample = activity.loc[
        activity["camera_id"].eq(camera_id)
    ]

    counts = sample[
        "total_vehicle_count"
    ].astype(float)

    mean = float(counts.mean())
    std = float(counts.std(ddof=1))

    maximum = max(
        15,
        int(counts.max()),
        int(math.ceil(mean + 3 * (
            std if math.isfinite(std) else 0
        ))),
    )

    default = min(
        max(0, round(mean)),
        maximum,
    )

    current = st.slider(
        "Vehicles visible in a sample snapshot",
        min_value=0,
        max_value=maximum,
        value=default,
        step=1,
        key=f"methodology_count_{camera_id}",
    )

    score = calculate_activity_index(
        current,
        mean,
        std,
    )

    if score > 50:
        interpretation = "Above usual activity"
        explanation = (
            "This snapshot contains more vehicles "
            "than the selected camera's average."
        )

    elif score < 50:
        interpretation = "Below usual activity"
        explanation = (
            "This snapshot contains fewer vehicles "
            "than the selected camera's average."
        )

    else:
        interpretation = "Usual activity"
        explanation = (
            "The visible count is approximately "
            "the selected camera's average."
        )

    with st.container(border=True):

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Camera average",
            f"{mean:.1f}",
            help="Mean detected vehicles per image.",
        )

        m2.metric(
            "Selected snapshot",
            str(current),
        )

        m3.metric(
            "Activity index",
            f"{score:.1f}",
        )

        st.progress(score / 100)

        st.markdown(f"**{interpretation}**")

        st.write(explanation)

        st.caption(
            f"Based on {len(sample):,} snapshots "
            f"from Camera #{camera_id}. "
            "The slider is hypothetical; "
            "the camera baseline is real."
        )

    with st.expander(
        "How is this index calculated?"
    ):

        st.write(
            "We measure how far the current vehicle "
            "count is from the camera's average, "
            "using its standard deviation."
        )

        st.latex(
            r"A_{i,t}=\operatorname{clip}"
            r"\left(50+15\frac{V_{i,t}-\mu_i}"
            r"{\sigma_i},\,0,\,100\right)"
        )

        st.markdown(
            "**In this example:**"
        )

        st.write(
            f"Current count (V): **{current} vehicles**"
        )

        st.write(
            f"Camera average (μ): **{mean:.2f} vehicles**"
        )

        st.write(
            "Standard deviation (σ): "
            f"**{std:.2f}**"
        )

        if math.isfinite(std) and std > 0:

            st.code(
                f"50 + 15 × ({current} - {mean:.2f}) "
                f"/ {std:.2f} = {score:.2f} "
                "(after clipping)",
                language="text",
            )

        else:

            st.write(
                "This camera has no variation in "
                "vehicle counts. Its index is set to 50."
            )

        st.caption(
            "The index is limited to 0–100. "
            "A score of 65 is approximately "
            "one standard deviation above the "
            "camera's average."
        )

    st.info(
        "Important: The Activity Index measures "
        "relative vehicle presence, not congestion. "
        "An index of 80 does not mean a road is "
        "80% congested, and scores from different "
        "cameras do not measure the same number "
        "of vehicles."
    )


# =====================================================
# 5. PROCESSING PIPELINE
# =====================================================

def render_pipeline(activity, context):

    st.subheader("From footage to findings")

    st.write(
        "Our workflow turns CCTV images and external "
        "location data into information that can be "
        "used to explore traffic patterns."
    )

    steps = [
        (
            "01 · Prepare",
            "Check image filenames, camera locations, "
            "and timestamps.",
        ),
        (
            "02 · Detect",
            "Use YOLO26m to detect and count "
            "four vehicle types.",
        ),
        (
            "03 · Enrich",
            "Connect each camera to districts, "
            "nearby POIs, and transit stops.",
        ),
        (
            "04 · Analyze",
            "Compare vehicle activity across "
            "hours, days, and urban environments.",
        ),
    ]

    for column, (title, description) in zip(
        st.columns(4),
        steps,
    ):

        with column:
            with st.container(border=True):

                st.markdown(f"**{title}**")
                st.caption(description)

    st.divider()

    render_feature_cards()

    render_activity_explorer(activity, context)

    with st.expander("Processed datasets and file paths"):

        st.code(
            "data/processed/external/camera_context.csv\n"
            "data/processed/vehicle_detection_yolo26m/"
            "image_features.parquet\n"
            "data/processed/vehicle_detection_yolo26m/"
            "detections.parquet\n"
            "data/processed/analytics/image_activity.parquet\n"
            "data/processed/analytics/"
            "camera_hour_activity.csv",
            language="text",
        )


# =====================================================
# 6. QUALITY & COVERAGE
# =====================================================

def render_quality(activity, hourly, context):

    st.subheader("Dataset integrity")

    duplicate_images = int(
        activity["image_id"].duplicated().sum()
    )

    duplicate_cameras = int(
        context["camera_id"].duplicated().sum()
    )

    unlinked_images = int(
        (~activity["camera_id"].isin(
            context["camera_id"]
        )).sum()
    )

    class_total = activity[
        list(CLASS_COLUMNS.values())
    ].sum(axis=1)

    total_mismatch = int(
        (~np.isclose(
            class_total,
            activity["total_vehicle_count"],
        )).sum()
    )

    hourly_images = int(
        hourly["images_in_hour"].sum()
    )

    tests = [
        (
            "Unique image IDs",
            duplicate_images == 0,
            f"{duplicate_images} duplicate images",
        ),
        (
            "Unique camera IDs",
            duplicate_cameras == 0,
            f"{duplicate_cameras} duplicate cameras",
        ),
        (
            "Every image matches a camera",
            unlinked_images == 0,
            f"{unlinked_images} unmatched images",
        ),
        (
            "Vehicle counts are consistent",
            total_mismatch == 0,
            f"{total_mismatch} count mismatches",
        ),
        (
            "Hourly records cover all images",
            hourly_images == len(activity),
            f"{hourly_images:,}/{len(activity):,} images",
        ),
    ]

    table = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASS" if passed else "REVIEW",
                "Details": detail,
            }
            for name, passed, detail in tests
        ]
    )

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
    )

    if all(passed for _, passed, _ in tests):

        st.success(
            "All dataset consistency checks passed. "
            "This does not measure model accuracy."
        )

    else:

        st.warning(
            "Some dataset checks require review."
        )

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Camera-hour records",
        f"{len(hourly):,}",
    )

    c2.metric(
        "Snapshots without detected vehicles",
        f"{int(activity.total_vehicle_count.eq(0).sum()):,}",
    )

    c3.metric(
        "Average vehicles / image",
        f"{activity.total_vehicle_count.mean():.2f}",
    )

    left, right = st.columns(2)

    with left:

        st.markdown("**Detected vehicle composition**")

        composition = pd.DataFrame(
            [
                {
                    "Vehicle": label,
                    "Detections": int(
                        activity[column].sum()
                    ),
                }
                for label, column in CLASS_COLUMNS.items()
            ]
        )

        chart = (
            alt.Chart(composition)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X(
                    "Detections:Q",
                    title="Predicted objects",
                ),
                y=alt.Y(
                    "Vehicle:N",
                    sort="-x",
                    title=None,
                ),
                tooltip=[
                    "Vehicle:N",
                    alt.Tooltip(
                        "Detections:Q",
                        format=",",
                    ),
                ],
            )
            .properties(height=230)
        )

        st.altair_chart(
            chart,
            use_container_width=True,
        )

    with right:

        st.markdown("**Image coverage by hour**")

        hourly_counts = (
            hourly.groupby(
                "hour",
                as_index=False,
            )["images_in_hour"]
            .sum()
        )

        chart = (
            alt.Chart(hourly_counts)
            .mark_bar()
            .encode(
                x=alt.X(
                    "hour:O",
                    title="Hour of day",
                    sort=list(range(24)),
                ),
                y=alt.Y(
                    "images_in_hour:Q",
                    title="CCTV snapshots",
                ),
                tooltip=[
                    alt.Tooltip("hour:O"),
                    alt.Tooltip(
                        "images_in_hour:Q",
                        format=",",
                    ),
                ],
            )
            .properties(height=230)
        )

        st.altair_chart(
            chart,
            use_container_width=True,
        )

    st.caption(
        "Vehicle detections are predictions from "
        "repeated snapshots. They are not counts "
        "of unique vehicles."
    )


# =====================================================
# 7. INTERPRETATION & LIMITATIONS
# =====================================================

def render_limitations():

    st.subheader("How should we interpret the results?")

    st.markdown("**What this analysis can tell us**")

    st.write(
        "We can explore when vehicle activity rises "
        "or falls, compare patterns across camera "
        "locations, and examine associations with "
        "nearby urban features."
    )

    st.markdown("**What it cannot establish**")

    st.write(
        "CCTV snapshots alone do not provide "
        "validated traffic speed, travel delay, "
        "or congestion levels. Relationships "
        "with nearby places are associations, "
        "not evidence of causation."
    )

    st.divider()

    st.markdown("**Important limitations**")

    limitations = [
        (
            "Repeated observations",
            "The same vehicle may appear in "
            "multiple CCTV snapshots.",
        ),
        (
            "Camera perspective",
            "Different viewpoints and road widths "
            "affect visible vehicle counts.",
        ),
        (
            "Detection errors",
            "YOLO26m may miss vehicles or confuse "
            "buses, trucks, and other vehicle types.",
        ),
        (
            "Geographic coverage",
            "The 100 cameras cover selected locations "
            "rather than every road in Bangkok.",
        ),
        (
            "Data timing",
            "External datasets collected later may "
            "not exactly reflect conditions during "
            "the August 2026 observation period.",
        ),
        (
            "Spatial proximity",
            "Nearby POI and transit distances are "
            "straight-line distances.",
        ),
    ]

    for title, explanation in limitations:

        with st.expander(title):
            st.write(explanation)

    st.divider()

    st.subheader("What about model accuracy?")

    st.write(
        "The current results contain YOLO26m predictions "
        "and bounding boxes, but no verified ground-truth "
        "evaluation set. Therefore, we cannot yet report "
        "a valid confusion matrix, precision, recall, or mAP."
    )

    st.info(
        "A future model evaluation should compare "
        "predictions with manually verified vehicle "
        "boxes and classes using a documented "
        "IoU threshold."
    )


# =====================================================
# 8. MAIN PAGE
# =====================================================

def render():

    st.title("From Footage to Findings")

    st.caption(
        "Data & Methodology · Understanding the "
        "datasets, processing steps, and metrics "
        "behind our traffic analysis."
    )

    try:
        activity, hourly, context = load_datasets()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as exc:

        st.error(str(exc))
        return

    quality = read_json(QUALITY_FILE)

    model = quality.get(
        "model",
        "YOLO26m",
    )

    period_start = (
        activity["timestamp"].min()
        .strftime("%d %b %Y")
    )

    period_end = (
        activity["timestamp"].max()
        .strftime("%d %b %Y")
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "CCTV snapshots",
        f"{len(activity):,}",
    )

    m2.metric(
        "Cameras",
        f"{context.camera_id.nunique():,}",
    )

    m3.metric(
        "Districts",
        f"{context.district_th.nunique():,}",
    )

    m4.metric(
        "Vehicle detections",
        f"{int(activity.total_vehicle_count.sum()):,}",
    )

    st.caption(
        f"{period_start} – {period_end} · "
        f"Model: {model}"
    )

    sources, pipeline, quality_tab, limitations = st.tabs(
        [
            "Data sources",
            "Processing pipeline",
            "Quality & coverage",
            "Interpretation",
        ]
    )

    with sources:
        render_sources(context)

    with pipeline:
        render_pipeline(activity, context)

    with quality_tab:
        render_quality(activity, hourly, context)

    with limitations:
        render_limitations()

    st.divider()

    st.caption(
        "Tracing Bangkok's Traffic · "
        "Course CCTV Dataset · "
        "BMA GIS · OpenStreetMap · "
        "OTP Namtang · YOLO26m"
    )


# =====================================================
# 9. STANDALONE PREVIEW
# =====================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Tracing Bangkok's Traffic | Methodology",
        layout="wide",
    )

    render()
