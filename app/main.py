from __future__ import annotations

import base64
import html
import json
import sys
from io import BytesIO
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from shapely.geometry import shape
from streamlit_folium import st_folium


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pages.cctv_explorer import render as render_explorer
from app.utils.data_loader import (
    image_path,
    load_cameras,
    load_manifest,
)


# =====================================================
# BRAND ASSETS
# =====================================================

def build_page_icon() -> Image.Image:
    """Create a minimal car favicon for the browser tab."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    navy = "#0F172A"
    white = "#FFFFFF"

    # Background badge
    draw.rounded_rectangle(
        (6, 6, 58, 58),
        radius=16,
        fill=navy,
    )

    # Car body
    draw.rounded_rectangle(
        (16, 30, 48, 41),
        radius=5,
        fill=white,
    )

    # Car roof
    draw.polygon(
        [(22, 30), (28, 22), (40, 22), (46, 30)],
        fill=white,
    )

    # Windows
    draw.polygon(
        [(28, 24), (31, 24), (31, 30), (24, 30)],
        fill=navy,
    )
    draw.polygon(
        [(33, 24), (39, 24), (44, 30), (33, 30)],
        fill=navy,
    )

    # Wheels
    draw.ellipse((21, 38, 29, 46), fill=navy)
    draw.ellipse((35, 38, 43, 46), fill=navy)

    # Wheel centers
    draw.ellipse((23, 40, 27, 44), fill=white)
    draw.ellipse((37, 40, 41, 44), fill=white)

    return img


def build_sidebar_logo_uri() -> str:
    """Create a minimal car logo as an SVG data URI for sidebar branding."""
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
      <rect x="4" y="4" width="56" height="56" rx="16" fill="#0F172A"/>
      <path d="M18 36h28c2.2 0 4-1.8 4-4v-3.6c0-1-.36-1.96-1.01-2.72l-4.01-4.6A4.98 4.98 0 0 0 41.2 19H28.7a5 5 0 0 0-3.87 1.84l-3.79 4.58A4.2 4.2 0 0 0 20 28.1V32c0 2.2 1.8 4 4 4Z" fill="white"/>
      <circle cx="25" cy="36" r="4.4" fill="#0F172A"/>
      <circle cx="39" cy="36" r="4.4" fill="#0F172A"/>
      <circle cx="25" cy="36" r="2" fill="white"/>
      <circle cx="39" cy="36" r="2" fill="white"/>
      <path d="M27.8 22.7 24.2 27h7.2v-4.3h-3.6Zm5.6 0V27h8.1l-3.6-4.3h-4.5Z" fill="#0F172A"/>
    </svg>
    """
    encoded = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded}"


PAGE_ICON = build_page_icon()
SIDEBAR_LOGO_URI = build_sidebar_logo_uri()


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Tracing Bangkok's Traffic",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# DESIGN SYSTEM
# =====================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1500px;
        padding: 5rem 2.4rem 3rem !important;
    }

    h1, h2, h3 {
        letter-spacing: -.035em;
    }

    h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] {
        background: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }

    [data-testid="stSidebarNav"]::before {
        content: "Tracing Bangkok's Traffic";
        display: block;
        margin: .5rem .75rem 1.3rem;
        padding: 1.18rem .25rem 1.4rem 3.55rem;
        color: #0F172A;
        font-size: 1.18rem;
        font-weight: 780;
        letter-spacing: -.04em;
        line-height: 1.1;
        border-bottom: 1px solid #E2E8F0;
        background-image: url('"""
    + SIDEBAR_LOGO_URI
    + """');
        background-repeat: no-repeat;
        background-size: 36px 36px;
        background-position: .45rem 1rem;
    }

    [data-testid="stSidebarNav"] a {
        border-radius: 9px;
        margin: 2px 8px;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        letter-spacing: -.03em;
        font-weight: 650;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px;
        border-color: #E2E8F0;
    }

    .dashboard-eyebrow {
        color: #0D9488;
        letter-spacing: .12em;
        font-weight: 700;
        font-size: .73rem;
        line-height: 1.5;
        margin-bottom: .45rem;
    }

    .dashboard-subtitle {
        color: #64748B;
        font-size: .97rem;
        margin-bottom: 1.5rem;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 4.8rem 1rem 2rem !important;
        }

        [data-testid="stSidebarNav"]::before {
            background-size: 32px 32px;
            padding-left: 3.25rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# SHARED COMPONENTS
# =====================================================

def header(breadcrumb, title, subtitle):

    st.markdown(
        f'<div class="dashboard-eyebrow">'
        f'{html.escape(breadcrumb.upper())}</div>',
        unsafe_allow_html=True,
    )

    st.title(title)

    st.markdown(
        f'<div class="dashboard-subtitle">'
        f'{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


# =====================================================
# LOAD DISTRICT DATA
# =====================================================

@st.cache_data(show_spinner=False)
def district_lookup():

    path = (
        ROOT
        / "data/processed/external/camera_districts.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            "Missing camera_districts.csv. "
            "Run scripts/build_camera_districts.py"
        )

    data = pd.read_csv(
        path,
        dtype={"district_code": "string"},
    )

    required = {
        "camera_id",
        "district_code",
        "district_th",
        "match_status",
    }

    if not required.issubset(data.columns):
        raise ValueError(
            f"Missing columns: {required - set(data.columns)}"
        )

    if data.camera_id.duplicated().any():
        raise ValueError(
            "Duplicate camera IDs in district lookup."
        )

    if not data.match_status.eq("matched").all():
        raise ValueError(
            "Some cameras have not been matched."
        )

    data["camera_id"] = pd.to_numeric(
        data.camera_id,
        errors="raise",
    ).astype(int)

    return data[
        ["camera_id", "district_code", "district_th"]
    ]


@st.cache_data(show_spinner=False)
def district_geojson():

    path = (
        ROOT
        / "data/external/raw/bangkok_districts.geojson"
    )

    if not path.is_file():
        raise FileNotFoundError(
            "Missing BMA district GeoJSON."
        )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if (
        data.get("type") != "FeatureCollection"
        or len(data.get("features", [])) != 50
    ):
        raise ValueError(
            "Expected GeoJSON with 50 BMA districts."
        )

    return data


def camera_context():

    cameras = load_cameras().copy()

    cameras["camera_id"] = pd.to_numeric(
        cameras.camera_id,
        errors="raise",
    ).astype(int)

    cameras["latitude"] = pd.to_numeric(
        cameras.latitude,
        errors="coerce",
    )

    cameras["longitude"] = pd.to_numeric(
        cameras.longitude,
        errors="coerce",
    )

    cameras = cameras.merge(
        district_lookup(),
        on="camera_id",
        how="left",
        validate="one_to_one",
    )

    if cameras.district_th.isna().any():
        raise ValueError(
            "Some cameras have no district mapping."
        )

    return cameras.dropna(
        subset=["latitude", "longitude"]
    ).copy()


def prepared_images():

    images = load_manifest().copy()

    if images.empty:
        return images

    images["camera_id"] = pd.to_numeric(
        images.camera_id,
        errors="raise",
    ).astype(int)

    images["timestamp"] = pd.to_datetime(
        images.timestamp,
        errors="coerce",
    )

    images = images.dropna(
        subset=["timestamp"]
    ).copy()

    images["date"] = images.timestamp.dt.date
    images["hour"] = images.timestamp.dt.hour

    return images


# =====================================================
# PAGE 1 — OVERVIEW
# =====================================================

def overview():

    header(
        "General / Overview",
        "Traffic Overview",
        "Coverage, observation volume, and geographic "
        "distribution of Bangkok CCTV cameras.",
    )

    cameras = camera_context()
    images = prepared_images()

    if images.empty:
        st.warning(
            "No valid CCTV observations available."
        )
        return

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Camera Locations",
        f"{cameras.camera_id.nunique():,}",
    )

    k2.metric(
        "CCTV Images",
        f"{len(images):,}",
    )

    k3.metric(
        "Observation Days",
        images.date.nunique(),
    )

    k4.metric(
        "Districts Covered",
        cameras.district_th.nunique(),
    )

    st.write("")

    with st.container(border=True):

        st.subheader("Daily Observation Volume")

        st.caption(
            "Images captured per day — not vehicle "
            "counts or traffic congestion."
        )

        daily = (
            images.groupby("date")
            .size()
            .rename("Images")
            .reset_index()
        )

        st.bar_chart(
            daily,
            x="date",
            y="Images",
            color="#0D9488",
        )

    col1, col2 = st.columns(
        2,
        gap="large",
    )

    with col1:
        with st.container(border=True):

            st.subheader("Observation Period")

            st.write(
                "**First capture:**",
                images.timestamp.min().strftime(
                    "%d %B %Y, %H:%M:%S"
                ),
            )

            st.write(
                "**Last capture:**",
                images.timestamp.max().strftime(
                    "%d %B %Y, %H:%M:%S"
                ),
            )

    with col2:
        with st.container(border=True):

            st.subheader("District Coverage")

            st.write(
                f"**{cameras.district_th.nunique()} districts** "
                "contain cameras in this dataset."
            )

            st.caption(
                "Districts without sampled CCTV cameras "
                "cannot be assessed using this dataset."
            )


# =====================================================
# FOLIUM MAP BUILDER
# =====================================================

def build_folium_map(
    geojson,
    cameras,
    active,
    selected_district,
    selected_camera,
):
    """
    Render OpenStreetMap with BMA district polygons
    and real CCTV camera markers.
    """

    center = [
        float(cameras.latitude.mean()),
        float(cameras.longitude.mean()),
    ]

    # OpenStreetMap base layer
    m = folium.Map(
        location=center,
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
        prefer_canvas=True,
        zoom_control=True,
    )

    # District boundaries
    def polygon_style(feature):

        selected = (
            selected_district != "All districts"
            and feature.get(
                "properties", {}
            ).get("district_th") == selected_district
        )

        return {
            "fillColor": (
                "#0D9488"
                if selected
                else "#CBD5E1"
            ),
            "color": (
                "#0D9488"
                if selected
                else "#64748B"
            ),
            "weight": (
                2.5
                if selected
                else 1
            ),
            "fillOpacity": (
                0.20
                if selected
                else 0.035
            ),
            "opacity": (
                0.95
                if selected
                else 0.55
            ),
        }

    folium.GeoJson(
        geojson,
        name="BMA District Boundaries",
        style_function=polygon_style,
        highlight_function=lambda feature: {
            "weight": 2.5,
            "color": "#0F172A",
            "fillOpacity": 0.10,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["district_th"],
            aliases=["District:"],
            labels=True,
            sticky=True,
        ),
    ).add_to(m)

    # CCTV camera markers
    for cam in active.itertuples(index=False):

        camera_id = int(cam.camera_id)

        is_selected = (
            camera_id == selected_camera
        )

        location = getattr(
            cam,
            "location",
            None,
        )

        name = (
            "Unknown location"
            if pd.isna(location)
            else str(location)
        )

        district = str(cam.district_th)

        popup_html = (
            f"<b>Camera {camera_id}</b>"
            f"<br>{html.escape(name)}"
            f"<br>District: {html.escape(district)}"
            f"<br>Images in hour: {int(cam.image_count)}"
        )

        folium.CircleMarker(
            location=[
                float(cam.latitude),
                float(cam.longitude),
            ],
            radius=(
                9
                if is_selected
                else 6
            ),
            color="#FFFFFF",
            weight=2,
            fill=True,
            fill_color=(
                "#0F172A"
                if is_selected
                else "#0D9488"
            ),
            fill_opacity=1.0,
            tooltip=(
                f"Camera {camera_id} · "
                f"{html.escape(name)}"
            ),
            popup=folium.Popup(
                popup_html,
                max_width=270,
            ),
        ).add_to(m)

    # Zoom to selected district
    if selected_district != "All districts":

        feature = next(
            (
                f for f in geojson["features"]
                if f.get(
                    "properties", {}
                ).get("district_th") == selected_district
            ),
            None,
        )

        if feature is not None:

            minx, miny, maxx, maxy = shape(
                feature["geometry"]
            ).bounds

            m.fit_bounds(
                [
                    [miny, minx],
                    [maxy, maxx],
                ],
                padding=(18, 18),
            )

    # Zoom to available camera network
    elif len(active) >= 2:

        m.fit_bounds(
            [
                [
                    float(active.latitude.min()),
                    float(active.longitude.min()),
                ],
                [
                    float(active.latitude.max()),
                    float(active.longitude.max()),
                ],
            ],
            padding=(22, 22),
        )

    return m


# =====================================================
# PAGE 2 — TRAFFIC MAP
# =====================================================

def traffic_map():

    header(
        "General / Spatial Exploration",
        "Traffic Map",
        "Explore BMA district boundaries and CCTV "
        "images by district, date, and time.",
    )

    cameras = camera_context()
    images = prepared_images()
    geojson = district_geojson()

    if images.empty:
        st.warning(
            "No CCTV images are available."
        )
        return

    districts = sorted(
        {
            f.get(
                "properties", {}
            ).get("district_th")
            for f in geojson["features"]
            if f.get(
                "properties", {}
            ).get("district_th")
        }
    )

    # ---------------------------------------------
    # OBSERVATION FILTERS
    # ---------------------------------------------

    with st.container(border=True):

        st.markdown(
            "**Observation Filters**"
        )

        f1, f2, f3 = st.columns(
            [1.3, 1, 1],
            gap="large",
        )

        with f1:

            selected_district = st.selectbox(
                "District",
                ["All districts"] + districts,
                key="traffic_district",
            )

        with f2:

            dates = sorted(
                images.date.dropna().unique()
            )

            selected_date = st.selectbox(
                "Capture Date",
                dates,
                index=len(dates) - 1,
                format_func=lambda value: (
                    value.strftime("%d %B %Y")
                ),
                key="traffic_date",
            )

        day = images.loc[
            images.date == selected_date
        ]

        hours = sorted(
            int(hour)
            for hour in day.hour.dropna().unique()
        )

        with f3:

            selected_hour = st.select_slider(
                "Capture Hour",
                options=hours,
                value=hours[len(hours) // 2],
                format_func=lambda h: f"{h:02d}:00",
                key="traffic_hour",
            )

    # ---------------------------------------------
    # APPLY FILTERS
    # ---------------------------------------------

    if selected_district == "All districts":
        area = cameras
    else:
        area = cameras.loc[
            cameras.district_th == selected_district
        ]

    records = images.loc[
        (images.date == selected_date)
        & (images.hour == selected_hour)
        & images.camera_id.isin(area.camera_id)
    ].copy()

    counts = (
        records.groupby("camera_id")
        .size()
    )

    active = area.loc[
        area.camera_id.isin(counts.index)
    ].copy()

    active["image_count"] = (
        active.camera_id
        .map(counts)
        .astype(int)
    )

    # ---------------------------------------------
    # KPI CARDS
    # ---------------------------------------------

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Cameras in Area",
        f"{len(area):,}",
    )

    k2.metric(
        "Cameras with Images",
        f"{len(active):,}",
    )

    k3.metric(
        "Images in Period",
        f"{len(records):,}",
    )

    k4.metric(
        "Availability",
        (
            f"{len(active) / len(area):.0%}"
            if len(area)
            else "—"
        ),
    )

    st.write("")

    map_col, inspector_col = st.columns(
        [1.65, 1],
        gap="large",
    )

    selected_id = None

    # ---------------------------------------------
    # CAMERA INSPECTOR
    # ---------------------------------------------

    with inspector_col:

        with st.container(border=True):

            st.subheader(
                "Camera Inspector"
            )

            if active.empty:

                st.info(
                    "No CCTV images for this district "
                    "and time. Change the filters."
                )

            else:

                locations = (
                    area.set_index("camera_id")["location"]
                    .to_dict()
                )

                camera_ids = sorted(
                    int(x)
                    for x in active.camera_id.unique()
                )

                selected_id = st.selectbox(
                    "Camera",
                    options=camera_ids,
                    format_func=lambda cid: (
                        f"Camera {cid} · "
                        f"{locations[cid] if pd.notna(locations[cid]) else 'Unknown location'}"
                    ),
                    key="traffic_camera",
                )

                rows = (
                    records.loc[
                        records.camera_id == selected_id
                    ]
                    .sort_values("timestamp")
                )

                times = rows.timestamp.tolist()

                selected_time = st.select_slider(
                    "Capture Time",
                    options=times,
                    value=times[0],
                    format_func=lambda t: (
                        t.strftime("%H:%M:%S")
                    ),
                    key=(
                        f"traffic_time_{selected_id}_"
                        f"{selected_date}_{selected_hour}"
                    ),
                )

                record = rows.loc[
                    rows.timestamp == selected_time
                ].iloc[0]

                path = image_path(
                    record.file_path
                )

                if (
                    path is not None
                    and path.is_file()
                ):
                    st.image(
                        str(path),
                        use_container_width=True,
                    )
                else:
                    st.warning(
                        "Image not found on disk."
                    )

                meta = active.loc[
                    active.camera_id == selected_id
                ].iloc[0]

                st.caption(
                    selected_time.strftime(
                        "%d %B %Y · %H:%M:%S"
                    )
                )

                st.write(
                    "**District:**",
                    meta.district_th,
                )

                st.write(
                    "**Location:**",
                    meta.get("location", "Unknown"),
                )

                direction = meta.get(
                    "location_detail"
                )

                if pd.notna(direction):
                    st.write(
                        "**Direction:**",
                        direction,
                    )

                st.write(
                    "**Images in this hour:**",
                    len(rows),
                )

    # ---------------------------------------------
    # INTERACTIVE MAP
    # ---------------------------------------------

    with map_col:

        with st.container(border=True):

            st.subheader(
                "Bangkok Districts & CCTV Network"
            )

            st.caption(
                "OpenStreetMap basemap · "
                "BMA district boundaries · "
                "CCTV camera locations"
            )

            map_obj = build_folium_map(
                geojson,
                cameras,
                active,
                selected_district,
                selected_id,
            )

            st_folium(
                map_obj,
                height=610,
                use_container_width=True,
                returned_objects=[],
                key="bangkok_district_map",
            )

            st.caption(
                "Teal dots: available cameras · "
                "Navy dot: selected camera. "
                "Markers show image availability, "
                "not traffic congestion."
            )

    # ---------------------------------------------
    # CAMERA COVERAGE TABLE
    # ---------------------------------------------

    with st.expander(
        "Camera Coverage Table"
    ):

        if active.empty:

            st.info(
                "No matching cameras for this time period."
            )

        else:

            st.dataframe(
                active[
                    [
                        "camera_id",
                        "district_th",
                        "location",
                        "image_count",
                    ]
                ].sort_values("camera_id"),
                hide_index=True,
                use_container_width=True,
            )


# =====================================================
# PAGE 3 — CONGESTION FACTORS
# =====================================================

def factors():

    header(
        "Analysis / Spatial Factors",
        "Congestion Factors",
        "Investigate whether surrounding infrastructure "
        "relates to CCTV traffic indicators.",
    )

    st.info(
        "District mapping is complete. This analysis "
        "needs additional road/transit features and "
        "validated vehicle-density indicators."
    )


# =====================================================
# PAGE 4 — CONGESTION DYNAMICS
# =====================================================

def dynamics():

    header(
        "Analysis / Temporal Patterns",
        "Congestion Dynamics",
        "Explore variation by time and camera location.",
    )

    st.info(
        "Detection-based temporal analysis will be "
        "added after model results are checked."
    )


# =====================================================
# PAGE 5 — CCTV EXPLORER
# =====================================================

def explorer_page():

    render_explorer()


# =====================================================
# PAGE 6 — DATA & METHODOLOGY
# =====================================================

def methodology():

    header(
        "Data Exploration / Research",
        "Data & Methodology",
        "Sources, processing, spatial matching, "
        "and model limitations.",
    )

    with st.container(border=True):

        st.subheader(
            "Primary CCTV Dataset"
        )

        st.write(
            "**Camera metadata:** "
            "`data/raw/cctv_info.csv`"
        )

        st.write(
            "**Raw images:** "
            "`data/raw/cctv_images/`"
        )

        st.write(
            "**Image manifest:** "
            "`data/processed/image_manifest.csv`"
        )

    with st.container(border=True):

        st.subheader(
            "District Mapping — BMA"
        )

        st.write(
            "Shapefile (EPSG:32647) → "
            "GeoJSON (EPSG:4326) → "
            "Point-in-Polygon Spatial Lookup"
        )

        st.write(
            "**Output:** "
            "`data/processed/external/camera_districts.csv`"
        )

        st.write(
            "**Boundary data:** "
            "`data/external/raw/bangkok_districts.geojson`"
        )

        st.success(
            "Matched 100 of 100 cameras "
            "to a district."
        )

    with st.container(border=True):

        st.subheader(
            "Vehicle Detection"
        )

        st.write(
            "**Inference model:** "
            "YOLO26m (COCO vehicle classes)"
        )

        st.warning(
            "Single-frame vehicle counts are not "
            "measured traffic flow, speed, or "
            "travel delay. Congestion proxies "
            "need validation."
        )


# =====================================================
# NAVIGATION
# =====================================================

nav = st.navigation(
    {
        "General": [
            st.Page(
                'pages/nav_overview.py',
                title="Overview",
                icon=":material/dashboard:",
                default=True,
            ),
            st.Page(
                'pages/nav_traffic_map_v2.py',
                title="Traffic Map",
                icon=":material/map:",
            ),
        ],

        "Analysis": [
            st.Page(
                'pages/nav_congestion_factors.py',
                title="Congestion Factors",
                icon=":material/analytics:",
            ),
            st.Page(
                'pages/nav_congestion_dynamics.py',
                title="Congestion Dynamics",
                icon=":material/timeline:",
            ),
        ],

        "Data Exploration": [
            st.Page(
                explorer_page,
                title="CCTV Explorer",
                icon=":material/videocam:",
            ),
            st.Page(
                'pages/nav_data_methodology.py',
                title="Data & Methodology",
                icon=":material/description:",
            ),
        ],
    }
)

nav.run()
