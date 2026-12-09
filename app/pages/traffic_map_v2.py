
"""Traffic Map 2.1: CCTV activity with nearby POI and transit layers.

Preview:
    streamlit run app/pages/traffic_map_v2.py

The existing nav_traffic_map_v2.py wrapper continues
to call render() without modification.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from zipfile import ZipFile

import folium
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed"

CAMERAS_FILE = PROCESSED / "cameras_clean.csv"
CONTEXT_FILE = PROCESSED / "external/camera_context.csv"
HOURLY_FILE = PROCESSED / "analytics/camera_hour_activity.csv"

GEOJSON_FILE = (
    ROOT / "data/external/raw/bangkok_districts.geojson"
)
POI_FILE = ROOT / "data/external/raw/bangkok_pois.csv"
GTFS_FILE = ROOT / "data/external/raw/namtang-gtfs.zip"

VEHICLES = {
    "All vehicles": "avg_visible_vehicles",
    "Cars": "avg_cars",
    "Motorcycles": "avg_motorcycles",
    "Buses": "avg_buses",
    "Trucks": "avg_trucks",
}

ACTIVITY_COLORS = {
    "Low": "#247B68",
    "Typical": "#E0AB38",
    "High": "#C85B43",
    "No data": "#9CA3AF",
}

CONTEXT_FIELDS = [
    "camera_id",
    "district_th",
    "place_context",
    "school_500m",
    "higher_education_500m",
    "retail_500m",
    "gtfs_stops_500m",
    "gtfs_nearest_stop_m",
]


# =====================================================
# 1. DATA LOADING
# =====================================================

def check_columns(df, names, filename):

    missing = set(names) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing {sorted(missing)}"
        )


@st.cache_data(show_spinner="Loading camera activity...")
def load_activity():

    cameras = pd.read_csv(CAMERAS_FILE)
    hourly = pd.read_csv(HOURLY_FILE)
    context = pd.read_csv(CONTEXT_FILE)

    check_columns(
        cameras,
        ["camera_id", "latitude", "longitude"],
        CAMERAS_FILE.name,
    )

    check_columns(
        context,
        CONTEXT_FIELDS,
        CONTEXT_FILE.name,
    )

    check_columns(
        hourly,
        [
            "camera_id",
            "date",
            "hour",
            "day_type",
            "images_in_hour",
            "avg_visible_vehicles",
            "avg_relative_activity",
            "avg_cars",
            "avg_motorcycles",
            "avg_buses",
            "avg_trucks",
        ],
        HOURLY_FILE.name,
    )

    for df in (cameras, context, hourly):
        df["camera_id"] = pd.to_numeric(
            df["camera_id"],
            errors="raise",
        ).astype(int)

    if (
        cameras.camera_id.duplicated().any()
        or context.camera_id.duplicated().any()
    ):
        raise ValueError("Duplicate camera IDs")

    if (
        len(cameras) != 100
        or set(cameras.camera_id) != set(context.camera_id)
    ):
        raise ValueError(
            "Camera metadata and context do not "
            "cover the same 100 cameras."
        )

    cameras = cameras[
        ["camera_id", "latitude", "longitude"]
    ].merge(
        context[CONTEXT_FIELDS],
        on="camera_id",
        validate="one_to_one",
    )

    for col in ["latitude", "longitude"]:
        cameras[col] = pd.to_numeric(
            cameras[col],
            errors="raise",
        )

    valid = (
        cameras.latitude.between(-90, 90)
        & cameras.longitude.between(-180, 180)
    )

    if not valid.all():
        raise ValueError("Invalid camera coordinates")

    hourly["date"] = pd.to_datetime(
        hourly["date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    for col in ["hour", "images_in_hour"]:
        hourly[col] = pd.to_numeric(
            hourly[col],
            errors="raise",
        ).astype(int)

    if (
        not hourly.hour.between(0, 23).all()
        or not (hourly.images_in_hour > 0).all()
    ):
        raise ValueError("Invalid camera-hour records")

    if hourly.duplicated(
        ["camera_id", "date", "hour"]
    ).any():
        raise ValueError(
            "Duplicate camera/date/hour records"
        )

    if not set(hourly.camera_id).issubset(
        set(cameras.camera_id)
    ):
        raise ValueError(
            "Hourly data contains unknown cameras"
        )

    for col in [
        *VEHICLES.values(),
        "avg_relative_activity",
    ]:

        hourly[col] = pd.to_numeric(
            hourly[col],
            errors="raise",
        )

        if (
            hourly[col].isna().any()
            or (hourly[col] < 0).any()
        ):
            raise ValueError(
                f"Invalid values in {col}"
            )

    return cameras, hourly


@st.cache_data(show_spinner=False)
def load_districts():

    if not GEOJSON_FILE.is_file():
        return None

    with GEOJSON_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:
        result = json.load(f)

    if result.get("type") != "FeatureCollection":
        raise ValueError("Invalid district GeoJSON")

    return result


# =====================================================
# 2. OPENSTREETMAP POIs
# =====================================================

@st.cache_data(show_spinner="Loading OpenStreetMap POIs...")
def load_pois():

    if not POI_FILE.is_file():
        raise FileNotFoundError(POI_FILE)

    df = pd.read_csv(POI_FILE)

    check_columns(
        df,
        ["Name", "Latitude", "Longitude", "Category"],
        POI_FILE.name,
    )

    category = (
        df["Category"]
        .astype("string")
        .str.lower()
        .str.strip()
        .str.replace(" ", "_", regex=False)
    )

    df["Group"] = np.select(
        [
            category.isin([
                "school",
                "college",
                "university",
            ]),
            category.isin([
                "mall",
                "department_store",
            ]),
        ],
        [
            "Education",
            "Retail",
        ],
        default="Other",
    )

    df = df.loc[
        df["Group"].isin(["Education", "Retail"])
    ].copy()

    df["Latitude"] = pd.to_numeric(
        df["Latitude"],
        errors="coerce",
    )

    df["Longitude"] = pd.to_numeric(
        df["Longitude"],
        errors="coerce",
    )

    valid = (
        df.Latitude.between(-90, 90)
        & df.Longitude.between(-180, 180)
    )

    df = df.loc[valid].copy()
    df["Category"] = category.loc[df.index]

    df["Name"] = (
        df["Name"]
        .fillna("Unnamed place")
        .astype(str)
    )

    return df.reset_index(drop=True)


# =====================================================
# 3. NAMTANG GTFS STOPS
# =====================================================

@st.cache_data(show_spinner="Loading Namtang GTFS stops...")
def load_stops():

    if not GTFS_FILE.is_file():
        raise FileNotFoundError(GTFS_FILE)

    with ZipFile(GTFS_FILE) as archive:

        candidates = [
            name
            for name in archive.namelist()
            if name.endswith("stops.txt")
        ]

        if len(candidates) != 1:
            raise ValueError(
                "GTFS ZIP must contain exactly "
                "one stops.txt"
            )

        with archive.open(candidates[0]) as stream:
            df = pd.read_csv(
                stream,
                dtype={"stop_id": "string"},
                low_memory=False,
            )

    check_columns(
        df,
        [
            "stop_id",
            "stop_name",
            "stop_lat",
            "stop_lon",
        ],
        "GTFS stops.txt",
    )

    for col in ["stop_lat", "stop_lon"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    valid = (
        df.stop_lat.between(-90, 90)
        & df.stop_lon.between(-180, 180)
    )

    df = (
        df.loc[valid]
        .drop_duplicates("stop_id")
        .copy()
    )

    # Keep stops and stations.
    # Exclude entrances and other non-stop locations.
    if "location_type" in df.columns:

        location_type = pd.to_numeric(
            df["location_type"],
            errors="coerce",
        ).fillna(0)

        df = df.loc[
            location_type.isin([0, 1])
        ].copy()

    df["stop_name"] = (
        df["stop_name"]
        .fillna("Unnamed stop")
        .astype(str)
    )

    return df.reset_index(drop=True)


# =====================================================
# 4. SPATIAL DISTANCES
# =====================================================

def distance_m(
    latitude,
    longitude,
    center_lat,
    center_lon,
):
    """Calculate straight-line Haversine distances."""

    lat1 = np.radians(
        latitude.to_numpy(dtype=float)
    )

    lon1 = np.radians(
        longitude.to_numpy(dtype=float)
    )

    lat2 = math.radians(center_lat)
    lon2 = math.radians(center_lon)

    dlat = lat1 - lat2
    dlon = lon1 - lon2

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return (
        2
        * 6_371_000
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def nearby(
    data,
    lat_col,
    lon_col,
    camera,
    radius,
):

    result = data.copy()

    result["distance_m"] = distance_m(
        result[lat_col],
        result[lon_col],
        float(camera.latitude),
        float(camera.longitude),
    )

    result = result.loc[
        result.distance_m <= radius
    ]

    return (
        result.sort_values("distance_m")
        .reset_index(drop=True)
    )


# =====================================================
# 5. CAMERA ACTIVITY
# =====================================================

def filter_hours(hourly, period, hour):

    result = hourly

    if period == "Weekdays":
        result = result.loc[
            result.day_type.eq("Weekday")
        ]

    elif period == "Weekends":
        result = result.loc[
            result.day_type.eq("Weekend")
        ]

    elif period != "All dates":
        result = result.loc[
            result.date.eq(period)
        ]

    if hour != "All hours":
        result = result.loc[
            result.hour.eq(int(hour[:2]))
        ]

    return result


def aggregate_cameras(
    cameras,
    observations,
    metric,
):

    if observations.empty:

        result = cameras.copy()
        result["value"] = np.nan
        result["images"] = 0

        return result

    data = observations[
        ["camera_id", "images_in_hour", metric]
    ].copy()

    data["weighted_sum"] = (
        data["images_in_hour"]
        * data[metric]
    )

    grouped = data.groupby(
        "camera_id",
        as_index=False,
    ).agg(
        weighted_sum=("weighted_sum", "sum"),
        images=("images_in_hour", "sum"),
    )

    grouped["value"] = (
        grouped["weighted_sum"]
        / grouped["images"]
    )

    result = cameras.merge(
        grouped[
            ["camera_id", "images", "value"]
        ],
        on="camera_id",
        how="left",
        validate="one_to_one",
    )

    result["images"] = (
        result["images"].fillna(0).astype(int)
    )

    return result


def activity_bands(data, relative):

    result = data.copy()
    result["band"] = "No data"

    valid = result.value.notna()

    if not valid.any():
        return result, "No matching observations."

    if relative:

        result.loc[
            valid & (result.value < 42),
            "band",
        ] = "Low"

        result.loc[
            valid & result.value.between(42, 58),
            "band",
        ] = "Typical"

        result.loc[
            valid & (result.value > 58),
            "band",
        ] = "High"

        note = (
            "Colors compare each camera with its "
            "usual activity. They do not measure congestion."
        )

    else:

        low, high = (
            result.loc[valid, "value"]
            .quantile([1 / 3, 2 / 3])
        )

        if low == high:

            result.loc[valid, "band"] = "Typical"

        else:

            result.loc[
                valid & (result.value < low),
                "band",
            ] = "Low"

            result.loc[
                valid & result.value.between(low, high),
                "band",
            ] = "Typical"

            result.loc[
                valid & (result.value > high),
                "band",
            ] = "High"

        note = (
            "Colors represent relative vehicle counts "
            "among cameras in the selected period."
        )

    return result, note


# =====================================================
# 6. FOLIUM MAP
# =====================================================

def safe(value):
    return html.escape(str(value), quote=True)


def build_map(
    camera_data,
    geojson,
    metric_name,
    focus,
    radius,
    places,
    stops,
):

    show_nearby = (
        places is not None
        or stops is not None
    )

    if show_nearby:

        center = [
            float(focus.latitude),
            float(focus.longitude),
        ]

        zoom = 15

    else:

        center = [
            float(camera_data.latitude.median()),
            float(camera_data.longitude.median()),
        ]

        zoom = 11

    fmap = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles="OpenStreetMap",
        control_scale=True,
        prefer_canvas=True,
    )

    # ---------------------------------------------
    # DISTRICT BOUNDARIES
    # ---------------------------------------------

    if geojson is not None:

        folium.GeoJson(
            geojson,
            name="Bangkok districts",
            style_function=lambda _: {
                "color": "#448F7A",
                "weight": 1.1,
                "fillOpacity": 0.025,
            },
            highlight_function=lambda _: {
                "color": "#1A715A",
                "weight": 2,
                "fillOpacity": 0.07,
            },
        ).add_to(fmap)

    # ---------------------------------------------
    # SELECTED CAMERA RADIUS
    # ---------------------------------------------

    if show_nearby:

        folium.Circle(
            location=center,
            radius=radius,
            color="#4C7293",
            weight=1.5,
            fill=True,
            fill_color="#A7C4D8",
            fill_opacity=0.07,
            tooltip=(
                f"{radius} m around "
                f"Camera #{int(focus.camera_id)}"
            ),
        ).add_to(fmap)

    # ---------------------------------------------
    # EDUCATION & RETAIL POIs
    # ---------------------------------------------

    if places is not None:

        for group in ["Education", "Retail"]:

            subset = places.loc[
                places.Group.eq(group)
            ]

            if subset.empty:
                continue

            layer = folium.FeatureGroup(
                name=f"{group} POIs ({len(subset)})",
                show=True,
            )

            cluster = MarkerCluster().add_to(layer)

            for place in subset.itertuples(index=False):

                popup = (
                    f"<strong>{safe(place.Name)}</strong><br>"
                    f"Type: {safe(place.Category)}<br>"
                    f"Distance: {place.distance_m:.0f} m<br>"
                    "Source: OpenStreetMap"
                )

                folium.Marker(
                    location=[
                        float(place.Latitude),
                        float(place.Longitude),
                    ],
                    icon=folium.Icon(
                        color=(
                            "purple"
                            if group == "Education"
                            else "blue"
                        ),
                        icon=(
                            "book"
                            if group == "Education"
                            else "shopping-cart"
                        ),
                        prefix="fa",
                    ),
                    popup=folium.Popup(
                        popup,
                        max_width=300,
                    ),
                    tooltip=f"{group} · {place.Name}",
                ).add_to(cluster)

            layer.add_to(fmap)

    # ---------------------------------------------
    # TRANSIT STOPS
    # ---------------------------------------------

    if stops is not None and not stops.empty:

        layer = folium.FeatureGroup(
            name=f"Transit stops ({len(stops)})",
            show=True,
        )

        cluster = MarkerCluster().add_to(layer)

        for stop in stops.itertuples(index=False):

            popup = (
                f"<strong>{safe(stop.stop_name)}</strong><br>"
                f"Stop ID: {safe(stop.stop_id)}<br>"
                f"Distance: {stop.distance_m:.0f} m<br>"
                "Source: OTP Namtang GTFS"
            )

            folium.Marker(
                location=[
                    float(stop.stop_lat),
                    float(stop.stop_lon),
                ],
                icon=folium.Icon(
                    color="cadetblue",
                    icon="bus",
                    prefix="fa",
                ),
                tooltip=(
                    f"Transit stop · {stop.stop_name}"
                ),
                popup=folium.Popup(
                    popup,
                    max_width=300,
                ),
            ).add_to(cluster)

        layer.add_to(fmap)

    # ---------------------------------------------
    # CCTV CAMERAS
    # ---------------------------------------------

    camera_layer = folium.FeatureGroup(
        name="CCTV camera activity",
        show=True,
    )

    for camera in camera_data.itertuples(
        index=False
    ):

        selected = (
            show_nearby
            and int(camera.camera_id)
            == int(focus.camera_id)
        )

        value = (
            "No observations"
            if pd.isna(camera.value)
            else f"{camera.value:.2f}"
        )

        education_count = int(
            camera.school_500m
            + camera.higher_education_500m
        )

        popup = (
            f"<strong>Camera #{int(camera.camera_id)}</strong><br>"
            f"District: {safe(camera.district_th)}<br>"
            f"Area: {safe(camera.place_context)}<br>"
            f"{safe(metric_name)}: <b>{safe(value)}</b><br>"
            f"Snapshots: {int(camera.images):,}<br>"
            f"Education POIs (500 m): {education_count}<br>"
            f"Retail POIs (500 m): {int(camera.retail_500m)}<br>"
            f"Transit stops (500 m): "
            f"{int(camera.gtfs_stops_500m)}<br>"
            f"Nearest transit stop: "
            f"{float(camera.gtfs_nearest_stop_m):.0f} m"
        )

        folium.CircleMarker(
            location=[
                float(camera.latitude),
                float(camera.longitude),
            ],
            radius=10 if selected else 6.5,
            color=(
                "#1F2937"
                if selected
                else "white"
            ),
            weight=3 if selected else 1.5,
            fill=True,
            fill_color=ACTIVITY_COLORS[camera.band],
            fill_opacity=(
                0.95
                if camera.images
                else 0.55
            ),
            popup=folium.Popup(
                popup,
                max_width=335,
            ),
            tooltip=(
                f"Camera #{int(camera.camera_id)} · {value}"
            ),
        ).add_to(camera_layer)

    camera_layer.add_to(fmap)

    folium.LayerControl(
        collapsed=False,
    ).add_to(fmap)

    return fmap


# =====================================================
# 7. STREAMLIT PAGE
# =====================================================

def render():

    st.title("Bangkok, Camera by Camera")

    st.caption(
        "Traffic Map · Explore YOLO26m vehicle "
        "activity alongside nearby urban infrastructure."
    )

    try:
        cameras, hourly = load_activity()
        geojson = load_districts()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as exc:

        st.error(str(exc))
        return

    # ---------------------------------------------
    # TRAFFIC FILTERS
    # ---------------------------------------------

    dates = sorted(
        hourly.date.unique().tolist()
    )

    hours = (
        ["All hours"]
        + [
            f"{hour:02d}:00"
            for hour in sorted(
                hourly.hour.unique()
            )
        ]
    )

    a, b, c, d = st.columns(
        [1.35, 1, 1.65, 1.4]
    )

    with a:

        period = st.selectbox(
            "Time period",
            [
                "All dates",
                "Weekdays",
                "Weekends",
                *dates,
            ],
            key="map2_period",
        )

    with b:

        hour = st.selectbox(
            "Hour",
            hours,
            index=(
                hours.index("08:00")
                if "08:00" in hours
                else 0
            ),
            key="map2_hour",
        )

    with c:

        measure = st.selectbox(
            "Measure",
            [
                "Relative activity index",
                "Visible vehicles per image",
            ],
            key="map2_measure",
        )

    with d:

        vehicle = st.selectbox(
            "Vehicle type",
            list(VEHICLES),
            disabled=(
                measure == "Relative activity index"
            ),
            key="map2_vehicle",
        )

    relative = (
        measure == "Relative activity index"
    )

    metric = (
        "avg_relative_activity"
        if relative
        else VEHICLES[vehicle]
    )

    metric_name = (
        "Relative activity index"
        if relative
        else f"{vehicle} / image"
    )

    observations = filter_hours(
        hourly,
        period,
        hour,
    )

    aggregate = aggregate_cameras(
        cameras,
        observations,
        metric,
    )

    marked, explanation = activity_bands(
        aggregate,
        relative,
    )

    # ---------------------------------------------
    # ACTIVITY SUMMARY
    # ---------------------------------------------

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Cameras with observations",
        (
            f"{int((marked.images > 0).sum())}"
            f" / {len(marked)}"
        ),
    )

    k2.metric(
        "Selected CCTV snapshots",
        f"{int(observations.images_in_hour.sum()):,}",
    )

    k3.metric(
        "Districts represented",
        int(
            marked.loc[
                marked.images > 0,
                "district_th",
            ].nunique()
        ),
    )

    st.caption(explanation)

    st.divider()

    # ---------------------------------------------
    # INFRASTRUCTURE CONTROLS
    # ---------------------------------------------

    st.subheader(
        "Surrounding urban infrastructure"
    )

    st.write(
        "Explore nearby schools, shopping areas, "
        "and public transport stops. "
        "Select a camera to focus on its surroundings."
    )

    by_camera = cameras.set_index(
        "camera_id",
        drop=False,
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        focus_id = st.selectbox(
            "Explore around camera",
            sorted(by_camera.index.tolist()),
            format_func=lambda camera_id: (
                f"Camera #{camera_id} · "
                f"{by_camera.loc[camera_id, 'district_th']}"
            ),
            key="map2_focus_camera",
        )

    with col2:

        radius = st.selectbox(
            "Search radius",
            [300, 500, 1000],
            index=1,
            format_func=lambda value: f"{value:,} m",
            key="map2_radius",
        )

    options = st.columns(3)

    with options[0]:

        education_on = st.checkbox(
            "Show education POIs",
            value=False,
            key="map2_education",
        )

    with options[1]:

        retail_on = st.checkbox(
            "Show retail POIs",
            value=False,
            key="map2_retail",
        )

    with options[2]:

        transit_on = st.checkbox(
            "Show transit stops",
            value=False,
            key="map2_transit",
        )

    focus = by_camera.loc[focus_id]

    nearby_pois = None
    nearby_stops = None

    # ---------------------------------------------
    # LOAD NEARBY INFRASTRUCTURE
    # ---------------------------------------------

    try:

        if education_on or retail_on:

            nearby_pois = nearby(
                load_pois(),
                "Latitude",
                "Longitude",
                focus,
                radius,
            )

            groups = []

            if education_on:
                groups.append("Education")

            if retail_on:
                groups.append("Retail")

            nearby_pois = nearby_pois.loc[
                nearby_pois.Group.isin(groups)
            ].copy()

        if transit_on:

            nearby_stops = nearby(
                load_stops(),
                "stop_lat",
                "stop_lon",
                focus,
                radius,
            )

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as exc:

        st.error(
            f"Could not load nearby facilities: {exc}"
        )
        return

    show_infrastructure = (
        education_on
        or retail_on
        or transit_on
    )

    # ---------------------------------------------
    # INFRASTRUCTURE KPIs
    # ---------------------------------------------

    if show_infrastructure:

        n1, n2, n3 = st.columns(3)

        education_count = (
            int(
                nearby_pois.Group.eq(
                    "Education"
                ).sum()
            )
            if nearby_pois is not None
            else None
        )

        retail_count = (
            int(
                nearby_pois.Group.eq(
                    "Retail"
                ).sum()
            )
            if nearby_pois is not None
            else None
        )

        n1.metric(
            "Education POIs nearby",
            (
                education_count
                if education_on
                else "Off"
            ),
        )

        n2.metric(
            "Retail POIs nearby",
            (
                retail_count
                if retail_on
                else "Off"
            ),
        )

        n3.metric(
            "Transit stops nearby",
            (
                len(nearby_stops)
                if nearby_stops is not None
                else "Off"
            ),
        )

        st.caption(
            f"Showing selected infrastructure within "
            f"{radius:,} m of Camera #{focus_id}. "
            "Distances are straight-line estimates."
        )

    st.markdown(
        "**CCTV activity:** "
        "🟢 Lower · 🟡 Typical · 🟠 Higher · "
        "⚪ No observations"
    )

    st.caption(
        "Infrastructure markers: "
        "Education (purple) · Retail (blue) · "
        "Transit (blue bus icons)"
    )

    # ---------------------------------------------
    # INTERACTIVE MAP
    # ---------------------------------------------

    fmap = build_map(
        marked,
        geojson,
        metric_name,
        focus,
        radius,
        nearby_pois,
        nearby_stops,
    )

    map_key = (
        f"map2_{period}_{hour}_{metric}_"
        f"{focus_id if show_infrastructure else 'city'}_"
        f"{radius}_{int(education_on)}"
        f"{int(retail_on)}{int(transit_on)}"
    )

    st_folium(
        fmap,
        height=610,
        use_container_width=True,
        returned_objects=[],
        key=map_key,
    )

    # ---------------------------------------------
    # NEARBY INFRASTRUCTURE DETAILS
    # ---------------------------------------------

    if show_infrastructure:

        with st.expander(
            "Nearby places and transit stops",
            expanded=False,
        ):

            if (
                nearby_pois is not None
                and not nearby_pois.empty
            ):

                st.markdown(
                    "**Selected OpenStreetMap POIs**"
                )

                poi_table = nearby_pois[
                    [
                        "Name",
                        "Category",
                        "Group",
                        "distance_m",
                    ]
                ].copy()

                poi_table.columns = [
                    "Place",
                    "Category",
                    "Group",
                    "Distance (m)",
                ]

                poi_table["Distance (m)"] = (
                    poi_table["Distance (m)"]
                    .round(0)
                    .astype(int)
                )

                st.dataframe(
                    poi_table,
                    hide_index=True,
                    use_container_width=True,
                )

            if (
                nearby_stops is not None
                and not nearby_stops.empty
            ):

                st.markdown(
                    "**Nearby Namtang transit stops**"
                )

                stop_table = nearby_stops[
                    [
                        "stop_id",
                        "stop_name",
                        "distance_m",
                    ]
                ].copy()

                stop_table.columns = [
                    "Stop ID",
                    "Stop",
                    "Distance (m)",
                ]

                stop_table["Distance (m)"] = (
                    stop_table["Distance (m)"]
                    .round(0)
                    .astype(int)
                )

                st.dataframe(
                    stop_table,
                    hide_index=True,
                    use_container_width=True,
                )

            no_pois = (
                nearby_pois is None
                or nearby_pois.empty
            )

            no_stops = (
                nearby_stops is None
                or nearby_stops.empty
            )

            if no_pois and no_stops:
                st.info(
                    "No selected infrastructure found "
                    "within this radius."
                )

    # ---------------------------------------------
    # CAMERA DATA TABLE
    # ---------------------------------------------

    st.subheader("Camera-level vehicle activity")

    columns = [
        "camera_id",
        "district_th",
        "place_context",
        "images",
        "value",
        "band",
        "school_500m",
        "higher_education_500m",
        "retail_500m",
        "gtfs_stops_500m",
        "gtfs_nearest_stop_m",
    ]

    table = marked[columns].copy()

    table["value"] = (
        table["value"].round(2)
    )

    table = table.sort_values(
        "value",
        ascending=False,
        na_position="last",
    )

    table = table.rename(
        columns={
            "camera_id": "Camera",
            "district_th": "District",
            "place_context": "Urban context",
            "images": "Snapshots",
            "value": metric_name,
            "band": "Activity band",
            "school_500m": "Schools (500m)",
            "higher_education_500m": "Higher ed (500m)",
            "retail_500m": "Retail (500m)",
            "gtfs_stops_500m": "Transit stops (500m)",
            "gtfs_nearest_stop_m": (
                "Nearest transit stop (m)"
            ),
        }
    )

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        height=310,
    )

    st.download_button(
        "Download selected camera summary",
        data=table.to_csv(
            index=False,
        ).encode("utf-8-sig"),
        file_name="traffic_map_camera_summary.csv",
        mime="text/csv",
    )

    st.caption(
        "Sources: CCTV snapshots (25–31 Aug 2026), "
        "YOLO26m, BMA GIS, OpenStreetMap, "
        "OTP Namtang GTFS. "
        "Infrastructure records were collected "
        "later than the CCTV observation period. "
        "Vehicle presence does not measure "
        "traffic speed or congestion."
    )


# =====================================================
# 8. STANDALONE PREVIEW
# =====================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Tracing Bangkok's Traffic | Map",
        layout="wide",
    )

    render()
