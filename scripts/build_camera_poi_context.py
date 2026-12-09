
"""Build nearby-place features for Bangkok CCTV cameras.

Inputs:
    data/processed/cameras_clean.csv
    data/external/raw/bangkok_pois.csv

Run:
    python scripts/build_camera_poi_context.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CAMERAS_CSV = ROOT / "data/processed/cameras_clean.csv"
POIS_CSV = ROOT / "data/external/raw/bangkok_pois.csv"
OUT = ROOT / "data/processed/external"

GROUPS = {
    "school": "school",
    "university": "higher_education",
    "college": "higher_education",
    "mall": "retail",
    "department_store": "retail",
}

RADII = (300, 500, 1000)


def haversine_m(lat, lon, poi_lats, poi_lons):
    """Straight-line distance in meters."""

    lat1, lon1 = np.radians([lat, lon])
    lat2 = np.radians(poi_lats)
    lon2 = np.radians(poi_lons)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return (
        2 * 6371000
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def load_cameras():

    cameras = pd.read_csv(CAMERAS_CSV)

    required = {
        "camera_id",
        "latitude",
        "longitude",
    }

    if not required.issubset(cameras.columns):
        raise ValueError("Missing camera metadata columns.")

    if (
        cameras.camera_id.isna().any()
        or cameras.camera_id.duplicated().any()
    ):
        raise ValueError("Camera IDs must be unique.")

    for col in ["latitude", "longitude"]:
        cameras[col] = pd.to_numeric(
            cameras[col],
            errors="coerce",
        )

    if cameras[
        ["latitude", "longitude"]
    ].isna().any().any():
        raise ValueError("Missing camera coordinates.")

    if not (
        cameras.latitude.between(-90, 90).all()
        and cameras.longitude.between(-180, 180).all()
    ):
        raise ValueError("Invalid GPS coordinates.")

    cameras["camera_id"] = cameras.camera_id.astype(int)

    return cameras


def load_pois():

    if not POIS_CSV.is_file():
        raise FileNotFoundError(
            f"Missing {POIS_CSV}. "
            "Rename the uploaded CSV to bangkok_pois.csv."
        )

    raw = pd.read_csv(
        POIS_CSV,
        dtype={"OSM ID": "string"},
    )

    required = {
        "Name",
        "Category",
        "Latitude",
        "Longitude",
        "OSM ID",
    }

    if not required.issubset(raw.columns):
        raise ValueError("Missing POI columns.")

    pois = pd.DataFrame({
        "poi_name": (
            raw["Name"]
            .fillna("")
            .astype(str)
            .str.strip()
        ),
        "category": (
            raw["Category"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        ),
        "latitude": pd.to_numeric(
            raw["Latitude"],
            errors="coerce",
        ),
        "longitude": pd.to_numeric(
            raw["Longitude"],
            errors="coerce",
        ),
        "osm_id": (
            raw["OSM ID"]
            .fillna("")
            .astype(str)
            .str.strip()
        ),
    })

    pois["context_group"] = (
        pois["category"].map(GROUPS)
    )

    invalid = (
        pois.poi_name.eq("")
        | pois.osm_id.eq("")
        | pois.context_group.isna()
        | ~pois.latitude.between(-90, 90)
        | ~pois.longitude.between(-180, 180)
    )

    rejected = int(invalid.sum())

    pois = (
        pois.loc[~invalid]
        .drop_duplicates("osm_id")
        .reset_index(drop=True)
    )

    if pois.empty:
        raise ValueError("No usable POIs.")

    print(
        f"Loaded {len(pois):,} POIs; "
        f"rejected {rejected:,} invalid rows."
    )

    return pois


def nearest_info(pois, distances, group):

    indices = np.flatnonzero(
        pois.context_group.to_numpy() == group
    )

    if len(indices) == 0:
        return float("nan"), ""

    nearest = int(
        indices[np.argmin(distances[indices])]
    )

    return (
        round(float(distances[nearest]), 1),
        str(pois.iloc[nearest].poi_name),
    )


def main():

    cameras = load_cameras()
    pois = load_pois()

    OUT.mkdir(parents=True, exist_ok=True)

    pois.to_csv(
        OUT / "poi_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )

    poi_lats = pois.latitude.to_numpy(dtype=float)
    poi_lons = pois.longitude.to_numpy(dtype=float)
    poi_groups = pois.context_group.to_numpy()

    features = []
    matches = []

    for camera in cameras.itertuples(index=False):

        distances = haversine_m(
            float(camera.latitude),
            float(camera.longitude),
            poi_lats,
            poi_lons,
        )

        row = {
            "camera_id": int(camera.camera_id)
        }

        for group in (
            "school",
            "higher_education",
            "retail",
        ):

            mask = poi_groups == group

            for radius in RADII:
                row[f"{group}_{radius}m"] = int(
                    np.count_nonzero(
                        mask & (distances <= radius)
                    )
                )

            nearest_distance, nearest_name = (
                nearest_info(
                    pois,
                    distances,
                    group,
                )
            )

            row[f"nearest_{group}_m"] = (
                nearest_distance
            )

            row[f"nearest_{group}_name"] = (
                nearest_name
            )

        school_near = row["school_500m"] > 0
        retail_near = row["retail_500m"] > 0

        if school_near and retail_near:
            row["place_context"] = "Mixed"

        elif school_near:
            row["place_context"] = "School"

        elif retail_near:
            row["place_context"] = "Retail"

        else:
            row["place_context"] = "Neither"

        features.append(row)

        # Save camera-POI pairs within 1 km.
        nearby_indices = np.flatnonzero(
            distances <= 1000
        )

        for idx in nearby_indices:

            poi = pois.iloc[int(idx)]

            matches.append({
                "camera_id": int(camera.camera_id),
                "poi_name": poi.poi_name,
                "category": poi.category,
                "context_group": poi.context_group,
                "distance_m": round(
                    float(distances[idx]),
                    1,
                ),
                "poi_latitude": float(poi.latitude),
                "poi_longitude": float(poi.longitude),
                "osm_id": poi.osm_id,
            })

    context = pd.DataFrame(features)

    if (
        len(context) != len(cameras)
        or context.camera_id.duplicated().any()
    ):
        raise RuntimeError(
            "Camera context failed integrity checks."
        )

    context.to_csv(
        OUT / "camera_poi_context.csv",
        index=False,
        encoding="utf-8-sig",
    )

    match_columns = [
        "camera_id",
        "poi_name",
        "category",
        "context_group",
        "distance_m",
        "poi_latitude",
        "poi_longitude",
        "osm_id",
    ]

    pd.DataFrame(
        matches,
        columns=match_columns,
    ).to_csv(
        OUT / "camera_poi_matches.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "processed_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "camera_count": len(cameras),
        "poi_count": len(pois),
        "poi_categories": {
            key: int(value)
            for key, value
            in pois.category.value_counts().items()
        },
        "context_distribution_500m": {
            key: int(value)
            for key, value
            in context.place_context.value_counts().items()
        },
        "camera_poi_pairs_1000m": len(matches),
        "osm_ids_missing_element_type": int(
            (
                ~pois.osm_id.str.contains(
                    "/",
                    regex=False,
                )
            ).sum()
        ),
        "distance_method": (
            "Haversine straight-line distance"
        ),
        "limitations": [
            "POI classifications may contain errors.",
            "Campus buildings may be counted separately.",
            "POI proximity does not establish causality.",
            "The source CSV does not prove API collection.",
        ],
    }

    (
        OUT / "poi_context_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nCamera context (500m):")
    print(
        context.place_context.value_counts().to_string()
    )

    print("\nSaved:")
    print("  camera_poi_context.csv")
    print("  camera_poi_matches.csv")
    print("  poi_clean.csv")
    print("  poi_context_summary.json")


if __name__ == "__main__":
    main()
