
"""Combine BMA, OSM POI, and Namtang features for CCTV cameras.

Run from project root:
    python scripts/build_camera_context.py

This step does not require YOLO results.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
EXTERNAL = PROCESSED / "external"

CAMERAS_FILE = PROCESSED / "cameras_clean.csv"
DISTRICTS_FILE = EXTERNAL / "camera_districts.csv"
POIS_FILE = EXTERNAL / "camera_poi_context.csv"
GTFS_FILE = EXTERNAL / "camera_gtfs_access.csv"

OUTPUT_FILE = EXTERNAL / "camera_context.csv"
REPORT_FILE = EXTERNAL / "camera_context_summary.json"


# =====================================================
# DATA LOADING & VALIDATION
# =====================================================

def load_table(path: Path, required: set[str]) -> pd.DataFrame:

    if not path.is_file():
        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

    df = pd.read_csv(
        path,
        dtype={"district_code": "string"},
    )

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} missing columns: {sorted(missing)}"
        )

    ids = pd.to_numeric(
        df["camera_id"],
        errors="coerce",
    )

    if ids.isna().any() or not ids.mod(1).eq(0).all():
        raise ValueError(
            f"Invalid camera_id values in {path.name}"
        )

    df["camera_id"] = ids.astype(int)

    if df.camera_id.duplicated().any():
        raise ValueError(
            f"Duplicate camera_id values in {path.name}"
        )

    return df


def validate_same_cameras(
    base: pd.DataFrame,
    other: pd.DataFrame,
    name: str,
) -> None:

    expected = set(base.camera_id)
    actual = set(other.camera_id)

    if expected != actual:

        missing = sorted(expected - actual)
        extra = sorted(actual - expected)

        raise ValueError(
            f"{name}: camera IDs do not match metadata. "
            f"Missing: {missing[:10]}; extra: {extra[:10]}"
        )


# =====================================================
# FILE OUTPUT HELPERS
# =====================================================

def atomic_csv(df: pd.DataFrame, path: Path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(
        path.name + ".tmp"
    )

    df.to_csv(
        temp,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temp, path)


def atomic_json(obj: dict, path: Path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(
        path.name + ".tmp"
    )

    temp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(temp, path)


# =====================================================
# MAIN PIPELINE
# =====================================================

def main():

    # 1. Load all four input tables.
    cameras = load_table(
        CAMERAS_FILE,
        {"camera_id", "latitude", "longitude"},
    )

    districts = load_table(
        DISTRICTS_FILE,
        {
            "camera_id",
            "district_code",
            "district_th",
            "match_status",
        },
    )

    pois = load_table(
        POIS_FILE,
        {
            "camera_id",
            "school_500m",
            "higher_education_500m",
            "retail_500m",
        },
    )

    gtfs = load_table(
        GTFS_FILE,
        {
            "camera_id",
            "gtfs_stops_500m",
            "gtfs_nearest_stop_m",
        },
    )

    # 2. Ensure all sources cover the same cameras.
    for name, source in [
        ("BMA", districts),
        ("OSM POIs", pois),
        ("Namtang GTFS", gtfs),
    ]:
        validate_same_cameras(
            cameras,
            source,
            name,
        )

    if not districts.match_status.eq("matched").all():
        raise ValueError(
            "BMA districts include unmatched cameras."
        )

    if districts.district_th.isna().any():
        raise ValueError(
            "Missing district names."
        )

    # 3. Select district information.
    district_columns = [
        "camera_id",
        "district_code",
        "district_th",
        "district_en_source",
    ]

    district_columns = [
        col
        for col in district_columns
        if col in districts.columns
    ]

    # Avoid duplicate coordinate columns.
    pois = pois.drop(
        columns=["latitude", "longitude"],
        errors="ignore",
    )

    gtfs = gtfs.drop(
        columns=["latitude", "longitude"],
        errors="ignore",
    )

    # 4. Join three external sources onto CCTV metadata.
    context = (
        cameras
        .merge(
            districts[district_columns],
            on="camera_id",
            validate="one_to_one",
        )
        .merge(
            pois,
            on="camera_id",
            validate="one_to_one",
        )
        .merge(
            gtfs,
            on="camera_id",
            validate="one_to_one",
        )
    )

    # 5. Validate numeric spatial features.
    count_columns = [
        col
        for col in context.columns
        if col.endswith(
            ("_300m", "_500m", "_1000m")
        )
        and col.startswith(
            (
                "school_",
                "higher_education_",
                "retail_",
                "gtfs_stops_",
            )
        )
    ]

    for col in count_columns:

        context[col] = pd.to_numeric(
            context[col],
            errors="coerce",
        )

        if (
            context[col].isna().any()
            or (context[col] < 0).any()
        ):
            raise ValueError(
                f"Invalid counts in {col}"
            )

    context["gtfs_nearest_stop_m"] = pd.to_numeric(
        context["gtfs_nearest_stop_m"],
        errors="coerce",
    )

    if (
        context["gtfs_nearest_stop_m"].isna().any()
        or (context["gtfs_nearest_stop_m"] < 0).any()
    ):
        raise ValueError(
            "Invalid nearest transit stop distances."
        )

    # 6. Classify urban context within 500 meters.
    #
    # Education = school + university + college
    # Retail = mall + department store

    education = (
        context["school_500m"]
        + context["higher_education_500m"]
    ) > 0

    retail = context["retail_500m"] > 0

    context["near_education_500m"] = education
    context["near_retail_500m"] = retail

    context["education_poi_count_500m"] = (
        context["school_500m"]
        + context["higher_education_500m"]
    )

    context["place_context"] = np.select(
        [
            education & retail,
            education & ~retail,
            ~education & retail,
        ],
        [
            "Mixed-use",
            "Education only",
            "Retail only",
        ],
        default="No nearby POI",
    )

    # 7. Final integrity validation.
    if (
        len(context) != len(cameras)
        or context.camera_id.nunique() != len(cameras)
    ):
        raise RuntimeError(
            "Merged dataset does not have "
            "exactly one row per camera."
        )

    context = (
        context.sort_values("camera_id")
        .reset_index(drop=True)
    )

    group_counts = {
        str(key): int(value)
        for key, value in (
            context.place_context.value_counts()
        ).items()
    }

    # 8. Data collection summary.
    report = {
        "generated_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "camera_count": len(context),
        "districts_represented": int(
            context.district_th.nunique()
        ),
        "sources": [
            "BMA GIS REST API",
            "OpenStreetMap Overpass API",
            "OTP Namtang GTFS",
        ],
        "place_context_counts": group_counts,
        "cameras_with_transit_stop_500m": int(
            (context.gtfs_stops_500m > 0).sum()
        ),
        "place_context_definition": (
            "Education includes school, college, "
            "and university within 500m. "
            "Retail includes mall and department "
            "store within 500m."
        ),
        "limitations": [
            "POI proximity does not establish causality.",
            "Distances are straight-line estimates.",
            "External data dates may differ from CCTV dates.",
        ],
    }

    # 9. Save outputs.
    atomic_csv(context, OUTPUT_FILE)
    atomic_json(report, REPORT_FILE)

    print("\nCAMERA CONTEXT INTEGRATION COMPLETED")
    print(f"Cameras: {len(context)}")
    print(
        "Districts represented:",
        report["districts_represented"],
    )

    print("\nPlace context (500m):")

    for name, count in group_counts.items():
        print(f"  {name}: {count}")

    print(
        "\nCameras with transit stop within 500m:",
        report["cameras_with_transit_stop_500m"],
    )

    print("\nSaved:")
    print("  camera_context.csv")
    print("  camera_context_summary.json")


if __name__ == "__main__":
    main()
