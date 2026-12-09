#Integrate YOLO26m vehicle counts with Bangkok CCTV and external context.

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"

CONTEXT_FILE = PROCESSED / "external/camera_context.csv"
MANIFEST_FILE = PROCESSED / "image_manifest.csv"
YOLO_FILE = (
    PROCESSED
    / "vehicle_detection_yolo26m/image_features.parquet"
)

OUTPUT = PROCESSED / "analytics"

VEHICLE_COLUMNS = [
    "car_count",
    "motorcycle_count",
    "bus_count",
    "truck_count",
]

CONTEXT_COLUMNS = [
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
# 1. UTILITIES
# =====================================================

def require(df, columns, filename):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing {sorted(missing)}; "
            f"actual columns: {df.columns.tolist()}"
        )


def save_csv(df, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Saved {path.relative_to(ROOT)}: "
        f"{len(df):,} rows"
    )


# =====================================================
# 2. LOAD CAMERA CONTEXT
# =====================================================

def load_context():
    df = pd.read_csv(CONTEXT_FILE)

    require(
        df,
        CONTEXT_COLUMNS,
        CONTEXT_FILE.name,
    )

    df["camera_id"] = pd.to_numeric(
        df["camera_id"],
        errors="raise",
    ).astype("int64")

    if (
        df["camera_id"].isna().any()
        or df["camera_id"].duplicated().any()
    ):
        raise ValueError(
            "Duplicate or missing camera IDs "
            "in camera_context.csv"
        )

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 camera records, found {len(df)}"
        )

    return df


def build_context_profiles(context):
    profile = (
        context.groupby(
            "place_context",
            as_index=False,
        )
        .agg(
            cameras=("camera_id", "nunique"),
            districts=("district_th", "nunique"),
            mean_schools_500m=("school_500m", "mean"),
            mean_higher_ed_500m=(
                "higher_education_500m", "mean"
            ),
            mean_retail_500m=("retail_500m", "mean"),
            median_transit_stops_500m=(
                "gtfs_stops_500m", "median"
            ),
            median_nearest_stop_m=(
                "gtfs_nearest_stop_m", "median"
            ),
        )
        .sort_values("cameras", ascending=False)
        .round(2)
    )

    district = (
        context.groupby(
            ["district_th", "place_context"],
            as_index=False,
        )
        .agg(cameras=("camera_id", "nunique"))
    )

    save_csv(profile, "context_profile.csv")
    save_csv(district, "district_context.csv")


# =====================================================
# 3. LOAD CCTV IMAGE MANIFEST
# =====================================================

def load_manifest():
    df = pd.read_csv(
        MANIFEST_FILE,
        dtype={"image_id": "string"},
    )

    require(
        df,
        [
            "image_id",
            "camera_id",
            "timestamp",
            "file_path",
        ],
        MANIFEST_FILE.name,
    )

    # Same validity filters as run_detection.py
    if {
        "image_status",
        "name_status",
    }.issubset(df.columns):

        df = df.loc[
            df["image_status"].eq("valid")
            & df["name_status"].eq("valid")
        ].copy()

    if (
        df["image_id"].isna().any()
        or df["image_id"].duplicated().any()
    ):
        raise ValueError(
            "Manifest contains duplicate/missing image_id"
        )

    df["camera_id"] = pd.to_numeric(
        df["camera_id"],
        errors="raise",
    ).astype("int64")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Manifest contains invalid timestamps"
        )

    return df[
        [
            "image_id",
            "camera_id",
            "timestamp",
            "file_path",
        ]
    ]


# =====================================================
# 4. LOAD AND VALIDATE YOLO26M
# =====================================================

def load_yolo():
    if not YOLO_FILE.exists():
        raise FileNotFoundError(
            f"YOLO result missing: {YOLO_FILE}"
        )

    df = pd.read_parquet(YOLO_FILE)

    expected = [
        "image_id",
        "camera_id",
        "model",
        *VEHICLE_COLUMNS,
        "total_vehicle_count",
    ]

    require(df, expected, YOLO_FILE.name)

    df = df[expected].copy()
    df["image_id"] = df["image_id"].astype("string")

    if (
        df["image_id"].isna().any()
        or df["image_id"].duplicated().any()
    ):
        raise ValueError(
            "YOLO output contains duplicate/missing image_id"
        )

    df["camera_id"] = pd.to_numeric(
        df["camera_id"],
        errors="raise",
    ).astype("int64")

    models = (
        df["model"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if (
        len(models) != 1
        or "yolo26" not in models[0].lower()
    ):
        raise ValueError(
            f"Expected one YOLO26 model, found: {models}"
        )

    for col in [
        *VEHICLE_COLUMNS,
        "total_vehicle_count",
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

        if (
            df[col].isna().any()
            or (df[col] < 0).any()
            or not (df[col] % 1 == 0).all()
        ):
            raise ValueError(
                f"Invalid vehicle counts in {col}"
            )

        df[col] = df[col].astype("int32")

    class_total = df[VEHICLE_COLUMNS].sum(axis=1)

    if not class_total.eq(
        df["total_vehicle_count"]
    ).all():
        raise ValueError(
            "YOLO vehicle totals do not match "
            "the four vehicle classes"
        )

    print(
        f"YOLO predictions: {len(df):,} images; "
        f"model: {models[0]}"
    )

    return df


# =====================================================
# 5. INTEGRATE YOLO + EXTERNAL DATA
# =====================================================

def build_traffic(context):
    manifest = load_manifest()
    yolo = load_yolo()

    expected = set(manifest["image_id"])
    actual = set(yolo["image_id"])

    if (
        expected != actual
        or len(manifest) != len(yolo)
    ):
        raise RuntimeError(
            f"YOLO/manifest mismatch: "
            f"manifest={len(manifest):,}, "
            f"YOLO={len(yolo):,}, "
            f"missing={len(expected - actual):,}, "
            f"unexpected={len(actual - expected):,}"
        )

    images = manifest.merge(
        yolo,
        on="image_id",
        validate="one_to_one",
        suffixes=("", "_yolo"),
    )

    if not images["camera_id"].eq(
        images["camera_id_yolo"]
    ).all():
        raise ValueError(
            "camera_id mismatch between manifest and YOLO"
        )

    images = images.drop(
        columns="camera_id_yolo"
    )

    images = images.merge(
        context[CONTEXT_COLUMNS],
        on="camera_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not images["_merge"].eq("both").all():
        raise ValueError(
            "Some cameras are missing from camera_context.csv"
        )

    images = images.drop(columns="_merge")

    # Temporal features
    images["date"] = (
        images["timestamp"].dt.strftime("%Y-%m-%d")
    )
    images["hour"] = images["timestamp"].dt.hour

    images["day_type"] = np.where(
        images["timestamp"].dt.day_of_week < 5,
        "Weekday",
        "Weekend",
    )

    # Within-camera normalization.
    # This is relative activity, NOT validated congestion.
    per_camera = images.groupby(
        "camera_id"
    )["total_vehicle_count"]

    mean = per_camera.transform("mean")

    std = (
        per_camera.transform("std")
        .replace(0, np.nan)
    )

    z = (
        (images["total_vehicle_count"] - mean)
        / std
    ).fillna(0)

    images["relative_activity_index"] = (
        50 + 15 * z
    ).clip(0, 100).round(2)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    images.to_parquet(
        OUTPUT / "image_activity.parquet",
        index=False,
    )

    print(
        "Saved data/processed/analytics/image_activity.parquet: "
        f"{len(images):,} rows"
    )

    # =================================================
    # 6. CAMERA-HOUR ACTIVITY
    # =================================================

    camera_hour = (
        images.groupby(
            [
                "camera_id",
                "district_th",
                "place_context",
                "date",
                "hour",
                "day_type",
            ],
            as_index=False,
        )
        .agg(
            images_in_hour=("image_id", "size"),
            avg_visible_vehicles=(
                "total_vehicle_count", "mean"
            ),
            avg_relative_activity=(
                "relative_activity_index", "mean"
            ),
            avg_cars=("car_count", "mean"),
            avg_motorcycles=("motorcycle_count", "mean"),
            avg_buses=("bus_count", "mean"),
            avg_trucks=("truck_count", "mean"),
        )
        .round(3)
    )

    save_csv(
        camera_hour,
        "camera_hour_activity.csv",
    )

    # Average across dates per camera first,
    # then compare cameras with equal weight.
    camera_typical = (
        camera_hour.groupby(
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
            mean_relative_activity=(
                "avg_relative_activity", "mean"
            ),
            mean_visible_vehicles=(
                "avg_visible_vehicles", "mean"
            ),
            observed_days=("date", "nunique"),
        )
    )

    # =================================================
    # 7. CONTEXT / DISTRICT HOURLY PATTERNS
    # =================================================

    outputs = [
        (
            ["place_context", "day_type", "hour"],
            "context_hourly_patterns.csv",
        ),
        (
            ["district_th", "day_type", "hour"],
            "district_hourly_patterns.csv",
        ),
    ]

    for group, filename in outputs:
        patterns = (
            camera_typical.groupby(
                group,
                as_index=False,
            )
            .agg(
                mean_relative_activity=(
                    "mean_relative_activity", "mean"
                ),
                mean_visible_vehicles=(
                    "mean_visible_vehicles", "mean"
                ),
                cameras=("camera_id", "nunique"),
            )
            .round(3)
        )

        save_csv(patterns, filename)

    # =================================================
    # 8. CAMERA-LEVEL SUMMARY
    # =================================================

    camera_summary = (
        images.groupby(
            "camera_id",
            as_index=False,
        )
        .agg(
            images=("image_id", "size"),
            avg_visible_vehicles=(
                "total_vehicle_count", "mean"
            ),
            median_visible_vehicles=(
                "total_vehicle_count", "median"
            ),
            p90_visible_vehicles=(
                "total_vehicle_count",
                lambda s: s.quantile(0.9),
            ),
            avg_cars=("car_count", "mean"),
            avg_motorcycles=(
                "motorcycle_count", "mean"
            ),
            avg_buses=("bus_count", "mean"),
            avg_trucks=("truck_count", "mean"),
        )
        .round(3)
    )

    camera_summary = camera_summary.merge(
        context[CONTEXT_COLUMNS],
        on="camera_id",
        validate="one_to_one",
    )

    save_csv(
        camera_summary,
        "camera_activity_summary.csv",
    )

    # =================================================
    # 9. ANALYSIS QUALITY REPORT
    # =================================================

    quality = {
        "generated_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "model": str(yolo["model"].iloc[0]),
        "images": int(len(images)),
        "cameras": int(images["camera_id"].nunique()),
        "districts": int(images["district_th"].nunique()),
        "camera_hour_rows": int(len(camera_hour)),
        "total_vehicle_detections_across_images": int(
            images["total_vehicle_count"].sum()
        ),
        "vehicle_classes": {
            name: int(images[name].sum())
            for name in VEHICLE_COLUMNS
        },
        "period_start": str(images["timestamp"].min()),
        "period_end": str(images["timestamp"].max()),
        "notes": [
            "Repeated image detections are not unique vehicles or vehicles/hour.",
            "Relative activity is a within-camera standardized visible count, not congestion or traffic speed.",
            "View angles, occlusion, and model misclassification affect counts.",
            "Nearby POIs and transit availability indicate associations, not causality.",
            "External data collection dates may differ from CCTV observations.",
        ],
    }

    report_file = OUTPUT / "traffic_analysis_quality.json"

    report_file.write_text(
        json.dumps(
            quality,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "Saved data/processed/analytics/"
        "traffic_analysis_quality.json"
    )

    print(
        f"\nSUCCESS: {len(images):,} images, "
        f"{quality['cameras']} cameras, "
        f"{len(camera_hour):,} camera-hour records"
    )


# =====================================================
# 10. MAIN
# =====================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context-only",
        action="store_true",
        help="Build context tables without YOLO",
    )

    args = parser.parse_args()

    context = load_context()

    build_context_profiles(context)

    if not args.context_only:
        build_traffic(context)
    else:
        print(
            "Context profiles complete "
            "(YOLO not required)."
        )


if __name__ == "__main__":
    main()
