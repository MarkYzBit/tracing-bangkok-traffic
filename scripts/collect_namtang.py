
"""Collect OTP Namtang GTFS stops and build nearby-transit features for CCTV.

Run from BANGKOK-CCTV root:
    python scripts/collect_namtang.py
    python scripts/collect_namtang.py --refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CAMERAS_FILE = ROOT / "data/processed/cameras_clean.csv"
RAW_ZIP = ROOT / "data/external/raw/namtang-gtfs.zip"
OUTPUT_DIR = ROOT / "data/processed/external"

GTFS_URL = (
    "https://namtang-api.otp.go.th/download/"
    "namtang-gtfs.zip"
)


# =====================================================
# FILE UTILITIES
# =====================================================

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")

    df.to_csv(
        temp,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temp, path)


# =====================================================
# 1. DOWNLOAD GTFS
# =====================================================

def download_gtfs(refresh: bool = False) -> None:
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)

    if (
        RAW_ZIP.exists()
        and zipfile.is_zipfile(RAW_ZIP)
        and not refresh
    ):
        print(
            f"Using existing GTFS: "
            f"{RAW_ZIP.relative_to(ROOT)}"
        )
        return

    temp = RAW_ZIP.with_name(RAW_ZIP.name + ".part")

    print("Downloading official OTP Namtang GTFS feed...")

    try:
        with requests.get(
            GTFS_URL,
            headers={
                "User-Agent": (
                    "BangkokCCTV-DataScience-Course/1.0"
                )
            },
            timeout=(20, 120),
            stream=True,
        ) as response:

            response.raise_for_status()

            with temp.open("wb") as out:
                for block in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if block:
                        out.write(block)

        if not zipfile.is_zipfile(temp):
            raise ValueError(
                "Server response is not a GTFS ZIP archive."
            )

        with zipfile.ZipFile(temp) as zf:
            has_stops = any(
                Path(name).name.lower() == "stops.txt"
                for name in zf.namelist()
            )

            if not has_stops:
                raise ValueError(
                    "Downloaded GTFS archive has no stops.txt."
                )

        os.replace(temp, RAW_ZIP)

    except Exception:
        temp.unlink(missing_ok=True)
        raise

    print(f"Saved: {RAW_ZIP.relative_to(ROOT)}")


# =====================================================
# 2. LOAD CAMERA METADATA
# =====================================================

def read_cameras() -> pd.DataFrame:
    if not CAMERAS_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {CAMERAS_FILE}"
        )

    cameras = pd.read_csv(CAMERAS_FILE)

    required = {
        "camera_id",
        "latitude",
        "longitude",
    }

    if not required.issubset(cameras.columns):
        raise ValueError(
            f"Camera columns missing: "
            f"{sorted(required - set(cameras.columns))}"
        )

    if (
        cameras.camera_id.isna().any()
        or cameras.camera_id.duplicated().any()
    ):
        raise ValueError(
            "camera_id must be present and unique."
        )

    for column in ["latitude", "longitude"]:
        cameras[column] = pd.to_numeric(
            cameras[column],
            errors="coerce",
        )

    if cameras[
        ["latitude", "longitude"]
    ].isna().any().any():
        raise ValueError(
            "Some cameras have invalid coordinates."
        )

    if (
        not cameras.latitude.between(13, 15).all()
        or not cameras.longitude.between(99, 102).all()
    ):
        raise ValueError(
            "Camera coordinates are outside the Bangkok region."
        )

    cameras["camera_id"] = pd.to_numeric(
        cameras.camera_id,
        errors="raise",
    ).astype(int)

    return cameras.sort_values(
        "camera_id"
    ).reset_index(drop=True)


# =====================================================
# 3. READ GTFS STOPS
# =====================================================

def read_stops() -> tuple[pd.DataFrame, list[str]]:
    with zipfile.ZipFile(RAW_ZIP) as zf:

        members = zf.namelist()

        stop_member = next(
            (
                name
                for name in members
                if Path(name).name.lower() == "stops.txt"
            ),
            None,
        )

        if stop_member is None:
            raise ValueError(
                "stops.txt not found in GTFS archive."
            )

        with zf.open(stop_member) as stream:
            stops = pd.read_csv(
                stream,
                dtype={"stop_id": "string"},
                low_memory=False,
            )

    required = {
        "stop_id",
        "stop_name",
        "stop_lat",
        "stop_lon",
    }

    if not required.issubset(stops.columns):
        raise ValueError(
            f"GTFS stop columns missing: "
            f"{sorted(required - set(stops.columns))}"
        )

    for column in ("stop_lat", "stop_lon"):
        stops[column] = pd.to_numeric(
            stops[column],
            errors="coerce",
        )

    stops = stops.dropna(
        subset=["stop_id", "stop_lat", "stop_lon"]
    ).copy()

    stops = stops[
        stops.stop_lat.between(-90, 90)
        & stops.stop_lon.between(-180, 180)
    ].copy()

    # Keep actual stops/platforms.
    if "location_type" in stops.columns:
        types = pd.to_numeric(
            stops.location_type,
            errors="coerce",
        ).fillna(0)

        stops = stops[types.eq(0)].copy()

    stops = stops.drop_duplicates("stop_id").copy()

    stops["stop_name"] = (
        stops["stop_name"]
        .fillna("Unnamed stop")
        .astype(str)
    )

    if stops.empty:
        raise ValueError(
            "No valid transit stops after cleaning."
        )

    return stops.reset_index(drop=True), members


# =====================================================
# 4. HAVERSINE DISTANCE
# =====================================================

def distance_m(
    lat: float,
    lon: float,
    lats: np.ndarray,
    lons: np.ndarray,
) -> np.ndarray:

    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(lats), np.radians(lons)

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    return (
        2
        * 6371000
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


# =====================================================
# 5. SPATIAL FEATURE ENGINEERING
# =====================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Redownload the GTFS feed",
    )

    args = parser.parse_args()

    cameras = read_cameras()
    download_gtfs(refresh=args.refresh)
    stops, members = read_stops()

    lats = stops.stop_lat.to_numpy(dtype=float)
    lons = stops.stop_lon.to_numpy(dtype=float)

    features = []
    matches = []

    for cam in cameras.itertuples(index=False):

        distances = distance_m(
            float(cam.latitude),
            float(cam.longitude),
            lats,
            lons,
        )

        nearest = int(np.argmin(distances))

        features.append({
            "camera_id": int(cam.camera_id),

            "gtfs_nearest_stop_id": str(
                stops.iloc[nearest].stop_id
            ),

            "gtfs_nearest_stop_name": str(
                stops.iloc[nearest].stop_name
            ),

            "gtfs_nearest_stop_m": round(
                float(distances[nearest]), 1
            ),

            "gtfs_stops_300m": int(
                np.count_nonzero(distances <= 300)
            ),

            "gtfs_stops_500m": int(
                np.count_nonzero(distances <= 500)
            ),

            "gtfs_stops_1000m": int(
                np.count_nonzero(distances <= 1000)
            ),
        })

        # Camera-stop pairs within 1 km.
        for idx in np.flatnonzero(distances <= 1000):

            stop = stops.iloc[int(idx)]

            matches.append({
                "camera_id": int(cam.camera_id),
                "stop_id": str(stop.stop_id),
                "stop_name": str(stop.stop_name),
                "stop_lat": float(stop.stop_lat),
                "stop_lon": float(stop.stop_lon),
                "distance_m": round(
                    float(distances[idx]), 1
                ),
            })

    features_df = pd.DataFrame(features)

    matches_df = pd.DataFrame(
        matches,
        columns=[
            "camera_id",
            "stop_id",
            "stop_name",
            "stop_lat",
            "stop_lon",
            "distance_m",
        ],
    )

    if (
        len(features_df) != len(cameras)
        or features_df.camera_id.duplicated().any()
    ):
        raise RuntimeError(
            "Camera-to-stop feature validation failed."
        )

    # ---------------------------------------------
    # SAVE OUTPUT DATA
    # ---------------------------------------------

    save_csv(
        features_df,
        OUTPUT_DIR / "camera_gtfs_access.csv",
    )

    save_csv(
        matches_df,
        OUTPUT_DIR / "camera_gtfs_stop_matches.csv",
    )

    local_ids = set(
        matches_df.stop_id.astype(str)
    )

    local_stops = stops[
        stops.stop_id.astype(str).isin(local_ids)
    ].copy()

    save_csv(
        local_stops,
        OUTPUT_DIR / "namtang_stops_near_cameras.csv",
    )

    # ---------------------------------------------
    # SAVE DATA COLLECTION EVIDENCE
    # ---------------------------------------------

    sha = hashlib.sha256()

    with RAW_ZIP.open("rb") as source:
        for chunk in iter(
            lambda: source.read(1024 * 1024),
            b"",
        ):
            sha.update(chunk)

    report = {
        "source": (
            "Office of Transport and Traffic Policy "
            "and Planning (OTP) — Namtang GTFS"
        ),
        "source_url": GTFS_URL,

        "retrieved_or_processed_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "raw_file": str(
            RAW_ZIP.relative_to(ROOT)
        ),

        "raw_file_sha256": sha.hexdigest(),

        "zip_members": members,

        "gtfs_valid_stops": len(stops),

        "cameras": len(cameras),

        "cameras_with_stop_within_500m": int(
            (features_df.gtfs_stops_500m > 0).sum()
        ),

        "matched_camera_stop_pairs_within_1000m": (
            len(matches_df)
        ),

        "method": (
            "GTFS stops.txt; Haversine straight-line "
            "distance in meters"
        ),

        "notes": [
            "Static stop locations, not live vehicle "
            "positions or service frequencies.",

            "Distance is straight-line proximity, "
            "not walking-network accessibility.",

            "Current GTFS may not represent network "
            "conditions during August 2026 CCTV captures.",
        ],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        OUTPUT_DIR / "namtang_collection_report.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------
    # SUMMARY
    # ---------------------------------------------

    print("\nNAMTANG COLLECTION COMPLETED")

    print(
        f"Valid GTFS stops: {len(stops):,}"
    )

    print(
        f"Cameras processed: {len(features_df):,}"
    )

    print(
        "Cameras with stops <=500m:",
        report["cameras_with_stop_within_500m"],
    )

    print(
        "Camera-stop pairs <=1000m:",
        len(matches_df),
    )

    print(
        "\nOutputs:"
        "\n  camera_gtfs_access.csv"
        "\n  camera_gtfs_stop_matches.csv"
        "\n  namtang_stops_near_cameras.csv"
        "\n  namtang_collection_report.json"
    )


if __name__ == "__main__":
    main()
