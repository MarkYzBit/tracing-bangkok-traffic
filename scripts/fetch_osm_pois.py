
"""Collect Bangkok POIs from OpenStreetMap via Overpass API.

The resulting CSV is compatible with build_camera_poi_context.py.

Run:
    python scripts/fetch_osm_pois.py --dry-run
    python scripts/fetch_osm_pois.py
    python scripts/fetch_osm_pois.py --refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

CAMERAS_CSV = (
    ROOT / "data/processed/cameras_clean.csv"
)

RAW_DIR = ROOT / "data/external/raw"
EVIDENCE_DIR = RAW_DIR / "osm_pois"

OUTPUT_CSV = RAW_DIR / "bangkok_pois.csv"

REPORT_JSON = (
    ROOT
    / "data/processed/external/"
    "osm_poi_collection_report.json"
)


# =====================================================
# OVERPASS CONFIGURATION
# =====================================================

API_ENDPOINTS = (
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)

CATEGORIES = {
    "school",
    "college",
    "university",
    "mall",
    "department_store",
}

# Keep the same columns as the previous POI CSV.
COLUMNS = [
    "Name",
    "English Name",
    "Location Type",
    "Category",
    "Latitude",
    "Longitude",
    "OSM ID",
]


# =====================================================
# FILE UTILITIES
# =====================================================

def atomic_write(path: Path, data: str) -> None:
    """Write text without leaving partially written files."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(path.name + ".tmp")

    temp.write_text(
        data,
        encoding="utf-8",
    )

    os.replace(temp, path)


# =====================================================
# LOAD CCTV CAMERA LOCATIONS
# =====================================================

def load_cameras() -> pd.DataFrame:

    cameras = pd.read_csv(CAMERAS_CSV)

    required = {
        "camera_id",
        "latitude",
        "longitude",
    }

    if not required.issubset(cameras.columns):
        raise ValueError(
            "Missing camera columns: "
            f"{sorted(required - set(cameras.columns))}"
        )

    if (
        cameras["camera_id"].isna().any()
        or cameras["camera_id"].duplicated().any()
    ):
        raise ValueError(
            "Camera IDs must be present and unique."
        )

    for column in ("latitude", "longitude"):
        cameras[column] = pd.to_numeric(
            cameras[column],
            errors="coerce",
        )

    if cameras[
        ["latitude", "longitude"]
    ].isna().any().any():
        raise ValueError(
            "Some cameras have missing coordinates."
        )

    if not (
        cameras.latitude.between(13, 15).all()
        and cameras.longitude.between(99, 102).all()
    ):
        raise ValueError(
            "Unexpected coordinates outside Bangkok region."
        )

    return cameras


# =====================================================
# CREATE QUERY REGIONS
# =====================================================

def make_tiles(
    cameras: pd.DataFrame,
    tile_size: float,
    buffer_m: float,
):
    """
    Split the camera coverage into geographic tiles.

    A buffer ensures that POIs near the outermost
    CCTV cameras are included.
    """

    mean_lat = float(cameras.latitude.mean())

    lat_margin = buffer_m / 111_000

    lon_margin = (
        buffer_m
        / (
            111_000
            * math.cos(math.radians(mean_lat))
        )
    )

    south = (
        float(cameras.latitude.min()) - lat_margin
    )

    north = (
        float(cameras.latitude.max()) + lat_margin
    )

    west = (
        float(cameras.longitude.min()) - lon_margin
    )

    east = (
        float(cameras.longitude.max()) + lon_margin
    )

    rows = max(
        1,
        math.ceil((north - south) / tile_size),
    )

    cols = max(
        1,
        math.ceil((east - west) / tile_size),
    )

    tiles = []

    for i in range(rows):
        for j in range(cols):

            tiles.append((
                round(
                    south + i * tile_size,
                    7,
                ),
                round(
                    west + j * tile_size,
                    7,
                ),
                round(
                    min(
                        north,
                        south + (i + 1) * tile_size,
                    ),
                    7,
                ),
                round(
                    min(
                        east,
                        west + (j + 1) * tile_size,
                    ),
                    7,
                ),
            ))

    return tiles


# =====================================================
# BUILD OVERPASS QL QUERY
# =====================================================

def overpass_query(bbox) -> str:

    south, west, north, east = bbox

    # Overpass bbox order:
    # south, west, north, east
    area = (
        f"({south:.7f},"
        f"{west:.7f},"
        f"{north:.7f},"
        f"{east:.7f})"
    )

    return (
        "[out:json][timeout:120];\n"
        "(\n"
        f'  nwr["amenity"~'
        f'"^(school|university|college)$"]'
        f"{area};\n"
        f'  nwr["shop"~'
        f'"^(mall|department_store)$"]'
        f"{area};\n"
        ");\n"
        "out center;\n"
    )


# =====================================================
# COLLECT DATA VIA API
# =====================================================

def fetch_tile(
    query: str,
    cache_path: Path,
    refresh: bool,
):
    """
    Request one geographic tile.

    Save original API JSON for reproducibility.
    Reuse cached responses on subsequent runs.
    """

    if cache_path.is_file() and not refresh:

        data = json.loads(
            cache_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            isinstance(data.get("elements"), list)
            and not data.get("remark")
        ):
            return data, "cached", True

        raise ValueError(
            f"Invalid cache: {cache_path}. "
            "Use --refresh."
        )

    last_error = "Unknown error"

    for endpoint in API_ENDPOINTS:

        for attempt in range(2):

            try:

                response = requests.post(
                    endpoint,
                    data={"data": query},
                    headers={
                        "User-Agent": (
                            "BangkokCCTV-DataScience-Course/1.0"
                        )
                    },
                    timeout=(20, 160),
                )

                response.raise_for_status()

                data = response.json()

                if (
                    not isinstance(
                        data.get("elements"),
                        list,
                    )
                    or data.get("remark")
                ):
                    raise ValueError(
                        "Invalid Overpass response: "
                        f"{str(data.get('remark'))[:180]}"
                    )

                atomic_write(
                    cache_path,
                    json.dumps(
                        data,
                        ensure_ascii=False,
                    ),
                )

                # Respect community-operated API services.
                time.sleep(2)

                return data, endpoint, False

            except (
                requests.RequestException,
                ValueError,
            ) as exc:

                last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

                time.sleep(
                    3 * (attempt + 1)
                )

    raise RuntimeError(
        "Overpass request failed: "
        f"{last_error}"
    )


# =====================================================
# CLEAN OSM FEATURES
# =====================================================

def normalized_record(element: dict):

    tags = element.get("tags") or {}

    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")

    if amenity in {
        "school",
        "college",
        "university",
    }:
        category = amenity
    else:
        category = shop

    if category not in CATEGORIES:
        return None

    name = str(
        tags.get("name")
        or tags.get("name:th")
        or tags.get("name:en")
        or ""
    ).strip()

    # Exclude unnamed POIs from the analysis.
    if not name:
        return None

    # Nodes have direct coordinates.
    # Ways and relations use Overpass 'center'.
    if element.get("type") == "node":
        coords = element
    else:
        coords = element.get("center", {})

    lat = coords.get("lat")
    lon = coords.get("lon")

    if lat is None or lon is None:
        return None

    lat = float(lat)
    lon = float(lon)

    if not (
        -90 <= lat <= 90
        and -180 <= lon <= 180
    ):
        return None

    osm_type = element.get("type")
    osm_id = element.get("id")

    if (
        osm_type not in {"node", "way", "relation"}
        or osm_id is None
    ):
        return None

    location_type = (
        "School / Education"
        if category in {
            "school",
            "college",
            "university",
        }
        else "Department Store"
    )

    return {
        "Name": name,
        "English Name": str(
            tags.get("name:en") or ""
        ).strip(),
        "Location Type": location_type,
        "Category": category,
        "Latitude": round(lat, 7),
        "Longitude": round(lon, 7),
        "OSM ID": f"{osm_type}/{osm_id}",
    }


# =====================================================
# MAIN PIPELINE
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the query without using the API.",
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch fresh data instead of using cache.",
    )

    parser.add_argument(
        "--tile-size",
        type=float,
        default=0.18,
        help="Geographic tile size in degrees.",
    )

    parser.add_argument(
        "--buffer-m",
        type=float,
        default=1500,
        help="Padding around camera coverage in meters.",
    )

    args = parser.parse_args()

    if not (
        0.04 <= args.tile_size <= 0.25
        and 1000 <= args.buffer_m <= 5000
    ):
        parser.error(
            "tile-size must be 0.04–0.25 "
            "and buffer-m must be 1000–5000."
        )

    cameras = load_cameras()

    tiles = make_tiles(
        cameras,
        args.tile_size,
        args.buffer_m,
    )

    print(
        f"Cameras: {len(cameras)} | "
        f"Overpass tiles: {len(tiles)}"
    )

    if len(tiles) > 60:
        raise ValueError(
            "Too many API tiles. "
            "Increase --tile-size."
        )

    if args.dry_run:

        print(
            "\nExample Overpass QL:\n"
            + overpass_query(tiles[0])
        )

        return

    # Deduplicate by OSM element type + ID.
    records = {}

    # Source provenance for reproducibility.
    sources = []

    total_elements = 0

    for tile_i, bbox in enumerate(
        tiles,
        start=1,
    ):

        query = overpass_query(bbox)

        query_hash = hashlib.sha256(
            query.encode("utf-8")
        ).hexdigest()[:12]

        stem = (
            f"tile_{tile_i:03d}_{query_hash}"
        )

        query_file = (
            EVIDENCE_DIR
            / "queries"
            / f"{stem}.ql"
        )

        raw_file = (
            EVIDENCE_DIR
            / "responses"
            / f"{stem}.json"
        )

        # Save the exact query used.
        atomic_write(
            query_file,
            query,
        )

        data, endpoint, used_cache = fetch_tile(
            query,
            raw_file,
            args.refresh,
        )

        elements = data["elements"]

        total_elements += len(elements)

        for item in elements:

            record = normalized_record(item)

            if record is not None:
                records[
                    record["OSM ID"]
                ] = record

        sources.append({
            "tile": tile_i,
            "bbox_south_west_north_east": bbox,
            "query_path": str(
                query_file.relative_to(ROOT)
            ),
            "raw_response_path": str(
                raw_file.relative_to(ROOT)
            ),
            "endpoint": endpoint,
            "cached": used_cache,
            "osm_database_timestamp": (
                (data.get("osm3s") or {})
                .get("timestamp_osm_base")
            ),
            "response_elements": len(elements),
        })

        print(
            f"Tile {tile_i}/{len(tiles)}: "
            f"{len(elements)} elements; "
            f"{len(records)} unique named POIs"
        )

    # -------------------------------------------------
    # DATA VALIDATION
    # -------------------------------------------------

    result = pd.DataFrame(
        records.values(),
        columns=COLUMNS,
    )

    if result.empty:
        raise RuntimeError(
            "No named POIs found. "
            "The previous CSV was not overwritten."
        )

    result = (
        result.sort_values(
            ["Category", "Name", "OSM ID"]
        )
        .reset_index(drop=True)
    )

    if (
        result["OSM ID"].duplicated().any()
        or result[
            ["Latitude", "Longitude"]
        ].isna().any().any()
    ):
        raise RuntimeError(
            "POI validation failed. "
            "The previous CSV was not overwritten."
        )

    # -------------------------------------------------
    # EXPORT DATASET
    # -------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = OUTPUT_CSV.with_name(
        OUTPUT_CSV.name + ".tmp"
    )

    result.to_csv(
        temp,
        index=False,
        encoding="utf-8-sig",
    )

    # Replace existing CSV only after full success.
    os.replace(temp, OUTPUT_CSV)

    # -------------------------------------------------
    # SAVE COLLECTION REPORT
    # -------------------------------------------------

    report = {
        "collection_run_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "source": (
            "OpenStreetMap via Overpass API"
        ),
        "source_url": (
            "https://www.openstreetmap.org/"
        ),
        "overpass_docs": (
            "https://wiki.openstreetmap.org/wiki/"
            "Overpass_API"
        ),
        "camera_count": len(cameras),
        "tile_count": len(tiles),
        "raw_api_elements_total_before_dedup": (
            total_elements
        ),
        "named_pois_after_osm_id_dedup": (
            len(result)
        ),
        "counts_by_category": {
            key: int(value)
            for key, value in (
                result["Category"].value_counts()
            ).items()
        },
        "output_csv": str(
            OUTPUT_CSV.relative_to(ROOT)
        ),
        "tiles": sources,
        "limitations": [
            "OSM is volunteered geographic data "
            "and may be incomplete.",
            "Way and relation centers are bounding-box "
            "centers, not building entrances.",
            "Different OSM IDs may represent "
            "the same physical institution.",
            "POI proximity does not establish "
            "a causal relationship with congestion.",
        ],
        "attribution": (
            "© OpenStreetMap contributors, ODbL 1.0"
        ),
    }

    atomic_write(
        REPORT_JSON,
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
    )

    print(
        "\nSUCCESS: Retrieved our own POI dataset"
    )

    print(
        result["Category"]
        .value_counts()
        .to_string()
    )

    print(
        f"\nCSV: {OUTPUT_CSV.relative_to(ROOT)}"
    )

    print(
        "Provenance: "
        f"{REPORT_JSON.relative_to(ROOT)}"
    )

    print(
        "\nNext: "
        "python scripts/build_camera_poi_context.py"
    )


if __name__ == "__main__":
    main()
