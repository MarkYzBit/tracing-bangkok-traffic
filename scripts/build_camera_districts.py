
"""Collect BMA districts via ArcGIS REST and match Bangkok CCTV cameras.

Run from project root:
    python scripts/build_camera_districts.py

Replaces the old shapefile-based pipeline. Existing outputs are NOT replaced
if any camera changes district or fails to match. Inspect comparison first.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from shapely import Point, STRtree
from shapely.geometry import shape
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
CAMERAS_CSV = ROOT / "data/processed/cameras_clean.csv"
RAW_DIR = ROOT / "data/external/raw"
API_DIR = RAW_DIR / "bma_api"
OUTPUT_DIR = ROOT / "data/processed/external"
DISTRICTS_CSV = OUTPUT_DIR / "camera_districts.csv"
DISTRICTS_GEOJSON = RAW_DIR / "bangkok_districts.geojson"
SUMMARY_JSON = OUTPUT_DIR / "district_lookup_summary.json"
REPORT_JSON = OUTPUT_DIR / "bma_api_collection_report.json"
COMPARISON_CSV = API_DIR / "camera_district_comparison.csv"

LAYER_URL = (
    "https://bmagis.bangkok.go.th/arcgis/rest/services/"
    "Hosted/BMA_district/FeatureServer/0"
)
ITEM_URL = (
    "https://bmagis.bangkok.go.th/portal/sharing/rest/content/items/"
    "4eeac4ae0a3b4667863b6c51580b9cac"
)
QUERY_URL = LAYER_URL + "/query"
QUERY_PARAMS = {
    "where": "1=1",
    "outFields": "fid,dcode,dname,dname_e,pcode,pname",
    "returnGeometry": "true",
    "outSR": 4326,
    "f": "geojson",
}
REQUIRED_FIELDS = {"dcode", "dname", "dname_e", "pcode", "pname"}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


# =====================================================
# 1. API COLLECTION
# =====================================================

def api_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = (
        "BangkokCCTV-DataScience-Research/1.0"
    )
    retries = Retry(
        total=2,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    session.mount(
        "https://",
        HTTPAdapter(max_retries=retries),
    )
    return session


def collect_api(
    session,
    url: str,
    params: dict,
    filename: str,
    request_log: list,
):
    response = session.get(
        url,
        params=params,
        timeout=(20, 90),
    )
    response.raise_for_status()

    payload = response.json()

    if not isinstance(payload, dict) or "error" in payload:
        raise RuntimeError(
            f"BMA API returned an error for {filename}: "
            f"{str(payload)[:240]}"
        )

    data = response.content

    API_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = API_DIR / filename
    temp = raw_path.with_name(raw_path.name + ".tmp")

    temp.write_bytes(data)
    os.replace(temp, raw_path)

    request_log.append({
        "requested_url": response.url,
        "parameters": params,
        "retrieved_at_utc": now_utc(),
        "status_code": response.status_code,
        "response_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "saved_as": str(raw_path.relative_to(ROOT)),
    })

    print(f"HTTP {response.status_code}: {filename}")
    return payload


# =====================================================
# 2. VALIDATE DISTRICT BOUNDARIES
# =====================================================

def collect_boundaries(session):
    log = []

    metadata = collect_api(
        session,
        LAYER_URL,
        {"f": "json"},
        "api_layer_metadata.json",
        log,
    )

    item = collect_api(
        session,
        ITEM_URL,
        {"f": "json"},
        "api_item_metadata.json",
        log,
    )

    count = collect_api(
        session,
        QUERY_URL,
        {
            "where": "1=1",
            "returnCountOnly": "true",
            "f": "json",
        },
        "api_record_count.json",
        log,
    )

    expected = int(count["count"])

    if expected != 50:
        raise ValueError(
            f"Expected 50 BMA districts; API reported {expected}."
        )

    if expected > int(metadata.get("maxRecordCount", 0)):
        raise ValueError(
            "BMA API limit too small; pagination would be needed."
        )

    fields = {
        field["name"]
        for field in metadata.get("fields", [])
    }

    if not REQUIRED_FIELDS.issubset(fields):
        raise ValueError(
            f"BMA API schema changed: {REQUIRED_FIELDS - fields}"
        )

    raw_geo = collect_api(
        session,
        QUERY_URL,
        QUERY_PARAMS,
        "api_districts_raw.geojson",
        log,
    )

    if (
        raw_geo.get("type") != "FeatureCollection"
        or raw_geo.get("exceededTransferLimit")
        or len(raw_geo.get("features", [])) != 50
    ):
        raise ValueError(
            "BMA GeoJSON response is incomplete or invalid."
        )

    crs = (
        (raw_geo.get("crs") or {})
        .get("properties", {})
        .get("name", "")
    )

    if crs and "4326" not in crs and "CRS84" not in crs:
        raise ValueError(
            f"Unexpected GeoJSON CRS: {crs}"
        )

    geometry = []
    records = []
    clean_features = []

    for feature in raw_geo["features"]:
        props = feature["properties"]

        if any(
            props.get(field) is None
            for field in REQUIRED_FIELDS
        ):
            raise ValueError(
                "Missing district properties in BMA response."
            )

        if str(props["pcode"]) != "10":
            raise ValueError(
                "District does not belong to Bangkok (pcode 10)."
            )

        polygon = shape(feature["geometry"])

        if (
            polygon.is_empty
            or not polygon.is_valid
            or polygon.geom_type not in {
                "Polygon",
                "MultiPolygon",
            }
        ):
            raise ValueError(
                f"Invalid polygon: {props['dcode']}"
            )

        west, south, east, north = polygon.bounds

        if not (
            -180 <= west <= east <= 180
            and -90 <= south <= north <= 90
        ):
            raise ValueError(
                "District geometry is not longitude/latitude."
            )

        record = {
            "district_code": str(props["dcode"]),
            "district_th": str(props["dname"]),
            "district_en_source": str(props["dname_e"]),
        }

        records.append(record)
        geometry.append(polygon)

        clean_features.append({
            "type": "Feature",
            "properties": record,
            "geometry": feature["geometry"],
        })

    if len({
        x["district_code"]
        for x in records
    }) != 50:
        raise ValueError(
            "BMA district codes are not unique."
        )

    clean_geojson = {
        "type": "FeatureCollection",
        "features": clean_features,
    }

    return clean_geojson, geometry, records, log, item


# =====================================================
# 3. CAMERA POINT-IN-POLYGON MATCHING
# =====================================================

def match_camera(lat, lon, tree, geometry, records):
    output = {
        "match_status": "invalid_coordinate",
        "district_code": None,
        "district_th": None,
        "district_en_source": None,
        "candidate_count": 0,
        "candidate_codes": "",
        "candidate_districts_th": "",
    }

    try:
        lat, lon = float(lat), float(lon)
    except (ValueError, TypeError, OverflowError):
        return output

    if not (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90 <= lat <= 90
        and -180 <= lon <= 180
    ):
        return output

    # Shapely expects longitude first.
    point = Point(lon, lat)

    hits = sorted(
        (
            int(i)
            for i in tree.query(
                point,
                predicate="intersects",
            )
        ),
        key=lambda i: records[i]["district_code"],
    )

    output["candidate_count"] = len(hits)

    output["candidate_codes"] = " | ".join(
        records[i]["district_code"]
        for i in hits
    )

    output["candidate_districts_th"] = " | ".join(
        records[i]["district_th"]
        for i in hits
    )

    if not hits:
        output["match_status"] = "outside_coverage"

    elif len(hits) > 1:
        output["match_status"] = "ambiguous"

    elif not geometry[hits[0]].contains(point):
        output["match_status"] = "boundary"

    else:
        output["match_status"] = "matched"
        output.update(records[hits[0]])

    return output


# =====================================================
# 4. COMPARE WITH EXISTING DISTRICT RESULTS
# =====================================================

def compare_previous(new: pd.DataFrame) -> int:
    """Compare API district codes with the old dataset."""

    if not DISTRICTS_CSV.exists():
        print(
            "No previous district results; "
            "first-time API collection."
        )
        return 0

    old = pd.read_csv(
        DISTRICTS_CSV,
        dtype={"district_code": "string"},
    )

    if (
        "camera_id" not in old
        or "district_code" not in old
    ):
        raise ValueError(
            "Existing district CSV has no camera_id/district_code."
        )

    if old.camera_id.duplicated().any():
        raise ValueError(
            "Existing district CSV contains duplicate camera IDs."
        )

    comparison = new[
        ["camera_id", "district_code", "district_th"]
    ].merge(
        old[
            ["camera_id", "district_code", "district_th"]
        ],
        on="camera_id",
        how="outer",
        suffixes=("_api", "_old"),
        indicator=True,
        validate="one_to_one",
    )

    same_code = (
        comparison["district_code_api"].astype("string")
        == comparison["district_code_old"].astype("string")
    ).fillna(False)

    comparison["code_matches"] = (
        same_code
        & comparison["_merge"].eq("both")
    )

    mismatch = int(
        (~comparison.code_matches).sum()
    )

    atomic_csv(comparison, COMPARISON_CSV)

    print(
        "Previous vs API district codes: "
        f"{len(comparison) - mismatch} agree, "
        f"{mismatch} differ."
    )

    print(
        "Comparison saved: "
        f"{COMPARISON_CSV.relative_to(ROOT)}"
    )

    return mismatch


# =====================================================
# 5. MAIN PIPELINE
# =====================================================

def main():
    if not CAMERAS_CSV.exists():
        raise FileNotFoundError(
            f"Missing camera metadata: {CAMERAS_CSV}"
        )

    cameras = pd.read_csv(CAMERAS_CSV)

    required = {
        "camera_id",
        "latitude",
        "longitude",
    }

    if not required.issubset(cameras.columns):
        raise ValueError(
            f"Camera metadata missing: "
            f"{required - set(cameras.columns)}"
        )

    if (
        cameras.camera_id.isna().any()
        or cameras.camera_id.duplicated().any()
    ):
        raise ValueError(
            "Camera IDs are missing or duplicated."
        )

    print(f"Camera records: {len(cameras)}")

    # Collect official BMA boundaries via REST API.
    cleaned, geometry, records, log, item = (
        collect_boundaries(api_session())
    )

    # Match camera coordinates.
    tree = STRtree(geometry)

    matches = [
        match_camera(
            lat,
            lon,
            tree,
            geometry,
            records,
        )
        for lat, lon in zip(
            cameras.latitude,
            cameras.longitude,
        )
    ]

    output = pd.concat(
        [
            cameras[
                ["camera_id", "latitude", "longitude"]
            ].reset_index(drop=True),
            pd.DataFrame(matches),
        ],
        axis=1,
    )

    statuses = Counter(output.match_status)

    print("Match status:", dict(statuses))

    # Save a diagnostic copy before replacing anything.
    atomic_csv(
        output,
        API_DIR / "camera_districts_candidate.csv",
    )

    if (
        len(output) != len(cameras)
        or statuses.get("matched", 0) != len(cameras)
    ):
        raise RuntimeError(
            "API did not match every camera; "
            "original results remain unchanged."
        )

    mismatch = compare_previous(output)

    if mismatch:
        raise RuntimeError(
            f"{mismatch} camera district codes differ "
            "from the existing dataset. "
            "Keep the old files and review "
            "camera_district_comparison.csv."
        )

    # All checks passed. Replace existing data.
    atomic_csv(output, DISTRICTS_CSV)

    atomic_text(
        DISTRICTS_GEOJSON,
        json.dumps(
            cleaned,
            ensure_ascii=False,
        ),
    )

    summary = {
        "source": (
            "Bangkok Metropolitan Administration "
            "— GIS REST API"
        ),
        "layer_url": LAYER_URL,
        "query_url": QUERY_URL,
        "processed_at_utc": now_utc(),
        "district_polygons": 50,
        "camera_rows": len(output),
        "match_status_counts": dict(statuses),
        "method": (
            "REST API GeoJSON and Shapely STRtree "
            "point-in-polygon"
        ),
    }

    atomic_text(
        SUMMARY_JSON,
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
    )

    report = {
        "source_name": (
            "Bangkok Metropolitan Administration GIS: "
            "BMA_district"
        ),
        "collection_method": (
            "ArcGIS REST API (parameterized requests)"
        ),
        "source_count_contribution": 1,
        "layer_url": LAYER_URL,
        "query_url": QUERY_URL,
        "portal_item_url": ITEM_URL,
        "portal_item_title": item.get("title"),
        "portal_item_modified_ms": item.get("modified"),
        "query_parameters": QUERY_PARAMS,
        "collected_at_utc": now_utc(),
        "districts": len(records),
        "cameras": len(cameras),
        "camera_matches": statuses.get("matched", 0),
        "previous_district_code_mismatches": mismatch,
        "raw_api_requests": log,
        "outputs": [
            str(DISTRICTS_CSV.relative_to(ROOT)),
            str(DISTRICTS_GEOJSON.relative_to(ROOT)),
        ],
        "boundary_effective_date": (
            "Not established by API metadata"
        ),
    }

    atomic_text(
        REPORT_JSON,
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
    )

    print(
        "\nSUCCESS: BMA REST API district "
        "collection complete"
    )
    print(f"  District polygons: {len(records)}")
    print(
        f"  Matched cameras: "
        f"{statuses.get('matched', 0)}/{len(cameras)}"
    )
    print(
        f"  Raw API evidence: "
        f"{API_DIR.relative_to(ROOT)}"
    )
    print(
        f"  Report: "
        f"{REPORT_JSON.relative_to(ROOT)}"
    )
    print(
        "  Traffic Map will continue "
        "using the same filenames."
    )


if __name__ == "__main__":
    main()
