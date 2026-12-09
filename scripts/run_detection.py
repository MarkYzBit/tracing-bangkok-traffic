"""Run resumable Bangkok CCTV vehicle detection.

Examples:
    python scripts/run_detection.py --limit 30
    python scripts/run_detection.py --limit 0

Each complete chunk is committed atomically. Re-running resumes completed chunks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection import DetectorConfig, VehicleDetector  # noqa: E402

IMAGE_COLUMNS = [
    "image_id", "camera_id", "timestamp", "file_path", "image_width", "image_height",
    "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count",
    "model", "imgsz", "confidence_threshold", "iou_threshold",
]
DETECTION_COLUMNS = [
    "image_id", "camera_id", "timestamp", "class_name", "confidence",
    "x1", "y1", "x2", "y2", "model",
]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/image_manifest.csv")
    parser.add_argument("--images-root", default="data/raw/cctv_images")
    parser.add_argument("--output-dir", default="data/processed/vehicle_detection")
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--device", default="cpu", help="cpu, mps, or 0 for GPU")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--limit", type=int, default=30, help="0 means all images")
    parser.add_argument("--combine", action="store_true",
                        help="After processing, combine chunks to two Parquet files")
    return parser.parse_args()


def atomic_parquet(df: pd.DataFrame, path: Path):
    temp = path.with_name(path.name + ".tmp")
    df.to_parquet(temp, index=False)
    os.replace(temp, path)


def resolve_image(images_root: Path, stored_path: str) -> Path:
    path = Path(stored_path)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return images_root / path


def combine_chunks(out: Path, expected_chunks: int):
    """Only combine when all requested chunks are available."""
    image_parts = [out / "chunks" / f"images_{i:05d}.parquet"
                   for i in range(expected_chunks)]
    det_parts = [out / "chunks" / f"detections_{i:05d}.parquet"
                 for i in range(expected_chunks)]
    if not all(p.exists() for p in image_parts + det_parts):
        print("Not combining: at least one chunk is missing.")
        return
    atomic_parquet(pd.concat([pd.read_parquet(p) for p in image_parts], ignore_index=True),
                   out / "image_features.parquet")
    atomic_parquet(pd.concat([pd.read_parquet(p) for p in det_parts], ignore_index=True),
                   out / "detections.parquet")
    print("Combined files: image_features.parquet, detections.parquet")


def main():
    args = get_args()
    if args.chunk_size < 1 or args.batch < 1 or args.limit < 0:
        raise ValueError("--chunk-size and --batch must be positive; --limit >= 0.")
    manifest = pd.read_csv(ROOT / args.manifest)
    required = {"image_id", "camera_id", "timestamp", "file_path"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(manifest.columns))}")
    if {"image_status", "name_status"}.issubset(manifest.columns):
        manifest = manifest[
            (manifest.image_status == "valid") & (manifest.name_status == "valid")
        ]
    manifest = manifest.sort_values(["camera_id", "timestamp", "image_id"]).reset_index(drop=True)
    if manifest["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values in manifest.")
    if args.limit:
        manifest = manifest.head(args.limit)
    if manifest.empty:
        raise ValueError("No valid images found.")

    out = ROOT / args.output_dir
    chunks_dir = out / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    settings = {
        "weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
        "iou": args.iou, "device": args.device, "batch": args.batch,
        "chunk_size": args.chunk_size, "limit": args.limit,
        "images_root": args.images_root, "manifest": args.manifest,
        "rows": len(manifest),
    }
    config_file = out / "settings.json"
    if config_file.exists():
        old = json.loads(config_file.read_text(encoding="utf-8"))
        if old != settings:
            raise ValueError(
                "Settings differ from previous run. Use a NEW --output-dir "
                "to prevent mixing incompatible predictions."
            )
    else:
        config_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    detector = None
    num_chunks = (len(manifest) + args.chunk_size - 1) // args.chunk_size
    for chunk_id in range(num_chunks):
        image_file = chunks_dir / f"images_{chunk_id:05d}.parquet"
        det_file = chunks_dir / f"detections_{chunk_id:05d}.parquet"
        if image_file.exists() and det_file.exists():
            print(f"Skipping completed chunk {chunk_id + 1}/{num_chunks}")
            continue
        if image_file.exists() != det_file.exists():
            image_file.unlink(missing_ok=True)
            det_file.unlink(missing_ok=True)

        rows = manifest.iloc[chunk_id * args.chunk_size:(chunk_id + 1) * args.chunk_size]
        paths = [resolve_image(ROOT / args.images_root, str(p)) for p in rows.file_path]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Image missing: {missing[0]}")

        if detector is None:
            detector = VehicleDetector(DetectorConfig(
                weights=args.weights, imgsz=args.imgsz, confidence=args.conf,
                iou=args.iou, device=args.device, batch=args.batch,
            ))
        image_records, detection_records = [], []
        for record, (_, summary, detections) in zip(
            rows.to_dict("records"), detector.infer(paths), strict=True
        ):
            meta = {
                "image_id": record["image_id"],
                "camera_id": record["camera_id"],
                "timestamp": record["timestamp"],
            }
            image_records.append({
                **meta, "file_path": record["file_path"], **summary,
                "model": args.weights, "imgsz": args.imgsz,
                "confidence_threshold": args.conf, "iou_threshold": args.iou,
            })
            for det in detections:
                detection_records.append({**meta, **det, "model": args.weights})

        atomic_parquet(pd.DataFrame(detection_records, columns=DETECTION_COLUMNS), det_file)
        atomic_parquet(pd.DataFrame(image_records, columns=IMAGE_COLUMNS), image_file)
        print(f"Finished chunk {chunk_id + 1}/{num_chunks}: {len(rows)} images")

    if args.combine:
        combine_chunks(out, num_chunks)
    print(f"Done. Chunk outputs: {chunks_dir}")


if __name__ == "__main__":
    main()
