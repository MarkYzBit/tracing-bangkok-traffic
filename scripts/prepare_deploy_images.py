
"""Prepare representative CCTV images for Streamlit deployment.

Run:
    python scripts/prepare_deploy_images.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ACTIVITY = ROOT / "data/processed/analytics/image_activity.parquet"
RAW_IMAGES = ROOT / "data/raw/cctv_images"
DEMO_ROOT = ROOT / "data/demo"
DEMO_INDEX = DEMO_ROOT / "demo_index.csv"


def find_original(file_path, camera_id):
    path = Path(str(file_path)).expanduser()

    candidates = [
        path,
        ROOT / path,
        ROOT / "data/raw" / path,
        RAW_IMAGES / path,
        RAW_IMAGES / str(camera_id) / path.name,
    ]

    for candidate in candidates:
        if (
            candidate.is_file()
            and candidate.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".webp"}
        ):
            return candidate

    return None


def select_frames(group, amount):
    group = group.copy()

    seconds = (
        group["timestamp"].dt.hour * 3600
        + group["timestamp"].dt.minute * 60
        + group["timestamp"].dt.second
    )

    targets = [
        8 * 3600,
        17 * 3600,
        12 * 3600,
    ]

    selected = []

    for target in targets[:amount]:
        remaining = group.loc[
            ~group.index.isin(selected)
        ]

        if remaining.empty:
            break

        index = (
            seconds.loc[remaining.index] - target
        ).abs().idxmin()

        selected.append(index)

    return group.loc[selected]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--per-camera-day",
        type=int,
        default=2,
        choices=[1, 2, 3],
    )

    args = parser.parse_args()

    if not ACTIVITY.is_file():
        raise FileNotFoundError(ACTIVITY)

    if not RAW_IMAGES.is_dir():
        raise FileNotFoundError(RAW_IMAGES)

    observations = pd.read_parquet(
        ACTIVITY,
        columns=[
            "image_id",
            "camera_id",
            "timestamp",
            "file_path",
        ],
    )

    observations["timestamp"] = pd.to_datetime(
        observations["timestamp"],
        errors="raise",
    )

    observations["date"] = (
        observations["timestamp"].dt.date
    )

    observations["camera_id"] = (
        observations["camera_id"].astype(int)
    )

    observations = observations.sort_values(
        ["camera_id", "timestamp", "image_id"]
    )

    selected = pd.concat(
        [
            select_frames(group, args.per_camera_day)
            for _, group in observations.groupby(
                ["camera_id", "date"],
                sort=True,
            )
        ],
        ignore_index=True,
    )

    copied = []
    missing = []

    for item in selected.itertuples(index=False):

        original = find_original(
            item.file_path,
            int(item.camera_id),
        )

        if original is None:
            missing.append(str(item.file_path))
            continue

        relative = (
            Path("cctv_images")
            / str(item.camera_id)
            / original.name
        )

        destination = DEMO_ROOT / relative

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            original,
            destination,
        )

        copied.append({
            "image_id": str(item.image_id),
            "camera_id": int(item.camera_id),
            "timestamp": item.timestamp.isoformat(),
            "demo_path": relative.as_posix(),
        })

    if not copied:
        raise RuntimeError(
            "No demo images copied. "
            "Check source image paths."
        )

    index = (
        pd.DataFrame(copied)
        .drop_duplicates("image_id")
    )

    DEMO_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    index.to_csv(
        DEMO_INDEX,
        index=False,
        encoding="utf-8",
    )

    total_bytes = sum(
        (DEMO_ROOT / path).stat().st_size
        for path in index["demo_path"]
    )

    camera_count = index["camera_id"].nunique()

    print("\nDEPLOYMENT DEMO READY")
    print(f"Images copied: {len(index):,}")
    print(f"Cameras covered: {camera_count}")
    print(
        f"Images size: "
        f"{total_bytes / 1024**2:.1f} MiB"
    )
    print(f"Missing selected images: {len(missing)}")
    print("Index: data/demo/demo_index.csv")

    if missing:
        print("First missing paths:", missing[:5])

    if camera_count != observations.camera_id.nunique():
        raise RuntimeError(
            "Demo does not cover every camera."
        )

    print(
        "Full analytics dataset remains unchanged."
    )


if __name__ == "__main__":
    main()
