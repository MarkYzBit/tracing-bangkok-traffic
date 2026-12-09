
"""Audit files before deploying to Streamlit Community Cloud.

Run:
    python scripts/check_deploy.py
"""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024

FILES = [
    "app/main.py",
    "app/pages/traffic_map_v2.py",
    "app/pages/detection_explorer.py",
    "data/processed/cameras_clean.csv",
    "data/processed/image_manifest.csv",
    "data/processed/external/camera_context.csv",
    "data/processed/external/camera_districts.csv",
    "data/processed/analytics/image_activity.parquet",
    "data/processed/analytics/camera_hour_activity.csv",
    "data/processed/analytics/camera_activity_summary.csv",
    "data/processed/vehicle_detection_yolo26m/detections.parquet",
    "data/external/raw/bangkok_districts.geojson",
    "data/external/raw/bangkok_pois.csv",
    "data/external/raw/namtang-gtfs.zip",
]


def git(*args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except FileNotFoundError:
        pass
    return None


def main():
    print("\nSTREAMLIT DEPLOYMENT AUDIT\n")

    missing = []
    oversized = []
    total = 0

    for relative in FILES:
        path = ROOT / relative

        if not path.is_file():
            missing.append(relative)
            print(f"MISSING      {relative}")
            continue

        size = path.stat().st_size
        total += size

        if size >= 100 * MIB:
            oversized.append(relative)

        print(
            f"{size / MIB:8.1f} MiB  {relative}"
        )

    image_dir = ROOT / "data/raw/cctv_images"
    image_count = 0
    image_bytes = 0

    if image_dir.is_dir():
        for path in image_dir.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower()
                in {".jpg", ".jpeg", ".png", ".webp"}
            ):
                image_count += 1
                image_bytes += path.stat().st_size

    print("\nIMAGE DATASET")
    print(f"Images: {image_count:,}")
    print(f"Total size: {image_bytes / MIB:,.1f} MiB")

    print("\nDEPLOYMENT SUMMARY")
    print(f"Other files: {total / MIB:,.1f} MiB")
    print(f"Missing files: {len(missing)}")
    print(f"Files >= 100 MiB: {len(oversized)}")

    if missing:
        print("Missing:", ", ".join(missing))

    if oversized:
        print("Oversized:", ", ".join(oversized))

    print("\nGIT STATUS")

    branch = git("branch", "--show-current")
    remote = git("remote", "-v")
    tracked = git(
        "ls-files", "data/raw/cctv_images"
    )

    print("Branch:", branch or "Not initialized")
    print("Remote:", remote or "Not configured")
    print(
        "Tracked CCTV images:",
        len(tracked.splitlines()) if tracked else 0,
    )

    other_dependencies = [
        name
        for name in [
            "uv.lock",
            "Pipfile",
            "environment.yml",
            "app/requirements.txt",
        ]
        if (ROOT / name).is_file()
    ]

    if other_dependencies:
        print(
            "Other dependency files:",
            ", ".join(other_dependencies),
        )

    print("\nAudit completed.")
    print("Do not commit the full CCTV image directory.")


if __name__ == "__main__":
    main()
