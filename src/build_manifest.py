"""Create image-level CCTV inventory from lecturer metadata and image filenames."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

EXTENSIONS = {'.jpg', '.jpeg', '.png'}
NAME_PATTERN = re.compile(r'^(?P<camera>\d+)_.*_(?P<date>\d{8})_(?P<clock>\d{6})(?:\(\d+\))?$', re.UNICODE)


def create_manifest(info_path: Path, images_root: Path, output_dir: Path, use_hash: bool = False) -> dict:
    info = pd.read_csv(info_path, dtype={'ip_address': 'string'})
    info['camera_id'] = pd.to_numeric(info['camera_id'], errors='raise').astype('int64')
    if info['camera_id'].duplicated().any():
        raise ValueError('Duplicate camera_id values in metadata')
    for col in ('latitude', 'longitude'):
        info[col] = pd.to_numeric(info[col], errors='coerce')
    if not ((info['latitude'].between(-90, 90)) & (info['longitude'].between(-180, 180))).all():
        raise ValueError('Invalid or missing camera coordinates')
    if not images_root.is_dir():
        raise FileNotFoundError(f'CCTV image folder does not exist: {images_root}')
    camera_ids = set(info['camera_id'])
    rows = []
    paths = sorted((p for p in images_root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS), key=str)
    for path in paths:
        match = NAME_PATTERN.match(path.stem)
        parsed_camera = int(match['camera']) if match else None
        timestamp = pd.to_datetime(match['date'] + match['clock'], format='%Y%m%d%H%M%S', errors='coerce') if match else pd.NaT
        folder_id = int(path.parent.name) if path.parent.name.isdigit() else None
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                width, height = img.size
            image_status = 'valid'
        except (OSError, ValueError, UnidentifiedImageError):
            width, height, image_status = None, None, 'corrupt'
        record = {
            'image_id': hashlib.sha256(str(path.relative_to(images_root)).encode('utf8')).hexdigest()[:20],
            'file_path': str(path.relative_to(images_root)),
            'camera_id': parsed_camera,
            'folder_camera_id': folder_id,
            'timestamp': timestamp,
            'width': width, 'height': height,
            'file_size_bytes': path.stat().st_size,
            'image_status': image_status,
            'name_status': 'valid' if match else 'invalid',
            'camera_in_metadata': parsed_camera in camera_ids,
            'folder_matches_camera': folder_id is None or folder_id == parsed_camera,
        }
        if use_hash:
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    digest.update(block)
            record['sha256'] = digest.hexdigest()
        rows.append(record)
    df = pd.DataFrame(rows, columns=[
        'image_id','file_path','camera_id','folder_camera_id','timestamp','width','height',
        'file_size_bytes','image_status','name_status','camera_in_metadata','folder_matches_camera'
    ] + (['sha256'] if use_hash else []))
    if not df.empty:
        df['date'] = df['timestamp'].dt.strftime('%Y-%m-%d')
        df['hour'] = df['timestamp'].dt.hour.astype('Int64')
        df['day_of_week'] = df['timestamp'].dt.day_name()
        df['duplicate_camera_timestamp'] = df.duplicated(['camera_id', 'timestamp'], keep=False) & df['timestamp'].notna()
        df = df.merge(info.drop(columns=['ip_address']), on='camera_id', how='left', validate='many_to_one')
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'image_manifest.csv', index=False)
    info.drop(columns=['ip_address']).to_csv(output_dir / 'cameras_clean.csv', index=False)
    if not df.empty:
        dates = df.dropna(subset=['timestamp']).groupby('camera_id')['timestamp'].agg(['min','max','count']).reset_index()
        dates.to_csv(output_dir / 'camera_coverage.csv', index=False)
        actual = df.groupby('camera_id').size().rename('actual_images')
    else:
        actual = pd.Series(dtype='int64', name='actual_images')
    counts = info[['camera_id', 'image_count']].join(actual, on='camera_id').fillna({'actual_images': 0})
    counts['actual_images'] = counts['actual_images'].astype(int)
    counts['difference'] = counts['actual_images'] - counts['image_count']
    counts.to_csv(output_dir / 'image_count_comparison.csv', index=False)
    summary = {
        'metadata_cameras': len(info), 'metadata_expected_images': int(info['image_count'].sum()),
        'files_found': len(df), 'matching_image_count_cameras': int((counts['difference'] == 0).sum()),
        'invalid_filenames': int((df['name_status'] != 'valid').sum()) if not df.empty else 0,
        'corrupt_images': int((df['image_status'] != 'valid').sum()) if not df.empty else 0,
        'unknown_camera_files': int((~df['camera_in_metadata']).sum()) if not df.empty else 0,
        'folder_mismatches': int((~df['folder_matches_camera']).sum()) if not df.empty else 0,
        'duplicate_camera_timestamps': int(df['duplicate_camera_timestamp'].sum()) if not df.empty else 0,
        'first_timestamp': str(df['timestamp'].min()) if not df.empty else None,
        'last_timestamp': str(df['timestamp'].max()) if not df.empty else None,
        'missing_location_en': int(info['location_en'].isna().sum()),
        'missing_location_detail_en': int(info['location_detail_en'].isna().sum()),
    }
    (output_dir / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Build and audit CCTV image manifest')
    parser.add_argument('--info', type=Path, default=Path('data/raw/cctv_info.csv'))
    parser.add_argument('--images', type=Path, default=Path('data/raw/cctv_images'))
    parser.add_argument('--output', type=Path, default=Path('data/processed'))
    parser.add_argument('--hash', action='store_true', help='SHA256 file hashes (slower)')
    args = parser.parse_args()
    print(json.dumps(create_manifest(args.info, args.images, args.output, args.hash), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
