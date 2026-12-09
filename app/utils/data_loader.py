"""Load Bangkok CCTV metadata without scanning the raw image directory.

Place this file at app/utils/data_loader.py.
"""
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / 'data' / 'processed'
IMAGE_ROOT = PROJECT_ROOT / 'data' / 'raw' / 'cctv_images'


@st.cache_data(show_spinner=False)
def load_cameras() -> pd.DataFrame:
    path = PROCESSED / 'cameras_clean.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run python -m src.build_manifest first.')
    cameras = pd.read_csv(path)
    cameras['camera_id'] = pd.to_numeric(cameras['camera_id'], errors='coerce').astype('Int64')
    return cameras


@st.cache_data(show_spinner=False)
def load_manifest() -> pd.DataFrame:
    path = PROCESSED / 'image_manifest.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run python -m src.build_manifest first.')
    # Only read columns needed by the dashboard; timestamp is in the manifest.
    cols = ['image_id', 'camera_id', 'timestamp', 'file_path',
            'image_status', 'name_status', 'date', 'hour']
    available = set(pd.read_csv(path, nrows=0).columns)
    required = {'camera_id', 'timestamp', 'file_path'}
    if not required.issubset(available):
        raise ValueError(f'Manifest missing columns: {sorted(required - available)}')
    df = pd.read_csv(path, usecols=[c for c in cols if c in available])
    df['camera_id'] = pd.to_numeric(df['camera_id'], errors='coerce').astype('Int64')
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    if 'image_status' in df.columns:
        df = df[df['image_status'].eq('valid')]
    if 'name_status' in df.columns:
        df = df[df['name_status'].eq('valid')]
    df = df.dropna(subset=['camera_id', 'timestamp', 'file_path']).copy()
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    return df


def image_path(relative_path: str) -> Path | None:
    """Resolve paths within raw images. Never trust outside absolute paths."""
    raw = Path(str(relative_path))
    if raw.is_absolute() or '..' in raw.parts:
        return None
    root = IMAGE_ROOT.resolve()
    path = (root / raw).resolve()
    if not path.is_relative_to(root):
        return None
    return path
