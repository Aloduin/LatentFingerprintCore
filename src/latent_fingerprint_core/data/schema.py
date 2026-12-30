"""Unified manifest schema supporting multi-dataset, multi-modality, and latent research."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SampleRecord:
    """One biometric image across fingerprint or palmprint datasets."""

    sample_id: str          # Globally unique ID, e.g. socofing::real::100__M_Left_index_finger
    dataset: str            # e.g. socofing, uareu, crossmatch, minex, bmpd, tsinghua, casia_palm
    modality: str           # fingerprint | palmprint
    path: str               # Absolute or dataset-root-relative filesystem path
    subject_id: str         # Globally unique subject ID (prefixed with dataset)
    raw_subject_id: str     # Original subject ID inside source dataset
    gender: str             # M | F | U (unknown)
    hand: str               # Left | Right | Unknown
    region: str             # thumb | index | middle | ring | little | palm | unknown
    identity_uid: str       # Matching class key: unique finger or palm ID (globally unique)
    is_real: bool           # True for clean reference/gallery image, False for altered/probe
    is_latent: bool         # True for latent fingerprint images
    difficulty: str         # Real | Easy | Medium | Hard | Unknown
    alteration: str         # None | CR | Obl | Zcut | Unknown (extensible to sensor/pressure/etc.)
    sensor: str             # e.g. socofing_synthetic, uareu, crossmatch, mobile
    dpi: int                # Nominal DPI (0 if unknown / non-standard)
    width: int
    height: int
    bpp: int
    split: str = "unassigned"  # train | val | test | unassigned

    def to_dict(self) -> dict:
        return asdict(self)


MANIFEST_COLUMNS = [f.name for f in fields(SampleRecord)]


def save_manifest(records: list[SampleRecord] | pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Save records to CSV (creating parent dirs) and return the normalized DataFrame."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame([r.to_dict() for r in records], columns=MANIFEST_COLUMNS)
    df.to_csv(out_path, index=False)
    return df


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a manifest CSV with stable dtypes for ID columns."""
    dtype_map = {
        "sample_id": str,
        "dataset": str,
        "modality": str,
        "path": str,
        "subject_id": str,
        "raw_subject_id": str,
        "gender": str,
        "hand": str,
        "region": str,
        "identity_uid": str,
        "difficulty": str,
        "alteration": str,
        "sensor": str,
        "split": str,
    }
    return pd.read_csv(path, dtype=dtype_map, keep_default_na=False).assign(
        is_real=lambda d: d["is_real"].astype(bool),
        is_latent=lambda d: d["is_latent"].astype(bool),
        dpi=lambda d: d["dpi"].astype(int),
        width=lambda d: d["width"].astype(int),
        height=lambda d: d["height"].astype(int),
        bpp=lambda d: d["bpp"].astype(int),
    )
