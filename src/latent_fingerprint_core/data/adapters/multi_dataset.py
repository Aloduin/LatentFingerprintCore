"""Adapters for multi-impression 500 dpi fingerprints and palmprints under D:\\Dataset\\archive."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from latent_fingerprint_core.data.adapters.base import BaseDatasetAdapter
from latent_fingerprint_core.data.schema import SampleRecord

_CM_UU_PATTERN = re.compile(r"^(?P<subject>\d+)_(?P<finger>\d+)_(?P<scan>\d+)\.tif$", re.IGNORECASE)
_FVC_PATTERN = re.compile(r"^(?P<finger>\d+)_(?P<scan>\d+)\.tif$", re.IGNORECASE)
_FPBMP_PATTERN = re.compile(r"^(?P<finger>\d+)_(?P<scan>\d+)\.bmp$", re.IGNORECASE)
_THU_PATTERN = re.compile(r"^(?P<subject>\d+)_(?P<hand>[lr])_(?P<scan>\d+)\.bmp$", re.IGNORECASE)
_BMPD_PATTERN = re.compile(
    r"^(?P<subject>\d+)_(?P<session>[FS])_(?P<hand>[LR])_(?P<scan>\d+)\.jpg$", re.IGNORECASE
)


def _image_meta(path: Path) -> tuple[int, int, int, int]:
    """Return (width, height, approx_bpp, dpi_x)."""
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
        bpp = {"1": 1, "L": 8, "P": 8, "RGB": 24, "RGBA": 32}.get(mode, 8)
        dpi_info = im.info.get("dpi", (0, 0))
        dpi = int(round(dpi_info[0])) if dpi_info and dpi_info[0] >= 50 else 0
    return w, h, bpp, dpi


class _NeurotechSampleAdapter(BaseDatasetAdapter):
    """Shared parser for Neurotechnology CrossMatch & UareU sample DBs (`xxx_yyy_zzz.tif`).

    Subjects overlap across CrossMatch and UareU (7 shared subjects, 39 shared fingers),
    so `raw_subject_id` + region preserves cross-sensor pairing keys cleanly.
    """

    modality = "fingerprint"
    sensor_tag: str = ""
    default_dpi: int = 500

    def scan(self) -> list[SampleRecord]:
        records: list[SampleRecord] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".tif":
                continue
            m = _CM_UU_PATTERN.match(p.name)
            if not m:
                continue
            subj = m.group("subject")
            finger = m.group("finger")
            scan = int(m.group("scan"))
            w, h, bpp, dpi = _image_meta(p)
            records.append(
                SampleRecord(
                    sample_id=f"{self.name}::{p.stem}",
                    dataset=self.name,
                    modality="fingerprint",
                    path=str(p.resolve()),
                    subject_id=f"{self.name}::{subj}",
                    raw_subject_id=subj,
                    gender="U",
                    hand="Unknown",
                    region=f"finger_{finger}",
                    identity_uid=f"{self.name}::{subj}_f{finger}",
                    is_real=(scan == 1),
                    is_latent=False,
                    difficulty="Standard",
                    alteration=f"scan_{scan}",
                    sensor=self.sensor_tag,
                    dpi=dpi or self.default_dpi,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )
        if not records:
            raise RuntimeError(f"No valid TIFF images found in {self.root}")
        return records


class CrossMatchAdapter(_NeurotechSampleAdapter):
    name = "crossmatch"
    sensor_tag = "crossmatch_500dpi"


class UareUAdapter(_NeurotechSampleAdapter):
    name = "uareu"
    sensor_tag = "uareu_500dpi"


class FVCAdapter(BaseDatasetAdapter):
    """Adapter for FVC Set B folders (`DB1_B`, `DB2_B`, `DB3_B`, `DB4_B`)."""

    name = "fvc"
    modality = "fingerprint"

    def scan(self) -> list[SampleRecord]:
        subset = str(self.options.get("subset", self.root.name))
        ds_name = f"fvc_{subset.lower()}"
        records: list[SampleRecord] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".tif":
                continue
            m = _FVC_PATTERN.match(p.name)
            if not m:
                continue
            finger = m.group("finger")
            scan = int(m.group("scan"))
            w, h, bpp, dpi = _image_meta(p)
            records.append(
                SampleRecord(
                    sample_id=f"{ds_name}::{p.stem}",
                    dataset=ds_name,
                    modality="fingerprint",
                    path=str(p.resolve()),
                    subject_id=f"{ds_name}::{finger}",
                    raw_subject_id=finger,
                    gender="U",
                    hand="Unknown",
                    region=f"finger_{finger}",
                    identity_uid=f"{ds_name}::{finger}",
                    is_real=(scan == 1),
                    is_latent=False,
                    difficulty=subset,
                    alteration=f"scan_{scan}",
                    sensor=ds_name,
                    dpi=dpi or 500,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )
        if not records:
            raise RuntimeError(f"No valid FVC TIFF images found in {self.root}")
        return records


class FingerprintBitmapsAdapter(BaseDatasetAdapter):
    """Adapter for `fingerprint_bitmaps` (`id_scan.bmp`, 256x256 RGB)."""

    name = "fingerprint_bitmaps"
    modality = "fingerprint"

    def scan(self) -> list[SampleRecord]:
        records: list[SampleRecord] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".bmp":
                continue
            m = _FPBMP_PATTERN.match(p.name)
            if not m:
                continue
            fid = m.group("finger")
            scan = int(m.group("scan"))
            w, h, bpp, dpi = _image_meta(p)
            records.append(
                SampleRecord(
                    sample_id=f"{self.name}::{p.stem}",
                    dataset=self.name,
                    modality="fingerprint",
                    path=str(p.resolve()),
                    subject_id=f"{self.name}::{fid}",
                    raw_subject_id=fid,
                    gender="U",
                    hand="Unknown",
                    region=f"finger_{fid}",
                    identity_uid=f"{self.name}::{fid}",
                    is_real=(scan == 1),
                    is_latent=False,
                    difficulty="Standard",
                    alteration=f"scan_{scan}",
                    sensor="fingerprint_bitmaps",
                    dpi=dpi,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )
        if not records:
            raise RuntimeError(f"No valid BMP images found in {self.root}")
        return records


class THUPALMLABAdapter(BaseDatasetAdapter):
    """Adapter for Tsinghua 500 dpi Palmprint Database (`THUPALMLAB/image/<subj>_<l|r>_<scan>.bmp`)."""

    name = "tsinghua_palm"
    modality = "palmprint"

    def scan(self) -> list[SampleRecord]:
        img_dir = self.root / "image" if (self.root / "image").is_dir() else self.root
        records: list[SampleRecord] = []
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".bmp":
                continue
            m = _THU_PATTERN.match(p.name)
            if not m:
                continue
            subj = m.group("subject")
            hand = "Left" if m.group("hand").lower() == "l" else "Right"
            scan = int(m.group("scan"))
            w, h, bpp, dpi = _image_meta(p)
            records.append(
                SampleRecord(
                    sample_id=f"{self.name}::{p.stem}",
                    dataset=self.name,
                    modality="palmprint",
                    path=str(p.resolve()),
                    subject_id=f"{self.name}::{subj}",
                    raw_subject_id=subj,
                    gender="U",
                    hand=hand,
                    region="palm",
                    identity_uid=f"{self.name}::{subj}_{hand}",
                    is_real=(scan == 1),
                    is_latent=False,
                    difficulty="Standard",
                    alteration=f"scan_{scan}",
                    sensor="thupalmlab_500dpi",
                    dpi=dpi or 500,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )
        if not records:
            raise RuntimeError(f"No valid THUPALMLAB BMP images found in {img_dir}")
        return records


class BMPDAdapter(BaseDatasetAdapter):
    """Adapter for Birjand University Mobile Palmprint Database (`<subj>_<F|S>_<L|R>_<scan>.JPG`).

    `F` = First session, `S` = Second session (cross-session mobile palmprint evaluation).
    """

    name = "bmpd"
    modality = "palmprint"

    def scan(self) -> list[SampleRecord]:
        records: list[SampleRecord] = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            m = _BMPD_PATTERN.match(p.name)
            if not m:
                continue
            subj = m.group("subject")
            sess = "session1" if m.group("session").upper() == "F" else "session2"
            hand = "Left" if m.group("hand").upper() == "L" else "Right"
            w, h, bpp, dpi = _image_meta(p)
            records.append(
                SampleRecord(
                    sample_id=f"{self.name}::{p.stem}",
                    dataset=self.name,
                    modality="palmprint",
                    path=str(p.resolve()),
                    subject_id=f"{self.name}::{subj}",
                    raw_subject_id=subj,
                    gender="U",
                    hand=hand,
                    region="palm",
                    identity_uid=f"{self.name}::{subj}_{hand}",
                    is_real=(sess == "session1"),
                    is_latent=False,
                    difficulty=sess,
                    alteration=sess,
                    sensor="mobile_rgb",
                    dpi=dpi,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )
        if not records:
            raise RuntimeError(f"No valid BMPD JPG images found in {self.root}")
        return records
