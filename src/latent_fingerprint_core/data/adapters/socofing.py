"""SOCOFing dataset adapter.

Handles the common Kaggle extraction layout where `Real/` and `Altered/` exist
both at top level and duplicated under `SOCOFing/`. Reads only one copy.
"""

from __future__ import annotations

import re
from pathlib import Path

from latent_fingerprint_core.data.adapters.base import BaseDatasetAdapter
from latent_fingerprint_core.data.schema import SampleRecord
from latent_fingerprint_core.utils.io import read_bmp_header_info

_REAL_PATTERN = re.compile(
    r"^(?P<subject>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_(?P<finger>\w+)_finger\.bmp$",
    re.IGNORECASE,
)
_ALTERED_PATTERN = re.compile(
    r"^(?P<subject>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_(?P<finger>\w+)_finger_(?P<alt>\w+)\.bmp$",
    re.IGNORECASE,
)

_LEVEL_DIRS = {
    "Easy": "Altered-Easy",
    "Medium": "Altered-Medium",
    "Hard": "Altered-Hard",
}


class SOCOFingAdapter(BaseDatasetAdapter):
    name = "socofing"
    modality = "fingerprint"

    def _resolve_base_dir(self) -> Path:
        use_nested = bool(self.options.get("use_nested_copy", False))
        nested = self.root / "SOCOFing"
        if use_nested and (nested / "Real").is_dir():
            return nested
        if (self.root / "Real").is_dir() and (self.root / "Altered").is_dir():
            return self.root
        if (nested / "Real").is_dir() and (nested / "Altered").is_dir():
            return nested
        raise FileNotFoundError(
            f"Could not find SOCOFing 'Real/' and 'Altered/' under {self.root}"
        )

    def scan(self) -> list[SampleRecord]:
        base = self._resolve_base_dir()
        records: list[SampleRecord] = []

        # 1. Real images (6,000 expected)
        real_dir = base / "Real"
        for p in sorted(real_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".bmp":
                continue
            m = _REAL_PATTERN.match(p.name)
            if not m:
                continue
            raw_subj = m.group("subject")
            gender = m.group("gender").upper()
            hand = m.group("hand").capitalize()
            finger = m.group("finger").lower()
            w, h, bpp = read_bmp_header_info(p)
            subj_uid = f"socofing::{raw_subj}"
            finger_uid = f"socofing::{raw_subj}_{hand}_{finger}"
            records.append(
                SampleRecord(
                    sample_id=f"socofing::real::{p.stem}",
                    dataset="socofing",
                    modality="fingerprint",
                    path=str(p.resolve()),
                    subject_id=subj_uid,
                    raw_subject_id=raw_subj,
                    gender=gender,
                    hand=hand,
                    region=finger,
                    identity_uid=finger_uid,
                    is_real=True,
                    is_latent=False,
                    difficulty="Real",
                    alteration="None",
                    sensor="socofing_real",
                    dpi=0,
                    width=w,
                    height=h,
                    bpp=bpp,
                )
            )

        # 2. Altered images (Easy / Medium / Hard)
        for level, subdir in _LEVEL_DIRS.items():
            alt_dir = base / "Altered" / subdir
            if not alt_dir.is_dir():
                continue
            for p in sorted(alt_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() != ".bmp":
                    continue
                m = _ALTERED_PATTERN.match(p.name)
                if not m:
                    continue
                raw_subj = m.group("subject")
                gender = m.group("gender").upper()
                hand = m.group("hand").capitalize()
                finger = m.group("finger").lower()
                alt = m.group("alt")
                w, h, bpp = read_bmp_header_info(p)
                subj_uid = f"socofing::{raw_subj}"
                finger_uid = f"socofing::{raw_subj}_{hand}_{finger}"
                records.append(
                    SampleRecord(
                        sample_id=f"socofing::{level.lower()}::{p.stem}",
                        dataset="socofing",
                        modality="fingerprint",
                        path=str(p.resolve()),
                        subject_id=subj_uid,
                        raw_subject_id=raw_subj,
                        gender=gender,
                        hand=hand,
                        region=finger,
                        identity_uid=finger_uid,
                        is_real=False,
                        is_latent=False,
                        difficulty=level,
                        alteration=alt,
                        sensor=f"socofing_{level.lower()}_{alt.lower()}",
                        dpi=0,
                        width=w,
                        height=h,
                        bpp=bpp,
                    )
                )

        if not records:
            raise RuntimeError(f"No valid SOCOFing BMP images found under {base}")
        return records
