"""Remaining placeholder stubs for datasets not yet downloaded."""

from __future__ import annotations

from latent_fingerprint_core.data.adapters.base import BaseDatasetAdapter
from latent_fingerprint_core.data.schema import SampleRecord


class _PlannedAdapter(BaseDatasetAdapter):
    expected_layout: str = ""

    def scan(self) -> list[SampleRecord]:
        raise NotImplementedError(
            f"Adapter '{self.name}' is scaffolded but not yet implemented. "
            f"Point `root` to the downloaded folder ({self.root}) and implement scan(). "
            f"{self.expected_layout}"
        )


class MINEXAdapter(_PlannedAdapter):
    name = "minex"
    modality = "fingerprint"
    expected_layout = "MINEX validation dataset (500 dpi interoperable templates/images)."


class CASIAPalmprintV1Adapter(_PlannedAdapter):
    name = "casia_palm_v1"
    modality = "palmprint"
    expected_layout = "CASIA-PalmprintV1."
