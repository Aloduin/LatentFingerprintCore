"""Extension stubs for upcoming fingerprint & palmprint datasets.

Once downloaded, implement `scan()` to map each dataset's folder/filename
layout into `SampleRecord` instances. Downstream splitting, preprocessing,
training, evaluation, and fusion pipelines work without changes.
"""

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


class UareUAdapter(_PlannedAdapter):
    name = "uareu"
    modality = "fingerprint"
    expected_layout = "Neurotechnology UareU optical sensor (typically 500 dpi)."


class CrossMatchAdapter(_PlannedAdapter):
    name = "crossmatch"
    modality = "fingerprint"
    expected_layout = "Neurotechnology CrossMatch sensor (typically 500 dpi)."


class MINEXAdapter(_PlannedAdapter):
    name = "minex"
    modality = "fingerprint"
    expected_layout = "MINEX validation dataset (500 dpi interoperable templates/images)."


class BMPDAdapter(_PlannedAdapter):
    name = "bmpd"
    modality = "palmprint"
    expected_layout = "Birjand University Mobile Palmprint Database."


class TsinghuaPalmprintAdapter(_PlannedAdapter):
    name = "tsinghua_palm"
    modality = "palmprint"
    expected_layout = "Tsinghua 500 dpi / Palmprint Database."


class CASIAPalmprintV1Adapter(_PlannedAdapter):
    name = "casia_palm_v1"
    modality = "palmprint"
    expected_layout = "CASIA-PalmprintV1."
