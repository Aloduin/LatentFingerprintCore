"""Abstract base class for all fingerprint / palmprint dataset adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from latent_fingerprint_core.data.schema import SampleRecord


class BaseDatasetAdapter(ABC):
    name: str
    modality: str

    def __init__(self, root: str | Path, **kwargs) -> None:
        self.root = Path(root)
        self.options = kwargs

    @abstractmethod
    def scan(self) -> list[SampleRecord]:
        """Scan dataset root and return a list of unified SampleRecord objects."""
