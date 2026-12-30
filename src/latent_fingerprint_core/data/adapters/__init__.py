from .base import BaseDatasetAdapter
from .multi_dataset import (
    BMPDAdapter,
    CrossMatchAdapter,
    FingerprintBitmapsAdapter,
    FVCAdapter,
    THUPALMLABAdapter,
    UareUAdapter,
)
from .socofing import SOCOFingAdapter
from .stubs import CASIAPalmprintV1Adapter, MINEXAdapter

_REGISTRY: dict[str, type[BaseDatasetAdapter]] = {
    "socofing": SOCOFingAdapter,
    "crossmatch": CrossMatchAdapter,
    "uareu": UareUAdapter,
    "fvc": FVCAdapter,
    "fingerprint_bitmaps": FingerprintBitmapsAdapter,
    "tsinghua_palm": THUPALMLABAdapter,
    "bmpd": BMPDAdapter,
    "minex": MINEXAdapter,
    "casia_palm_v1": CASIAPalmprintV1Adapter,
}


def get_adapter(name: str, root: str, **kwargs) -> BaseDatasetAdapter:
    key = name.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown dataset adapter '{name}'. Available: {available}")
    return _REGISTRY[key](root=root, **kwargs)


def list_adapters() -> list[str]:
    return sorted(_REGISTRY)


__all__ = [
    "BaseDatasetAdapter",
    "get_adapter",
    "list_adapters",
    "SOCOFingAdapter",
    "CrossMatchAdapter",
    "UareUAdapter",
    "FVCAdapter",
    "FingerprintBitmapsAdapter",
    "THUPALMLABAdapter",
    "BMPDAdapter",
]
