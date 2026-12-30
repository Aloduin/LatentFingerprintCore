from .base import BaseDatasetAdapter
from .socofing import SOCOFingAdapter
from .stubs import (
    BMPDAdapter,
    CASIAPalmprintV1Adapter,
    CrossMatchAdapter,
    MINEXAdapter,
    TsinghuaPalmprintAdapter,
    UareUAdapter,
)

_REGISTRY: dict[str, type[BaseDatasetAdapter]] = {
    "socofing": SOCOFingAdapter,
    "uareu": UareUAdapter,
    "crossmatch": CrossMatchAdapter,
    "minex": MINEXAdapter,
    "bmpd": BMPDAdapter,
    "tsinghua_palm": TsinghuaPalmprintAdapter,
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


__all__ = ["BaseDatasetAdapter", "get_adapter", "list_adapters", "SOCOFingAdapter"]
