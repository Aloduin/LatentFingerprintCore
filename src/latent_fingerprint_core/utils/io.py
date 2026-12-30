"""I/O helpers, config merging, Unicode-safe image loading, and reproducibility."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving optional `base_config` inheritance."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_ref = cfg.get("base_config")
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute() and not base_path.exists():
            base_path = cfg_path.parent / base_path
        base_cfg = load_config(base_path)
        cfg = _deep_merge(base_cfg, {k: v for k, v in cfg.items() if k != "base_config"})
    return cfg


def save_json(data: Any, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_bmp_header_info(path: str | Path) -> tuple[int, int, int]:
    """Fast stdlib BMP header parser returning (width, height, bits_per_pixel)."""
    import struct

    with open(path, "rb") as fp:
        hdr = fp.read(30)
    if len(hdr) >= 30 and hdr[:2] == b"BM":
        w, h = struct.unpack("<ii", hdr[18:26])
        bpp = struct.unpack("<H", hdr[28:30])[0]
        return abs(w), abs(h), int(bpp)
    img = load_grayscale_image(path)
    h, w = img.shape[:2]
    return w, h, 8


def load_grayscale_image(path: str | Path) -> np.ndarray:
    """Safely load any image (including palette TIFF, 24/32-bit BMP, Unicode paths) as uint8 grayscale."""
    p = Path(path)
    # Palette-indexed TIFFs (e.g. CrossMatch / UareU 500 dpi) are decoded accurately via Pillow.
    if p.suffix.lower() in {".tif", ".tiff"}:
        from PIL import Image

        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        return gray

    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        from PIL import Image

        with Image.open(p) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)

    if img.ndim == 2:
        gray = img
    elif img.shape[2] == 4:
        # Handle 32-bit BGRA BMPs cleanly: composite alpha over white if transparent pixels exist
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        if alpha.min() < 255:
            a = alpha.astype(np.float32) / 255.0
            comp = bgr.astype(np.float32) * a[..., None] + 255.0 * (1.0 - a[..., None])
            bgr = np.clip(comp, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray
