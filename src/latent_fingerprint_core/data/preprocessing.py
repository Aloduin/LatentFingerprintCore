"""Unified image normalization and ridge enhancement (CLAHE / orientation-aware Gabor)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from latent_fingerprint_core.utils.io import load_grayscale_image


@dataclass
class PreprocessConfig:
    image_size: int = 128
    keep_aspect_ratio: bool = True
    pad_value: int = 255
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    apply_gabor: bool = False
    normalize_illumination: bool = False


def normalize_canvas(
    img: np.ndarray,
    size: int,
    keep_aspect_ratio: bool = True,
    pad_value: int = 255,
) -> np.ndarray:
    """Resize grayscale image to `(size, size)`, normalizing resolution outliers cleanly."""
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    if not keep_aspect_ratio:
        interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_CUBIC
        return cv2.resize(img, (size, size), interpolation=interp)

    scale = size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    canvas = np.full((size, size), pad_value, dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def estimate_ridge_mask_and_orientation(
    img: np.ndarray,
    block_size: int = 8,
    std_thresh: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute foreground ridge mask, local ridge orientation (radians), and coherence."""
    f = img.astype(np.float32)
    h, w = f.shape

    # Local variance segmentation (handles padded white borders and low-info background)
    mean = cv2.blur(f, (block_size, block_size))
    sq_mean = cv2.blur(f * f, (block_size, block_size))
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
    mask = (std > std_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Gradient squared tensor for ridge orientation
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=block_size * 0.5)
    gyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=block_size * 0.5)
    gxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=block_size * 0.5)

    v_x = 2.0 * gxy
    v_y = gxx - gyy
    denom = np.sqrt(v_x * v_x + v_y * v_y) + 1e-6
    coherence = denom / (gxx + gyy + 1e-6)
    # Ridge angle perpendicular to gradient
    theta = 0.5 * np.arctan2(v_x, v_y) + 0.5 * np.pi
    theta = np.mod(theta, np.pi)
    return mask.astype(bool), theta.astype(np.float32), coherence.astype(np.float32)


def enhance_gabor(
    img: np.ndarray,
    num_orientations: int = 8,
    ksize: int = 11,
    sigma: float = 2.5,
    lambd: float = 6.0,
    gamma: float = 0.6,
    block_size: int = 8,
) -> np.ndarray:
    """Fast orientation-guided Gabor bank ridge enhancement."""
    # Pre-normalize to zero mean / unit std
    f = img.astype(np.float32)
    f = (f - f.mean()) / (f.std() + 1e-6)

    mask, theta, _ = estimate_ridge_mask_and_orientation(img, block_size=block_size)
    # Orientation bank quantized to num_orientations
    angles = np.linspace(0.0, np.pi, num_orientations, endpoint=False)
    responses = np.empty((num_orientations, f.shape[0], f.shape[1]), dtype=np.float32)
    for idx, ang in enumerate(angles):
        # OpenCV Gabor kernel angle aligns with normal to ridge when rotated by pi/2
        kern = cv2.getGaborKernel(
            (ksize, ksize), sigma, float(ang + np.pi / 2.0), lambd, gamma, psi=0, ktype=cv2.CV_32F
        )
        kern -= kern.mean()
        responses[idx] = cv2.filter2D(f, cv2.CV_32F, kern)

    # Select response matching local ridge orientation
    q = np.floor((theta / np.pi) * num_orientations).astype(np.int32) % num_orientations
    yy, xx = np.indices(f.shape)
    enhanced = responses[q, yy, xx]

    # Rescale to [0, 255] inside mask, white outside
    out = np.full(f.shape, 255.0, dtype=np.float32)
    if mask.any():
        vals = enhanced[mask]
        lo, hi = np.percentile(vals, [2, 98])
        scaled = np.clip((vals - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 255.0
        out[mask] = scaled
    else:
        lo, hi = np.percentile(enhanced, [2, 98])
        out = np.clip((enhanced - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 255.0
    return out.astype(np.uint8)


def preprocess_image(
    path_or_img,
    cfg: PreprocessConfig | None = None,
) -> np.ndarray:
    """Load (if path) and apply unified normalization + optional CLAHE / Gabor enhancement."""
    if cfg is None:
        cfg = PreprocessConfig()
    img = (
        path_or_img
        if isinstance(path_or_img, np.ndarray)
        else load_grayscale_image(path_or_img)
    )
    img = normalize_canvas(
        img,
        size=cfg.image_size,
        keep_aspect_ratio=cfg.keep_aspect_ratio,
        pad_value=cfg.pad_value,
    )
    if cfg.normalize_illumination:
        bg = cv2.GaussianBlur(img, (0, 0), sigmaX=max(7, cfg.image_size // 10))
        diff = img.astype(np.float32) - bg.astype(np.float32) + 128.0
        img = np.clip(diff, 0, 255).astype(np.uint8)
    if cfg.apply_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=(cfg.clahe_tile_grid, cfg.clahe_tile_grid),
        )
        img = clahe.apply(img)
    if cfg.apply_gabor:
        img = enhance_gabor(img)
    return img
