"""Masks in native coordinates for post-detection keypoint selection."""

import numpy as np

from latent_fingerprint_core.data.preprocessing import estimate_ridge_mask_and_orientation


def ridge_roi(img: np.ndarray, coherence_min: float | None = None) -> np.ndarray:
    """Return the variance foreground, optionally gated by local orientation coherence."""
    mask, _, coherence = estimate_ridge_mask_and_orientation(img, block_size=9, std_thresh=9)
    if coherence_min is not None:
        mask &= coherence >= coherence_min
    return mask


def select_centers(xy: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    """Map floating canvas centers to half-open pixel cells in the centered source."""
    h, w = mask.shape
    if max(h, w) > size:
        raise ValueError("source exceeds canvas")
    x, y = np.floor(xy).astype(int).reshape(-1, 2).T
    x -= (size - w) // 2
    y -= (size - h) // 2
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    inside[inside] = mask[y[inside], x[inside]]
    return inside
