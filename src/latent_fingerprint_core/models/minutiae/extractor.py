"""Minutiae extraction interface + Crossing-Number baseline + FingerNet plug-in stub."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from latent_fingerprint_core.data.preprocessing import (
    enhance_gabor,
    estimate_ridge_mask_and_orientation,
    normalize_canvas,
)
from latent_fingerprint_core.utils.io import load_grayscale_image


@dataclass
class MinutiaSet:
    """Standardized minutiae representation shared by classical and learned (FingerNet) extractors."""

    xy: np.ndarray           # (N, 2) float32 coordinates in normalized image frame
    theta: np.ndarray        # (N,) float32 ridge orientations in [0, pi)
    mtype: np.ndarray        # (N,) int32: 1=ending, 3=bifurcation
    quality: np.ndarray      # (N,) float32 confidence in [0, 1]
    image_size: int


class MinutiaeExtractorBase(ABC):
    @abstractmethod
    def extract(self, path_or_img) -> MinutiaSet:
        """Extract standardized minutiae from a fingerprint image or path."""


def _crossing_number_candidates(skel: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Rutovitz Crossing Number on a 1-pixel binary skeleton."""
    s = (skel > 0).astype(np.uint8)
    # 8-neighbor clockwise ring around (y, x)
    p2 = s[:-2, 1:-1]
    p3 = s[:-2, 2:]
    p4 = s[1:-1, 2:]
    p5 = s[2:, 2:]
    p6 = s[2:, 1:-1]
    p7 = s[2:, :-2]
    p8 = s[1:-1, :-2]
    p9 = s[:-2, :-2]
    center = s[1:-1, 1:-1]
    interior_mask = mask[1:-1, 1:-1]

    cn = 0.5 * (
        np.abs(p2.astype(np.int16) - p3)
        + np.abs(p3.astype(np.int16) - p4)
        + np.abs(p4.astype(np.int16) - p5)
        + np.abs(p5.astype(np.int16) - p6)
        + np.abs(p6.astype(np.int16) - p7)
        + np.abs(p7.astype(np.int16) - p8)
        + np.abs(p8.astype(np.int16) - p9)
        + np.abs(p9.astype(np.int16) - p2)
    )

    valid = (center == 1) & interior_mask
    end_y, end_x = np.where(valid & (cn == 1))
    bif_y, bif_x = np.where(valid & (cn == 3))

    ys = np.concatenate([end_y + 1, bif_y + 1])
    xs = np.concatenate([end_x + 1, bif_x + 1])
    mtypes = np.concatenate(
        [np.ones(len(end_y), dtype=np.int32), np.full(len(bif_y), 3, dtype=np.int32)]
    )
    coords = np.stack([xs, ys], axis=1).astype(np.float32) if len(xs) else np.zeros((0, 2), dtype=np.float32)
    return coords, mtypes


def _prune_close_minutiae(
    xy: np.ndarray,
    theta: np.ndarray,
    mtype: np.ndarray,
    quality: np.ndarray,
    min_dist: float = 7.0,
    max_minutiae: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(xy) == 0:
        return xy, theta, mtype, quality
    order = np.argsort(-quality)
    keep: list[int] = []
    min_dist_sq = min_dist * min_dist
    for idx in order:
        if keep:
            diffs = xy[keep] - xy[idx]
            d2 = np.sum(diffs * diffs, axis=1)
            if np.any(d2 < min_dist_sq):
                continue
        keep.append(int(idx))
        if len(keep) >= max_minutiae:
            break
    keep_arr = np.asarray(keep, dtype=np.int64)
    return xy[keep_arr], theta[keep_arr], mtype[keep_arr], quality[keep_arr]


class CrossingNumberMinutiaeExtractor(MinutiaeExtractorBase):
    """Pure Python/OpenCV minutiae extractor using Gabor enhancement + skeleton CN."""

    def __init__(
        self,
        image_size: int = 192,
        border_margin: int = 8,
        min_distance: float = 7.0,
        max_minutiae: int = 80,
        min_coherence: float = 0.25,
    ) -> None:
        self.image_size = image_size
        self.border_margin = border_margin
        self.min_distance = min_distance
        self.max_minutiae = max_minutiae
        self.min_coherence = min_coherence

    def extract(self, path_or_img) -> MinutiaSet:
        img = (
            path_or_img
            if isinstance(path_or_img, np.ndarray)
            else load_grayscale_image(path_or_img)
        )
        img = normalize_canvas(img, size=self.image_size, keep_aspect_ratio=True, pad_value=255)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        mask, theta_map, coherence = estimate_ridge_mask_and_orientation(img, block_size=9, std_thresh=9.0)
        # Erode mask to avoid false ridge endings at segmentation boundaries
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.border_margin * 2 + 1, self.border_margin * 2 + 1))
        inner_mask = cv2.erode(mask.astype(np.uint8), ek) > 0
        # Also clip image borders
        inner_mask[: self.border_margin, :] = False
        inner_mask[-self.border_margin :, :] = False
        inner_mask[:, : self.border_margin] = False
        inner_mask[:, -self.border_margin :] = False

        if inner_mask.sum() < 100:
            inner_mask = np.zeros_like(mask, dtype=bool)
            inner_mask[self.border_margin : -self.border_margin, self.border_margin : -self.border_margin] = True

        enhanced = enhance_gabor(img, num_orientations=8, ksize=11, sigma=2.5, lambd=6.5)
        # Adaptive binarization (dark ridges -> True for skeletonization)
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 2
        )
        skel = skeletonize(binary > 0)

        xy, mtype = _crossing_number_candidates(skel, inner_mask)
        if len(xy) == 0:
            return MinutiaSet(
                xy=np.zeros((0, 2), dtype=np.float32),
                theta=np.zeros((0,), dtype=np.float32),
                mtype=np.zeros((0,), dtype=np.int32),
                quality=np.zeros((0,), dtype=np.float32),
                image_size=self.image_size,
            )

        xi = np.clip(xy[:, 0].astype(np.int32), 0, self.image_size - 1)
        yi = np.clip(xy[:, 1].astype(np.int32), 0, self.image_size - 1)
        theta = theta_map[yi, xi]
        quality = coherence[yi, xi]

        keep_q = quality >= self.min_coherence
        xy, theta, mtype, quality = xy[keep_q], theta[keep_q], mtype[keep_q], quality[keep_q]
        xy, theta, mtype, quality = _prune_close_minutiae(
            xy, theta, mtype, quality, min_dist=self.min_distance, max_minutiae=self.max_minutiae
        )
        return MinutiaSet(xy=xy, theta=theta, mtype=mtype, quality=quality, image_size=self.image_size)


class FingerNetMinutiaeStub(MinutiaeExtractorBase):
    """Placeholder interface for a PyTorch FingerNet latent minutiae extractor.

    Plug in pretrained FingerNet weights (orientation + segmentation + enhancement
    + minutiae map head) and output `MinutiaSet` to reuse the exact same matching,
    evaluation, and score-fusion pipeline.
    """

    def __init__(self, weights_path: str | None = None, device: str = "cuda") -> None:
        self.weights_path = weights_path
        self.device = device

    def extract(self, path_or_img) -> MinutiaSet:
        raise NotImplementedError(
            "FingerNetMinutiaeStub is reserved for the learned FingerNet extractor. "
            "Provide a PyTorch implementation returning MinutiaSet."
        )
