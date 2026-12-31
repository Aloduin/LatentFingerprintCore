"""Classical local-descriptor fingerprint matcher (SIFT / ORB + Lowe ratio + RANSAC)."""

from __future__ import annotations

import cv2
import numpy as np

from latent_fingerprint_core.data.preprocessing import enhance_gabor, normalize_canvas
from latent_fingerprint_core.utils.io import load_grayscale_image


class ClassicalLocalMatcher:
    def __init__(
        self,
        descriptor: str = "sift",
        use_gabor: bool = True,
        ratio_thresh: float = 0.75,
        ransac_reproj_thresh: float = 5.0,
        min_inliers_for_homography: int = 6,
        max_features: int = 500,
        resize_for_matching: int = 192,
        score_mode: str = "combined",
    ) -> None:
        self.descriptor_name = descriptor.lower()
        self.use_gabor = use_gabor
        self.ratio_thresh = ratio_thresh
        self.ransac_reproj_thresh = ransac_reproj_thresh
        self.min_inliers_for_homography = min_inliers_for_homography
        self.max_features = max_features
        self.resize_for_matching = resize_for_matching
        self.score_mode = score_mode

        if self.descriptor_name == "sift":
            self._det = cv2.SIFT_create(nfeatures=max_features)
            self._norm = cv2.NORM_L2
        elif self.descriptor_name == "orb":
            self._det = cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=8)
            self._norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"Unsupported descriptor: {descriptor}. Use 'sift' or 'orb'.")
        self._bf = cv2.BFMatcher(self._norm, crossCheck=False)

    def extract(self, path_or_img) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
        img = (
            path_or_img
            if isinstance(path_or_img, np.ndarray)
            else load_grayscale_image(path_or_img)
        )
        img = normalize_canvas(
            img, size=self.resize_for_matching, keep_aspect_ratio=True, pad_value=255
        )
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return self.extract_equalized(clahe.apply(img))

    def extract_equalized(self, img: np.ndarray) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
        """Extract from an already normalized CLAHE canvas without equalizing twice."""
        if self.use_gabor:
            img = enhance_gabor(img, num_orientations=8, ksize=11, sigma=2.5, lambd=6.5)
        return self.extract_enhanced(img)

    def extract_enhanced(self, img: np.ndarray) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
        """Detect and describe an enhanced canvas without further preprocessing."""
        kps, desc = self._det.detectAndCompute(img, None)
        return list(kps), desc

    def match_features(
        self,
        feat_a: tuple[list[cv2.KeyPoint], np.ndarray | None],
        feat_b: tuple[list[cv2.KeyPoint], np.ndarray | None],
        *,
        diagnostics: dict[str, float] | None = None,
    ) -> float:
        kps_a, desc_a = feat_a
        kps_b, desc_b = feat_b
        if diagnostics is not None:
            diagnostics.update(good=0, inliers=0, unique_targets=0, scale=np.nan)
            diagnostics.update(span=np.nan, rotation=np.nan, center_shift=np.nan, ratio=0.0)
        if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
            return 0.0
        knn = self._bf.knnMatch(desc_a, desc_b, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio_thresh * n.distance:
                    good.append(m)

        denom = max(1, min(len(kps_a), len(kps_b)))
        good_ratio = len(good) / denom
        if diagnostics is not None:
            diagnostics["good"] = len(good)
            diagnostics["ratio"] = good_ratio
        if self.score_mode == "good_matches":
            return float(good_ratio)

        inliers = 0
        if len(good) >= max(4, self.min_inliers_for_homography):
            pts_a = np.float32([kps_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_b = np.float32([kps_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            transform, mask = cv2.estimateAffinePartial2D(
                pts_a,
                pts_b,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.ransac_reproj_thresh,
                maxIters=500,
                confidence=0.95,
            )
            if mask is not None:
                inliers = int(mask.ravel().sum())
                if diagnostics is not None:
                    diagnostics["inliers"] = inliers
                    diagnostics["unique_targets"] = len(
                        {good[i].trainIdx for i in np.flatnonzero(mask)}
                    )
                    if transform is not None:
                        diagnostics["scale"] = float(np.linalg.norm(transform[:, 0]))
                        diagnostics["rotation"] = float(
                            np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
                        )
                        center = (self.resize_for_matching - 1) / 2
                        projected = transform @ np.array([center, center, 1.0])
                        diagnostics["center_shift"] = float(np.linalg.norm(projected - center))
                        if inliers:
                            targets = pts_b[mask.ravel().astype(bool), 0]
                            diagnostics["span"] = float(np.linalg.norm(np.ptp(targets, axis=0)))

        inlier_ratio = inliers / denom
        if self.score_mode == "inliers":
            return float(inlier_ratio)
        # Combined smooth score prevents zero ties at low feature counts
        return float(
            0.65 * (inliers / max(1, len(good)) if good else 0.0) * min(1.0, inliers / 12.0)
            + 0.35 * good_ratio
        )

    def match(self, path_or_img_a, path_or_img_b) -> float:
        return self.match_features(self.extract(path_or_img_a), self.extract(path_or_img_b))
