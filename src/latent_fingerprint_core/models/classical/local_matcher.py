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
        img = normalize_canvas(img, size=self.resize_for_matching, keep_aspect_ratio=True, pad_value=255)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        if self.use_gabor:
            img = enhance_gabor(img, num_orientations=8, ksize=11, sigma=2.5, lambd=6.5)
        kps, desc = self._det.detectAndCompute(img, None)
        return list(kps), desc

    def match_features(
        self,
        feat_a: tuple[list[cv2.KeyPoint], np.ndarray | None],
        feat_b: tuple[list[cv2.KeyPoint], np.ndarray | None],
    ) -> float:
        kps_a, desc_a = feat_a
        kps_b, desc_b = feat_b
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
        if self.score_mode == "good_matches":
            return float(good_ratio)

        inliers = 0
        if len(good) >= max(4, self.min_inliers_for_homography):
            pts_a = np.float32([kps_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_b = np.float32([kps_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.estimateAffinePartial2D(
                pts_a,
                pts_b,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.ransac_reproj_thresh,
                maxIters=500,
                confidence=0.95,
            )
            if mask is not None:
                inliers = int(mask.ravel().sum())

        inlier_ratio = inliers / denom
        if self.score_mode == "inliers":
            return float(inlier_ratio)
        # Combined smooth score prevents zero ties at low feature counts
        return float(0.65 * (inliers / max(1, len(good)) if good else 0.0) * min(1.0, inliers / 12.0) + 0.35 * good_ratio)

    def match(self, path_or_img_a, path_or_img_b) -> float:
        return self.match_features(self.extract(path_or_img_a), self.extract(path_or_img_b))
