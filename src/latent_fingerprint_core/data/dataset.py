"""PyTorch datasets with latent-fingerprint-oriented augmentations."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from latent_fingerprint_core.data.preprocessing import PreprocessConfig, preprocess_image


def build_latent_augmentation(
    img: np.ndarray,
    rng: random.Random,
    aug_prob: float = 0.65,
    max_rotation_deg: float = 35.0,
    allow_full_rotation_prob: float = 0.15,
) -> np.ndarray:
    """Apply realistic degradations mimicking partial / noisy / distorted latent prints."""
    out = img.copy()
    h, w = out.shape[:2]

    # 1. Rotation + slight scale/translation (always helpful for fingerprint matching)
    if rng.random() < 0.85:
        if rng.random() < allow_full_rotation_prob:
            angle = rng.uniform(-180.0, 180.0)
        else:
            angle = rng.uniform(-max_rotation_deg, max_rotation_deg)
        scale = rng.uniform(0.88, 1.12)
        tx = rng.uniform(-0.08, 0.08) * w
        ty = rng.uniform(-0.08, 0.08) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(
            out,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    if rng.random() > aug_prob:
        return out

    # 2. Brightness / contrast fade (low-contrast latent ridge lift)
    if rng.random() < 0.5:
        alpha = rng.uniform(0.55, 1.35)
        beta = rng.uniform(-25.0, 35.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. Gaussian blur (smudged ridges)
    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), sigmaX=rng.uniform(0.4, 1.2))

    # 4. Gaussian noise (sensor / surface background texture)
    if rng.random() < 0.45:
        sigma = rng.uniform(3.0, 16.0)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5. Random partial occlusion / obliteration (mimics Zcut / Obl / partial latent lift)
    if rng.random() < 0.45:
        n_blobs = rng.randint(1, 3)
        for _ in range(n_blobs):
            bw = rng.randint(max(6, w // 10), max(10, w // 3))
            bh = rng.randint(max(6, h // 10), max(10, h // 3))
            x0 = rng.randint(0, max(0, w - bw))
            y0 = rng.randint(0, max(0, h - bh))
            fill = rng.choice([255, 220, 128, int(out.mean())])
            out[y0 : y0 + bh, x0 : x0 + bw] = fill

    # 6. Mild affine shear (non-linear skin elasticity approximation)
    if rng.random() < 0.30:
        sh = rng.uniform(-0.10, 0.10)
        M = np.float32([[1.0, sh, -0.5 * sh * h], [0.0, 1.0, 0.0]])
        out = cv2.warpAffine(
            out,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    return out


def _to_3ch_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert uint8 grayscale (H,W) -> float32 normalized tensor (3,H,W)."""
    f = img.astype(np.float32) / 255.0
    f = (f - 0.5) / 0.5
    return torch.from_numpy(f).unsqueeze(0).repeat(3, 1, 1)


class FingerprintTrainDataset(Dataset):
    """Training dataset returning `(image_tensor, class_index)` for identity_uid classification."""

    def __init__(
        self,
        df: pd.DataFrame,
        preprocess_cfg: PreprocessConfig,
        label_map: dict[str, int] | None = None,
        augment: bool = True,
        latent_aug_prob: float = 0.65,
        max_rotation_deg: float = 35.0,
        allow_full_rotation_prob: float = 0.15,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.paths = self.df["path"].tolist()
        self.uids = self.df["identity_uid"].tolist()
        if label_map is None:
            unique_uids = sorted(set(self.uids))
            label_map = {u: i for i, u in enumerate(unique_uids)}
        self.label_map = label_map
        self.labels = [label_map[u] for u in self.uids]
        self.num_classes = len(label_map)
        self.preprocess_cfg = preprocess_cfg
        self.augment = augment
        self.latent_aug_prob = latent_aug_prob
        self.max_rotation_deg = max_rotation_deg
        self.allow_full_rotation_prob = allow_full_rotation_prob

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = preprocess_image(self.paths[idx], self.preprocess_cfg)
        if self.augment:
            rng = random.Random()
            img = build_latent_augmentation(
                img,
                rng=rng,
                aug_prob=self.latent_aug_prob,
                max_rotation_deg=self.max_rotation_deg,
                allow_full_rotation_prob=self.allow_full_rotation_prob,
            )
        return _to_3ch_tensor(img), self.labels[idx]


class FingerprintImageDataset(Dataset):
    """Inference dataset returning `(image_tensor, sample_id)` with optional rotation angle."""

    def __init__(
        self,
        sample_ids: list[str],
        paths: list[str],
        preprocess_cfg: PreprocessConfig,
        rotation_deg: float = 0.0,
    ) -> None:
        self.sample_ids = list(sample_ids)
        self.paths = list(paths)
        self.preprocess_cfg = preprocess_cfg
        self.rotation_deg = float(rotation_deg)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        img = preprocess_image(self.paths[idx], self.preprocess_cfg)
        if abs(self.rotation_deg) > 1e-3:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), self.rotation_deg, 1.0)
            img = cv2.warpAffine(
                img,
                M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
        return _to_3ch_tensor(img), self.sample_ids[idx]


class FingerprintPairDataset(Dataset):
    """Lightweight container for pair iteration."""

    def __init__(self, pairs_df: pd.DataFrame, preprocess_cfg: PreprocessConfig) -> None:
        self.pairs_df = pairs_df.reset_index(drop=True)
        self.preprocess_cfg = preprocess_cfg

    def __len__(self) -> int:
        return len(self.pairs_df)

    def __getitem__(self, idx: int) -> dict:
        row = self.pairs_df.iloc[idx]
        img_a = preprocess_image(row["path_a"], self.preprocess_cfg)
        img_b = preprocess_image(row["path_b"], self.preprocess_cfg)
        return {
            "pair_id": int(row["pair_id"]),
            "img_a": img_a,
            "img_b": img_b,
            "label": int(row["label"]),
        }
