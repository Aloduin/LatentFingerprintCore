"""Embedding extraction (with optional rotation TTA) and similarity computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from latent_fingerprint_core.data.dataset import FingerprintImageDataset
from latent_fingerprint_core.data.preprocessing import PreprocessConfig


@torch.inference_mode()
def compute_embeddings(
    model: nn.Module,
    sample_ids: list[str],
    paths: list[str],
    preprocess_cfg: PreprocessConfig,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 4,
    rotations: tuple[float, ...] = (0.0,),
) -> dict[str, np.ndarray]:
    """Compute L2-normalized embeddings averaged over optional rotation TTA angles."""
    model.eval()
    # Deduplicate by sample_id to avoid redundant forward passes
    seen: dict[str, str] = {}
    for sid, p in zip(sample_ids, paths):
        seen[sid] = p
    uniq_ids = list(seen.keys())
    uniq_paths = [seen[s] for s in uniq_ids]

    acc: np.ndarray | None = None
    for angle in rotations:
        ds = FingerprintImageDataset(uniq_ids, uniq_paths, preprocess_cfg, rotation_deg=angle)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        chunks = []
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                emb = model(imgs, normalize=True)
            chunks.append(emb.float().cpu().numpy())
        mat = np.concatenate(chunks, axis=0)
        acc = mat if acc is None else (acc + mat)

    assert acc is not None
    t = F.normalize(torch.from_numpy(acc), p=2, dim=1).numpy()
    return {sid: t[i] for i, sid in enumerate(uniq_ids)}


def score_pairs_from_embeddings(pairs_df: pd.DataFrame, emb_map: dict[str, np.ndarray]) -> np.ndarray:
    """Fast vectorized cosine similarity for a verification pairs DataFrame."""
    ea = np.stack([emb_map[s] for s in pairs_df["sample_a"].tolist()], axis=0)
    eb = np.stack([emb_map[s] for s in pairs_df["sample_b"].tolist()], axis=0)
    return np.sum(ea * eb, axis=1).astype(np.float64)


def score_matrix_from_embeddings(
    probes_df: pd.DataFrame,
    gallery_df: pd.DataFrame,
    emb_map: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute (n_probes, n_gallery) cosine similarity matrix for 1:N identification."""
    ep = np.stack([emb_map[s] for s in probes_df["sample_id"].tolist()], axis=0)
    eg = np.stack([emb_map[s] for s in gallery_df["sample_id"].tolist()], axis=0)
    return (ep @ eg.T).astype(np.float64)
