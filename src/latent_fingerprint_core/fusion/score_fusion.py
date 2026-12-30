"""Score-level calibration and weighted fusion across Global / Minutiae / Classical matchers."""

from __future__ import annotations

import itertools

import numpy as np

from latent_fingerprint_core.evaluation.metrics import compute_eer


def normalize_scores(
    scores: np.ndarray,
    method: str = "zscore",
    ref_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize scores using statistics fitted on `ref_scores` (or `scores` if None)."""
    s = np.asarray(scores, dtype=np.float64)
    ref = s if ref_scores is None else np.asarray(ref_scores, dtype=np.float64)
    key = method.lower()
    if key == "none":
        return s.copy()
    if key == "zscore":
        return (s - ref.mean()) / (ref.std() + 1e-8)
    if key == "minmax":
        lo, hi = ref.min(), ref.max()
        return (s - lo) / (hi - lo + 1e-8)
    raise ValueError(f"Unknown normalization method: {method}")


def fuse_scores(score_dict: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total_w = sum(weights.get(k, 0.0) for k in score_dict)
    if total_w <= 0:
        raise ValueError("Fusion weights must sum to a positive value.")
    out = None
    for k, arr in score_dict.items():
        w = weights.get(k, 0.0) / total_w
        if w == 0.0:
            continue
        term = w * np.asarray(arr, dtype=np.float64)
        out = term if out is None else (out + term)
    assert out is not None
    return out


def tune_weights_grid(
    labels: np.ndarray,
    score_dict: dict[str, np.ndarray],
    step: float = 0.05,
) -> tuple[dict[str, float], float]:
    """Simple simplex grid search minimizing EER on validation scores."""
    keys = list(score_dict.keys())
    if len(keys) == 1:
        eer, _ = compute_eer(labels, score_dict[keys[0]])
        return {keys[0]: 1.0}, eer

    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    best_w = {k: 1.0 / len(keys) for k in keys}
    best_eer = float("inf")
    for combo in itertools.product(grid, repeat=len(keys) - 1):
        s = sum(combo)
        if s > 1.0 + 1e-9:
            continue
        last = round(1.0 - s, 4)
        w = {keys[i]: float(combo[i]) for i in range(len(keys) - 1)}
        w[keys[-1]] = float(max(0.0, last))
        fused = fuse_scores(score_dict, w)
        eer, _ = compute_eer(labels, fused)
        if eer < best_eer:
            best_eer = eer
            best_w = w
    return best_w, best_eer
