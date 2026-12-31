"""Core biometric verification (1:1) and identification (1:N) metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return `(eer, threshold)` using linear interpolation on FPR and FNR."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    idx = int(np.searchsorted(diff, 0))
    # Linear interpolation around crossing if possible
    if idx > 0 and diff[idx] * diff[idx - 1] < 0:
        d0, d1 = diff[idx - 1], diff[idx]
        alpha = -d0 / (d1 - d0)
        eer = float(fpr[idx - 1] + alpha * (fpr[idx] - fpr[idx - 1]))
        # Tied scores may require randomization. Report the closest observed operating point.
        thr = float(thresholds[idx - 1] if alpha < 0.5 and idx > 1 else thresholds[idx])
    else:
        eer = float(0.5 * (fpr[idx] + fnr[idx]))
        thr = float(thresholds[idx])
    return eer, thr


def compute_tar_at_far(
    labels: np.ndarray,
    scores: np.ndarray,
    far_targets: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4),
) -> dict[str, float]:
    """Compute True Accept Rate at target False Accept Rates."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return {f"TAR@FAR={t:.0e}": float("nan") for t in far_targets}
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    result: dict[str, float] = {}
    for target in far_targets:
        valid = np.where(fpr <= target)[0]
        result[f"TAR@FAR={target:.0e}"] = float(tpr[valid[-1]]) if len(valid) > 0 else 0.0
    return result


def compute_verification_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute standard 1:1 verification summary dict."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    n = len(labels)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pairs": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "eer": float("nan"),
            "auc": float("nan"),
        }
    eer, eer_thr = compute_eer(labels, scores)
    auc = float(roc_auc_score(labels, scores))
    tars = compute_tar_at_far(labels, scores)
    out = {
        "n_pairs": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "eer": eer,
        "eer_threshold": eer_thr,
        "auc": auc,
    }
    out.update(tars)
    return out


def compute_cmc(
    score_matrix: np.ndarray,
    probe_uids: np.ndarray,
    gallery_uids: np.ndarray,
    ranks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute closed-set 1:N CMC Rank-K accuracies from (n_probes, n_gallery) similarity matrix."""
    n_probes, n_gallery = score_matrix.shape
    if n_probes == 0 or n_gallery == 0:
        return {f"rank_{r}": float("nan") for r in ranks}
    order = np.argsort(-score_matrix, axis=1)
    ranked_uids = gallery_uids[order]
    matches = ranked_uids == probe_uids[:, None]
    result: dict[str, float] = {"n_probes": int(n_probes), "n_gallery": int(n_gallery)}
    for r in ranks:
        k = min(r, n_gallery)
        result[f"rank_{r}"] = float(matches[:, :k].any(axis=1).mean())
    return result
