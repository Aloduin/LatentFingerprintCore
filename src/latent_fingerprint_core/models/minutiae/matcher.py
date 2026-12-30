"""Rotation- & translation-invariant Local Star minutiae matcher."""

from __future__ import annotations

import numpy as np

from latent_fingerprint_core.models.minutiae.extractor import MinutiaSet


def _angle_diff_pi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest undirected angle difference modulo pi."""
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)


def _compute_local_star_descriptors(m: MinutiaSet, k_neighbors: int = 5) -> np.ndarray:
    """Build invariant local triangle/star descriptors around each minutia.

    For each minutia i and its k nearest neighbors j, encode:
      [dist(i,j) / image_size, min_angle_diff(theta_i, theta_j) / (pi/2)]
    sorted by distance. Invariant to global rotation & translation.
    """
    n = len(m.xy)
    if n < 2:
        return np.zeros((0, k_neighbors * 2), dtype=np.float32)

    diff = m.xy[:, None, :] - m.xy[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dists, np.inf)

    k_eff = min(k_neighbors, n - 1)
    nn_idx = np.argsort(dists, axis=1)[:, :k_eff]
    descs = np.zeros((n, k_neighbors * 2), dtype=np.float32)
    norm = max(1.0, float(m.image_size))
    for i in range(n):
        js = nn_idx[i]
        d_feat = dists[i, js] / norm
        o_feat = _angle_diff_pi(m.theta[i], m.theta[js]) / (0.5 * np.pi)
        # Interleave (distance, rel_orientation)
        descs[i, : 2 * k_eff : 2] = d_feat
        descs[i, 1 : 2 * k_eff : 2] = o_feat
    return descs


class LocalStarMinutiaeMatcher:
    """Fast local-descriptor minutiae matcher with soft mutual matching & geometric consistency."""

    def __init__(
        self,
        k_neighbors: int = 5,
        dist_sigma: float = 0.08,
        angle_thresh_deg: float = 28.0,
        spatial_thresh: float = 16.0,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.dist_sigma = dist_sigma
        self.angle_thresh = np.deg2rad(angle_thresh_deg)
        self.spatial_thresh = spatial_thresh

    def prepare(self, m: MinutiaSet) -> tuple[MinutiaSet, np.ndarray]:
        return m, _compute_local_star_descriptors(m, k_neighbors=self.k_neighbors)

    def match_prepared(
        self,
        a: tuple[MinutiaSet, np.ndarray],
        b: tuple[MinutiaSet, np.ndarray],
    ) -> float:
        ma, da = a
        mb, db = b
        na, nb = len(da), len(db)
        if na < 3 or nb < 3:
            return 0.0

        # Pairwise L2 distance in descriptor space -> similarity in (0, 1]
        sq = (
            np.sum(da * da, axis=1, keepdims=True)
            + np.sum(db * db, axis=1, keepdims=True).T
            - 2.0 * (da @ db.T)
        )
        sq = np.maximum(sq, 0.0)
        sim = np.exp(-sq / (2.0 * self.dist_sigma * self.dist_sigma))

        # Soft type agreement boost
        type_eq = (ma.mtype[:, None] == mb.mtype[None, :]).astype(np.float32)
        sim *= 0.8 + 0.2 * type_eq

        # Quality weighting
        qw = np.sqrt(np.clip(ma.quality[:, None], 0.1, 1.0) * np.clip(mb.quality[None, :], 0.1, 1.0))
        sim_w = sim * qw

        # One-to-one greedy / reciprocal best-match score
        best_b = sim_w.argmax(axis=1)
        best_a = sim_w.argmax(axis=0)
        recip_mask = best_a[best_b] == np.arange(na)
        recip_idx_a = np.where(recip_mask)[0]
        if len(recip_idx_a) == 0:
            return float(np.mean(np.sort(sim.max(axis=1))[-3:]) * 0.25)

        recip_idx_b = best_b[recip_idx_a]
        local_score = float(sim[recip_idx_a, recip_idx_b].sum() / max(1, min(na, nb)))

        # Lightweight rotation/translation Hough check on reciprocal pairs
        geom_bonus = 0.0
        if len(recip_idx_a) >= 3:
            pa = ma.xy[recip_idx_a]
            pb = mb.xy[recip_idx_b]
            # Test top candidate anchors for translation consistency under median angle delta
            dtheta = (mb.theta[recip_idx_b] - ma.theta[recip_idx_a]) % np.pi
            dtheta_2 = np.exp(2j * dtheta)
            rot = 0.5 * np.angle(np.mean(dtheta_2))
            c, s = np.cos(rot), np.sin(rot)
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            pa_rot = pa @ R.T
            trans = pb - pa_rot
            # Pairwise residual count against each anchor translation
            diffs = trans[:, None, :] - trans[None, :, :]
            inlier_counts = (np.sum(diffs * diffs, axis=-1) <= self.spatial_thresh**2).sum(axis=1)
            best_inliers = int(inlier_counts.max())
            geom_bonus = min(1.0, best_inliers / max(4.0, 0.35 * min(na, nb)))

        return float(0.55 * local_score + 0.45 * geom_bonus)
