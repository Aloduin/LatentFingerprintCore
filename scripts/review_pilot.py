"""Check E02 pilot alignment, calculate sensitivity and image quality proxies."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from latent_fingerprint_core.data.preprocessing import estimate_ridge_mask_and_orientation
from latent_fingerprint_core.evaluation.metrics import compute_eer, compute_verification_metrics
from latent_fingerprint_core.utils.io import load_grayscale_image


def quality(img):
    mask, _, c = estimate_ridge_mask_and_orientation(img, 9, 9)
    # Peak spatial frequency on non-overlapping foreground tiles. Diagnostic only.
    n = 64
    window = np.outer(np.hanning(n), np.hanning(n))
    axis = np.fft.fftfreq(n)
    freq = np.hypot(axis[:, None], axis)
    band = (freq >= 1 / 16) & (freq <= 1 / 5)
    periods = []
    for y in range(0, img.shape[0] - n + 1, n):
        for x in range(0, img.shape[1] - n + 1, n):
            tile = np.s_[y : y + n, x : x + n]
            if mask[tile].mean() < 0.75 or c[tile].mean() < 0.35:
                continue
            block = img[tile].astype(float)
            spectrum = np.abs(np.fft.fft2((block - block.mean()) * window))
            periods.append(1 / freq[band][spectrum[band].argmax()])
    return (
        mask.mean(),
        c[mask].mean() if mask.any() else np.nan,
        np.median(periods) if periods else np.nan,
    )


def review(root, prefix, out):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    meta = pd.read_csv(root / "manifest.csv", dtype=str).set_index("sample_id")
    m = meta[meta.dataset.isin(["crossmatch", "uareu"])].copy()
    m[["foreground", "coherence", "period"]] = [quality(load_grayscale_image(p)) for p in m.path]
    m.to_csv(out / "quality.csv")
    print(
        m.groupby("dataset")[["foreground", "coherence", "period"]].median(), m.period.isna().sum()
    )
    rows = []
    sensitivity = []
    for arm in "ABCD":
        folder = prefix.with_name(prefix.name + "-" + arm)
        features = pd.read_csv(folder / "features.csv")
        print(
            arm,
            features.groupby("dataset")[["sift", "minutiae_cn"]].mean(),
            (features[["sift", "minutiae_cn"]] == 0).sum().to_dict(),
        )
        summary = pd.read_csv(folder / "summary.csv")
        if len(summary) != 6 or summary.duplicated(["method", "protocol"]).any():
            raise ValueError("incomplete results")
        for row in summary.itertuples():
            f = pd.read_csv(root / "pilot" / f"{row.protocol}_pairs.csv")
            scores = pd.read_csv(
                folder / f"{row.method}_{row.protocol}.csv", converters={"score": float}
            )
            if (
                not scores[["pair_id", "label"]].equals(f[["pair_id", "label"]])
                or not np.isfinite(scores.score).all()
            ):
                raise ValueError("score alignment error")
            y, s = f.label.to_numpy(), scores.score.to_numpy()
            a, b = [f[col].map(m.raw_subject_id) for col in ("sample_a", "sample_b")]
            fields = {"arm": arm, "method": row.method, "protocol": row.protocol}
            for i, person in enumerate(sorted(set(a) | set(b))):
                for scope, keep in [
                    ("exclude", (a != person) & (b != person)),
                    ("include", (a == person) | (b == person)),
                ]:
                    sensitivity.append(
                        {
                            **fields,
                            "scope": scope,
                            "index": i,
                            "eer": compute_eer(y[keep], s[keep])[0],
                        }
                    )
            metrics = compute_verification_metrics(y, s)
            far, tar, _ = roc_curve(y, s, drop_intermediate=False)
            k = np.flatnonzero(far <= 0.01)[-1]
            if not np.isclose(row.eer, metrics["eer"]) or not np.isclose(
                tar[k], metrics["TAR@FAR=1e-02"]
            ):
                raise ValueError("metric mismatch")
            rows.append(
                {
                    **fields,
                    **metrics,
                    "far": far[k],
                    "false_accepts": round(far[k] * metrics["n_neg"]),
                }
            )
    pd.DataFrame(rows).to_csv(out / "verified.csv", index=False)
    detail = pd.DataFrame(sensitivity)
    detail.to_csv(out / "sensitivity.csv", index=False)
    loo = detail[detail.scope == "exclude"].pivot(
        index=["method", "protocol", "index"], columns="arm", values="eer"
    )
    print((100 * (loo.D - loo.A)).groupby(level=[0, 1]).agg(["min", "max"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "prefix", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    review(args.root, args.prefix, args.out)
