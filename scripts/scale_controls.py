"""E02-H/I and E03. Run with python -m scripts.scale_controls from the repository root."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from scripts.scale_pilot import native_canvas
from sklearn.metrics import roc_curve

from latent_fingerprint_core.data.preprocessing import enhance_gabor
from latent_fingerprint_core.data.roi import ridge_roi, select_centers
from latent_fingerprint_core.evaluation.metrics import compute_eer, compute_verification_metrics
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.models.minutiae import (
    CrossingNumberMinutiaeExtractor,
    LocalStarMinutiaeMatcher,
)
from latent_fingerprint_core.utils.io import load_grayscale_image


def point_counts(xy: np.ndarray, shape: tuple[int, int], size: int) -> tuple[int, int, int]:
    """Count all, edge (including padding), and outside-image points."""
    h, w = shape
    x, y = np.asarray(xy).reshape(-1, 2).T
    x = x - (size - w) // 2
    y = y - (size - h) // 2
    outside = (x < 0) | (x >= w) | (y < 0) | (y >= h)
    edge = (x < 8) | (x >= w - 8) | (y < 8) | (y >= h - 8)
    return len(x), int(edge.sum()), int(outside.sum())


def check_reference(reference: Path, pairs: pd.DataFrame, scores: np.ndarray) -> None:
    old = pd.read_csv(reference, converters={"score": float})
    if not old[["pair_id", "label"]].equals(pairs[["pair_id", "label"]]):
        raise ValueError("D reference alignment mismatch")
    np.testing.assert_allclose(old.score, scores, rtol=0, atol=1e-12)


def translate_points(
    points: list[cv2.KeyPoint], shape: tuple[int, int], size: int
) -> list[cv2.KeyPoint]:
    """Move native coordinates into a centered canvas, preserving detector metadata."""
    h, w = shape
    if max(shape) > size:
        raise ValueError("source exceeds canvas")
    dx, dy = (size - w) // 2, (size - h) // 2
    return [
        cv2.KeyPoint(p.pt[0] + dx, p.pt[1] + dy, p.size, p.angle, p.response, p.octave, p.class_id)
        for p in points
    ]


def roi_features(
    img: np.ndarray, matcher: ClassicalLocalMatcher, size: int, arm: str
) -> tuple[tuple[list, np.ndarray | None], float, int]:
    """E03 variants share the same detector, descriptor budget and downstream matcher."""
    if arm not in {"D", "A", "B", "V", "C", "AB", "BC", "D1", "N", "T", "F"}:
        raise ValueError("unknown E03 arm")
    if "B" in arm or arm in {"D1", "N", "T", "F"}:
        equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
        if arm in {"D1", "N", "T", "F"}:
            enhanced = enhance_gabor(equalized, num_orientations=8, ksize=11, sigma=2.5, lambd=6.5)
            if arm in {"N", "T"}:
                points, desc = matcher.extract_enhanced(enhanced)
                if arm == "T":
                    points = translate_points(points, img.shape, size)
                return (points, desc), 1.0, len(points)
            feat = matcher.extract_enhanced(native_canvas(enhanced, size))
            if arm == "D1":
                return feat, 1.0, len(feat[0])
        else:
            feat = matcher.extract_equalized(native_canvas(equalized, size))
    else:
        feat = matcher.extract(native_canvas(img, size))
    points, desc = feat
    if arm in {"D", "B"}:
        return feat, 1.0, len(points)
    if arm in {"A", "AB", "F"}:
        mask = np.ones(img.shape, dtype=bool)
    else:
        mask = ridge_roi(img, None if arm == "V" else 0.35)
    keep = select_centers(np.array([pt.pt for pt in points]), mask, size)
    selected = [points[i] for i in np.flatnonzero(keep)]
    return (selected, desc[keep] if desc is not None else None), float(mask.mean()), len(points)


def evaluate(
    images: dict,
    pairs: pd.DataFrame,
    size: int,
    method: str,
    cap: int,
    pool: ThreadPoolExecutor,
    arm: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    if method == "sift":
        matcher = ClassicalLocalMatcher(resize_for_matching=size, max_features=cap, use_gabor=True)
        match = matcher.match_features
    else:
        extractor = CrossingNumberMinutiaeExtractor(image_size=size, max_minutiae=cap)
        matcher = LocalStarMinutiaeMatcher()
        match = matcher.match_prepared

    def extract(img):
        extra = ()
        if method == "sift":
            if arm is None:
                feat = matcher.extract(native_canvas(img, size))
            else:
                feat, coverage, raw = roi_features(img, matcher, size, arm)
                extra = (coverage, raw)
            xy = np.array([pt.pt for pt in feat[0]])
        else:
            feat = matcher.prepare(extractor.extract(native_canvas(img, size)))
            xy = feat[0].xy
        if arm == "N":
            h, w = img.shape
            xy = xy.reshape(-1, 2) + np.array([(size - w) // 2, (size - h) // 2])
        return feat, point_counts(xy, img.shape, size) + extra

    start = perf_counter()
    features, counts = zip(*pool.map(extract, images.values()), strict=True)
    cache = dict(zip(images, features, strict=True))
    columns = ["points", "edge", "outside"]
    if arm:
        columns.extend(["coverage", "detected"])
    stats = pd.DataFrame(counts, index=list(images), columns=columns)
    mid = perf_counter()
    scores = np.array(
        list(
            pool.map(
                match,
                map(cache.__getitem__, pairs.sample_a),
                map(cache.__getitem__, pairs.sample_b),
            )
        )
    )
    end = perf_counter()
    if not np.isfinite(scores).all() or not stats.points.sum():
        raise ValueError("invalid scores or empty features")
    far, _, _ = roc_curve(pairs.label, scores, drop_intermediate=False)
    actual = far[far <= 0.01][-1]
    metrics = compute_verification_metrics(pairs.label, scores)
    if arm:
        metrics.update(
            coverage=stats.coverage.mean(),
            retained=stats.points.sum() / stats.detected.sum(),
            insufficient=int((stats.points < 2).sum()),
        )
    metrics.update(
        extract_s=mid - start,
        match_s=end - mid,
        points=stats.points.mean(),
        capped=int((stats.points >= cap).sum()),
        empty=int((stats.points == 0).sum()),
        edge=stats.edge.sum() / stats.points.sum(),
        outside=stats.outside.sum() / stats.points.sum(),
        false_accepts=round(actual * metrics["n_neg"]),
        far=actual,
    )
    return scores, stats, metrics


def run(root: Path, ref: Path, out: Path, experiment: str, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=False)
    hashes = {
        name: sha
        for sha, name in (
            line.split("  ", 1) for line in (root / "checksums.txt").read_text().splitlines()
        )
    }
    domains = ["uareu"] if experiment == "H" else ["uareu", "crossmatch"]
    files = ["manifest.csv", "pixels.json", *(f"pilot/{d}_pairs.csv" for d in domains)]
    for name in files:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"changed input {name}")
    (out / "inputs.json").write_text(json.dumps({name: hashes[name] for name in files}, indent=2))
    pixels = json.loads((root / "pixels.json").read_text())
    meta = pd.read_csv(root / "manifest.csv", dtype=str).set_index("sample_id")
    if not meta.index.is_unique:
        raise ValueError("duplicate sample ID")
    cv2.setNumThreads(1)
    rows = []
    sensitivity = []
    with ThreadPoolExecutor(workers) as pool:
        for domain in domains:
            m = meta[meta.dataset == domain]
            pairs = pd.read_csv(root / "pilot" / f"{domain}_pairs.csv")
            if not pairs.pair_id.is_unique or pairs.label.value_counts().to_dict() != {
                0: 1092,
                1: 1092,
            }:
                raise ValueError("unexpected pilot pairs")
            images = dict(zip(m.index, pool.map(load_grayscale_image, m.path), strict=True))
            if any(
                hashlib.sha256(img.tobytes()).hexdigest() != pixels[k] for k, img in images.items()
            ):
                raise ValueError("pixel digest mismatch")
            a, b = [pairs[col].map(m.raw_subject_id) for col in ("sample_a", "sample_b")]
            if a.isna().any() or b.isna().any() or len(m) != 312 or m.raw_subject_id.nunique() != 7:
                raise ValueError("unexpected cohort")
            if experiment == "D4":
                sizes = (512, 357) if domain == "uareu" else (512,)
                arms = [(512, "sift", 800, "N")]
                arms.extend((s, "sift", 800, arm) for s in sizes for arm in ("T", "D1", "F"))
            elif experiment == "D1":
                sizes = (512, 357) if domain == "uareu" else (512,)
                arms = [(s, "sift", 800, arm) for s in sizes for arm in ("B", "D1")]
            elif experiment == "E03":
                arms = [(512, "sift", 800, arm) for arm in ("D", "A", "B", "V", "C", "AB", "BC")]
                if domain == "uareu":
                    arms.extend([(357, "sift", 800, "D"), (357, "sift", 800, "B")])
            elif experiment == "H":
                arms = [
                    (size, method, cap, None)
                    for size in (512, 357, 384)
                    for method, cap in (("sift", 800), ("minutiae_cn", 80))
                ]
            else:
                arms = [(512, "minutiae_cn", cap, None) for cap in (80, 160)]
            for size, method, cap, arm in arms:
                name = f"{domain}_{method}_{size}_{cap}"
                if arm:
                    name += f"_{arm}"
                scores, stats, metrics = evaluate(images, pairs, size, method, cap, pool, arm)
                if (experiment, arm) in {("D1", "B"), ("D4", "D1")}:
                    check_reference(ref / f"{name}_scores.csv", pairs, scores)
                if size == 512 and cap in (80, 800) and arm in (None, "D"):
                    check_reference(ref / f"{method}_{domain}.csv", pairs, scores)
                stats.to_csv(out / f"{name}_features.csv", index_label="sample_id")
                pairs[["pair_id", "label"]].assign(score=scores).to_csv(
                    out / f"{name}_scores.csv", index=False
                )
                for i, person in enumerate(sorted(m.raw_subject_id.unique())):
                    keep = (a != person) & (b != person)
                    sensitivity.append(
                        {
                            "arm": name,
                            "excluded": i,
                            "eer": compute_eer(pairs.label[keep], scores[keep])[0],
                        }
                    )
                rows.append({"arm": name, **metrics})
                print(name, metrics["eer"], flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["H", "I", "E03", "D1", "D4"])
    for arg in ("root", "ref", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.root, args.ref, args.out, args.experiment, args.workers)
