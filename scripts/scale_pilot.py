"""E02 exploratory scale ablation. Never infer identity from the scores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from latent_fingerprint_core.evaluation.metrics import compute_verification_metrics
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.models.minutiae import (
    CrossingNumberMinutiaeExtractor,
    LocalStarMinutiaeMatcher,
)
from latent_fingerprint_core.utils.io import load_grayscale_image


def native_canvas(img, size):
    h, w = img.shape
    if max(h, w) > size:
        raise ValueError("cropping prohibited")
    y, x = (size - h) // 2, (size - w) // 2
    out = np.full((size, size), 255, np.uint8)
    out[y : y + h, x : x + w] = img
    return out


def run(root, out, arm, workers):
    out.mkdir(parents=True, exist_ok=False)
    size = {"A": 256, "B": 384, "C": 512, "D": 512}[arm]
    cv2.setNumThreads(1)
    pairs = {
        name: pd.read_csv(root / "pilot" / f"{name}_pairs.csv")
        for name in ("crossmatch", "uareu", "cross_sensor_cm_uu")
    }
    meta = pd.read_csv(root / "manifest.csv", dtype=str)
    meta = meta[meta.dataset.isin(["crossmatch", "uareu"])].set_index("sample_id")

    def load(path):
        img = load_grayscale_image(path)
        return native_canvas(img, size) if arm == "D" else img

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        images = dict(zip(meta.index, pool.map(load, meta.path), strict=True))
        for method in ["sift", "minutiae_cn"]:
            start = perf_counter()
            if method == "sift":
                obj = ClassicalLocalMatcher(
                    resize_for_matching=size, max_features=800, use_gabor=True
                )
                extract = obj.extract
                match = obj.match_features
            else:
                ext = CrossingNumberMinutiaeExtractor(image_size=size)
                obj = LocalStarMinutiaeMatcher()

                def extract(img, obj=obj, ext=ext):
                    return obj.prepare(ext.extract(img))

                match = obj.match_prepared
            cache = dict(zip(images, pool.map(extract, images.values()), strict=True))
            elapsed = perf_counter() - start
            counts = [len(v[0]) if method == "sift" else len(v[0].xy) for v in cache.values()]
            meta[method] = counts
            for name, f in pairs.items():
                start = perf_counter()
                scores = np.array(
                    list(
                        pool.map(
                            match,
                            map(cache.__getitem__, f.sample_a),
                            map(cache.__getitem__, f.sample_b),
                        )
                    )
                )
                if not np.isfinite(scores).all() or not f.pair_id.is_unique:
                    raise ValueError("invalid scores or duplicate pair_id")
                result = compute_verification_metrics(f.label, scores)
                rows.append(
                    dict(
                        arm=arm,
                        method=method,
                        protocol=name,
                        extract_seconds=elapsed,
                        match_seconds=perf_counter() - start,
                        **result,
                    )
                )
                f[["pair_id", "label"]].assign(score=scores).to_csv(
                    out / f"{method}_{name}.csv", index=False
                )
                print(arm, method, name, round(result["eer"], 4), flush=True)
    meta[["dataset", "sift", "minutiae_cn"]].to_csv(out / "features.csv")
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for arm in args.arms:
        run(args.root, args.out.with_name(args.out.name + "-" + arm), arm, args.workers)
