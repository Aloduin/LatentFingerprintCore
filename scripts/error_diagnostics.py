"""E03-D5. Reproduce A/V scores, trace geometric matches and audit threshold transfer."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scripts.audit_protocols import digest, read
from scripts.scale_controls import check_reference, roi_features

from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.utils.io import load_grayscale_image


def cutoff(negatives: np.ndarray) -> float:
    """Accept strictly above this score to allow at most floor(N/100) false accepts."""
    if not len(negatives) or not np.isfinite(negatives).all():
        raise ValueError("missing or invalid negatives")
    return float(np.sort(negatives)[::-1][len(negatives) // 100])


def decisions(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    accept = s > t
    return {
        "cut": t,
        "fa": int(accept[~y].sum()),
        "tp": int(accept[y].sum()),
        "far": accept[~y].mean(),
        "tar": accept[y].mean(),
    }


def subject_folds(a: np.ndarray, b: np.ndarray):
    """Yield subject-disjoint calibration and test pair masks."""
    for held in combinations(np.union1d(a, b), 2):
        i, j = np.isin(a, held), np.isin(b, held)
        yield ~i & ~j, i & j


def trace(imgs: dict, pairs: pd.DataFrame, arm: str, pool: ThreadPoolExecutor) -> pd.DataFrame:
    matcher = ClassicalLocalMatcher(max_features=800, resize_for_matching=512, use_gabor=True)
    features = dict(
        zip(
            imgs,
            pool.map(lambda img: roi_features(img, matcher, 512, arm)[0], imgs.values()),
            strict=True,
        )
    )

    def score(a, b):
        info = {}
        info["score"] = matcher.match_features(features[a], features[b], diagnostics=info)
        return info

    return pd.DataFrame(pool.map(score, pairs.sample_a, pairs.sample_b))


def run(root: Path, ref: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    files = json.loads((ref / "inputs.json").read_text())
    hashes = {}
    for name in (
        "manifest.csv",
        "pixels.json",
        "pilot/uareu_pairs.csv",
        "pilot/crossmatch_pairs.csv",
    ):
        hashes[name] = digest(root / name)
        if hashes[name] != files[name]:
            raise ValueError("input mismatch")
    pixels = json.loads((root / "pixels.json").read_text())
    meta = read(root / "manifest.csv").set_index("sample_id")
    results, folds = [], []
    with ThreadPoolExecutor(8) as pool:
        for domain in ("uareu", "crossmatch"):
            m = meta[meta.dataset == domain]
            imgs = dict(zip(m.index, pool.map(load_grayscale_image, m.path), strict=True))
            if len(imgs) != 312 or any(
                hashlib.sha256(im.tobytes()).hexdigest() != pixels[k] for k, im in imgs.items()
            ):
                raise ValueError("image mismatch")
            f = pd.read_csv(root / "pilot" / f"{domain}_pairs.csv")
            if not f.pair_id.is_unique or f.label.value_counts().to_dict() != {0: 1092, 1: 1092}:
                raise ValueError("pilot mismatch")
            y = f.label.to_numpy(dtype=bool)
            a, b = [m.loc[f[c], "raw_subject_id"].to_numpy() for c in ("sample_a", "sample_b")]
            data = f[["pair_id", "label", "pair_type"]].copy()
            data["same_subject"] = a == b
            data["same_region"] = (
                m.loc[f.sample_a, "region"].to_numpy() == m.loc[f.sample_b, "region"].to_numpy()
            )
            for arm in ("A", "V"):
                details = trace(imgs, f, arm, pool)
                s = details.score.to_numpy()
                path = ref / f"{domain}_{arm}_scores.csv"
                check_reference(path, f, s)
                hashes[path.name] = digest(path)
                t = cutoff(s[~y])
                if arm == "A":
                    anchor = t
                else:
                    results.append({"domain": domain, "arm": "V_at_A", **decisions(y, s, anchor)})
                results.append({"domain": domain, "arm": arm, **decisions(y, s, t)})
                data = data.join(details.add_prefix(arm + "_"))
                data[arm + "_accept"] = s > t
                for i, (cal, test) in enumerate(subject_folds(a, b)):
                    tc = cutoff(s[cal & ~y])
                    folds.append(
                        {
                            "domain": domain,
                            "arm": arm,
                            "fold": i,
                            "cal_neg": int((cal & ~y).sum()),
                            "test_neg": int((test & ~y).sum()),
                            "test_pos": int((test & y).sum()),
                            **decisions(y[test], s[test], tc),
                        }
                    )
            data.to_csv(out / f"{domain}_errors.csv", index=False)
            print(domain, results[-3:], flush=True)
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "ref", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.ref, args.out)
