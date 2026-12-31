"""E03-D3 matched-count controls. Run as python -m scripts.roi_random."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from scripts.audit_protocols import COLUMNS, audit_pairs, digest, enumerate_pairs, pilot, read
from scripts.scale_controls import check_reference
from scripts.scale_pilot import native_canvas
from sklearn.metrics import roc_curve

from latent_fingerprint_core.data.roi import ridge_roi, select_centers
from latent_fingerprint_core.evaluation.metrics import compute_eer, compute_verification_metrics
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.utils.io import load_grayscale_image


def sample_indices(pool: np.ndarray, n: int, sid: str, seed: int) -> np.ndarray:
    """Reproducible per-image draw regardless of scheduling or manifest ordering."""
    entropy = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8], "little")
    rng = np.random.default_rng([seed, entropy])
    return np.sort(rng.choice(pool, n, replace=False))


def run(root: Path, ref: Path, out: Path, archive: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    hashes = json.loads((ref / "inputs.json").read_text())
    for name, sha in hashes.items():
        if digest(root / name) != sha:
            raise ValueError(f"input mismatch: {name}")
    if digest(archive) != json.loads((root / "audit.json").read_text())["source"][archive.name]:
        raise ValueError("archive manifest changed")
    meta = read(root / "manifest.csv")
    pixels = json.loads((root / "pixels.json").read_text())
    full = read(archive)
    subjects = meta[meta.dataset == "crossmatch"].raw_subject_id
    extra = full[(full.dataset == "crossmatch") & ~full.raw_subject_id.isin(subjects)].sort_values(
        "sample_id"
    )
    if extra.raw_subject_id.nunique() != 2 or len(extra) != 96:
        raise ValueError("unexpected supplementary cohort")
    path = out / "extra_pairs.csv"
    pilot(pd.DataFrame(enumerate_pairs(extra.itertuples()), columns=COLUMNS)).to_csv(
        path, index=False
    )
    hashes["extra_pairs.csv"] = digest(path)
    hashes[archive.name] = digest(archive)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2))
    rows, loo = [], []
    matcher = ClassicalLocalMatcher(resize_for_matching=512, max_features=800, use_gabor=True)

    def extract(r):
        img = load_grayscale_image(r.path)
        if hashlib.sha256(img.tobytes()).hexdigest() != pixels[r.sample_id]:
            raise ValueError("pixel mismatch")
        points, desc = matcher.extract(native_canvas(img, 512))
        xy = np.array([p.pt for p in points])
        indices = {
            "D": np.arange(len(points)),
            "A": np.flatnonzero(select_centers(xy, np.ones(img.shape, bool), 512)),
            "V": np.flatnonzero(select_centers(xy, ridge_roi(img), 512)),
        }
        return points, desc, indices

    with ThreadPoolExecutor(8) as pool:
        for domain in ("uareu", "crossmatch", "extra"):
            m = extra if domain == "extra" else meta[meta.dataset == domain]
            f = pd.read_csv(path if domain == "extra" else root / "pilot" / f"{domain}_pairs.csv")
            samples = {r.sample_id: r for r in m.itertuples()}
            audit = audit_pairs(f, samples, False)
            if audit["unique"] != len(f) or len(f) != (672 if domain == "extra" else 2184):
                raise ValueError("unexpected pair set")
            people = m.set_index("sample_id").raw_subject_id
            a, b = [f[col].map(people) for col in ("sample_a", "sample_b")]
            cache = dict(zip(samples, pool.map(extract, samples.values()), strict=True))
            counts = pd.DataFrame(
                {sid: {k: len(x) for k, x in idx.items()} for sid, (_, _, idx) in cache.items()}
            ).T
            counts.to_csv(out / f"{domain}_counts.csv", index_label="sample_id")
            arms = [("D", None), ("A", None), ("V", None)] + [
                (k, i) for k in ("R", "RA") for i in range(10)
            ]
            for arm, seed in arms:
                start = perf_counter()
                name = f"{domain}_{arm}" + ("" if seed is None else str(seed))
                selected = {}
                for sid, (pts, desc, idx) in cache.items():
                    if seed is None:
                        ids = idx[arm]
                    else:
                        ids = sample_indices(
                            idx["D" if arm == "R" else "A"], len(idx["V"]), sid, seed
                        )
                        if len(ids) != len(idx["V"]):
                            raise ValueError("feature count mismatch")
                    selected[sid] = ([pts[i] for i in ids], desc[ids] if desc is not None else None)
                scores = np.array(
                    list(
                        pool.map(
                            matcher.match_features,
                            map(selected.__getitem__, f.sample_a),
                            map(selected.__getitem__, f.sample_b),
                        )
                    )
                )
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite score")
                if seed is None and domain != "extra":
                    check_reference(ref / f"{domain}_sift_512_800_{arm}_scores.csv", f, scores)
                f[["pair_id", "label"]].assign(score=scores).to_csv(
                    out / f"{name}_scores.csv", index=False
                )
                metrics = compute_verification_metrics(f.label, scores)
                far = roc_curve(f.label, scores, drop_intermediate=False)[0]
                rows.append(
                    {
                        "arm": name,
                        "seconds": perf_counter() - start,
                        "far": far[far <= 0.01][-1],
                        **metrics,
                    }
                )
                if domain != "extra":
                    for j, person in enumerate(sorted(people.unique())):
                        keep = (a != person) & (b != person)
                        loo.append(
                            {
                                "arm": name,
                                "excluded": j,
                                "eer": compute_eer(f.label[keep], scores[keep])[0],
                            }
                        )
                if seed in (None, 9):
                    print(name, metrics["eer"], flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(loo).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "ref", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--archive", type=Path, default=Path("outputs/datasets/archive_extra_manifest.csv")
    )
    args = p.parse_args()
    run(args.root, args.ref, args.out, args.archive)
