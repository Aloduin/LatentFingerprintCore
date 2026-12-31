"""Audit V1 and generate provisional E01 pair lists. Run where manifest paths resolve."""

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from latent_fingerprint_core.utils.io import load_grayscale_image

CM, UU, CROSS = "crossmatch", "uareu", "cross_sensor_cm_uu"
EXTRA = ["fingerprint_bitmaps", *(f"fvc_db{i}_b" for i in range(1, 5))]
COLUMNS = [
    "pair_id",
    "sample_a",
    "path_a",
    "sample_b",
    "path_b",
    "label",
    "pair_type",
    "difficulty",
    "alteration",
    "identity_a",
    "identity_b",
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return (row.raw_subject_id, row.region) if row.dataset in (CM, UU) else row.identity_uid


def audit_pairs(frame, samples, cross):
    check(frame.pair_id.is_unique, "duplicate pair_id")
    seen = set()
    negatives = set()
    for r in frame.itertuples():
        a, b = samples[r.sample_a], samples[r.sample_b]
        check(
            (a.dataset, b.dataset) == (CM, UU) if cross else a.dataset == b.dataset, "wrong domains"
        )
        check(
            (a.path, b.path, a.identity_uid, b.identity_uid)
            == (r.path_a, r.path_b, r.identity_a, r.identity_b),
            "metadata mismatch",
        )
        check(
            a.sample_id != b.sample_id and int(r.label) == int(key(a) == key(b)),
            "self pair or wrong label",
        )
        pair = tuple(sorted((a.sample_id, b.sample_id)))
        seen.add(pair)
        if not int(r.label):
            negatives.add(pair)
    return {
        "rows": len(frame),
        "unique": len(seen),
        "negative": int((frame.label.astype(int) == 0).sum()),
        "unique_negative": len(negatives),
    }


def enumerate_pairs(left, right=None):
    pairs = combinations(left, 2) if right is None else product(left, right)
    for i, (a, b) in enumerate(pairs):
        same = key(a) == key(b)
        kind = (
            "genuine"
            if same
            else (
                "impostor_same_subject"
                if a.raw_subject_id == b.raw_subject_id
                else "impostor_other_subject"
            )
        )
        yield (
            i,
            a.sample_id,
            a.path,
            b.sample_id,
            b.path,
            int(same),
            kind,
            a.difficulty if right is None else "cross_sensor",
            a.dataset if right is None else "crossmatch_vs_uareu",
            a.identity_uid,
            b.identity_uid,
        )


def pilot(frame):
    pos = frame[frame.label == 1]
    neg = frame[frame.label == 0]
    idx = np.random.default_rng(42).choice(len(neg), len(pos), replace=False)
    return pd.concat([pos, neg.iloc[idx]]).sort_values("pair_id")


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocols").mkdir()
    (out / "pilot").mkdir()
    manifest = root / "archive_extra_manifest.csv"
    df = read(manifest)
    check(df.sample_id.is_unique and df.path.is_unique, "nonunique manifest")
    df = df[df.dataset.isin([CM, UU, *EXTRA])].sort_values("sample_id")
    samples = {r.sample_id: r for r in df.itertuples()}
    report = {
        "status": "candidate only: cross-domain IDs unconfirmed",
        "source": {},
        "v1": {},
        "candidate": {},
    }
    for path in [manifest, *sorted((root / "protocols").glob("*_pairs.csv"))]:
        report["source"][path.name] = digest(path)
    for name in [CM, UU, CROSS, "fvc_all", "fingerprint_bitmaps"]:
        f = read(root / "protocols" / f"{name}_pairs.csv")
        report["v1"][name] = audit_pairs(f, samples, name == CROSS)
        for method in ["sift", "minutiae_cn"]:
            path = root / "eval" / method / f"scores_{name}.csv"
            s = read(path)
            check(
                s[["pair_id", "label"]].equals(f[["pair_id", "label"]])
                and np.isfinite(s.score.astype(float)).all(),
                "score alignment",
            )
            report["source"][str(path.relative_to(root))] = digest(path)
    print(report["v1"], flush=True)
    images = {}
    for r in samples.values():
        img = load_grayscale_image(r.path)
        check(img.shape == (int(r.height), int(r.width)), "image shape mismatch")
        images[r.sample_id] = hashlib.sha256(img.tobytes()).hexdigest()
    report["image_count"] = len(images)
    report["duplicate_pixels"] = len(images) - len(set(images.values()))
    (out / "pixels.json").write_text(json.dumps(images, sort_keys=True))
    groups = {k: list(g.itertuples()) for k, g in df.groupby("dataset")}
    shared = {key(r) for r in groups[CM]} & {key(r) for r in groups[UU]}
    report["shared"] = [len({s for s, _ in shared}), len(shared)]
    for k in [CM, UU]:
        groups[k] = [r for r in groups[k] if key(r) in shared]
    ids = {r.sample_id for group in groups.values() for r in group}
    df[df.sample_id.isin(ids)].to_csv(out / "manifest.csv", index=False)
    for name in [CM, UU, CROSS, *EXTRA]:
        left, right = (groups[CM], groups[UU]) if name == CROSS else (groups[name], None)
        frame = pd.DataFrame(enumerate_pairs(left, right), columns=COLUMNS)
        stats = audit_pairs(frame, samples, name == CROSS)
        check(stats["unique"] == len(frame) and frame.label.nunique() == 2, "invalid pair set")
        stats["logical_sha256"] = hashlib.sha256(
            frame[["sample_a", "sample_b", "label"]]
            .to_csv(index=False, lineterminator="\n")
            .encode()
        ).hexdigest()
        stats["strata"] = frame.pair_type.value_counts().to_dict()
        report["candidate"][name] = stats
        frame.to_csv(out / "protocols" / f"{name}_pairs.csv", index=False)
        if name in [CM, UU, CROSS]:
            pilot(frame).to_csv(out / "pilot" / f"{name}_pairs.csv", index=False)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "checksums.txt").write_text(
        "".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files)
    )
    print(report["shared"], report["duplicate_pixels"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/datasets"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.out)
