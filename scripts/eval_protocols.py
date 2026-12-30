"""Run Classical (SIFT/ORB) and Minutiae (CN + LocalStar) baselines on any fixed pairs CSV."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from latent_fingerprint_core.evaluation import evaluate_verification, format_report_markdown
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.models.minutiae import (
    CrossingNumberMinutiaeExtractor,
    LocalStarMinutiaeMatcher,
)
from latent_fingerprint_core.utils import get_logger, save_json

logger = get_logger("eval_protocols")


def _eval_one_protocol(
    pairs_path: Path,
    method: str,
    image_size: int,
    num_workers: int,
    out_dir: Path,
) -> dict:
    tag = pairs_path.stem.replace("_pairs", "")
    pairs_df = pd.read_csv(pairs_path)
    uniq = {}
    for sid, p in zip(pairs_df["sample_a"], pairs_df["path_a"]):
        uniq[sid] = p
    for sid, p in zip(pairs_df["sample_b"], pairs_df["path_b"]):
        uniq[sid] = p
    keys = list(uniq.keys())

    if method in ("sift", "orb"):
        matcher = ClassicalLocalMatcher(
            descriptor=method,
            use_gabor=True,
            resize_for_matching=image_size,
            max_features=800 if image_size >= 256 else 500,
        )
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            feats = list(tqdm(ex.map(lambda k: matcher.extract(uniq[k]), keys), total=len(keys), desc=f"{method}:{tag}:ext"))
        cache = dict(zip(keys, feats))
        pair_tuples = list(zip(pairs_df["sample_a"], pairs_df["sample_b"]))
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            scores = np.asarray(
                list(tqdm(ex.map(lambda ab: matcher.match_features(cache[ab[0]], cache[ab[1]]), pair_tuples), total=len(pair_tuples), desc=f"{method}:{tag}:match")),
                dtype=np.float64,
            )
    elif method == "minutiae_cn":
        ext = CrossingNumberMinutiaeExtractor(image_size=image_size)
        matcher = LocalStarMinutiaeMatcher()
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            msets = list(tqdm(ex.map(lambda k: matcher.prepare(ext.extract(uniq[k])), keys), total=len(keys), desc=f"{method}:{tag}:ext"))
        cache = dict(zip(keys, msets))
        pair_tuples = list(zip(pairs_df["sample_a"], pairs_df["sample_b"]))
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            scores = np.asarray(
                list(tqdm(ex.map(lambda ab: matcher.match_prepared(cache[ab[0]], cache[ab[1]]), pair_tuples), total=len(pair_tuples), desc=f"{method}:{tag}:match")),
                dtype=np.float64,
            )
    else:
        raise ValueError(f"Unsupported method: {method}")

    save_dir = out_dir / method
    save_dir.mkdir(parents=True, exist_ok=True)
    pairs_df[["pair_id", "label"]].assign(score=scores).to_csv(save_dir / f"scores_{tag}.csv", index=False)
    report = evaluate_verification(pairs_df, scores)
    save_json(report, save_dir / f"report_{tag}.json")
    md = format_report_markdown(f"{method} on {tag} (size={image_size})", ver_report=report)
    (save_dir / f"report_{tag}.md").write_text(md, encoding="utf-8")
    ov = report["overall"]
    logger.info(
        "[%-11s | %-20s] EER=%6.2f%% | AUC=%.4f | TAR@1e-2=%6.2f%% | TAR@1e-3=%6.2f%%",
        method,
        tag,
        ov["eer"] * 100.0,
        ov["auc"],
        ov["TAR@FAR=1e-02"] * 100.0,
        ov["TAR@FAR=1e-03"] * 100.0,
    )
    return {"method": method, "protocol": tag, "image_size": image_size, **ov}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark baselines across multi-dataset protocols.")
    parser.add_argument("--protocols-dir", type=str, default="outputs/datasets/protocols")
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=["fvc_all", "crossmatch", "uareu", "cross_sensor_cm_uu", "fingerprint_bitmaps"],
    )
    parser.add_argument("--methods", nargs="+", default=["sift", "minutiae_cn"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="outputs/datasets/eval")
    args = parser.parse_args()

    proto_dir = Path(args.protocols_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for proto in args.protocols:
        p = proto_dir / f"{proto}_pairs.csv"
        if not p.exists():
            logger.warning("Missing protocol file: %s", p)
            continue
        for m in args.methods:
            rows.append(_eval_one_protocol(p, m, args.image_size, args.num_workers, out_dir))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False)
    save_json(rows, out_dir / "summary.json")
    print("\n=== Cross-Dataset Summary ===")
    print(
        df[["protocol", "method", "n_pairs", "eer", "auc", "TAR@FAR=1e-02", "TAR@FAR=1e-03"]]
        .assign(
            eer=lambda d: (d["eer"] * 100).round(2),
            **{
                "TAR@FAR=1e-02": lambda d: (d["TAR@FAR=1e-02"] * 100).round(2),
                "TAR@FAR=1e-03": lambda d: (d["TAR@FAR=1e-03"] * 100).round(2),
            },
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
