"""Evaluate minutiae baseline (Gabor + Crossing-Number + Local Star matcher)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from latent_fingerprint_core.evaluation import evaluate_verification, format_report_markdown
from latent_fingerprint_core.models.minutiae import CrossingNumberMinutiaeExtractor, LocalStarMinutiaeMatcher
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("minutiae_baseline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Crossing-Number minutiae fingerprint baseline.")
    parser.add_argument("--config", type=str, default="configs/socofing_base.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="outputs/minutiae_cn")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_path = Path(cfg["protocols_dir"]) / f"{args.split}_pairs.csv"
    pairs_df = pd.read_csv(pairs_path)
    if args.max_pairs > 0:
        n_per = max(1, args.max_pairs // max(1, pairs_df["difficulty"].nunique() * 2))
        pairs_df = (
            pairs_df.sort_values(["difficulty", "label"])
            .groupby(["difficulty", "label"], as_index=False)
            .head(n_per)
            .reset_index(drop=True)
        )

    extractor = CrossingNumberMinutiaeExtractor(image_size=args.image_size)
    matcher = LocalStarMinutiaeMatcher()

    uniq_items = {}
    for sid, p in zip(pairs_df["sample_a"], pairs_df["path_a"]):
        uniq_items[sid] = p
    for sid, p in zip(pairs_df["sample_b"], pairs_df["path_b"]):
        uniq_items[sid] = p

    logger.info("Extracting minutiae for %d unique images ...", len(uniq_items))
    keys = list(uniq_items.keys())
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        msets = list(tqdm(ex.map(lambda k: matcher.prepare(extractor.extract(uniq_items[k])), keys), total=len(keys)))
    cache = dict(zip(keys, msets))

    counts = [len(m[0].xy) for m in msets]
    logger.info(
        "Minutiae stats: mean=%.1f, median=%.1f, min=%d, max=%d",
        float(np.mean(counts)),
        float(np.median(counts)),
        int(np.min(counts)),
        int(np.max(counts)),
    )

    logger.info("Matching %d verification pairs ...", len(pairs_df))
    pair_tuples = list(zip(pairs_df["sample_a"], pairs_df["sample_b"]))
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        scores = np.asarray(
            list(tqdm(ex.map(lambda ab: matcher.match_prepared(cache[ab[0]], cache[ab[1]]), pair_tuples), total=len(pair_tuples))),
            dtype=np.float64,
        )

    score_df = pairs_df[["pair_id", "label"]].copy()
    score_df["score"] = scores
    score_df.to_csv(out_dir / f"scores_{args.split}_pairs.csv", index=False)

    report = evaluate_verification(pairs_df, scores)
    report["minutiae_stats"] = {
        "mean_count": float(np.mean(counts)),
        "median_count": float(np.median(counts)),
        "min_count": int(np.min(counts)),
        "max_count": int(np.max(counts)),
    }
    save_json(report, out_dir / f"report_{args.split}.json")
    md = format_report_markdown(f"Minutiae-CN-LocalStar ({args.split})", ver_report=report)
    (out_dir / f"report_{args.split}.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
