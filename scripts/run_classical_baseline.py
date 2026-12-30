"""Evaluate classical local-descriptor baseline (SIFT / ORB + Gabor + RANSAC)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from latent_fingerprint_core.evaluation import evaluate_verification, format_report_markdown
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("classical_baseline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical SIFT/ORB fingerprint baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline_local.yaml")
    parser.add_argument("--split", type=str, default=None, help="Override eval split (val|test)")
    parser.add_argument("--max-pairs", type=int, default=None, help="Limit pairs for quick smoke test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    m_cfg = cfg["method"]
    split = args.split or cfg["eval"].get("split", "test")
    max_pairs = args.max_pairs if args.max_pairs is not None else int(cfg["eval"].get("max_pairs", 0))
    num_workers = int(cfg["eval"].get("num_workers", 8))

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = Path(cfg["protocols_dir"]) / f"{split}_pairs.csv"
    pairs_df = pd.read_csv(pairs_path)
    if max_pairs > 0:
        # Stratified subset so both genuine & impostor buckets appear in smoke tests
        n_per = max(1, max_pairs // max(1, pairs_df["difficulty"].nunique() * 2))
        pairs_df = (
            pairs_df.sort_values(["difficulty", "label"])
            .groupby(["difficulty", "label"], as_index=False)
            .head(n_per)
            .reset_index(drop=True)
        )

    matcher = ClassicalLocalMatcher(
        descriptor=m_cfg["descriptor"],
        use_gabor=bool(m_cfg.get("use_gabor", True)),
        ratio_thresh=float(m_cfg.get("ratio_thresh", 0.75)),
        ransac_reproj_thresh=float(m_cfg.get("ransac_reproj_thresh", 5.0)),
        min_inliers_for_homography=int(m_cfg.get("min_inliers_for_homography", 6)),
        max_features=int(m_cfg.get("max_features", 500)),
        resize_for_matching=int(m_cfg.get("resize_for_matching", 192)),
        score_mode=m_cfg.get("score_mode", "combined"),
    )

    # Cache features for unique images
    uniq_items = {}
    for sid, p in zip(pairs_df["sample_a"], pairs_df["path_a"]):
        uniq_items[sid] = p
    for sid, p in zip(pairs_df["sample_b"], pairs_df["path_b"]):
        uniq_items[sid] = p

    logger.info(
        "Extracting %s features (gabor=%s) for %d unique images ...",
        m_cfg["descriptor"].upper(),
        m_cfg.get("use_gabor", True),
        len(uniq_items),
    )
    keys = list(uniq_items.keys())
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        feats = list(tqdm(ex.map(lambda k: matcher.extract(uniq_items[k]), keys), total=len(keys)))
    feat_cache = dict(zip(keys, feats))

    logger.info("Matching %d verification pairs ...", len(pairs_df))

    def _score_row(row_tuple) -> float:
        sa, sb = row_tuple
        return matcher.match_features(feat_cache[sa], feat_cache[sb])

    pair_tuples = list(zip(pairs_df["sample_a"], pairs_df["sample_b"]))
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        scores = np.asarray(
            list(tqdm(ex.map(_score_row, pair_tuples), total=len(pair_tuples))), dtype=np.float64
        )

    score_df = pairs_df[["pair_id", "label"]].copy()
    score_df["score"] = scores
    score_df.to_csv(out_dir / f"scores_{split}_pairs.csv", index=False)

    report = evaluate_verification(pairs_df, scores)
    save_json(report, out_dir / f"report_{split}.json")
    md = format_report_markdown(f"Classical-{m_cfg['descriptor'].upper()} ({split})", ver_report=report)
    (out_dir / f"report_{split}.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
