"""Score-level fusion across Deep + Minutiae + Classical matchers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from latent_fingerprint_core.evaluation import evaluate_verification, format_report_markdown
from latent_fingerprint_core.fusion import fuse_scores, normalize_scores, tune_weights_grid
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("run_fusion")


def _load_aligned_scores(src_map: dict[str, str]) -> tuple[pd.DataFrame | None, dict[str, pd.Series]]:
    base = None
    series: dict[str, pd.Series] = {}
    for name, path in src_map.items():
        p = Path(path)
        if not p.exists():
            logger.warning("Skipping missing score file for '%s': %s", name, p)
            continue
        df = pd.read_csv(p)[["pair_id", "label", "score"]].rename(columns={"score": name})
        if base is None:
            base = df
        else:
            base = base.merge(df[["pair_id", name]], on="pair_id", how="inner")
    if base is None:
        return None, {}
    for name in src_map:
        if name in base.columns:
            series[name] = base[name].to_numpy()
    return base, series


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse score matrices from multiple matching tracks.")
    parser.add_argument("--config", type=str, default="configs/fusion_eval.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_method = cfg.get("normalization", "zscore")

    test_df, test_raw = _load_aligned_scores(cfg["sources"])
    if test_df is None or not test_raw:
        raise FileNotFoundError("No valid test score files found. Run baseline/deep eval scripts first.")

    # Load full test protocol metadata for stratified reporting
    pairs_meta = pd.read_csv(Path(cfg["protocols_dir"]) / "test_pairs.csv")
    test_df = pairs_meta.merge(test_df.drop(columns=["label"]), on="pair_id", how="inner")

    val_df, val_raw = _load_aligned_scores(cfg.get("val_sources", {}))
    weights = {k: float(cfg.get("weights", {}).get(k, 1.0)) for k in test_raw}

    # Normalize test scores using val stats if available (strict zero test-peeking)
    test_norm = {}
    for k, arr in test_raw.items():
        ref = val_raw[k] if (val_raw and k in val_raw) else None
        test_norm[k] = normalize_scores(arr, method=norm_method, ref_scores=ref)

    if bool(cfg.get("auto_tune_on_val", True)) and val_df is not None and len(set(test_raw) & set(val_raw)) >= 2:
        common = sorted(set(test_raw) & set(val_raw))
        val_norm = {k: normalize_scores(val_raw[k], method=norm_method) for k in common}
        weights, val_eer = tune_weights_grid(val_df["label"].to_numpy(), val_norm, step=0.05)
        logger.info("Tuned fusion weights on val (EER=%.2f%%): %s", val_eer * 100.0, weights)

    fused = fuse_scores({k: test_norm[k] for k in weights if k in test_norm}, weights)
    out_scores = test_df[["pair_id", "label"]].copy()
    out_scores["score"] = fused
    out_scores.to_csv(out_dir / "scores_test_fused.csv", index=False)

    report = evaluate_verification(test_df, fused)
    report["weights"] = weights
    report["normalization"] = norm_method
    save_json(report, out_dir / "report_test_fused.json")
    md = format_report_markdown("Score-Fusion", ver_report=report)
    (out_dir / "report_test_fused.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
