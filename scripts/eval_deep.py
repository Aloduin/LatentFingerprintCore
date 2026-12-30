"""Evaluate a trained deep fingerprint embedding checkpoint on val or test protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latent_fingerprint_core.data import PreprocessConfig
from latent_fingerprint_core.evaluation import evaluate_identification, evaluate_verification, format_report_markdown
from latent_fingerprint_core.models.deep import FingerprintEmbeddingNet, compute_embeddings, score_pairs_from_embeddings
from latent_fingerprint_core.models.deep.matcher import score_matrix_from_embeddings
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("eval_deep")


def _build_preprocess_cfg(cfg: dict) -> PreprocessConfig:
    p = cfg["preprocessing"]
    d = cfg["data"]
    return PreprocessConfig(
        image_size=int(d.get("image_size", p["image_size"])),
        keep_aspect_ratio=bool(p.get("keep_aspect_ratio", True)),
        pad_value=int(p.get("pad_value", 255)),
        apply_clahe=bool(p.get("apply_clahe", True)),
        clahe_clip_limit=float(p.get("clahe_clip_limit", 2.0)),
        clahe_tile_grid=int(p.get("clahe_tile_grid", 8)),
        apply_gabor=bool(p.get("apply_gabor", False)),
        normalize_illumination=bool(p.get("normalize_illumination", False)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deep fingerprint checkpoint.")
    parser.add_argument("--config", type=str, default="configs/train_arcface.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true", help="Enable rotation TTA pooling")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    m_cfg = cfg["model"]
    model = FingerprintEmbeddingNet(
        backbone=m_cfg["backbone"],
        pretrained=False,
        embedding_dim=int(m_cfg.get("embedding_dim", 256)),
        pooling=m_cfg.get("pooling", "gem"),
        use_bnneck=bool(m_cfg.get("use_bnneck", True)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    proto_dir = Path(cfg["protocols_dir"])
    pairs_df = pd.read_csv(proto_dir / f"{args.split}_pairs.csv")
    gallery_df = pd.read_csv(proto_dir / f"{args.split}_gallery.csv")
    probes_df = pd.read_csv(proto_dir / f"{args.split}_probes.csv")

    rotations = tuple(float(a) for a in cfg["eval"].get("tta_rotations", [0.0])) if args.tta else (0.0,)
    pre_cfg = _build_preprocess_cfg(cfg)

    all_ids = (
        pairs_df["sample_a"].tolist()
        + pairs_df["sample_b"].tolist()
        + gallery_df["sample_id"].tolist()
        + probes_df["sample_id"].tolist()
    )
    all_paths = (
        pairs_df["path_a"].tolist()
        + pairs_df["path_b"].tolist()
        + gallery_df["path"].tolist()
        + probes_df["path"].tolist()
    )
    logger.info("Computing embeddings (TTA rotations=%s) on %s ...", rotations, device)
    emb_map = compute_embeddings(
        model,
        all_ids,
        all_paths,
        pre_cfg,
        device=device,
        batch_size=int(cfg["data"].get("batch_size", 128)),
        num_workers=int(cfg["data"].get("num_workers", 4)),
        rotations=rotations,
    )

    pair_scores = score_pairs_from_embeddings(pairs_df, emb_map)
    score_df = pairs_df[["pair_id", "label"]].copy()
    score_df["score"] = pair_scores
    tag = f"{args.split}_tta" if args.tta else args.split
    score_df.to_csv(out_dir / f"scores_{tag}_pairs.csv", index=False)

    id_mat = score_matrix_from_embeddings(probes_df, gallery_df, emb_map)
    np.save(out_dir / f"id_scores_{tag}.npy", id_mat)

    ver_rep = evaluate_verification(pairs_df, pair_scores)
    id_rep = evaluate_identification(id_mat, probes_df, gallery_df)
    save_json({"verification": ver_rep, "identification": id_rep}, out_dir / f"report_{tag}.json")

    md = format_report_markdown(f"Deep-{m_cfg['backbone']} ({tag})", ver_report=ver_rep, id_report=id_rep)
    (out_dir / f"report_{tag}.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
