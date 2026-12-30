"""Train deep metric learning fingerprint matcher (ResNet/ConvNeXt + ArcFace/CosFace/SupCon)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from latent_fingerprint_core.data import FingerprintTrainDataset, PreprocessConfig
from latent_fingerprint_core.evaluation import evaluate_identification, evaluate_verification
from latent_fingerprint_core.models.deep import (
    FingerprintEmbeddingNet,
    build_loss,
    compute_embeddings,
    score_pairs_from_embeddings,
)
from latent_fingerprint_core.models.deep.matcher import score_matrix_from_embeddings
from latent_fingerprint_core.utils import get_logger, load_config, save_json, set_seed

logger = get_logger("train_deep")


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


def _cosine_lr(epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float, min_lr: float) -> float:
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deep fingerprint embedding model.")
    parser.add_argument("--config", type=str, default="configs/train_arcface.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "resolved_config.json")

    splits_dir = Path(cfg["splits_dir"])
    proto_dir = Path(cfg["protocols_dir"])
    train_df = pd.read_csv(splits_dir / "train.csv")

    d_cfg = cfg["data"]
    keep_levels = list(d_cfg.get("include_levels", ["Easy", "Medium", "Hard"]))
    if d_cfg.get("include_real", True):
        keep_levels = ["Real"] + keep_levels
    train_df = train_df[train_df["difficulty"].isin(keep_levels)].reset_index(drop=True)

    pre_cfg = _build_preprocess_cfg(cfg)
    train_ds = FingerprintTrainDataset(
        train_df,
        preprocess_cfg=pre_cfg,
        augment=True,
        latent_aug_prob=float(d_cfg.get("latent_aug_prob", 0.65)),
        max_rotation_deg=float(d_cfg.get("max_rotation_deg", 35.0)),
        allow_full_rotation_prob=float(d_cfg.get("allow_full_rotation_prob", 0.15)),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(d_cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=int(d_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    val_pairs = pd.read_csv(proto_dir / "val_pairs.csv")
    val_gallery = pd.read_csv(proto_dir / "val_gallery.csv")
    val_probes = pd.read_csv(proto_dir / "val_probes.csv")

    m_cfg = cfg["model"]
    model = FingerprintEmbeddingNet(
        backbone=m_cfg["backbone"],
        pretrained=False if args.no_pretrained else bool(m_cfg.get("pretrained", True)),
        embedding_dim=int(m_cfg.get("embedding_dim", 256)),
        pooling=m_cfg.get("pooling", "gem"),
        use_bnneck=bool(m_cfg.get("use_bnneck", True)),
        dropout=float(m_cfg.get("dropout", 0.1)),
    ).to(device)

    l_cfg = cfg["loss"]
    criterion = build_loss(
        name=l_cfg["name"],
        embedding_dim=int(m_cfg.get("embedding_dim", 256)),
        num_classes=train_ds.num_classes,
        scale=float(l_cfg.get("scale", 30.0)),
        margin=float(l_cfg.get("margin", 0.35)),
        sub_centers=int(l_cfg.get("sub_centers", 3)),
        label_smoothing=float(l_cfg.get("label_smoothing", 0.0)),
    ).to(device)

    o_cfg = cfg["optim"]
    total_epochs = int(args.epochs) if args.epochs is not None else int(o_cfg.get("epochs", 40))
    base_lr = float(o_cfg.get("lr", 3e-4))
    head_lr_mult = float(o_cfg.get("head_lr_mult", 5.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": base_lr, "weight_decay": float(o_cfg.get("weight_decay", 1e-4))},
            {"params": criterion.parameters(), "lr": base_lr * head_lr_mult, "weight_decay": 0.0},
        ]
    )
    use_amp = bool(o_cfg.get("amp", True)) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    logger.info(
        "Training %s + %s on %s | %d train images (%d classes) | %d epochs",
        m_cfg["backbone"],
        l_cfg["name"],
        device,
        len(train_ds),
        train_ds.num_classes,
        total_epochs,
    )

    best_eer = float("inf")
    history = []
    eval_every = int(cfg["eval"].get("eval_every", 2))
    grad_clip = float(o_cfg.get("grad_clip", 5.0))

    for epoch in range(total_epochs):
        t0 = time.time()
        lr = _cosine_lr(
            epoch,
            total_epochs,
            warmup_epochs=int(o_cfg.get("warmup_epochs", 3)),
            base_lr=base_lr,
            min_lr=float(o_cfg.get("min_lr", 1e-6)),
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.param_groups[1]["lr"] = lr * head_lr_mult

        model.train()
        criterion.train()
        running_loss = 0.0
        steps = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=False)
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb = model(imgs, normalize=True)
                loss = criterion(emb, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()), grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running_loss/steps:.4f}", lr=f"{lr:.2e}")

        avg_loss = running_loss / max(1, steps)
        rec = {"epoch": epoch + 1, "loss": avg_loss, "lr": lr, "sec": time.time() - t0}

        if (epoch + 1) % eval_every == 0 or (epoch + 1) == total_epochs:
            val_ids = (
                val_pairs["sample_a"].tolist()
                + val_pairs["sample_b"].tolist()
                + val_gallery["sample_id"].tolist()
                + val_probes["sample_id"].tolist()
            )
            val_paths = (
                val_pairs["path_a"].tolist()
                + val_pairs["path_b"].tolist()
                + val_gallery["path"].tolist()
                + val_probes["path"].tolist()
            )
            emb_map = compute_embeddings(
                model,
                val_ids,
                val_paths,
                pre_cfg,
                device=device,
                batch_size=int(d_cfg.get("batch_size", 128)),
                num_workers=int(d_cfg.get("num_workers", 4)),
            )
            pair_scores = score_pairs_from_embeddings(val_pairs, emb_map)
            ver_rep = evaluate_verification(val_pairs, pair_scores)
            id_mat = score_matrix_from_embeddings(val_probes, val_gallery, emb_map)
            id_rep = evaluate_identification(id_mat, val_probes, val_gallery)

            eer = ver_rep["overall"]["eer"]
            r1 = id_rep["overall"]["rank_1"]
            rec.update({"val_eer": eer, "val_auc": ver_rep["overall"]["auc"], "val_rank1": r1})
            logger.info(
                "Epoch %02d/%02d | loss=%.4f | val EER=%.2f%% | val Rank-1=%.2f%% | %.1fs",
                epoch + 1,
                total_epochs,
                avg_loss,
                eer * 100.0,
                r1 * 100.0,
                rec["sec"],
            )
            if eer < best_eer:
                best_eer = eer
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state": model.state_dict(),
                        "val_eer": eer,
                        "val_rank1": r1,
                        "config": cfg,
                    },
                    out_dir / "best.pt",
                )
        else:
            logger.info(
                "Epoch %02d/%02d | loss=%.4f | lr=%.2e | %.1fs",
                epoch + 1,
                total_epochs,
                avg_loss,
                lr,
                rec["sec"],
            )

        history.append(rec)
        save_json(history, out_dir / "history.json")

    torch.save({"epoch": total_epochs, "model_state": model.state_dict(), "config": cfg}, out_dir / "last.pt")
    logger.info("Finished training. Best val EER = %.2f%% (saved to %s/best.pt)", best_eer * 100.0, out_dir)


if __name__ == "__main__":
    main()
