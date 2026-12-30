"""Prepare SOCOFing manifest, leak-free open-set splits, fixed protocols, and EDA summary."""

from __future__ import annotations

import argparse
from pathlib import Path

from latent_fingerprint_core.data.adapters import get_adapter
from latent_fingerprint_core.data.schema import save_manifest
from latent_fingerprint_core.data.splits import (
    assign_subject_disjoint_splits,
    generate_identification_protocol,
    generate_verification_pairs,
)
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("prepare_socofing")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SOCOFing dataset manifests and protocols.")
    parser.add_argument("--config", type=str, default="configs/socofing_base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    sp_cfg = cfg["splits"]
    pr_cfg = cfg["protocols"]

    out_dir = Path(cfg["output_dir"])
    splits_dir = Path(cfg["splits_dir"])
    proto_dir = Path(cfg["protocols_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    proto_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Scanning dataset '%s' at %s ...", ds_cfg["name"], ds_cfg["root"])
    adapter = get_adapter(
        ds_cfg["name"],
        root=ds_cfg["root"],
        use_nested_copy=ds_cfg.get("use_nested_copy", False),
    )
    records = adapter.scan()
    logger.info("Scanned %d unique records.", len(records))

    df = save_manifest(records, cfg["manifest_path"])
    df = assign_subject_disjoint_splits(
        df,
        train_subjects=int(sp_cfg["train_subjects"]),
        val_subjects=int(sp_cfg["val_subjects"]),
        test_subjects=int(sp_cfg["test_subjects"]),
        seed=int(sp_cfg["seed"]),
        stratify_by_gender=bool(sp_cfg.get("stratify_by_gender", True)),
    )
    save_manifest(df, cfg["manifest_path"])

    for split_name in ("train", "val", "test"):
        sdf = df[df["split"] == split_name]
        sdf.to_csv(splits_dir / f"{split_name}.csv", index=False)
        logger.info(
            "Split %-5s: %5d images | %3d subjects | %4d identities | Real=%d",
            split_name,
            len(sdf),
            sdf["subject_id"].nunique(),
            sdf["identity_uid"].nunique(),
            int(sdf["is_real"].sum()),
        )

    # Fixed 1:1 verification and 1:N identification protocols
    for split_name, n_pairs, n_probes in [
        ("val", int(pr_cfg["pairs_per_bucket_val"]), int(pr_cfg["id_probes_per_bucket_val"])),
        ("test", int(pr_cfg["pairs_per_bucket_test"]), int(pr_cfg["id_probes_per_bucket_test"])),
    ]:
        sdf = df[df["split"] == split_name]
        pairs = generate_verification_pairs(
            sdf,
            pairs_per_bucket=n_pairs,
            hard_impostor_ratio=float(pr_cfg.get("hard_impostor_ratio", 0.5)),
            seed=int(sp_cfg["seed"]) + (1 if split_name == "val" else 2),
        )
        pairs.to_csv(proto_dir / f"{split_name}_pairs.csv", index=False)

        gallery, probes = generate_identification_protocol(
            sdf,
            max_probes_per_bucket=n_probes,
            seed=int(sp_cfg["seed"]) + (11 if split_name == "val" else 12),
        )
        gallery.to_csv(proto_dir / f"{split_name}_gallery.csv", index=False)
        probes.to_csv(proto_dir / f"{split_name}_probes.csv", index=False)
        logger.info(
            "Protocol %-4s: %d pairs (%d pos / %d neg) | ID: %d gallery x %d probes",
            split_name,
            len(pairs),
            int((pairs["label"] == 1).sum()),
            int((pairs["label"] == 0).sum()),
            len(gallery),
            len(probes),
        )

    # EDA Summary JSON
    real_df = df[df["is_real"]]
    res_counts = (
        df.assign(res=df["width"].astype(str) + "x" + df["height"].astype(str))
        .groupby("res")
        .size()
        .to_dict()
    )
    summary = {
        "dataset": ds_cfg["name"],
        "total_images": int(len(df)),
        "total_subjects": int(df["subject_id"].nunique()),
        "total_identities": int(df["identity_uid"].nunique()),
        "real_images": int(len(real_df)),
        "real_gender_counts": {str(k): int(v) for k, v in real_df["gender"].value_counts().items()},
        "difficulty_counts": {str(k): int(v) for k, v in df["difficulty"].value_counts().items()},
        "alteration_counts": {str(k): int(v) for k, v in df["alteration"].value_counts().items()},
        "resolution_counts": {str(k): int(v) for k, v in res_counts.items()},
        "bpp_counts": {str(k): int(v) for k, v in df["bpp"].value_counts().items()},
        "splits": {
            s: {
                "images": int((df["split"] == s).sum()),
                "subjects": int(df.loc[df["split"] == s, "subject_id"].nunique()),
                "identities": int(df.loc[df["split"] == s, "identity_uid"].nunique()),
                "female_subjects": int(
                    df.loc[(df["split"] == s) & (df["gender"] == "F"), "subject_id"].nunique()
                ),
            }
            for s in ("train", "val", "test")
        },
    }
    save_json(summary, out_dir / "eda_summary.json")
    logger.info("Saved manifest, splits, protocols, and eda_summary.json under %s", out_dir)


if __name__ == "__main__":
    main()
