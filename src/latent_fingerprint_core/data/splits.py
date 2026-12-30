"""Leak-free open-set splitting and deterministic evaluation protocol generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_subject_disjoint_splits(
    df: pd.DataFrame,
    train_subjects: int = 400,
    val_subjects: int = 80,
    test_subjects: int = 120,
    seed: int = 42,
    stratify_by_gender: bool = True,
) -> pd.DataFrame:
    """Assign each subject strictly to one split (train / val / test)."""
    rng = np.random.default_rng(seed)
    subj_meta = (
        df[["subject_id", "gender"]]
        .drop_duplicates(subset=["subject_id"])
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    total_subjects = len(subj_meta)
    if train_subjects + val_subjects + test_subjects != total_subjects:
        raise ValueError(
            f"Split sizes ({train_subjects}+{val_subjects}+{test_subjects}) "
            f"must equal total subjects ({total_subjects})."
        )

    split_map: dict[str, str] = {}
    if stratify_by_gender and subj_meta["gender"].nunique() > 1:
        val_ratio = val_subjects / total_subjects
        test_ratio = test_subjects / total_subjects
        rem_val, rem_test = val_subjects, test_subjects
        groups = list(subj_meta.groupby("gender"))
        # Process smaller groups first, last group absorbs rounding remainder
        groups.sort(key=lambda kv: len(kv[1]))
        for idx, (_, gdf) in enumerate(groups):
            ids = gdf["subject_id"].to_numpy(copy=True)
            rng.shuffle(ids)
            n = len(ids)
            if idx == len(groups) - 1:
                n_val, n_test = rem_val, rem_test
            else:
                n_val = int(round(n * val_ratio))
                n_test = int(round(n * test_ratio))
                n_val = min(n_val, rem_val, n)
                n_test = min(n_test, rem_test, n - n_val)
            rem_val -= n_val
            rem_test -= n_test
            for s in ids[:n_val]:
                split_map[str(s)] = "val"
            for s in ids[n_val : n_val + n_test]:
                split_map[str(s)] = "test"
            for s in ids[n_val + n_test :]:
                split_map[str(s)] = "train"
    else:
        ids = subj_meta["subject_id"].to_numpy(copy=True)
        rng.shuffle(ids)
        for s in ids[:train_subjects]:
            split_map[str(s)] = "train"
        for s in ids[train_subjects : train_subjects + val_subjects]:
            split_map[str(s)] = "val"
        for s in ids[train_subjects + val_subjects :]:
            split_map[str(s)] = "test"

    out = df.copy()
    out["split"] = out["subject_id"].map(split_map)
    if out["split"].isna().any():
        raise RuntimeError("Some records failed to receive a split assignment.")

    # Defensive assertion: zero subject or identity leakage
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        sa = set(out.loc[out["split"] == a, "subject_id"])
        sb = set(out.loc[out["split"] == b, "subject_id"])
        if sa & sb:
            raise AssertionError(f"Subject leakage detected between {a} and {b}!")
    return out


def generate_verification_pairs(
    df_split: pd.DataFrame,
    pairs_per_bucket: int = 250,
    hard_impostor_ratio: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic 1:1 verification pairs (Real gallery vs Altered probe).

    Impostors mix:
      - `hard_same_subject`: same person, different finger/region
      - `hard_same_region`: different person, same finger/region name
      - `random`: different person, random finger/region
    """
    rng = np.random.default_rng(seed)
    real_df = df_split[df_split["is_real"]].copy()
    alt_df = df_split[~df_split["is_real"]].copy()

    real_by_uid = real_df.groupby("identity_uid")["sample_id"].first().to_dict()
    real_path_by_id = real_df.set_index("sample_id")["path"].to_dict()
    real_meta = real_df.set_index("sample_id")[["subject_id", "identity_uid", "region"]]
    real_by_subj = real_df.groupby("subject_id")["sample_id"].apply(list).to_dict()
    real_by_region = real_df.groupby("region")["sample_id"].apply(list).to_dict()
    all_real_ids = real_df["sample_id"].tolist()

    buckets = sorted(
        alt_df[["difficulty", "alteration"]].drop_duplicates().itertuples(index=False, name=None)
    )

    rows: list[dict] = []
    pair_idx = 0
    for level, alt in buckets:
        bdf = alt_df[(alt_df["difficulty"] == level) & (alt_df["alteration"] == alt)]
        # Keep only probes with an existing real reference
        bdf = bdf[bdf["identity_uid"].isin(real_by_uid)].reset_index(drop=True)
        if bdf.empty:
            continue
        n_gen = min(pairs_per_bucket, len(bdf))
        chosen_pos = bdf.sample(n=n_gen, random_state=int(rng.integers(0, 1_000_000_000)))

        # Genuine pairs
        for row in chosen_pos.itertuples(index=False):
            ref_id = real_by_uid[row.identity_uid]
            rows.append(
                {
                    "pair_id": pair_idx,
                    "sample_a": ref_id,
                    "path_a": real_path_by_id[ref_id],
                    "sample_b": row.sample_id,
                    "path_b": row.path,
                    "label": 1,
                    "pair_type": "genuine",
                    "difficulty": level,
                    "alteration": alt,
                    "identity_a": row.identity_uid,
                    "identity_b": row.identity_uid,
                }
            )
            pair_idx += 1

        # Impostor pairs (same count per bucket for balanced ROC / EER slices)
        n_hard = int(round(n_gen * hard_impostor_ratio))
        n_same_subj = n_hard // 2
        n_same_region = n_hard - n_same_subj
        chosen_neg = bdf.sample(
            n=n_gen,
            replace=(n_gen > len(bdf)),
            random_state=int(rng.integers(0, 1_000_000_000)),
        ).reset_index(drop=True)

        for i, row in enumerate(chosen_neg.itertuples(index=False)):
            target_uid = row.identity_uid
            target_subj = row.subject_id
            target_region = row.region
            imp_id = None
            pair_type = "impostor_random"

            if i < n_same_subj:
                cands = [
                    sid
                    for sid in real_by_subj.get(target_subj, [])
                    if real_meta.at[sid, "identity_uid"] != target_uid
                ]
                if cands:
                    imp_id = cands[int(rng.integers(len(cands)))]
                    pair_type = "impostor_same_subject"
            elif i < n_same_subj + n_same_region:
                cands = [
                    sid
                    for sid in real_by_region.get(target_region, [])
                    if real_meta.at[sid, "subject_id"] != target_subj
                ]
                if cands:
                    imp_id = cands[int(rng.integers(len(cands)))]
                    pair_type = "impostor_same_region"

            if imp_id is None:
                while True:
                    cand = all_real_ids[int(rng.integers(len(all_real_ids)))]
                    if real_meta.at[cand, "identity_uid"] != target_uid:
                        imp_id = cand
                        break

            rows.append(
                {
                    "pair_id": pair_idx,
                    "sample_a": imp_id,
                    "path_a": real_path_by_id[imp_id],
                    "sample_b": row.sample_id,
                    "path_b": row.path,
                    "label": 0,
                    "pair_type": pair_type,
                    "difficulty": level,
                    "alteration": alt,
                    "identity_a": str(real_meta.at[imp_id, "identity_uid"]),
                    "identity_b": target_uid,
                }
            )
            pair_idx += 1

    return pd.DataFrame(rows)


def generate_identification_protocol(
    df_split: pd.DataFrame,
    max_probes_per_bucket: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (gallery_df, probes_df) for open-set 1:N identification."""
    gallery = (
        df_split[df_split["is_real"]][
            ["sample_id", "path", "subject_id", "identity_uid", "hand", "region"]
        ]
        .drop_duplicates(subset=["identity_uid"])
        .sort_values("identity_uid")
        .reset_index(drop=True)
    )
    gallery_uids = set(gallery["identity_uid"])

    alt_df = df_split[(~df_split["is_real"]) & (df_split["identity_uid"].isin(gallery_uids))]
    rng = np.random.default_rng(seed)
    probe_parts = []
    for (level, alt), bdf in sorted(alt_df.groupby(["difficulty", "alteration"])):
        n = len(bdf) if max_probes_per_bucket <= 0 else min(max_probes_per_bucket, len(bdf))
        part = bdf.sample(n=n, random_state=int(rng.integers(0, 1_000_000_000)))
        probe_parts.append(
            part[["sample_id", "path", "subject_id", "identity_uid", "difficulty", "alteration"]]
        )
    probes = pd.concat(probe_parts, ignore_index=True)
    return gallery, probes
