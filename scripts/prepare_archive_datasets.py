"""Prepare unified manifests and evaluation protocols for all non-SOCOFing archive datasets.

Builds:
  - Per-dataset manifests under `outputs/datasets/<name>/manifest.csv`
  - Combined `outputs/datasets/archive_extra_manifest.csv`
  - Fixed 1:1 verification protocols under `outputs/datasets/protocols/`:
      * `fvc_all_pairs.csv`          (FVC Set B DB1_B..DB4_B multi-impression)
      * `crossmatch_pairs.csv`       (CrossMatch 500 dpi multi-impression)
      * `uareu_pairs.csv`            (UareU 500 dpi multi-impression)
      * `cross_sensor_cm_uu_pairs.csv` (CrossMatch <-> UareU cross-sensor, 39 shared fingers)
      * `fingerprint_bitmaps_pairs.csv` (21 fingers x 8 scans)
      * `bmpd_cross_session_pairs.csv` (BMPD session1 <-> session2 mobile palmprint)
      * `thupalmlab_pairs.csv`       (THUPALMLAB 500 dpi palmprint)
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from latent_fingerprint_core.data.adapters import get_adapter
from latent_fingerprint_core.data.schema import save_manifest
from latent_fingerprint_core.utils import get_logger, load_config, save_json

logger = get_logger("prepare_archive")


def _build_intra_pairs(
    df: pd.DataFrame,
    max_genuine: int = 1200,
    impostor_ratio: float = 1.0,
    seed: int = 42,
    pair_difficulty_col: str = "difficulty",
) -> pd.DataFrame:
    """Create balanced multi-impression 1:1 pairs (genuine: same identity, diff scan)."""
    rng = np.random.default_rng(seed)
    gen_candidates = []
    for uid, g in df.groupby("identity_uid"):
        rows = g.sort_values("sample_id").to_dict("records")
        for a, b in itertools.combinations(rows, 2):
            gen_candidates.append((a, b))

    if not gen_candidates:
        return pd.DataFrame()
    if max_genuine > 0 and len(gen_candidates) > max_genuine:
        idxs = rng.choice(len(gen_candidates), size=max_genuine, replace=False)
        gen_sel = [gen_candidates[int(i)] for i in sorted(idxs)]
    else:
        gen_sel = gen_candidates

    rows_out = []
    pair_id = 0
    for a, b in gen_sel:
        rows_out.append(
            {
                "pair_id": pair_id,
                "sample_a": a["sample_id"],
                "path_a": a["path"],
                "sample_b": b["sample_id"],
                "path_b": b["path"],
                "label": 1,
                "pair_type": "genuine",
                "difficulty": str(a[pair_difficulty_col]),
                "alteration": str(a["dataset"]),
                "identity_a": a["identity_uid"],
                "identity_b": b["identity_uid"],
            }
        )
        pair_id += 1

    # Impostor pairs matched by dataset/difficulty slice so slices stay balanced
    n_imp = int(round(len(gen_sel) * impostor_ratio))
    by_diff = {d: g.to_dict("records") for d, g in df.groupby(pair_difficulty_col)}
    diff_weights = [a[pair_difficulty_col] for a, _ in gen_sel]
    for i in range(n_imp):
        dkey = diff_weights[i % len(diff_weights)]
        pool = by_diff[dkey]
        while True:
            ia, ib = rng.integers(0, len(pool), size=2)
            a, b = pool[int(ia)], pool[int(ib)]
            if a["identity_uid"] != b["identity_uid"]:
                ptype = (
                    "impostor_same_subject"
                    if a["raw_subject_id"] == b["raw_subject_id"] and a["dataset"] == b["dataset"]
                    else "impostor_random"
                )
                rows_out.append(
                    {
                        "pair_id": pair_id,
                        "sample_a": a["sample_id"],
                        "path_a": a["path"],
                        "sample_b": b["sample_id"],
                        "path_b": b["path"],
                        "label": 0,
                        "pair_type": ptype,
                        "difficulty": str(dkey),
                        "alteration": str(a["dataset"]),
                        "identity_a": a["identity_uid"],
                        "identity_b": b["identity_uid"],
                    }
                )
                pair_id += 1
                break
    return pd.DataFrame(rows_out)


def _build_cross_domain_pairs(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    key_col_a: str,
    key_col_b: str,
    tag: str,
    difficulty: str,
    max_genuine: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Create balanced cross-sensor or cross-session 1:1 verification pairs."""
    rng = np.random.default_rng(seed)
    ga = {k: g.to_dict("records") for k, g in df_a.groupby(key_col_a)}
    gb = {k: g.to_dict("records") for k, g in df_b.groupby(key_col_b)}
    shared_keys = sorted(set(ga) & set(gb))
    if not shared_keys:
        raise RuntimeError(f"No shared keys found for cross-domain protocol '{tag}'.")

    gen_candidates = []
    for k in shared_keys:
        for ra in ga[k]:
            for rb in gb[k]:
                gen_candidates.append((ra, rb))

    if max_genuine > 0 and len(gen_candidates) > max_genuine:
        idxs = rng.choice(len(gen_candidates), size=max_genuine, replace=False)
        gen_sel = [gen_candidates[int(i)] for i in sorted(idxs)]
    else:
        gen_sel = gen_candidates

    rows_out = []
    pair_id = 0
    for a, b in gen_sel:
        rows_out.append(
            {
                "pair_id": pair_id,
                "sample_a": a["sample_id"],
                "path_a": a["path"],
                "sample_b": b["sample_id"],
                "path_b": b["path"],
                "label": 1,
                "pair_type": "genuine_cross",
                "difficulty": difficulty,
                "alteration": tag,
                "identity_a": a["identity_uid"],
                "identity_b": b["identity_uid"],
            }
        )
        pair_id += 1

    # Balanced impostors: 50% same subject different finger (if available) / 50% diff subject
    list_a = df_a.to_dict("records")
    list_b = df_b.to_dict("records")
    by_subj_b = {s: g.to_dict("records") for s, g in df_b.groupby("raw_subject_id")}
    for i in range(len(gen_sel)):
        a = list_a[int(rng.integers(0, len(list_a)))]
        b = None
        ptype = "impostor_random"
        if i % 2 == 0 and a["raw_subject_id"] in by_subj_b:
            cands = [r for r in by_subj_b[a["raw_subject_id"]] if r[key_col_b] != a[key_col_a]]
            if cands:
                b = cands[int(rng.integers(0, len(cands)))]
                ptype = "impostor_same_subject"
        if b is None:
            while True:
                cand = list_b[int(rng.integers(0, len(list_b)))]
                if cand[key_col_b] != a[key_col_a]:
                    b = cand
                    break
        rows_out.append(
            {
                "pair_id": pair_id,
                "sample_a": a["sample_id"],
                "path_a": a["path"],
                "sample_b": b["sample_id"],
                "path_b": b["path"],
                "label": 0,
                "pair_type": ptype,
                "difficulty": difficulty,
                "alteration": tag,
                "identity_a": a["identity_uid"],
                "identity_b": b["identity_uid"],
            }
        )
        pair_id += 1
    return pd.DataFrame(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare newly downloaded archive datasets.")
    parser.add_argument("--config", type=str, default="configs/datasets_archive.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    archive_root = Path(cfg["archive_root"])
    out_dir = Path(cfg["output_dir"])
    proto_dir = out_dir / "protocols"
    out_dir.mkdir(parents=True, exist_ok=True)
    proto_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    p_cfg = cfg["protocols"]

    dfs: dict[str, pd.DataFrame] = {}
    summary: dict = {"datasets": {}, "protocols": {}}
    for entry in cfg["datasets"]:
        name = entry["name"]
        root = archive_root / entry["subdir"]
        if not root.exists():
            logger.warning("Skipping missing dataset dir: %s", root)
            continue
        adapter = get_adapter(entry["adapter"], root=str(root), **(entry.get("options") or {}))
        records = adapter.scan()
        df = save_manifest(records, out_dir / name / "manifest.csv")
        dfs[name] = df
        summary["datasets"][name] = {
            "modality": str(df["modality"].iloc[0]),
            "images": int(len(df)),
            "subjects": int(df["subject_id"].nunique()),
            "identities": int(df["identity_uid"].nunique()),
            "dpi_values": sorted(int(x) for x in df["dpi"].unique()),
            "resolutions": (
                df.assign(res=df["width"].astype(str) + "x" + df["height"].astype(str))["res"]
                .value_counts()
                .head(5)
                .to_dict()
            ),
        }
        logger.info(
            "Scanned %-20s: %4d imgs | %3d subj | %3d ids | %s",
            name,
            len(df),
            df["subject_id"].nunique(),
            df["identity_uid"].nunique(),
            df["modality"].iloc[0],
        )

    all_df = pd.concat(list(dfs.values()), ignore_index=True)
    save_manifest(all_df, out_dir / "archive_extra_manifest.csv")

    max_gen = int(p_cfg.get("max_genuine_per_dataset", 1200))
    imp_ratio = float(p_cfg.get("impostor_ratio", 1.0))

    def _save_proto(tag: str, pairs: pd.DataFrame) -> None:
        if pairs.empty:
            return
        path = proto_dir / f"{tag}_pairs.csv"
        pairs.to_csv(path, index=False)
        summary["protocols"][tag] = {
            "pairs": int(len(pairs)),
            "genuine": int((pairs["label"] == 1).sum()),
            "impostor": int((pairs["label"] == 0).sum()),
        }
        logger.info("Protocol %-24s: %4d pairs (%d pos / %d neg)", tag, len(pairs), int((pairs["label"] == 1).sum()), int((pairs["label"] == 0).sum()))

    # 1. FVC combined (DB1_B..DB4_B)
    fvc_keys = [k for k in ("fvc_db1_b", "fvc_db2_b", "fvc_db3_b", "fvc_db4_b") if k in dfs]
    if fvc_keys:
        fvc_df = pd.concat([dfs[k] for k in fvc_keys], ignore_index=True)
        _save_proto("fvc_all", _build_intra_pairs(fvc_df, max_genuine=1120, impostor_ratio=imp_ratio, seed=seed))

    # 2. CrossMatch & UareU intra-sensor
    for name, off in [("crossmatch", 1), ("uareu", 2), ("fingerprint_bitmaps", 3), ("tsinghua_palm", 4)]:
        if name in dfs:
            _save_proto(name, _build_intra_pairs(dfs[name], max_genuine=max_gen, impostor_ratio=imp_ratio, seed=seed + off))

    # 3. Cross-sensor CrossMatch <-> UareU (shared raw_subject_id + region)
    if "crossmatch" in dfs and "uareu" in dfs:
        cm = dfs["crossmatch"].assign(shared_key=lambda d: d["raw_subject_id"] + "_" + d["region"])
        uu = dfs["uareu"].assign(shared_key=lambda d: d["raw_subject_id"] + "_" + d["region"])
        cm_uu = _build_cross_domain_pairs(
            cm, uu, "shared_key", "shared_key",
            tag="crossmatch_vs_uareu",
            difficulty="cross_sensor",
            max_genuine=int(p_cfg.get("cross_sensor_max_genuine", 1200)),
            seed=seed + 10,
        )
        _save_proto("cross_sensor_cm_uu", cm_uu)

    # 4. Cross-session BMPD mobile palmprint (session1 vs session2)
    if "bmpd" in dfs:
        bmpd = dfs["bmpd"]
        s1 = bmpd[bmpd["difficulty"] == "session1"]
        s2 = bmpd[bmpd["difficulty"] == "session2"]
        bmpd_pairs = _build_cross_domain_pairs(
            s1, s2, "identity_uid", "identity_uid",
            tag="bmpd_s1_vs_s2",
            difficulty="cross_session",
            max_genuine=int(p_cfg.get("bmpd_max_genuine", 1200)),
            seed=seed + 20,
        )
        _save_proto("bmpd_cross_session", bmpd_pairs)

    save_json(summary, out_dir / "summary.json")
    logger.info("Saved all extra dataset manifests and protocols to %s", out_dir)


if __name__ == "__main__":
    main()
