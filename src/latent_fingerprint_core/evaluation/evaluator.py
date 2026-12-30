"""Unified evaluator producing overall + stratified breakdowns by difficulty/alteration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from latent_fingerprint_core.evaluation.metrics import compute_cmc, compute_verification_metrics


def evaluate_verification(pairs_df: pd.DataFrame, scores: np.ndarray) -> dict:
    """Evaluate 1:1 verification overall, by difficulty, by alteration, and by impostor type."""
    df = pairs_df.reset_index(drop=True).copy()
    df["score"] = np.asarray(scores, dtype=np.float64)

    report: dict = {
        "overall": compute_verification_metrics(df["label"].to_numpy(), df["score"].to_numpy()),
        "by_difficulty": {},
        "by_alteration": {},
        "by_bucket": {},
        "by_impostor_type": {},
    }

    for level, g in sorted(df.groupby("difficulty")):
        report["by_difficulty"][str(level)] = compute_verification_metrics(
            g["label"].to_numpy(), g["score"].to_numpy()
        )
    for alt, g in sorted(df.groupby("alteration")):
        report["by_alteration"][str(alt)] = compute_verification_metrics(
            g["label"].to_numpy(), g["score"].to_numpy()
        )
    for (level, alt), g in sorted(df.groupby(["difficulty", "alteration"])):
        report["by_bucket"][f"{level}/{alt}"] = compute_verification_metrics(
            g["label"].to_numpy(), g["score"].to_numpy()
        )

    # Compare genuine scores against each impostor difficulty tier
    pos_df = df[df["label"] == 1]
    if "pair_type" in df.columns and not pos_df.empty:
        for ptype in sorted(df.loc[df["label"] == 0, "pair_type"].unique()):
            neg_df = df[df["pair_type"] == ptype]
            sub = pd.concat([pos_df, neg_df], ignore_index=True)
            report["by_impostor_type"][str(ptype)] = compute_verification_metrics(
                sub["label"].to_numpy(), sub["score"].to_numpy()
            )
    return report


def evaluate_identification(
    score_matrix: np.ndarray,
    probes_df: pd.DataFrame,
    gallery_df: pd.DataFrame,
) -> dict:
    """Evaluate 1:N identification overall, by difficulty, by alteration, and by bucket."""
    p_uids = probes_df["identity_uid"].to_numpy()
    g_uids = gallery_df["identity_uid"].to_numpy()
    report: dict = {
        "overall": compute_cmc(score_matrix, p_uids, g_uids),
        "by_difficulty": {},
        "by_alteration": {},
        "by_bucket": {},
    }
    probes_reset = probes_df.reset_index(drop=True)
    for level, idx in sorted(probes_reset.groupby("difficulty").groups.items()):
        i = np.asarray(list(idx), dtype=np.int64)
        report["by_difficulty"][str(level)] = compute_cmc(score_matrix[i], p_uids[i], g_uids)
    for alt, idx in sorted(probes_reset.groupby("alteration").groups.items()):
        i = np.asarray(list(idx), dtype=np.int64)
        report["by_alteration"][str(alt)] = compute_cmc(score_matrix[i], p_uids[i], g_uids)
    for (level, alt), idx in sorted(probes_reset.groupby(["difficulty", "alteration"]).groups.items()):
        i = np.asarray(list(idx), dtype=np.int64)
        report["by_bucket"][f"{level}/{alt}"] = compute_cmc(score_matrix[i], p_uids[i], g_uids)
    return report


def format_report_markdown(
    method_name: str,
    ver_report: dict | None = None,
    id_report: dict | None = None,
) -> str:
    """Render a concise Markdown summary table for logs and experiment tracking."""
    lines = [f"## Evaluation Report: {method_name}", ""]
    if ver_report:
        ov = ver_report["overall"]
        lines.append("### 1:1 Verification")
        lines.append("| Slice | Pairs | EER ↓ | AUC ↑ | TAR@1e-2 ↑ | TAR@1e-3 ↑ |")
        lines.append("|---|---:|---:|---:|---:|---:|")

        def _row(label: str, m: dict) -> str:
            return (
                f"| {label} | {m.get('n_pairs', 0)} | {m.get('eer', float('nan'))*100:.2f}% "
                f"| {m.get('auc', float('nan')):.4f} | {m.get('TAR@FAR=1e-02', float('nan'))*100:.2f}% "
                f"| {m.get('TAR@FAR=1e-03', float('nan'))*100:.2f}% |"
            )

        lines.append(_row("**Overall**", ov))
        for k, m in ver_report.get("by_difficulty", {}).items():
            lines.append(_row(f"Level: {k}", m))
        for k, m in ver_report.get("by_alteration", {}).items():
            lines.append(_row(f"Alt: {k}", m))
        for k, m in ver_report.get("by_impostor_type", {}).items():
            lines.append(_row(f"Impostor: {k}", m))
        lines.append("")

    if id_report:
        ov = id_report["overall"]
        lines.append("### 1:N Identification")
        lines.append("| Slice | Probes | Rank-1 ↑ | Rank-5 ↑ | Rank-10 ↑ |")
        lines.append("|---|---:|---:|---:|---:|")

        def _id_row(label: str, m: dict) -> str:
            return (
                f"| {label} | {m.get('n_probes', 0)} | {m.get('rank_1', float('nan'))*100:.2f}% "
                f"| {m.get('rank_5', float('nan'))*100:.2f}% | {m.get('rank_10', float('nan'))*100:.2f}% |"
            )

        lines.append(_id_row("**Overall**", ov))
        for k, m in id_report.get("by_difficulty", {}).items():
            lines.append(_id_row(f"Level: {k}", m))
        for k, m in id_report.get("by_alteration", {}).items():
            lines.append(_id_row(f"Alt: {k}", m))
        lines.append("")
    return "\n".join(lines)
