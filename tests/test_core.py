"""Unit tests for core invariants: open-set split isolation, metrics, minutiae, and ArcFace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from latent_fingerprint_core.data.splits import assign_subject_disjoint_splits, generate_verification_pairs
from latent_fingerprint_core.evaluation.metrics import compute_cmc, compute_eer, compute_verification_metrics
from latent_fingerprint_core.fusion import fuse_scores, normalize_scores, tune_weights_grid
from latent_fingerprint_core.models.minutiae import CrossingNumberMinutiaeExtractor, LocalStarMinutiaeMatcher


def _synthetic_manifest(n_subjects: int = 20) -> pd.DataFrame:
    rows = []
    for s in range(1, n_subjects + 1):
        gender = "F" if s % 4 == 0 else "M"
        for finger in ("index", "thumb"):
            uid = f"syn::{s}_Left_{finger}"
            rows.append(
                {
                    "sample_id": f"real_{s}_{finger}",
                    "dataset": "syn",
                    "modality": "fingerprint",
                    "path": f"/tmp/{s}_{finger}.bmp",
                    "subject_id": f"syn::{s}",
                    "raw_subject_id": str(s),
                    "gender": gender,
                    "hand": "Left",
                    "region": finger,
                    "identity_uid": uid,
                    "is_real": True,
                    "is_latent": False,
                    "difficulty": "Real",
                    "alteration": "None",
                    "sensor": "syn",
                    "dpi": 0,
                    "width": 96,
                    "height": 103,
                    "bpp": 32,
                    "split": "unassigned",
                }
            )
            for alt in ("CR", "Obl"):
                rows.append(
                    {
                        "sample_id": f"alt_{s}_{finger}_{alt}",
                        "dataset": "syn",
                        "modality": "fingerprint",
                        "path": f"/tmp/{s}_{finger}_{alt}.bmp",
                        "subject_id": f"syn::{s}",
                        "raw_subject_id": str(s),
                        "gender": gender,
                        "hand": "Left",
                        "region": finger,
                        "identity_uid": uid,
                        "is_real": False,
                        "is_latent": False,
                        "difficulty": "Easy",
                        "alteration": alt,
                        "sensor": "syn",
                        "dpi": 0,
                        "width": 96,
                        "height": 103,
                        "bpp": 32,
                        "split": "unassigned",
                    }
                )
    return pd.DataFrame(rows)


def test_open_set_split_no_leakage():
    df = _synthetic_manifest(n_subjects=20)
    out = assign_subject_disjoint_splits(df, train_subjects=12, val_subjects=4, test_subjects=4, seed=7)
    train_s = set(out.loc[out["split"] == "train", "subject_id"])
    val_s = set(out.loc[out["split"] == "val", "subject_id"])
    test_s = set(out.loc[out["split"] == "test", "subject_id"])
    assert not (train_s & val_s)
    assert not (train_s & test_s)
    assert not (val_s & test_s)
    assert len(train_s) == 12 and len(val_s) == 4 and len(test_s) == 4


def test_verification_pairs_include_hard_impostors():
    df = _synthetic_manifest(n_subjects=10)
    pairs = generate_verification_pairs(df, pairs_per_bucket=8, hard_impostor_ratio=0.5, seed=1)
    assert (pairs["label"] == 1).sum() == (pairs["label"] == 0).sum()
    neg_types = set(pairs.loc[pairs["label"] == 0, "pair_type"])
    assert "impostor_same_subject" in neg_types
    assert "impostor_same_region" in neg_types
    # Genuine must share identity, impostors must not
    gen = pairs[pairs["label"] == 1]
    imp = pairs[pairs["label"] == 0]
    assert (gen["identity_a"] == gen["identity_b"]).all()
    assert (imp["identity_a"] != imp["identity_b"]).all()


def test_metrics_perfect_separation():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.85, 0.95, 0.1, 0.2, 0.05, 0.15])
    m = compute_verification_metrics(labels, scores)
    assert m["eer"] == pytest.approx(0.0, abs=1e-6)
    assert m["auc"] == pytest.approx(1.0, abs=1e-6)
    eer, _ = compute_eer(labels, scores)
    assert eer == pytest.approx(0.0, abs=1e-6)

    mat = np.array([[0.9, 0.1, 0.2], [0.2, 0.8, 0.1]])
    cmc = compute_cmc(mat, np.array(["a", "b"]), np.array(["a", "b", "c"]))
    assert cmc["rank_1"] == 1.0


def test_minutiae_extractor_and_matcher_synthetic_ridges():
    yy, xx = np.mgrid[0:160, 0:160]
    # Sinusoidal ridge pattern with a phase break creating minutiae
    phase = xx * 0.55 + np.where((xx > 75) & (yy > 80), 3.1, 0.0)
    img = (127.5 + 110.0 * np.sin(phase)).clip(0, 255).astype(np.uint8)
    ext = CrossingNumberMinutiaeExtractor(image_size=160)
    ms = ext.extract(img)
    matcher = LocalStarMinutiaeMatcher()
    prep = matcher.prepare(ms)
    score_self = matcher.match_prepared(prep, prep)
    assert score_self >= 0.0


def test_score_fusion_calibration():
    labels = np.array([1, 1, 1, 0, 0, 0])
    a = normalize_scores(np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.0]), "zscore")
    b = normalize_scores(np.array([10.0, 9.0, 8.0, 2.0, 1.0, 0.5]), "zscore")
    w, eer = tune_weights_grid(labels, {"a": a, "b": b}, step=0.25)
    assert eer == pytest.approx(0.0, abs=1e-6)
    fused = fuse_scores({"a": a, "b": b}, w)
    assert fused.shape == labels.shape


def test_adapter_registry_complete():
    from latent_fingerprint_core.data.adapters import list_adapters

    names = set(list_adapters())
    expected = {
        "socofing",
        "crossmatch",
        "uareu",
        "fvc",
        "fingerprint_bitmaps",
        "tsinghua_palm",
        "bmpd",
    }
    assert expected.issubset(names)


def test_arcface_loss_forward():
    torch = pytest.importorskip("torch")
    from latent_fingerprint_core.models.deep.losses import ArcFaceLoss, SubCenterArcFaceLoss, SupConLoss

    emb = torch.randn(8, 32)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    for loss_fn in [
        ArcFaceLoss(32, num_classes=5),
        SubCenterArcFaceLoss(32, num_classes=5, sub_centers=2),
        SupConLoss(),
    ]:
        val = loss_fn(emb, labels)
        assert torch.isfinite(val) and val.item() >= 0.0
