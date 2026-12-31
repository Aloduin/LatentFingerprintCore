import cv2
import numpy as np
import pytest
from scripts.error_diagnostics import cutoff, subject_folds
from scripts.scale_controls import translate_points

from latent_fingerprint_core.models.classical import ClassicalLocalMatcher


def test_negative_budget_never_splits_ties() -> None:
    negatives = np.array([1.0, 1.0] + [0.0] * 98)
    assert cutoff(negatives) == 1.0
    assert cutoff(np.arange(99)) == 98
    assert cutoff(np.arange(100)) == 98
    with pytest.raises(ValueError):
        cutoff(np.array([np.nan]))


def test_calibration_and_test_do_not_share_subjects() -> None:
    a, b = np.indices((7, 7)).reshape(2, -1)
    masks = list(subject_folds(a, b))
    assert len(masks) == 21
    for cal, test in masks:
        assert cal.sum() == 25 and test.sum() == 4
        assert not set(np.r_[a[cal], b[cal]]) & set(np.r_[a[test], b[test]])


def test_native_translation_preserves_metadata() -> None:
    k = cv2.KeyPoint(2.25, 4.5, 3, 45, 0.5, 2, 1)
    t = translate_points([k], (5, 6), 10)[0]
    assert t.pt == (4.25, 6.5) and k.pt == (2.25, 4.5)
    assert (t.size, t.angle, t.response, t.octave, t.class_id) == (3, 45, 0.5, 2, 1)
    with pytest.raises(ValueError):
        translate_points([k], (12, 6), 10)


def test_trace_does_not_change_score() -> None:
    xy = [(10, 10), (32, 15), (22, 70), (45, 50), (85, 60), (60, 23), (83, 83), (30, 67)]
    points = [cv2.KeyPoint(x, y, 3) for x, y in xy]
    desc = np.eye(len(points), dtype=np.float32)
    matcher = ClassicalLocalMatcher()
    info = {}
    feat = (points, desc)
    assert matcher.match_features(feat, feat, diagnostics=info) == matcher.match_features(
        feat, feat
    )
    assert info["inliers"] == info["unique_targets"] == len(points)
    assert info["scale"] == pytest.approx(1)
    assert info["center_shift"] == pytest.approx(0)
    assert info["span"] == pytest.approx(np.hypot(75, 73))
    assert matcher.match_features(([], None), feat, diagnostics=info) == 0
    assert info["inliers"] == 0 and np.isnan(info["scale"])
