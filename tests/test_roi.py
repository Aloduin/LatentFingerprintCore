import cv2
import numpy as np
import pytest
from scripts.scale_controls import roi_features

from latent_fingerprint_core.data.roi import ridge_roi, select_centers
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher


def test_native_cell_bounds_and_empty_points() -> None:
    mask = np.ones((4, 3), dtype=bool)
    mask[0, 1] = False
    xy = np.array([[1.99, 2], [2, 2], [3.1, 2], [4.99, 5.99], [5, 3], [3, 6]])
    assert select_centers(xy, mask, 8).tolist() == [False, True, False, True, False, False]
    assert select_centers(np.empty((0, 2)), mask, 8).size == 0
    with pytest.raises(ValueError):
        select_centers(xy, mask, 3)


def test_coherence_gate_rejects_background_and_preserves_ridges() -> None:
    img = np.full((96, 96), 255, np.uint8)
    img[:, :48] = 128 + 90 * np.cos(np.arange(48) * np.pi / 5)
    mask = ridge_roi(img, 0.35)
    assert mask[:, 10:35].all()
    assert not mask[:, 65:].any()
    assert np.all(~mask | ridge_roi(img))


@pytest.mark.parametrize(
    "base,filtered", [("D", "A"), ("D", "V"), ("D", "C"), ("B", "AB"), ("B", "BC")]
)
def test_filtered_descriptors_stay_aligned(base: str, filtered: str) -> None:
    img = np.random.default_rng(11).integers(0, 256, (98, 115), dtype=np.uint8)
    matcher = ClassicalLocalMatcher(resize_for_matching=160)
    (points, desc), _, _ = roi_features(img, matcher, 160, base)
    (kept, selected), _, count = roi_features(img, matcher, 160, filtered)
    assert count == len(points) > 0
    mask = np.ones_like(img, dtype=bool)
    if filtered in {"V", "C", "BC"}:
        mask = ridge_roi(img, None if filtered == "V" else 0.35)
    flags = select_centers(np.array([p.pt for p in points]), mask, 160)
    assert len(kept) == int(flags.sum())
    np.testing.assert_array_equal(selected, desc[flags])


def test_equalize_original_before_padding_once() -> None:
    img = np.random.default_rng(12).integers(0, 256, (100, 120), dtype=np.uint8)
    matcher = ClassicalLocalMatcher(resize_for_matching=128)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    padded = np.pad(equalized, ((14, 14), (4, 4)), constant_values=255)
    _, expected = matcher.extract_equalized(padded)
    (_, actual), _, _ = roi_features(img, matcher, 128, "B")
    np.testing.assert_array_equal(actual, expected)
