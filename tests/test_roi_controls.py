import cv2
import numpy as np
import pytest
from scripts.roi_random import sample_indices
from scripts.scale_controls import roi_features

from latent_fingerprint_core.data.preprocessing import enhance_gabor
from latent_fingerprint_core.models.classical import ClassicalLocalMatcher


def test_gabor_on_native_pixels_before_odd_padding() -> None:
    img = np.random.default_rng(31).integers(0, 256, (117, 104), dtype=np.uint8)
    matcher = ClassicalLocalMatcher(resize_for_matching=160, max_features=800)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    expected = np.pad(
        enhance_gabor(equalized, lambd=6.5), ((21, 22), (28, 28)), constant_values=255
    )
    _, desc = cv2.SIFT_create(nfeatures=800).detectAndCompute(expected, None)
    (_, actual), _, count = roi_features(img, matcher, 160, "D1")
    assert count > 0
    np.testing.assert_array_equal(desc, actual)


def test_matched_draw_is_reproducible_sorted_and_image_specific() -> None:
    pool = np.arange(1, 200, 2)
    ids = sample_indices(pool, 55, "a", 1)
    assert len(ids) == 55 and np.all(np.diff(ids) > 0) and np.isin(ids, pool).all()
    assert not np.array_equal(ids, sample_indices(pool, 55, "b", 1))
    assert not np.array_equal(ids, sample_indices(pool, 55, "a", 2))
    np.testing.assert_array_equal(ids, sample_indices(pool, 55, "a", 1))
    np.testing.assert_array_equal(pool, sample_indices(pool, len(pool), "a", 1))
    assert sample_indices(pool, 0, "a", 1).size == 0
    with pytest.raises(ValueError):
        sample_indices(pool, 101, "a", 1)
