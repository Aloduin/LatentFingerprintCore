from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scripts.scale_controls import check_reference, point_counts


def test_edge_counts_use_original_bounds_with_odd_padding() -> None:
    # 20 by 18 image in a 25 square. Origin is (2, 3).
    xy = np.array([[2, 3], [1, 6], [22, 16], [10, 11], [13, 12], [14, 12], [12, 21]])
    assert point_counts(xy, (18, 20), 25) == (7, 5, 3)
    assert point_counts(np.empty((0, 2)), (18, 20), 25) == (0, 0, 0)


def test_reference_requires_pair_alignment_and_matching_scores(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    pairs = pd.DataFrame({"pair_id": [2, 5], "label": [1, 0]})
    scores = np.array([0.5, 0.3])
    pairs.assign(score=scores).to_csv(path, index=False)
    check_reference(path, pairs, scores)
    with pytest.raises(ValueError, match="alignment"):
        check_reference(path, pairs.iloc[::-1].reset_index(drop=True), scores)
    with pytest.raises(AssertionError):
        check_reference(path, pairs, scores[::-1])
