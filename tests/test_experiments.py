from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scripts.audit_protocols import COLUMNS, audit_pairs, enumerate_pairs, pilot
from scripts.scale_pilot import native_canvas

from latent_fingerprint_core.evaluation.metrics import compute_eer, compute_tar_at_far


@pytest.mark.parametrize("labels,expected", [([0, 1, 0, 1, 1], 2 / 3), ([1, 1, 0, 1, 0], 1 / 3)])
def test_eer_brackets_crossing(labels, expected):
    assert compute_eer(labels, np.arange(5, 0, -1))[0] == pytest.approx(expected)


def test_tied_roc_and_missing_class():
    labels = [0, 1, 0, 1, 0, 1]
    scores = [3, 3, 2, 2, 1, 1]
    assert compute_eer(labels, scores)[0] == pytest.approx(0.5)
    assert compute_tar_at_far(labels, scores, (0.67,))["TAR@FAR=7e-01"] == pytest.approx(2 / 3)
    assert np.isnan(compute_eer([1], [1])[0])
    assert np.isnan(compute_tar_at_far([0], [1])["TAR@FAR=1e-02"])


def test_native_canvas_does_not_resample():
    img = np.arange(15, dtype=np.uint8).reshape(3, 5)
    canvas = native_canvas(img, 8)
    assert np.array_equal(canvas[2:5, 1:6], img)
    assert (canvas == 255).sum() == 49
    with pytest.raises(ValueError):
        native_canvas(img, 4)


def test_protocol_keys_and_sampling():
    def rows(domain):
        return [
            SimpleNamespace(
                dataset=domain,
                sample_id=f"{domain}{i}",
                path=str(i),
                raw_subject_id=str(i // 4),
                region=str(i // 2),
                difficulty="standard",
                identity_uid=f"{domain}{i // 2}",
            )
            for i in range(6)
        ]

    left, right = rows("crossmatch"), rows("uareu")
    samples = {r.sample_id: r for r in left + right}
    f = pd.DataFrame(enumerate_pairs(left, right), columns=COLUMNS)
    assert f.label.sum() == 12
    assert audit_pairs(f, samples, True)["unique_negative"] == 24
    assert len(list(enumerate_pairs(left))) == 15
    p = pilot(f)
    assert len(p) == 24 and p.pair_id.is_unique and p.equals(pilot(f))
    f.loc[0, "label"] = 0
    with pytest.raises(ValueError, match="wrong label"):
        audit_pairs(f, samples, True)
