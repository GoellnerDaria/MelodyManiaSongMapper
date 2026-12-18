import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup" / "smoke"))
from vocal_ensemble import average_stems  # noqa: E402


def test_average_is_the_sample_wise_mean_of_the_stems():
    a = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[3.0, 2.0, 1.0], [1.0, -1.0, 0.5]], dtype=np.float32)
    out = average_stems([a, b])
    np.testing.assert_allclose(out, [[2.0, 2.0, 2.0], [0.5, -0.5, 0.25]])
    assert out.dtype == np.float32


def test_stems_of_different_shapes_are_refused():
    with pytest.raises(ValueError, match="shape"):
        average_stems([np.zeros((2, 10)), np.zeros((2, 11))])


def test_no_stems_is_refused():
    with pytest.raises(ValueError):
        average_stems([])
