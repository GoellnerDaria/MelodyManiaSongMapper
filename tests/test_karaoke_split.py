import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup" / "smoke"))
from karaoke_split import backing_of, lead_energy_share  # noqa: E402


def test_backing_is_what_the_lead_leaves_of_the_vocal_stem():
    vocals = np.array([[1.0, 0.5, -1.0], [0.0, 2.0, 1.0]], dtype=np.float32)
    lead = np.array([[0.75, 0.5, -0.25], [0.0, 1.0, 1.5]], dtype=np.float32)
    out = backing_of(vocals, lead)
    np.testing.assert_allclose(out, [[0.25, 0.0, -0.75], [0.0, 1.0, -0.5]])
    assert out.dtype == np.float32


def test_lead_energy_share_is_the_leads_share_of_the_vocal_energy():
    vocals = np.array([[2.0, -2.0, 2.0, -2.0]], dtype=np.float32)
    assert lead_energy_share(vocals, vocals / 2) == pytest.approx(0.25)
    assert lead_energy_share(vocals, vocals) == pytest.approx(1.0)


def test_lead_and_vocals_of_different_shapes_are_refused():
    with pytest.raises(ValueError, match="shape"):
        backing_of(np.zeros((2, 10)), np.zeros((2, 11)))
    with pytest.raises(ValueError, match="shape"):
        lead_energy_share(np.ones((2, 11)), np.ones((2, 10)))


def test_share_of_a_silent_vocal_stem_is_refused():
    with pytest.raises(ValueError, match="silent"):
        lead_energy_share(np.zeros((2, 10)), np.zeros((2, 10)))
