"""Core masking for MMS_FA's CTC path (vm/ctc_core.py, #20)."""
import numpy as np

from vm.ctc_core import core_frames, mask_outside_core, min_frames

BLANK = 0


def test_core_frames_are_the_frames_lying_wholly_inside_the_core():
    # 20 ms frames, core 0.50-1.00 s: frame 25 starts at 0.50, frame 49 ends at 1.00
    assert core_frames((0.5, 1.0), 0.02, 100) == (25, 50)
    # a core edge inside a frame excludes that frame
    assert core_frames((0.51, 0.99), 0.02, 100) == (26, 49)
    # clipped to the emission
    assert core_frames((0.0, 5.0), 0.02, 100) == (0, 100)


def test_frames_outside_the_core_may_only_emit_blank():
    em = np.log(np.full((6, 3), 1 / 3, dtype=np.float32))
    out = mask_outside_core(em, 2, 4, BLANK)
    assert np.isneginf(out[[0, 1, 4, 5]][:, 1:]).all()
    np.testing.assert_array_equal(out[:, BLANK], em[:, BLANK])
    np.testing.assert_array_equal(out[2:4], em[2:4])
    assert not np.isneginf(em).any()   # the input is not changed


def test_min_frames_counts_a_blank_between_repeated_tokens():
    assert min_frames([[1, 2], [3]]) == 3
    assert min_frames([[1, 1, 2]]) == 4        # "ll": l, blank, l, x
    assert min_frames([[1], [1]]) == 3         # word end == next word start: also a repeat
    assert min_frames([]) == 0


def test_emission_chunks_tile_the_audio_with_context_and_keep_each_core_once():
    from vm.ctc_core import emission_chunks
    hop = 320
    plan = emission_chunks(100_000, chunk=32_000, context=3_200, hop=hop)
    # (context start, context end, first kept frame, last kept frame or None = to the end)
    assert plan == [(0, 35_200, 0, 100), (28_800, 67_200, 10, 110), (60_800, 99_200, 10, 110),
                    (92_800, 100_000, 10, None)]


def test_short_audio_is_one_chunk():
    from vm.ctc_core import emission_chunks
    assert emission_chunks(5_000, chunk=32_000, context=3_200, hop=320) == [(0, 5_000, 0, None)]
