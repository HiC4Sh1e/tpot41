"""CPU oracle for the optional TP8 selection paths in run_megamla_v3.

Run with python -m unittest discover -s bench -p test_short_select.py.
This models the histogram and DMA spans. An Ascend run is still needed
to exercise device memory ordering, instruction selection and timing.
"""
import unittest

import numpy as np


def packed_counts(codes, old_cutoff, step):
    """Reproduce the eight vector accumulators and the FP32 bit casts."""
    assert len(codes) % 64 == 0 and 0 < len(codes) < 32 * 64
    low = old_cutoff + np.array([1, 2, 3, 4, 5, 6, 7, 0]) * step
    values = codes.reshape(-1, 64, 1)
    words = np.where(values >= low + 8 * step, 2049, values >= low)
    packed = words.astype(np.float32).sum(axis=0).sum(axis=0)
    bits = (packed + np.float32(8388608)).view(np.uint32)
    lanes = np.arange(16)
    shifts = np.where((lanes > 6) & (lanes < 15), 11, 0).astype(np.uint32)
    fields = (bits[lanes & 7] >> shifts) & np.uint32(2047)
    return (fields + np.uint32(0x4B000000)).view(np.float32) - np.float32(8388608)


def direct_select(scores):
    """Compute disjoint writes from the same ten local plans used by V6/V7."""
    n_tiles = (len(scores) + 63) // 64
    padded = np.pad(scores, (0, 64 * n_tiles - len(scores)), constant_values=-2)
    offsets = (np.arange(11) * n_tiles // 10) * 64
    slices = np.split(padded, offsets[1:-1])
    cutoff = 0
    strict = np.zeros(10, dtype=np.int32)
    for shift in (12, 8, 4, 0):
        step = 1 << shift
        probes = cutoff + (np.arange(1, 17) % 16) * step
        hist = []
        for codes in slices:
            counts = np.count_nonzero(codes[:, None] >= probes, axis=0)
            if 0 < len(codes) < 32 * 64:
                packed = packed_counts(codes, cutoff, step)
                np.testing.assert_array_equal(packed, counts)
                counts = packed.astype(np.int32)
            hist.append(counts)
        hist = np.array(hist)
        digit = np.count_nonzero(hist[:, :15].sum(axis=0) >= 512)
        cutoff += digit * step
        if digit < 15:
            strict = hist[:, digit]
    equal = hist[:, digit - 1] - strict
    ties = 512 - strict.sum()
    picks = np.full(512, -1, dtype=np.int32)
    # Reverse the order to ensure that lane 0 cannot supply another lane's state.
    for lane in reversed(range(10)):
        taken = min(ties, equal[:lane].sum())
        start = strict[:lane].sum() + taken
        mine = min(equal[lane], ties - taken)
        codes = slices[lane]
        keep = codes > cutoff
        keep[np.flatnonzero(codes == cutoff)[:mine]] = True
        # V12 first compacts ties when only a prefix of them is accepted.
        if 0 < len(codes) <= 55 * 64:
            stop_tie = np.flatnonzero(codes == cutoff)[mine-1]+1 if mine else 0
            positions = np.arange(len(codes))
            compact = (codes > cutoff) | ((codes == cutoff) & (positions < stop_tie))
            np.testing.assert_array_equal(keep, compact)
        indices = offsets[lane] + np.flatnonzero(keep)
        stop = start + len(indices)
        if stop > 512 or np.any(picks[start:stop] != -1):
            raise AssertionError(f"overlapping or out-of-range span {lane=} {start=} {stop=}")
        picks[start:stop] = indices
    return picks


class ShortSelectTest(unittest.TestCase):
    def check(self, scores):
        self.assertGreaterEqual(np.count_nonzero(scores >= 0), 512)
        selected = np.argsort(-scores, kind="stable")[:512]
        np.testing.assert_array_equal(direct_select(scores), np.sort(selected))

    def test_ties_and_maximum_packed_value(self):
        # All ties, including all four digits equal to 15 (strict inherited).
        for value in (0, 0xFFFF, 0xF0F0, 0x7FFF):
            self.check(np.full(31 * 64 * 10, value, dtype=np.int32))

    def test_row_boundaries_and_masked_scores(self):
        rng = np.random.default_rng(7129)
        for pos in (6144, 16384):
            for ratio in (1, 2):
                for row in range(6):
                    n = (pos + row + 1) // ratio
                    scores = rng.integers(0xBAA0, 0xBAC0, n, dtype=np.int32)
                    scores[::5] = -1
                    self.check(scores)

    def test_partial_tiles_and_fallback(self):
        rng = np.random.default_rng(1117)
        # Cover empty lanes, mixed short/long lanes, and the multichunk case.
        for n in (512, 513, 31 * 64 * 10 + 1, 32 * 64 * 10, 524288):
            self.check(rng.integers(0, 65536, n, dtype=np.int32))

    def test_only_one_nonempty_write(self):
        scores = np.full(6144, -1, dtype=np.int32)
        scores[7:519] = 0
        self.check(scores)


if __name__ == "__main__":
    unittest.main()
