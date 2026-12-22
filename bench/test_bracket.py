"""Compare the narrowed radix search with exact stable Top-512 selection."""
import unittest
import numpy as np


def picks(codes):
    # The vector plan computes per-lane "strictly greater" counts. With
    # best_k=15 their upper bound comes from the previous histogram.
    shards = np.array_split(codes, 10)
    upper = np.zeros(10, dtype=np.int64)
    cutoff = 0xb700
    enclosed = False
    work = 0
    for digit in (16, 12, 8, 4, 0):
        if enclosed and digit >= 8:
            continue
        shift = 8 if digit == 16 else digit
        bins = cutoff + (np.arange(16) << shift)
        counts = np.stack([len(s) - np.searchsorted(np.sort(s), bins) for s in shards])
        k = int((counts[:,1:].sum(0) >= 512).sum())
        work += 1
        cutoff += k << shift
        if k < 15:
            upper = counts[:,k+1]
        if digit == 16:
            enclosed = 0 < k < 15
            if not enclosed:
                cutoff = 0
                upper = np.zeros_like(upper)
        if digit == 0:
            equal = counts[:,k] - upper
    np.testing.assert_array_equal(upper, [(s > cutoff).sum() for s in shards])
    np.testing.assert_array_equal(equal, [(s == cutoff).sum() for s in shards])
    need = 512 - upper.sum()
    tied = np.flatnonzero(codes == cutoff)[:need]
    selected = np.sort(np.r_[np.flatnonzero(codes > cutoff), tied])
    return selected, work


class BracketTests(unittest.TestCase):
    def check_picks(self, values):
        ref = np.argsort(-values, kind="stable")[:512]
        actual, work = picks(values)
        self.assertEqual(work, 3 if 0xb800 <= values[ref[-1]] < 0xc600 else 5)
        np.testing.assert_array_equal(actual, np.sort(ref))

    def test_edges_and_ties(self):
        for edge in [0, 1, 15, 0x7fff, 0x8000, 0xfffe, 0xffff,
                     *[0xb700+i*256+j for i in range(16) for j in (-1,0,1)]]:
            self.check_picks(np.full(619, edge))
            self.check_picks(np.r_[np.full(511, 0xffff), np.full(13,edge), np.full(99,-1)])

    def test_randomized(self):
        rng = np.random.default_rng(41)
        for i in range(300):
            low, high = [(0,65536),(0xb800,0xc600),(0xb845,0xb849)][i%3]
            values = rng.integers(low,high,size=rng.integers(1024,8500))
            values[::4] = -1
            self.check_picks(values)
