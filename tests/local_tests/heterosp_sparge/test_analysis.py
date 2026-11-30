"""B1 traffic accounting checked against independent token enumeration."""
import unittest

import numpy as np

from fastvideo.attention.heterosp.sparge.layout import PackedLayout
from fastvideo.attention.heterosp.sparge.analysis import measure, owners


class AnalysisTests(unittest.TestCase):
    def test_traffic_matches_independent_token_enumeration(self):
        rng = np.random.default_rng(9)
        layout = PackedLayout((7, 13, (3, 5, 17)), ('text', 'audio', 'video'))
        for bq, bk in ((128, 64), (64, 128)):
            nq, nk = (layout.length+bq-1)//bq, (layout.length+bk-1)//bk
            mask = rng.random((2, 3, nq, nk)) > .5
            mask[..., 0] = True
            for p in (1, 2, 4, 8):
                for mode in ('hilbert_contiguous', 'interval_cyclic', 'spatial_3d'):
                    result, demand = measure(mask, np.ones(mask.shape[:-1], bool),
                        np.ones((*mask.shape[:2], nk), bool), layout, bq, bk, p, mode, head_dim=64)
                    owner = owners(layout, p, mode)
                    sent, received, work = np.zeros(p, int), np.zeros(p, int), np.zeros(p, int)
                    for b in range(2):
                        for h in range(3):
                            needs = [set() for _ in range(p)]
                            for q in range(layout.length):
                                r = owner[q]
                                for k in range(layout.length):
                                    if mask[b, h, q//bq, k//bk]:
                                        work[r] += 1
                                        if owner[k] != r:
                                            needs[r].add(k)
                            for r, keys in enumerate(needs):
                                for k in keys:
                                    received[r] += 2*64*2
                                    sent[owner[k]] += 2*64*2
                    np.testing.assert_array_equal(result['estimated_kv_bytes_sent'], sent)
                    np.testing.assert_array_equal(result['estimated_kv_bytes_recv'], received)
                    np.testing.assert_array_equal(result['qk_pair_work'], work)
                    self.assertEqual(sum(sent), sum(received))



if __name__ == '__main__':
    unittest.main()
