"""B0 ordering, capture integrity and dense oracle checks."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fastvideo.attention.heterosp.sparge.layout import PackedLayout, hilbert_order
from fastvideo.attention.heterosp.sparge.selector import Parameters, Selection, reference_attention
from fastvideo.attention.heterosp.sparge.records import save_record, load_record
from fastvideo.attention.heterosp.sparge.adapter import H3SpargeAttention


class ComponentTests(unittest.TestCase):
    def test_hilbert_cube_adjacency_and_known_orientation(self):
        np.testing.assert_array_equal(hilbert_order((2, 2, 2)), [0, 1, 3, 2, 6, 7, 5, 4])
        xyz = np.indices((8, 8, 8)).reshape(3, -1).T[hilbert_order((8, 8, 8))]
        self.assertTrue((np.abs(np.diff(xyz, axis=0)).sum(-1) == 1).all())
        order = hilbert_order((3, 5, 7))
        np.testing.assert_array_equal(np.sort(order), np.arange(105))

    def test_prefix_and_multiple_video_regions(self):
        layout = PackedLayout((7, 13, (3, 5, 7), (2, 2, 2)), ('text', 'audio', 'video', 'reference'))
        order, labels, _ = layout.arrays()
        np.testing.assert_array_equal(order[:20], np.arange(20))
        self.assertTrue((labels[20:125] == 2).all())
        np.testing.assert_array_equal(np.sort(order[125:]), np.arange(125, 133))
        forward, inverse = layout.indices('cpu')
        x = torch.arange(layout.length)
        torch.testing.assert_close(x[forward][inverse], x, atol=0, rtol=0)

    def test_record_tail_roundtrip_and_corruption(self):
        layout = PackedLayout((3, 2, (3, 5, 17)), ('text', 'audio', 'video'))
        mask = torch.ones(1, 2, 3, 5, dtype=torch.bool)
        mask[0, 1, 1, 3] = False
        selection = Selection(mask, torch.ones(1, 2, 3, dtype=torch.bool),
                              torch.ones(1, 2, 5, dtype=torch.bool), 128, 64, 64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mask.npz'
            args = dict(prompt_id='p0', seed=1, step=0, layer=0, input_source='synthetic')
            save_record(path, selection, layout, Parameters(), **args)
            actual, *_ = load_record(path)
            np.testing.assert_array_equal(actual, mask.numpy())
            with self.assertRaises(FileExistsError):
                save_record(path, selection, layout, Parameters(), **args)
            with np.load(path, allow_pickle=False) as archive:
                values = {k: archive[k] for k in archive.files}
            meta = json.loads(str(values['metadata']))
            meta['prompt_id'] = 'tampered'
            values['metadata'] = json.dumps(meta)
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_record(path)


    def test_masked_reference_matches_token_softmax(self):
        torch.manual_seed(18)
        q, k, v = [torch.randn(1, 2, 260, 64) for _ in range(3)]
        mask = torch.tensor([[[[1,0,1,0,1],[0,1,0,1,0],[1,1,1,1,1]]]], dtype=torch.bool).expand(1,2,3,5)
        selection = Selection(mask, None, None, 128, 64)
        token_mask = mask.repeat_interleave(128, -2).repeat_interleave(64, -1)[..., :260, :260]
        scores = (q @ k.transpose(-1,-2) / 8).masked_fill(~token_mask, -torch.inf)
        expected = scores.softmax(-1) @ v
        torch.testing.assert_close(reference_attention(q,k,v,selection), expected, atol=1e-6, rtol=1e-5)

    def test_adapter_restores_dense_h3_semantics(self):
        class DenseSelector:
            def select(self, q, k, parameters):
                b,h,n,_ = q.shape
                return Selection(torch.ones(b,h,(n+127)//128,(n+63)//64,dtype=torch.bool), None,None,128,64)
        layout=PackedLayout((7,13,(3,5,7)),('text','audio','video'))
        adapter=H3SpargeAttention(DenseSelector(),layout,execution='reference')
        q,k,v=[torch.randn(1,layout.length,2,64) for _ in range(3)]
        with torch.inference_mode():
            actual,_=adapter(q,k,v)
            expected=torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
            with self.assertRaises(ValueError): adapter(q,k,v,gate_compress=q)
            with self.assertRaises(ValueError): adapter(q,k,v,original_seq_len=4)
        with self.assertRaises(RuntimeError): adapter(q,k,v)

    def test_invalid_parameters(self):
        for kwargs in ({'tau':0},{'theta':2},{'pv_threshold':float('nan')}):
            with self.assertRaises(ValueError): Parameters(**kwargs)
        with self.assertRaises(ValueError):
            H3SpargeAttention(None,None,Parameters(pv_threshold=10),execution='reference')


if __name__ == '__main__':
    unittest.main()
