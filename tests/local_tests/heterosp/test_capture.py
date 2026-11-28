"""Capture must preserve exact masks and reject ambiguous records."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from fastvideo.attention.heterosp.capture import MaskRecorder, load_mask


class CaptureTests(unittest.TestCase):
    def test_csr_roundtrip_dense_and_variable_rows(self):
        meta = SimpleNamespace(num_prefix_tiles=1, num_video_tiles=3, tile_elems=4,
                               variable_block_sizes=torch.tensor([2, 4, 3, 1]),
                               untile_combined_index=torch.tensor([0, 1, 4, 5, 6, 7, 8, 9, 10, 12]),
                               video_tile_spans=((1, 4),), span_sparsities=(0.5,), VSA_sparsity=0.5,
                               exempt=True, current_timestep=0, packed_segments=(2, (1, 2, 4)), patch_size=(1, 1, 1))
        mask = torch.eye(4, dtype=torch.bool)[None, None].expand(1, 2, 4, 4).clone()
        mask[:, :, 0, :] = True
        mask[:, :, :, 0] = True
        mask[0, 1, 1, 2] = True
        with tempfile.TemporaryDirectory() as directory:
            recorder = MaskRecorder(Path(directory), 'p0', 42)
            recorder.record(mask, meta, 0)
            path = next((Path(directory) / 'masks').glob('*.npz'))
            np.testing.assert_array_equal(load_mask(path), mask.numpy())
            with self.assertRaises(FileExistsError):
                recorder.record(mask, meta, 0)
            invalid = mask.clone()
            invalid[:, :, 0, 2] = False
            with self.assertRaises(ValueError):
                recorder.record(invalid, meta, 1)


if __name__ == '__main__':
    unittest.main()
