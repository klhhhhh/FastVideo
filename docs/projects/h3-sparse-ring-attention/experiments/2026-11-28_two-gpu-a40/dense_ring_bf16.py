# SPDX-License-Identifier: Apache-2.0
"""Run the repository's dense Ring worker with the BF16 compute default set."""
from pathlib import Path
import runpy

import torch

if __name__ == '__main__':
    torch.set_default_dtype(torch.bfloat16)
    runpy.run_path(str(Path.cwd() / 'fastvideo/tests/distributed/test_ring_attention.py'), run_name='__main__')
