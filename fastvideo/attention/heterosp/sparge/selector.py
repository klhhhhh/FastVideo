# SPDX-License-Identifier: Apache-2.0
"""Optional, pinned upstream CDF semantics, including K smoothing and flags."""
from dataclasses import dataclass
import importlib
import hashlib
import importlib.util
from pathlib import Path
import subprocess

import torch

UPSTREAM_COMMIT = 'ae5b629ebb41e41f86b3ea2ab5a3283f13ac151a'


@dataclass(frozen=True)
class Parameters:
    tau: float = 0.9
    theta: float = 0.6
    pv_threshold: float = 50.0

    def __post_init__(self) -> None:
        if not 0 < self.tau <= 1 or not -1 <= self.theta <= 1 or not 0 <= self.pv_threshold < float('inf'):
            raise ValueError('Require 0 < tau <= 1, -1 <= theta <= 1 and finite nonnegative PV threshold')


@dataclass
class Selection:
    mask: torch.Tensor
    query_similar: torch.Tensor
    key_similar: torch.Tensor
    query_block: int
    key_block: int
    head_dim: int | None = None


class UpstreamCDF:
    """Load the upstream Triton selector without requiring its CUDA extension.

    An explicit source checkout is useful on unsupported build environments.
    Native attention still requires the installed CUDA package; there is no
    automatic substitution of the reference evaluator for native execution.
    """

    def __init__(self, source=None) -> None:
        self.source = None if source is None else Path(source).resolve()
        if self.source is None:
            self.utils = importlib.import_module('spas_sage_attn.utils')
        else:
            revision = subprocess.check_output(['git', '-C', str(self.source), 'rev-parse', 'HEAD'], text=True).strip()
            if revision != UPSTREAM_COMMIT:
                raise ValueError(f'Expected upstream commit {UPSTREAM_COMMIT}, got {revision}')
            changes = subprocess.check_output(
                ['git', '-C', str(self.source), 'diff', 'HEAD', '--', 'spas_sage_attn/utils.py'], text=True)
            if changes:
                raise ValueError('Upstream selector source must be unmodified')
            spec = importlib.util.spec_from_file_location('heterosp_upstream_sparge_utils',
                                                          self.source / 'spas_sage_attn/utils.py')
            if spec is None or spec.loader is None:
                raise ImportError('Cannot load upstream Sparge selector')
            self.utils = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.utils)

        expected = 'eecf9109d12bbf34e853e327c4fa8f1b60e66dca74ec1a6ca355236bbbd06325'
        if hashlib.sha256(Path(self.utils.__file__ or "").read_bytes()).hexdigest() != expected:
            raise ValueError('Installed selector source does not match the pinned upstream revision')

    @staticmethod
    def blocks(device) -> tuple:
        return (64, 128) if torch.cuda.get_device_capability(device) == (9, 0) else (128, 64)

    def select(self, q, k, parameters) -> Selection:
        """Inputs are contiguous BHND, after RoPE and video permutation."""
        if not q.is_cuda or q.shape != k.shape or q.ndim != 4 or q.shape[-1] not in (64, 128):
            raise ValueError('Selector requires matching CUDA BHND Q/K with head dim 64 or 128')
        if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or k.device != q.device:
            raise ValueError('Selector requires matching FP16/BF16 Q/K on one device')
        q, k = q.contiguous(), k.contiguous()
        bq, bk = self.blocks(q.device)
        threshold = self.utils.hyperparameter_check(parameters.theta, q.shape[1], q.device)
        km = k.mean(dim=-2, keepdim=True)
        mask, *_ = self.utils.get_block_map_meansim_fuse_quant(q,
                                                               k,
                                                               km,
                                                               BLKQ=bq,
                                                               BLKK=bk,
                                                               simthreshd1=parameters.theta,
                                                               cdfthreshd=parameters.tau,
                                                               return_lut=False)
        # Capture the exact fused selector flags, including centered K. Extra
        # pooling is intentional in this instrumentation path, not a speed claim.
        _, query_similar, *_ = self.utils.get_pool_sim_triton_simmean_fuse_quant(q, None, bq, threshold)
        _, key_similar, *_ = self.utils.get_pool_sim_triton_simmean_fuse_quant(k, km, bk, threshold)
        return Selection(mask, query_similar, key_similar, bq, bk, q.shape[-1])

    @staticmethod
    def native(q, k, v, parameters) -> torch.Tensor:
        core = importlib.import_module('spas_sage_attn.core')
        return core.spas_sage2_attn_meansim_cuda(q,
                                                 k,
                                                 v,
                                                 simthreshd1=parameters.theta,
                                                 cdfthreshd=parameters.tau,
                                                 pvthreshd=parameters.pv_threshold,
                                                 smooth_k=True,
                                                 tensor_layout='HND')


def reference_attention(q, k, v, selection) -> torch.Tensor:
    """FP32 masked attention oracle; excludes quantization and online PV skips.

    Process one query block at a time to avoid materializing an N x N mask.
    This is a correctness evaluator, never a substitute for Sparge kernel timing.
    """
    bq, bk = selection.query_block, selection.key_block
    out = torch.empty_like(q)
    key_ids = torch.arange(k.shape[-2], device=k.device) // bk
    for row in range(selection.mask.shape[-2]):
        qs = slice(row * bq, min((row + 1) * bq, q.shape[-2]))
        scores = q[..., qs, :].float() @ k.float().transpose(-1, -2) * q.shape[-1]**-0.5
        allowed = selection.mask[..., row, :].index_select(-1, key_ids)
        scores.masked_fill_(~allowed.unsqueeze(-2), -torch.inf)
        out[..., qs, :] = (scores.softmax(-1) @ v.float()).to(q.dtype)
    return out
