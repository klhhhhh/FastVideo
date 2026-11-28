# SPDX-License-Identifier: Apache-2.0
"""Attention programs independent of the transport driver."""
import torch
from .transport import Exchange, TensorSpec


def partial_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allowed=None) -> tuple:
    """Portable FP32 partial output and natural-log LSE, including empty rows."""
    shape = (q.shape[0], q.shape[2], q.shape[1])
    if k.shape[1] == 0:
        return q.new_zeros((*shape, q.shape[-1]), dtype=torch.float32), q.new_full(shape,
                                                                                   -torch.inf,
                                                                                   dtype=torch.float32)
    scores = q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-1, -2) / q.shape[-1]**0.5
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    lse = torch.logsumexp(scores, -1)
    shift = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    weights = torch.exp(scores - shift.unsqueeze(-1))
    return weights @ v.transpose(1, 2).float(), lse


def merge(left: tuple | None, right: tuple) -> tuple:
    if left is None:
        return right
    a, x = left
    b, y = right
    lse = torch.logaddexp(x, y)
    shift = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    return a * torch.exp(x - shift).unsqueeze(-1) + b * torch.exp(y - shift).unsqueeze(-1), lse


def dense_ring(q, k, v, rank, lengths, kernel='reference'):
    """Uneven local shards, real local Q, and one circulating KV block per phase."""
    ranks, state = len(lengths), None
    block = torch.stack((k, v))
    for step in range(ranks):
        if q.shape[1] == 0 or block.shape[2] == 0:
            partial = partial_attention(q, block[0], block[1])
        elif kernel == 'fa2':
            from fastvideo.attention.ring.kernels.attention import flash_attn_forward
            out, lse = flash_attn_forward(q, block[0], block[1], causal=False, softcap=0.0)
            partial = out.transpose(1, 2).float(), lse.float()
        elif kernel == 'reference':
            partial = partial_attention(q, block[0], block[1])
        else:
            raise ValueError('Unknown dense kernel')
        state = merge(state, partial)
        if step + 1 < ranks:
            source = (rank - step - 1) % ranks
            previous, following = (rank - 1) % ranks, (rank + 1) % ranks
            shape = (2, q.shape[0], lengths[source], q.shape[2], q.shape[3])
            received = yield Exchange(f'dense_ring_{step}', {following: block},
                                      {previous: TensorSpec(shape, q.dtype, q.device)})
            block = received[previous]
    assert state is not None
    return state[0].transpose(1, 2).to(q.dtype)


def sparse_partial(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, qtiles, ktiles, mask) -> tuple:
    """Return FP32 partial output and LSE; CUDA uses the actual fused kernel."""
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        allowed = mask[:, :, qtiles[:, None], ktiles[None, :]]
        return partial_attention(q, k, v, allowed)
    from .sparse_kernel import accumulate_cuda
    shape = (q.shape[0], q.shape[2], q.shape[1])
    maximum = q.new_full(shape, -torch.inf, dtype=torch.float32)
    denominator = q.new_zeros(shape, dtype=torch.float32)
    numerator = q.new_zeros((*shape, q.shape[-1]), dtype=torch.float32)
    accumulate_cuda(q, k, v, qtiles, ktiles, mask, (maximum, denominator, numerator), q.shape[-1]**-0.5)
    return numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1), maximum + denominator.log()
