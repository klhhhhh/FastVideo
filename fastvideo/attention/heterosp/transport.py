# SPDX-License-Identifier: Apache-2.0
"""Phase-ordered communication shared by one-process simulation and NCCL."""
from dataclasses import dataclass
from typing import Any
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: torch.dtype
    device: torch.device


@dataclass
class Exchange:
    label: str
    sends: dict[int, torch.Tensor]
    receives: dict[int, TensorSpec]


def simulate(programs):
    """Advance all rank generators to each communication boundary before copying.

    Timing is intentionally not returned: this validates dependencies, not overlap.
    """
    world = len(programs)
    replies: list[Any] = [None] * world
    results, done = [None] * world, [False] * world
    stats = [dict(bytes_sent=0, bytes_recv=0) for _ in programs]
    while True:
        events = []
        for rank, program in enumerate(programs):
            try:
                events.append(program.send(replies[rank]))
            except StopIteration as stop:
                results[rank], done[rank] = stop.value, True
                events.append(None)
        if all(done):
            return results, stats
        if any(done) or len({e.label for e in events}) != 1:
            raise ValueError('Ranks reached different communication phases')
        replies = [{} for _ in programs]
        for source, event in enumerate(events):
            for destination, tensor in event.sends.items():
                spec = events[destination].receives.get(source)
                if spec is None or tuple(tensor.shape) != spec.shape or tensor.dtype != spec.dtype:
                    raise ValueError('Send/receive contract mismatch')
                replies[destination][source] = tensor.to(spec.device).clone()
                amount = tensor.numel() * tensor.element_size()
                stats[source]['bytes_sent'] += amount
                stats[destination]['bytes_recv'] += amount
        for rank, event in enumerate(events):
            if set(replies[rank]) != set(event.receives):
                raise ValueError('A receive has no matching send')


def run_nccl(program, group, stats=None):
    """Drive the same rank program with real NCCL; never emulate ranks on one GPU."""
    if dist.get_backend(group) != 'nccl':
        raise ValueError('Real transport requires an NCCL process group')
    result = None
    if stats is None:
        stats = dict(bytes_sent=0, bytes_recv=0)
    while True:
        try:
            event = program.send(result)
        except StopIteration as stop:
            return stop.value
        result, ops, storage = {}, [], []
        for peer, spec in sorted(event.receives.items()):
            tensor = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            result[peer] = tensor
            ops.append(dist.P2POp(dist.irecv, tensor, dist.get_global_rank(group, peer), group))
            stats['bytes_recv'] += tensor.numel() * tensor.element_size()
        for peer, tensor in sorted(event.sends.items()):
            tensor = tensor.contiguous()
            storage.append(tensor)
            ops.append(dist.P2POp(dist.isend, tensor, dist.get_global_rank(group, peer), group))
            stats['bytes_sent'] += tensor.numel() * tensor.element_size()
        for request in dist.batch_isend_irecv(ops) if ops else []:
            request.wait()
