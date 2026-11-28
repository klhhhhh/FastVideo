# SPDX-License-Identifier: Apache-2.0
"""Phase-ordered communication shared by one-process simulation and NCCL."""
from dataclasses import dataclass
from typing import Any
import math
import weakref
import torch
import torch.distributed as dist

_INITIALIZED_GROUPS: weakref.WeakSet = weakref.WeakSet()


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
    collective: bool = False


@dataclass
class BeginExchange:
    exchange: Exchange

    @property
    def label(self) -> str:
        return self.exchange.label


@dataclass
class FinishExchange:
    label: str


def simulate(programs):
    """Advance every rank to communication boundaries; never report GPU overlap."""
    world = len(programs)
    replies: list[Any] = [None] * world
    results, done = [None] * world, [False] * world
    pending: list[dict] = [{} for _ in programs]
    stats = [dict(bytes_sent=0, bytes_recv=0, peak_pending_receive_bytes=0) for _ in programs]
    while True:
        events = []
        for rank, program in enumerate(programs):
            try:
                events.append(program.send(replies[rank]))
            except StopIteration as stop:
                results[rank], done[rank] = stop.value, True
                events.append(None)
        if all(done):
            if any(pending):
                raise ValueError('Unconsumed asynchronous exchanges')
            return results, stats
        if any(done) or len({(type(e), e.label) for e in events}) != 1:
            raise ValueError('Ranks reached different communication phases')
        if isinstance(events[0], FinishExchange):
            replies = [pending[r].pop(e.label) for r, e in enumerate(events)]
            continue
        asynchronous = isinstance(events[0], BeginExchange)
        if asynchronous:
            events = [e.exchange for e in events]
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
            buffers = list(replies[rank].values()) + [t for reply in pending[rank].values() for t in reply.values()]
            stats[rank]['peak_pending_receive_bytes'] = max(stats[rank]['peak_pending_receive_bytes'],
                                                            sum(t.numel() * t.element_size() for t in buffers))
            if asynchronous:
                if event.label in pending[rank]:
                    raise ValueError('Duplicate asynchronous exchange label')
                pending[rank][event.label] = replies[rank]
        if asynchronous:
            replies = [None] * world


@dataclass
class Pending:
    replies: dict
    requests: list
    storage: list
    stream: Any

    def wait(self) -> dict:
        # Work.wait inserts the NCCL completion dependency on the consumer stream.
        for request in self.requests:
            request.wait()
        consumer = torch.cuda.current_stream()
        consumer.wait_stream(self.stream)
        for tensor in self.storage + list(self.replies.values()):
            tensor.record_stream(consumer)
        return self.replies


def post_exchange(event: Exchange, group, stream, stats: dict) -> Pending:
    """Retain producers and receive buffers until the consuming stream waits."""
    stream.wait_stream(torch.cuda.current_stream())
    result, requests, storage = {}, [], []
    with torch.cuda.stream(stream):
        if event.collective:
            world = dist.get_world_size(group)
            exemplar = next(iter(event.sends.values()))
            sent = [event.sends[p].numel() if p in event.sends else 0 for p in range(world)]
            received = [math.prod(event.receives[p].shape) if p in event.receives else 0 for p in range(world)]
            outgoing = torch.cat([event.sends[p].reshape(-1) for p in range(world) if p in event.sends])
            incoming = exemplar.new_empty(sum(received))
            requests.append(dist.all_to_all_single(incoming, outgoing, received, sent, group=group, async_op=True))
            storage = [outgoing, incoming]
            offset = 0
            for p in range(world):
                if p in event.receives:
                    result[p] = incoming[offset:offset + received[p]].view(event.receives[p].shape)
                offset += received[p]
        else:
            ops = []
            for peer, spec in sorted(event.receives.items()):
                tensor = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                result[peer] = tensor
                if tensor.numel():
                    ops.append(dist.P2POp(dist.irecv, tensor, dist.get_global_rank(group, peer), group))
            for peer, tensor in sorted(event.sends.items()):
                tensor = tensor.contiguous()
                tensor.record_stream(stream)
                storage.append(tensor)
                if tensor.numel():
                    ops.append(dist.P2POp(dist.isend, tensor, dist.get_global_rank(group, peer), group))
            requests = dist.batch_isend_irecv(ops) if ops else []
    sent_bytes = sum(t.numel() * t.element_size() for t in event.sends.values())
    recv_bytes = sum(t.numel() * t.element_size() for t in result.values())
    stats['bytes_sent'] += sent_bytes
    stats['bytes_recv'] += recv_bytes
    stats.setdefault('phases', []).append(dict(label=event.label, bytes_sent=sent_bytes, bytes_recv=recv_bytes))
    return Pending(result, requests, storage, stream)


def run_nccl(program, group, stats=None):
    """Execute the same program using a dedicated CUDA communication stream."""
    if dist.get_backend(group) != 'nccl':
        raise ValueError('Real transport requires an NCCL process group')
    if group not in _INITIALIZED_GROUPS:
        # NCCL's first batched P2P call otherwise requires every rank to participate,
        # which sparse empty-demand ranks need not do. Bootstrap once collectively.
        bootstrap = torch.zeros(1, device='cuda')
        dist.all_reduce(bootstrap, group=group)
        _INITIALIZED_GROUPS.add(group)
    result = None
    if stats is None:
        stats = dict(bytes_sent=0, bytes_recv=0)
    stream = torch.cuda.Stream()
    pending: dict[str, Pending] = {}
    try:
        while True:
            try:
                event = program.send(result)
            except StopIteration as stop:
                if pending:
                    raise ValueError('Unconsumed asynchronous exchanges') from None
                return stop.value
            if isinstance(event, FinishExchange):
                result = pending.pop(event.label).wait()
            else:
                asynchronous = isinstance(event, BeginExchange)
                exchange = event.exchange if asynchronous else event
                if exchange.label in pending:
                    raise ValueError('Duplicate asynchronous exchange label')
                operation = post_exchange(exchange, group, stream, stats)
                buffers = list(operation.replies.values()) + [t for p in pending.values() for t in p.replies.values()]
                stats['peak_pending_receive_bytes'] = max(stats.get('peak_pending_receive_bytes', 0),
                                                          sum(t.numel() * t.element_size() for t in buffers))
                if asynchronous:
                    pending[exchange.label] = operation
                    result = None
                else:
                    result = operation.wait()
    finally:
        # Local exceptions must not free live send buffers before NCCL completes.
        for operation in pending.values():
            operation.wait()
