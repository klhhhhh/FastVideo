#!/usr/bin/env python3
"""Run with torchrun: NCCL neighbor P2P, all-gather and equal-split all-to-all.

message_bytes is the input buffer size on each rank. Bandwidth is logical
remote payload / maximum rank latency, not an estimate of physical link traffic.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import statistics
import time

from baseline import capture, write_csv


def remote_bytes(primitive, message_bytes, world_size):
    if primitive == "send_recv":
        return message_bytes
    if primitive == "all_gather":
        return message_bytes * (world_size - 1)
    if primitive == "all_to_all":
        return message_bytes * (world_size - 1) // world_size
    raise ValueError(primitive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--sizes-mb", nargs="+", type=float,
                        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 270, 512])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 3 or args.iterations < 1 or any(s <= 0 for s in args.sizes_mb):
        parser.error("Need repeats >= 3, iterations >= 1 and positive sizes")
    import torch
    import torch.distributed as dist
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        parser.error("NCCL communication requires torchrun with at least two GPUs")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    rank = dist.get_rank()
    try:
        # Every rank checks the same path before collecting; avoid rank-0-only errors/deadlocks.
        run = args.run_dir.resolve()
        if run.exists():
            raise FileExistsError(run)
        dist.barrier()
        if rank == 0:
            run.mkdir(parents=True)
            (run / "config.yaml").write_text(json.dumps({**vars(args), "run_dir": str(run), "P": world_size,
                                                         "MB": 1000000, "warmup_iterations": args.iterations}, indent=2))
            (run / "env.txt").write_text(capture(["nvidia-smi"]) + capture(["nvidia-smi", "topo", "-m"]) +
                                          capture(["git", "rev-parse", "HEAD"]) +
                                          f"torch={torch.__version__} CUDA={torch.version.cuda} NCCL={torch.cuda.nccl.version()}\n" +
                                          json.dumps({k: v for k, v in os.environ.items() if k.startswith("NCCL_")}))
        dist.barrier()
        rows = []
        for size_mb in args.sizes_mb:
            # BF16 and equal split divisibility; record exact allocated size.
            elements = int(size_mb * 1000000) // (2 * world_size) * world_size
            if elements == 0:
                raise ValueError("Message is too small for this world size")
            for primitive in ("send_recv", "all_gather", "all_to_all"):
                src = torch.randn(elements, device="cuda", dtype=torch.bfloat16)
                dst = torch.empty(elements * (world_size if primitive == "all_gather" else 1),
                                  device="cuda", dtype=src.dtype)

                def operation():
                    if primitive == "send_recv":
                        requests = dist.batch_isend_irecv([
                            dist.P2POp(dist.isend, src, (rank + 1) % world_size),
                            dist.P2POp(dist.irecv, dst, (rank - 1) % world_size),
                        ])
                        for request in requests:
                            request.wait()
                    elif primitive == "all_gather":
                        dist.all_gather_into_tensor(dst, src)
                    else:
                        dist.all_to_all_single(dst, src)

                for _ in range(args.iterations):
                    operation()
                torch.cuda.synchronize()
                for repeat in range(args.repeats):
                    dist.barrier()
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    wall_start = time.perf_counter()
                    start.record()
                    for _ in range(args.iterations):
                        operation()
                    end.record()
                    end.synchronize()
                    wall_ms = (time.perf_counter() - wall_start) * 1000 / args.iterations
                    elapsed_ms = start.elapsed_time(end) / args.iterations
                    times = torch.tensor([elapsed_ms, wall_ms], device="cuda", dtype=torch.float64)
                    dist.all_reduce(times, op=dist.ReduceOp.MAX)
                    latency_ms, max_wall_ms = times.tolist()
                    actual_bytes = src.numel() * src.element_size()
                    payload = remote_bytes(primitive, actual_bytes, world_size)
                    if rank == 0:
                        rows.append(dict(primitive=primitive, P=world_size, repeat=repeat,
                                         message_bytes=actual_bytes, output_buffer_bytes=dst.numel() * dst.element_size(),
                                         bytes_sent=payload, bytes_recv=payload,
                                         comm_latency_us=latency_ms * 1000, wall_latency_us=max_wall_ms * 1000,
                                         comm_bw_gbps=payload / (latency_ms * 1e6)))
                        write_csv(run / "metrics.csv", rows)
                del src, dst
        if rank == 0:
            summary = []
            for primitive in ("send_recv", "all_gather", "all_to_all"):
                for size in sorted({r["message_bytes"] for r in rows}):
                    group = [r for r in rows if r["primitive"] == primitive and r["message_bytes"] == size]
                    summary.append(dict(primitive=primitive, P=world_size, message_bytes=size,
                                        comm_latency_us=statistics.median(r["comm_latency_us"] for r in group),
                                        comm_bw_gbps=statistics.median(r["comm_bw_gbps"] for r in group)))
            write_csv(run / "summary.csv", summary)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
