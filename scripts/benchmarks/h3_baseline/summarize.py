#!/usr/bin/env python3
"""Summarize H3 benchmark samples and calibrate a deliberately simple Ring cost estimate."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from baseline import write_csv


def interpolate_latency(samples, message_bytes):
    """Interpolate measured P2P latency, never extrapolate beyond measured sizes."""
    if not samples or not samples[0][0] <= message_bytes <= samples[-1][0]:
        raise ValueError("KV message size must lie within the measured P2P size range")
    for size, latency in samples:
        if size == message_bytes:
            return latency
    for (left, a), (right, b) in zip(samples, samples[1:]):
        if left < message_bytes < right:
            return a + (b - a) * (message_bytes - left) / (right - left)
    raise ValueError("Invalid communication samples")


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in ("prompt_id", "P", "variant", "step", "layer", "rank"))
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        result = dict(zip(("prompt_id", "P", "variant", "step", "layer", "rank"), key))
        result["samples"] = len(group)
        for metric in ("e2e_s", "attn_ms", "ulysses_a2a_ms", "proj_ms", "qkv_proj_ms", "out_proj_ms", "ffn_ms", "layer_ms"):
            values = [float(r[metric]) for r in group if r.get(metric)]
            if values:
                result[metric] = statistics.median(values)
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--communication", type=Path)
    parser.add_argument("--ring-size", type=int, default=4)
    parser.add_argument("--kv-message-bytes", type=int,
                        help="Actual planned KV send-buffer bytes, including padding; required for Ring estimate")
    parser.add_argument("--dit-flops-per-forward", type=float,
                        help="Global model FLOPs per DiT forward; use executed sparse FLOPs for sparse MFU")
    parser.add_argument("--peak-tflops-per-gpu", type=float, help="BF16 non-structured-sparse peak per GPU")
    parser.add_argument("--flops-source", help="FLOP accounting method and hardware peak source")
    args = parser.parse_args()
    if args.ring_size < 2:
        parser.error("ring-size must be >= 2")
    mfu_inputs = (args.dit_flops_per_forward, args.peak_tflops_per_gpu, args.flops_source)
    if any(v is not None for v in mfu_inputs) and not all(mfu_inputs):
        parser.error("MFU requires all of --dit-flops-per-forward, --peak-tflops-per-gpu, --flops-source")
    if all(mfu_inputs) and (args.dit_flops_per_forward <= 0 or args.peak_tflops_per_gpu <= 0):
        parser.error("FLOPs and peak must be positive")
    with (args.baseline / "metrics.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    medians = summarize(raw)
    write_csv(args.baseline / "summary.csv", medians)
    report = {"mfu": None, "ring_estimate": None,
              "notes": ["Layer measurements include instrumentation overhead.",
                        "MFU uses summed measured DiT block spans; excludes text encoding, VAE and export.",
                        "Ring compute estimate is single-GPU VSA attention divided by P, not a Ring measurement.",
                        "Selection, pooling and gate costs need not scale as 1/P; validate at stage 4."]}
    if all(mfu_inputs):
        forwards = {}
        for row in raw:
            if row.get("layer_ms"):
                key = tuple(row[k] for k in ("prompt_id", "repeat", "step", "P", "rank"))
                forwards[key] = forwards.get(key, 0.0) + float(row["layer_ms"])
        critical = {}
        for key, milliseconds in forwards.items():
            critical[key[:-1]] = max(critical.get(key[:-1], 0), milliseconds)
        report["mfu"] = {"source": args.flops_source, "flops_per_forward": args.dit_flops_per_forward,
                         "peak_tflops_per_gpu": args.peak_tflops_per_gpu,
                         "median_fraction": statistics.median(
                             args.dit_flops_per_forward / (ms / 1000 * int(key[-1]) * args.peak_tflops_per_gpu * 1e12)
                             for key, ms in critical.items())}
    if args.communication:
        if not args.kv_message_bytes or args.kv_message_bytes <= 0:
            parser.error("Communication calibration requires positive --kv-message-bytes")
        with (args.communication / "metrics.csv").open() as stream:
            comm = list(csv.DictReader(stream))
        groups = {}
        for row in comm:
            if row["primitive"] == "send_recv" and int(row["P"]) == args.ring_size:
                groups.setdefault(int(row["message_bytes"]), []).append(float(row["comm_latency_us"]))
        samples = sorted((size, statistics.median(values)) for size, values in groups.items())
        comm_ms = interpolate_latency(samples, args.kv_message_bytes) / 1000
        single = [r for r in medians if r["P"] == "1" and "attn_ms" in r]
        if not single:
            parser.error("Ring estimate requires single-GPU attention measurements")
        estimates = [{**{k: r[k] for k in ("prompt_id", "step", "layer")},
                      "estimated_compute_ms": r["attn_ms"] / args.ring_size,
                      "measured_comm_ms": comm_ms,
                      "estimated_exposed_comm_ms": max(0, comm_ms - r["attn_ms"] / args.ring_size)} for r in single]
        write_csv(args.baseline / "ring_estimate.csv", estimates)
        compute = statistics.median(r["estimated_compute_ms"] for r in estimates)
        report["ring_estimate"] = {"P": args.ring_size, "kv_message_bytes": args.kv_message_bytes,
                                   "median_compute_ms": compute, "comm_ms": comm_ms,
                                   "consider_larger_scale": compute >= comm_ms}
    (args.baseline / "cost_model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
