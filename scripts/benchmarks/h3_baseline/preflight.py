#!/usr/bin/env python3
"""Check the selected Python environment and run a tiny BF16 VSA/timer CUDA smoke test.

No checkpoint weights are downloaded. --check-model queries repository metadata only.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

from baseline import MODEL, ROOT, capture

sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()
    import torch
    import fastvideo
    import fastvideo_kernel
    import fastvideo.envs as envs
    from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl, MiniMaxH3VSAMetadataBuilder
    from fastvideo.models.dits.minimax_h3_vsa_fp4 import _StageTimer
    report = {"python": sys.executable, "torch": torch.__version__, "cuda": torch.version.cuda,
              "nccl": torch.cuda.nccl.version(), "fastvideo": fastvideo.__file__,
              "fastvideo_kernel": fastvideo_kernel.__file__,
              "kernel_version": importlib.metadata.version("fastvideo-kernel"),
              "gpu_count": torch.cuda.device_count(), "gpu": torch.cuda.get_device_name(),
              "free_disk_bytes": shutil.disk_usage(ROOT).free,
              "topology": capture(["nvidia-smi", "topo", "-m"])}
    if args.check_model:
        from huggingface_hub import HfApi, try_to_load_from_cache
        info = HfApi().model_info(MODEL, files_metadata=True)
        report["model"] = {"id": info.id, "revision": info.sha,
                           "repository_bytes": sum(f.size or 0 for f in info.siblings),
                           "config_cached": isinstance(try_to_load_from_cache(MODEL, "transformer/config.json"), str)}
    with envs.override_external("FASTVIDEO_VSA_TRITON", "1"), envs.override_external("FASTVIDEO_VSA_SM100A", "0"):
        meta = MiniMaxH3VSAMetadataBuilder().build(
            current_timestep=0, patch_size=(1, 1, 1), VSA_sparsity=0.9,
            packed_segments=(17, 9, (5, 8, 8)), device=torch.device("cuda"), tile_size=64)
        impl = MiniMaxH3VSAImpl(num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5)
        timer = _StageTimer()
        timer.enabled = True
        torch.manual_seed(123)
        with torch.inference_mode():
            qkv = [torch.randn(1, meta.total_seq_length, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
            tq, tk, tv = [impl.tile(x, meta).clone() for x in qkv]
            gate = torch.randn_like(tq) * 0.1
            reference = impl.forward(tq, tk, tv, gate, meta)
            for layer in range(2):
                with timer.layer(layer), timer.span("block_total"):
                    with timer.span("attention"):
                        output = impl.forward(tq, tk, tv, gate, meta)
            totals = timer.flush()
            assert torch.isfinite(output).all()
            torch.testing.assert_close(reference, output, rtol=0, atol=0)
            assert set(timer.last_layers) == {0, 1}
            assert all(v["attention"] > 0 for v in timer.last_layers.values())
            assert abs(totals["attention"] - sum(v["attention"] for v in timer.last_layers.values())) <= 0.051
            try:
                with timer.layer(3), timer.span("failure"):
                    raise ValueError("test cleanup")
            except ValueError:
                pass
            assert timer.layer_idx is None
            timer.flush()
    report["smoke"] = "passed: BF16 Triton VSA tile64/sparsity0.9, edge padding, active gate, timer parity and cleanup"
    report["limitations"] = ["Smoke test is not an end-to-end baseline or a performance measurement."]
    if report["gpu_count"] < 4:
        report["limitations"].append("Four-GPU Ulysses and NCCL benchmarks require another host.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
