"""CPU tests for H3 benchmark log parsing, communication accounting, and metric aggregation."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/benchmarks/h3_baseline"
sys.path.insert(0, str(SCRIPTS))
from baseline import parse_layers, write_csv
from communication import remote_bytes
from summarize import interpolate_latency, summarize


class H3BenchmarkMetricsTests(unittest.TestCase):
    def test_profile_excludes_warmup_and_preserves_rank_step_repeat(self):
        lines = []
        for i in range(800):
            for rank in range(2):
                record = dict(rank=rank, step=999 - (i // 50 % 4), layer=i % 50,
                              attention=0.123456, qkv_proj=0.2, out_proj=0.1,
                              feed_forward=0.4, block_total=0.9)
                lines.append("worker log H3_LAYER_MS " + json.dumps(record))
        rows = parse_layers("\n".join(lines), "p", 2, 3)
        self.assertEqual(len(rows), 1200)
        self.assertEqual(rows[0]["repeat"], 0)
        self.assertEqual(rows[-1]["repeat"], 2)
        self.assertEqual(rows[-1]["step"], 3)
        self.assertEqual(rows[-1]["rank"], 1)
        self.assertEqual(rows[0]["attn_ms"], 0.123456)
        with self.assertRaises(ValueError):
            parse_layers("\n".join(lines[:-1]), "p", 2, 3)

    def test_payload_uses_collective_specific_semantics(self):
        self.assertEqual(remote_bytes("send_recv", 1000000, 4), 1000000)
        self.assertEqual(remote_bytes("all_gather", 1000000, 4), 3000000)
        self.assertEqual(remote_bytes("all_to_all", 1000000, 4), 750000)

    def test_latency_does_not_extrapolate(self):
        samples = [(100, 10.0), (300, 30.0)]
        self.assertEqual(interpolate_latency(samples, 200), 20.0)
        self.assertEqual(interpolate_latency(samples, 100), 10.0)
        with self.assertRaises(ValueError):
            interpolate_latency(samples, 301)
        with self.assertRaises(ValueError):
            interpolate_latency([], 100)

    def test_mfu_uses_slowest_rank_and_global_peak(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(prompt_id="p", repeat="0", step="0", P="4", rank=str(rank),
                         layer=str(layer), layer_ms=duration)
                    for rank, duration in ((0, 1), (1, 2), (2, 1), (3, 1)) for layer in range(2)]
            write_csv(root / "metrics.csv", rows)
            subprocess.run([sys.executable, str(SCRIPTS / "summarize.py"), "--baseline", str(root),
                            "--dit-flops-per-forward", "8000000000", "--peak-tflops-per-gpu", "1",
                            "--flops-source", "synthetic test fixture"], check=True, capture_output=True)
            report = json.loads((root / "cost_model.json").read_text())
            self.assertEqual(report["mfu"]["median_fraction"], 0.5)
            self.assertIsNone(report["ring_estimate"])

    def test_medians_do_not_mix_ranks_or_prompts(self):
        rows = [dict(prompt_id=p, P="4", variant="ulysses", step="0", layer="0", rank=r, attn_ms=str(t))
                for p in ("p0", "p1") for r in ("0", "1") for t in (1, 2, 90)]
        result = summarize(rows)
        self.assertEqual(len(result), 4)
        self.assertTrue(all(row["attn_ms"] == 2 and row["samples"] == 3 for row in result))


if __name__ == "__main__":
    unittest.main()
