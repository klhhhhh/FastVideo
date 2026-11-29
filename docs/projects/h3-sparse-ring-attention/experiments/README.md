# Experiment Data and Analysis

Create a `<date>_<feature>_<configuration>` subdirectory for each actual run.
Include the experiment record, configuration, lightweight raw samples, and
analysis tables. Use the [experiment template](../templates/experiment-record.md)
and link the run from its implementation report.

Available records:

- `baseline-validation/`: environment and baseline tooling checks.
- `component-replay/`: initial 19-test implementation run, retained as historical evidence.
- `component-replay-final/`: expanded 21-test run including real FA2 and empty ranks.
- `joint-placement-checks/`: final static-cover integration validation and component measurements.
- The [two-A40 run](2026-11-28_two-gpu-a40/README.md) covers real NCCL attention and packed DiT parity, tile demand, and payload.
- The [trained FastH3 experiment](2026-11-28_native-fine-a40/README.md) covers attention replay and full-checkpoint video generation on two A40s.
- The [forward follow-up](2026-11-28_native-fine-a40/forward-study.md) records resident-block controls, PCIe contention, FP32 Overlap, and offline demand. The [optimization results](../optimization-results.md) collect the measured gains and next experiments.
- The [early-KV transport study](2026-11-28_early-kv-a40/README.md) compares real resident forwards, FP8 and head-group precision, and demand at 1344 × 768.

See each run's source hashes. An intermediate successful run may precede later
source changes. The trained-checkpoint generation timings use recorded prompt
conditioning. The [baseline report](../reports/baseline-instrumentation.md)
records historical environment checks.

Store large artifacts in run directories or external storage and record their
locations and checksums. Do not commit weights, videos, or large traces here.
