# Deferred projection and communication scheduling (stage 7)

## Implementation and per-file rationale

- `attention/heterosp/transport.py`: explicit begin/finish protocol shared by
  simulation and NCCL. A dedicated CUDA stream waits for producing operations;
  consumer waits and record_stream protect storage lifetime. Async operations
  retain send buffers and work handles. Record payloads per phase and receive
  allocation peaks. Pending transfers are drained on local exceptions.
- `heterosp/selective.py`: send the first selected K block as soon as the exact
  QK mask is known. Pipeline remote KV rounds with local/previous-block compute,
  using bounded double buffering. Send only V for the already-transferred K.
- `heterosp/sparse.py`: optional deferred V/gate callback, QK pooling and selector
  before V projection, then independent V pooling for the unchanged coarse term.
- `heterosp/balanced.py`: retain prefix split-KV and select pipelined video work.
- `attention/ring_attention.py`: pass the deferred projection through the H3
  adapter, preserving valid local lengths and inference-only constraints.
- `models/dits/minimax_h3.py`: project QK first for the overlap variant, apply
  native QK normalization/partial RoPE, and defer V/gate until K is in flight.
  Preserve the existing shared-input QKV projection path for other variants.
- `tests/local_tests/heterosp/test_sparse_execution.py`: compare deferred and
  precomputed projection inputs bitwise, native VSA within BF16 tolerance,
  payload conservation, and one projector invocation per simulated rank.
- `tests/local_tests/heterosp/test_transport.py`: async producer lifetime and
  rejection of unfinished transfers, alongside uneven dense Ring tests.

## Evidence and boundaries

Executed the component unittest suite: 12 tests PASS on one GB10, including
real sparse CUDA kernels for 2/4/8 simulated ranks. Deferred V/gate and the
precomputed overlap path produce identical outputs and transfer totals.
Pre-commit validates changed core modules. Simulation copies payloads at begin
and checks their consumption at finish; it does not measure concurrency.

The implementation establishes stream dependencies but does not prove speedup.
Prefix exchange and split-KV remain blocking; local/previous video attention
is the overlapped compute. Head-group pipelining remains conditional on a
measured tail, as requested by the plan. No tail profile exists on this host.
Real NCCL overlap, exposed communication, receive memory, full-model projection
numerics and end-to-end improvement over balanced Ring remain pending.
