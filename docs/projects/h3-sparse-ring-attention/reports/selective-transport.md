# Exact sparse transfers (stage 6)

## Implementation and file rationale

- `attention/heterosp/selective.py`: derive selected whole-tile, all-head
  payloads independently at both endpoints. Lockstep consumes one source per
  Ring-distance round; direct P2P consumes two peers per bounded wave. An
  all-to-allv variant provides the requested collective comparison.
- `heterosp/transport.py`: execute variable-split all-to-all with NCCL, omit
  zero-element P2P operations, retain zero-size replies in the shared protocol.
- `heterosp/balanced.py` and `sparse.py`: change only video KV movement while
  preserving fixed layout, prefix split-KV, exact selection and coarse/gate.
- `models/dits/minimax_h3.py`: accept the three additional experimental variants.
- `tests/local_tests/heterosp/test_sparse_execution.py`: native-kernel parity,
  equal payload counts across selective variants, and fewer bytes than the
  full video Ring for the sparse test fixture.

## Evidence and limits

The first test attempt caught a missing variant forwarding argument: the byte
comparison detected that all paths still executed full Ring. The call was fixed
and the same test rerun. This regression assertion is retained.

Nine configurations use real CUDA BF16 kernels with 2/4/8 simulated ranks on
one GB10. Tests compare outputs with native H3 VSA and mask hashes across ranks.
The direct path currently waits for its bounded wave before consuming it;
independent communication/computation scheduling is a separate stage 7 change.
All-to-allv deliberately allocates all peer buffers and is a comparison path.

No real NCCL peer traffic or latency has been measured on this one-GPU host.
Byte savings on this small random fixture do not establish production savings:
real 56-head union demand can be substantially denser. Hardware performance
acceptance remains pending.
