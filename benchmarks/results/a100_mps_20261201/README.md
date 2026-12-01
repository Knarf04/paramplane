# MPS off and on (8 x A100 node, 2026-12-01) — OPTIMIZATION.md section 3, and the first step of section 2

Package source hash `8f425488…` (the working tree with the packed layout). The MPS control daemon was started inside one job step
(`mps_run.sh`: default compute mode, one server for all eight GPUs), and stopped at its end. With MPS on, all 74 GPU tests of the
package pass on the node (CUDA IPC memory, interprocess events, NVSHMEM, killed worker, lost owner). One run on one machine.

**The 4-layer trace under MPS** (`summary.json`, `trace_*.json`; Bamba-9B-v2, layers 0 to 3, a block of 64 tokens, 4 owners, one
worker, event delivery, 20 passes). Milliseconds, medians; "MPS off" is `../a100_trace_4layers_packed_20261201/`:

| | pipelined, MPS off | pipelined, MPS on | serial sum, MPS on |
|---|---|---|---|
| resident (no transfers) | 18.27 | 18.26 | |
| peer, per-parameter | 25.58 | **21.35** | 26.34 |
| peer, flat | 25.13 | **20.59** | 25.07 |
| peer, packed | 29.78 | **24.49** | 29.29 |
| NVSHMEM, per-parameter | 25.43 | **21.56** | 26.83 |
| NVSHMEM, flat | 22.79 | **20.45** | 25.16 |
| NVSHMEM, packed | 28.63 | **24.48** | 29.91 |

With MPS the pipelined forward is 2.34 ms (NVSHMEM, flat) to 5.29 ms (peer, packed) shorter, and 4.5 to 5.4 ms below its own
serial sum: transfers now largely hide behind computation. A cold run of four layers cannot reach the resident time: the first
layer must arrive before anything computes. The reference computed from this run's own isolated timings is in
`../a100_range_20261201/README.md`; proximity to an earlier estimate does not show that all avoidable overhead is gone. The
per-parameter layout is close to flat but still 0.76 ms (peer) and 1.11 ms (NVSHMEM) slower over the four layers; with peer copies
the two ranges of the 20 passes do not overlap (21.30..21.53 against 20.55..20.89), with NVSHMEM they do (21.13..22.00 against
20.24..21.80). The packed layout still pays its second pass. Peer copies and NVSHMEM are within 0.2 ms of each other.

MPS is a demonstrated mitigation for this workload on this machine. Compatibility is claimed only as far as the package's 74
GPU tests, which pass with it on. Transfers measured alone are also slightly shorter with
MPS (1.9 to 2.0 ms against 2.0 to 2.1 for a per-parameter layer).

**Isolated transfer shapes** (`transfer_shapes.py`, synthetic PyTorch copies: a 528 MiB unit written to cuda:0 by another process
while this process computes 4.9 ms of small kernels on cuda:0). What the delivery adds to the computation alone, milliseconds:

| shape | MPS off | MPS on |
|---|---|---|
| one remote copy of the whole unit | 0.45 | 0.30 |
| direct: 3 remote quarters (three GPUs) + 1 local quarter, straight to their place | 0.58 | 0.46 |
| packed: the same quarters to staging, then the copy-out | 1.83 | 1.22 |
| per-parameter: 21 remote + 7 local pieces | 3.10 | 0.44 |

Without MPS the direct four-range shape costs about as little as a single copy and a fifth of the per-parameter shape; this is
the shape of direct per-unit range placement (OPTIMIZATION.md section 2, the `range` layout). With MPS the per-parameter shape
is as cheap as the direct one, and only the packed shape, with its second pass, stays expensive.

Caveats. Synthetic shapes are PyTorch copies, not NVSHMEM and not the model. MPS changes fault isolation (clients share a server
process) and was not tested for the failure cases beyond the package's own tests. The node's GPUs were in default compute mode.
