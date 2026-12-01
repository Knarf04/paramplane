# The `range` layout, with MPS off and on (8 x A100 node, 2026-12-01) — OPTIMIZATION.md section 2

`layout="range"`: each unit's bytes, in slot order, cut into one contiguous range per owner and copied straight to their place
(4 device operations per layer with 4 owners, no staging buffer, every layer drawing from every owner). Package source hash
`823457b9…` (the working tree with the range layout). Its 22 multi-GPU tests pass on the node with both transfer backends.
Same trace as the earlier ones: Bamba-9B-v2, layers 0 to 3 (531 MiB each), a block of 64 tokens, 4 owners, one worker, event
delivery, 2 slots, 20 passes. `nomps/` and `mps/` hold `summary.json` and the traces. One run on one machine.

Milliseconds. Pipelined: median [min..max] of 20 passes. "Cold reference" is computed from the same run's isolated timings as
T_0 + sum over i of max(T_i, C_(i-1)) + C_last: the first layer must arrive, later transfers hide behind the previous layer's
computation if they are shorter. It assumes no contention at all and transfers that start as early as the two slots allow.

| MPS off | ops / layer | transfer alone | pipelined | cold reference | above it |
|---|---|---|---|---|---|
| resident | | | 18.23 [18.12..18.29] | | |
| peer, per-parameter | 24 to 28 | 1.99 to 2.05 | 25.52 [25.46..25.86] | 20.52 | 4.99 |
| peer, flat | 1 to 2 | 1.22 / 2.48 | 25.04 [25.00..25.22] | 19.77 | 5.26 |
| peer, packed | 5 | 2.85 to 2.90 | 29.68 [29.10..29.78] | 21.38 | 8.30 |
| **peer, range** | 4 | 1.96 to 1.99 | 25.84 [25.76..25.92] | 20.50 | 5.33 |
| NVSHMEM, per-parameter | 24 to 28 | 2.23 to 2.32 | 25.33 [24.85..25.41] | 20.78 | 4.55 |
| NVSHMEM, flat | 1 to 2 | 1.30 / 2.58 | 22.72 [22.62..24.44] | 19.85 | 2.87 |
| NVSHMEM, packed | 5 | 2.98 to 3.02 | 28.53 [27.77..29.32] | 21.56 | 6.97 |
| **NVSHMEM, range** | 4 | 2.16 to 2.25 | 25.10 [24.62..25.68] | 20.70 | 4.40 |

| MPS on | transfer alone | pipelined | cold reference | above it |
|---|---|---|---|---|
| resident | | 18.24 [18.11..18.29] | | |
| peer, per-parameter | 1.90 to 1.99 | 21.18 [21.07..21.35] | 20.42 | 0.76 |
| peer, flat | 0.96 / 2.29 | 20.42 [20.32..20.52] | 19.48 | 0.93 |
| peer, packed | 2.59 to 2.63 | 24.37 [24.29..24.60] | 21.11 | 3.26 |
| **peer, range** | 1.76 to 1.80 | 21.14 [21.03..21.53] | 20.27 | 0.87 |
| NVSHMEM, per-parameter | 1.96 to 2.06 | 21.42 [21.12..21.63] | 20.47 | 0.94 |
| NVSHMEM, flat | 0.99 / 2.26 | 20.36 [20.24..20.62] | 19.51 | 0.86 |
| NVSHMEM, packed | 2.74 to 2.79 | 24.57 [24.47..24.81] | 21.27 | 3.30 |
| **NVSHMEM, range** | 1.90 to 2.01 | 21.49 [21.38..25.59] | 20.47 | 1.02 |

What this says:

- **Without MPS the range layout does not improve the real model's latency.** 25.84 ms (peer) and 25.10 ms (NVSHMEM) against
  25.52 and 25.33 for the per-parameter layout: equal within the spread, and with peer copies slightly worse. The synthetic
  shape test (`../a100_mps_20261201/`) predicted a large gain (0.58 ms added per unit against 3.10); the full system does not show
  it. Without MPS every unstaged layout sits 4.4 to 5.3 ms above its cold reference whatever its number of operations (4, 28 or
  1 to 2), except NVSHMEM with the flat layout (2.9 ms). Reducing the operation count therefore did not fix the bottleneck.
  That does not show that the operation count contributes nothing: other costs may dominate or offset its reduction. The
  synthetic experiment was not a model of the real pipeline.
- **With MPS everything unstaged is 0.8 to 1.0 ms above its cold reference**, about 0.2 ms per layer, and range ties with
  per-parameter. Flat's lower total (about 0.75 to 1.1 ms) therefore comes from its lower cold reference, not from better
  overlap: in this four-layer sample its first two layers are local to the worker's GPU (1.0 ms). A full model with every
  owner busy does not have that advantage on every layer, so this sample overstates flat.
- **Packed is 3.3 ms above its own reference under MPS**, although that reference already contains the copy-out measured
  alone. Its penalty in the pipeline is therefore larger than the isolated copy-out cost; where the rest enters is not known.
- The remaining 0.2 ms per layer under MPS, and the 5 ms without it, are not attributed. The control path (two socket round
  trips per layer), the polling of completion events and device-level interference are all candidates; the Nsight profile of
  OPTIMIZATION.md section 1 is what would separate them.
- **Status of the range layout: experimental.** It is correct (exact bytes, all tests) and has shown no end-to-end performance
  benefit. Further layout work is paused. The all-owners-busy comparison (`../a100_busy_20261201/`) still includes it.
- The best-supported conclusion: MPS recovers most of the missing overlap for this single-worker workload; changing the shard
  geometry alone does not.
