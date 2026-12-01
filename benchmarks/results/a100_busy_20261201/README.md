# All owners busy (8 x A100 node, 2026-12-01)

`benchmarks/busy_owners.py`: Bamba-9B-v2, 4 owners, one worker process on every owner's GPU at once, 1,536 tokens, 3 passes,
event delivery, 2 slots; `aligned` (every worker in blocks of 64 tokens) and `staggered` (blocks of 64, 48, 96, 32). The
reference is `replicated` measured at the same occupancy (a full copy and one worker on each of the four GPUs). Every run
passed the checks (worker logits within the cross-process tolerance of resident with the same top tokens, owners intact, no
quarantined slot, no owner allocation growth). Package source hash `823457b9…`. One run of each on one machine.

**Use `pinned_nomps/` and `pinned_mps/`.** The first pass (`unpinned_*`) is kept but its throughput numbers are not valid:
unpinned, worker processes on different GPUs slow each other through host CPU scheduling alone. `replicated_check.json` shows
it without any transfer involved: each GPU alone 409 to 410 tokens/s; two resident workers together anything from 215 to 405
each, changing from run to run; with every worker pinned to its own CPU core, 389 to 390 each on four GPUs, every time. The
script now gives every worker a core of its own and keeps the owner processes off those cores. Why the node's scheduler does
this was not established. The concurrent-worker throughputs of the earlier runs (`../a100_run_20261130T205318Z/` and
`../a100_two_workers_20261130/`) were measured unpinned and may be understated in the same way; their correctness checks stand.

Tokens per second of the four workers, mean ± spread over the passes (percent of replicated in the same column):

| | aligned, MPS off | aligned, MPS on | staggered, MPS off | staggered, MPS on | GPU memory |
|---|---|---|---|---|---|
| **replicated** | 1557 ± 4 | 1555 ± 3 | 1141 ± 5 | 1137 ± 4 | 32.7 GiB |
| peer, per-parameter | 976 ± 9 (63 %) | 1378 ± 1 (89 %) | 637 ± 25 (56 %) | 949 ± 22 (83 %) | 23.3 GiB |
| peer, flat | 1034 ± 18 (66 %) | 1378 ± 10 (89 %) | 678 ± 14 (59 %) | 929 ± 41 (82 %) | 22.4 GiB |
| peer, range | 1004 ± 7 (64 %) | 1376 ± 1 (88 %) | 652 ± 24 (57 %) | 957 ± 20 (84 %) | 23.3 GiB |
| NVSHMEM, per-parameter | 1212 ± 4 (78 %) | 1404 ± 8 (90 %) | 819 ± 15 (72 %) | 963 ± 21 (85 %) | 25.7 GiB |
| NVSHMEM, flat | 1242 ± 14 (80 %) | 1380 ± 13 (89 %) | 820 ± 25 (72 %) | 935 ± 47 (82 %) | 24.9 GiB |
| NVSHMEM, range | 1214 ± 5 (78 %) | 1405 ± 9 (90 %) | 812 ± 18 (71 %) | 960 ± 22 (84 %) | 25.7 GiB |

Parameter-wait p99 (owners): 13 to 17 ms without MPS, 9.5 to 14 ms with it. Per-worker rates are even when aligned (within 5 %)
and follow the block sizes when staggered, in every run; no worker starved.

What this says:

- **The single-worker gain from MPS survives source and link contention.** With every owner busy, MPS lifts streaming from
  56 to 80 % of replicated to 82 to 90 %, and replicated itself is unchanged by MPS.
- **Under MPS the layout and the transfer backend no longer matter**: all six configurations are within 2 % aligned and within
  their spreads staggered. Without MPS, NVSHMEM is 19 to 29 % ahead of peer copies and the flat layout 2 to 6 % ahead of the
  per-parameter one. The `range` layout shows no benefit in either setting.
- **Replicated stays ahead in throughput** wherever a full copy fits: by 10 to 12 % (aligned) and 15 to 18 % (staggered) under
  MPS. What streaming buys is 7 to 10 GiB per GPU on this 18.2 GiB model.
- MPS compatibility is still claimed only as far as the package's GPU tests and these runs.
