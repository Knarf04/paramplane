# What the transfer competes for on the worker's GPU (8 x A100 node, 2026-12-01)

Two stand-alone experiments, no paramplane code: a 531 MiB copy from cuda:1 into cuda:0 while a computation runs on cuda:0.
Scripts next to this file; medians of 40 repetitions; the first experiment was run twice with the same result to 0.01 ms.
They are synthetic: PyTorch copies and matrix products, not the model and not NVSHMEM.

**1. Same process or another process** (`contention_same_or_other_process.py`). Copy alone 2.04 ms (254 GiB/s).

| computation, alone | + copy from another stream of the same process | + copy from another process | serial sum |
|---|---|---|---|
| one long kernel, 7.35 ms | 9.40 ms | 7.79 ms | 9.39 ms |
| four fp16-to-fp32 casts of 531 MiB, 5.84 ms | 7.90 ms | 6.70 ms | 7.89 ms |

A single copy issued by another process overlaps the computation almost for free (+0.44 and +0.86 ms). Issued from another
stream of the same process it did not overlap at all (the sum). So two processes sharing the GPU is not, by itself, what makes
transfers expensive, and memory bandwidth is a small effect (the memory-bound computation loses 0.86 ms, not 2).

**2. Shape of the transfer, issued by another process** (`contention_transfer_shapes.py`).

| transfer (time alone) | long kernel 7.35 ms: computation / transfer | many small kernels 4.90 ms: computation / transfer |
|---|---|---|
| one remote copy (2.05 ms) | 7.83 (+0.48) / 2.38 | 5.25 (+0.36) / 2.29 |
| the same bytes as 21 remote pieces (2.60 ms) | 8.93 (+1.58) / 11.16 | 5.84 (+0.94) / 8.15 |
| 21 remote + 7 same-GPU pieces (2.10 ms) | 9.22 (+1.87) / 10.83 | 6.12 (+1.23) / 7.82 |
| 133 MiB from the same GPU only (0.26 ms) | 8.04 (+0.69) / 2.58 | 5.51 (+0.61) / 2.54 |

Cut into pieces, the same bytes cost the computation three times as much, and the transfer itself takes 8 to 11 ms instead of
2.6: longer than doing the two things one after the other. A 0.26 ms same-GPU copy takes 2.5 ms and costs the computation more
than its own length. What the transfer competes for is therefore the GPU's turn-taking between the two processes, paid per
operation the owner issues on the worker's GPU, not link or memory bandwidth.

This matches the 4-layer trace (README.md here): the per-parameter layout issues 24 to 28 copies per layer and hides 1.1 ms (peer)
or 2.3 ms (NVSHMEM) of its transfers; the flat layout issues 1 or 2 and hides up to 3.5 ms; and in the traced pass a transfer
that takes 2.0 ms alone took 3.5 to 4.9 ms. It is an explanation consistent with the measurements, not a test of the full system.
