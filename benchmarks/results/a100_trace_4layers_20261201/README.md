# Trace of a 4-layer forward (Bamba-9B-v2, 8 x A100-40GB node, 2026-12-01)

`benchmarks/trace_forward.py --layers 4 --block 64 --repeats 20 --backends peer nvshmem --layouts param flat` on 4 owners
(cuda:0 to cuda:3), one worker on cuda:0, event delivery, 2 slots. Package source hash `9dd56f43…` (the validated run's).
Layers 0 to 3 are all Mamba layers of 531 MiB (fp16). `summary.json` holds every number; `trace_<backend>_<layout>.json` is one
pipelined pass for https://ui.perfetto.dev. One run on one machine.

Milliseconds, median of 20 passes (the spread is below 0.2 ms except one 3.85 ms outlier):

| | transfer per layer, alone | compute per layer, alone | transfer / compute | 4 layers: serial sum | pipelined | resident |
|---|---|---|---|---|---|---|
| peer, per-parameter | 2.00 to 2.09 | 4.64 | 0.44 | 26.74 | 25.59 | 18.27 |
| peer, flat | 1.22 (local) / 2.47 (remote) | 4.64 | 0.40 | 25.96 | 25.18 | 18.27 |
| NVSHMEM, per-parameter | 2.24 to 2.32 | 4.64 | 0.49 | 27.70 | 25.44 | 18.27 |
| NVSHMEM, flat | 1.30 (local) / 2.56 (remote) | 4.64 | 0.42 | 26.30 | 22.84 | 18.27 |

"Transfer" is from the request for the unit until its bytes are complete on the worker's GPU, with the GPU otherwise idle.
With the flat layout layers 0 and 1 lie in the worker's own owner's range (a copy on one GPU); layers 2 and 3 come from another GPU.

What the pipelined column says: overlapping the transfers with computation saves 4 % (peer, per-parameter), 3 % (peer, flat),
8 % (NVSHMEM, per-parameter) and 13 % (NVSHMEM, flat) of the serial time. Against the 7.4 to 9.1 ms of transfers in those four
layers, 1.1, 0.8, 2.3 and 3.5 ms were hidden; the rest is still paid. The traced pass shows where: a layer whose weights were
already there took 6.6 to 7.0 ms on the device (peer) instead of 4.64 ms while the next layer's transfer ran. The transfer and
the computation overlap in time but slow each other down by about the transfer's length. The owner and the worker are separate
processes on one GPU without MPS, which take turns on the device; that this is the cause was not tested here.
