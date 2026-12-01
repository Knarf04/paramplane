# Nsight Systems profile of the 4-layer forward (8 x A100 node, 2026-12-01) — OPTIMIZATION.md section 1

`nsys profile --trace=cuda,nvtx` around `benchmarks/trace_forward.py --nvtx --no-trace --repeats 5` (Bamba-9B-v2, layers 0 to 3, a
block of 64 tokens, 4 owners, one worker on cuda:0, event delivery), one capture per configuration, with MPS off and on
(`nsys_all.sh`). `benchmarks/nsys_analyze.py` reads each capture: for the last three instances of every marked phase it takes the
worker's kernels by their device timestamps (CUPTI) and separates the time they were running ("busy", the union of their
intervals) from the time between them ("idle"), and lists what other processes ran on the worker's GPU meanwhile. The `*.json`
files here are its output; the captures themselves (12 to 16 MB each) are on the node under `~/paramplane-runs/nsys/`.
Profiled runs are slower than timing runs (pipelined 27.2 ms against 25.5 ms for peer / per-parameter) and are diagnostics, not
performance numbers. Package source hash `823457b9…` plus NVTX markers in the benchmark script only. One capture each.

The same 244 kernels run in every pass. Milliseconds, medians of three passes:

| | wall | worker's kernels running | idle between them | owners on this GPU during the pass |
|---|---|---|---|---|
| resident (any capture) | 18.6 | 18.1 | 0.41 to 0.49 | none |
| **MPS off** peer, per-parameter | 27.3 | 24.5 (+6.4) | 0.34 | 13 copies, 0.6 ms |
| NVSHMEM, per-parameter | 26.7 | 22.8 (+4.7) | 0.36 | 54 copies, 4.4 ms |
| NVSHMEM, flat | 22.5 | 20.0 (+1.9) | 0.35 | 3 copies, 4.1 ms |
| peer, packed | 30.1 | 24.7 (+6.6) | 2.05 | 5 copies 0.8 ms; 3 kernels, 3.1 ms |
| **MPS on** peer, per-parameter | 21.8 | 18.7 (+0.6) | 0.87 | 19 copies, 1.1 ms |
| NVSHMEM, flat | 20.6 | 18.3 (+0.2) | 0.41 | 3 copies, 4.1 ms |
| peer, packed | 24.8 | 19.5 (+1.4) | 2.24 | 5 copies 1.2 ms; 3 kernels, 2.5 ms |

(Peer copies from other GPUs are recorded on their source device, so only the local pieces appear in the last column for the
peer backend; NVSHMEM gets are recorded on the destination.)

What the profile shows:

- **Without MPS the loss is in the worker's kernels, not between them.** The same kernels occupy the device 1.9 to 6.6 ms longer
  than on a resident copy, while the idle time between them does not grow (0.34 to 0.36 ms against 0.44). Launches are not
  delayed and the host is not the bottleneck: the kernels' own device intervals stretch while an owner process works on the
  same GPU. This is what time-slicing between contexts looks like from the worker; the profile does not show a context
  switch directly.
- **With MPS the stretch is nearly gone** (+0.2 to +0.6 ms). What remains of the pipeline's overhead is the wait for the first
  layer (wall minus the kernels' span, about 2 ms) and, for peer / per-parameter, 0.4 ms more idle time between kernels than
  resident. That idle time is where control-path or polling improvements could act; it is small.
- **Where the packed layout's extra cost enters.** Its copy-out is a kernel of the owner on the worker's GPU: three of them
  fall inside the pass and take 2.5 to 3.1 ms. The worker's kernel stream has 2.1 to 2.2 ms of idle time in the packed runs
  (against 0.3 to 0.9 otherwise): the worker waits for readiness behind the copy-out. With MPS the worker's kernels are also
  1.4 ms slower, where the other layouts lose 0.2 to 0.6: the copy-out competes for the compute engine, which a memory copy
  does much less. So the penalty is the copy-out's duration appearing as a readiness wait, plus compute competition, which is
  more than the isolated copy-out time.
- NVSHMEM without MPS stretches the worker's kernels less than peer copies do (+4.7 against +6.4 ms per-parameter, +1.9 flat),
  in line with its better timings without MPS. Why the peer path's copies disturb the worker more was not isolated.

Not shown by this profile: context switches themselves, and which of the control round trips or the completion polling
accounts for the remaining idle time under MPS. `nsys` was run with CPU sampling and context-switch tracing off.
