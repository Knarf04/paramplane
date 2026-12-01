# Weight-streaming optimization plan

The objective is to reduce the latency added by streaming frozen weights while preserving exact bytes, bounded memory, independent worker schedules, and safe slot reuse. NVSHMEM supplies one-sided communication; it does not guarantee that transfers will overlap computation without slowing it down.

This plan is based on source inspection and the saved A100 measurements. The experiments below have not been run as part of this review.

## Baseline and interpretation

The [four-layer packed-layout comparison](benchmarks/results/a100_trace_4layers_packed_20261201/README.md) measured Bamba-9B-v2, four owners, one worker, blocks of 64 tokens, event delivery, and two slots:

| NVSHMEM layout | Serial transfer + compute | Pipelined |
|---|---:|---:|
| Per-parameter | 27.38 ms | 25.43 ms |
| Flat | 26.29 ms | 22.79 ms |
| Packed | 30.84 ms | 28.63 ms |

Resident computation took 18.27 ms. Flat is the strongest measured NVSHMEM option in this comparison; it is not established as the best layout for every workload or concurrent-worker schedule.

Important qualifications:

- Transport slots are preallocated. The recurring cost is weight materialization, coordination, and resource contention, rather than allocating transport storage for every layer.
- The displayed “compute” intervals in [trace_forward.py](benchmarks/trace_forward.py) are reconstructed from acquire return and host-observed completion. They include readiness waits, CPU submission gaps, scheduling, and polling delay. They are not measurements of individual CUDA kernel durations.
- A cold pipeline must fetch its first layer. For identical layers, ideal latency without contention is approximately `T_transfer + (L - 1) * max(T_transfer, T_compute) + T_compute`. With four layers, 2.3 ms transfers, and 4.64 ms computation, this is about 21 ms. Perfect steady-state overlap would therefore still not match the 18.3 ms resident measurement for this short cold run.
- The [contention experiments](benchmarks/results/a100_trace_4layers_20261201/CONTENTION.md) use synthetic PyTorch copies and computation, not NVSHMEM and the model. They suggest explanations but do not isolate the cause of the full system's slowdown. The same-process comparison also needs explicit source-stream ordering checked before drawing conclusions about process placement.
- The Bamba benchmark uses `fp32_reference`, including repeated FP16-to-FP32 weight conversions. Its compute and memory-traffic profile differs from an optimized inference forward.

## 1. Profile the actual critical path

Before changing the process architecture, capture the owner and worker together with Nsight Systems. Its [CUDA tracing](https://docs.nvidia.com/nsight-systems/UserGuide/) distinguishes host API calls, device kernels, and memory operations.

Compare four cases with the same model, layer sequence, inputs, and precision:

1. Resident computation.
2. Transfers alone.
3. Deliberately serialized transfer and computation.
4. Normal pipelined streaming.

Warm up allocations, kernels, and the first NVSHMEM operations before timing. Measure computation with CUDA events placed after the layer's readiness wait and around its arithmetic; use the profiler to distinguish kernel duration from gaps between kernels. Event intervals can still include scheduling delays.

Record end-to-end latency, cold startup, steady-state layer intervals, kernel durations, copy durations, CPU submission gaps, readiness waits, and slot-reuse delays. Inspect context scheduling where supported. Keep profiled diagnostics separate from repeated unprofiled performance measurements.

**Decision:** identify whether the main loss comes from slower kernels, delayed launches, transfer contention, readiness waits, or lack of reusable slots. Do not use timeline overlap percentage alone as a success metric.

## 2. Prototype direct per-layer range placement

Use `backend="nvshmem", layout="flat", delivery="event"` as the existing performance baseline for this experiment.

Prototype a new placement that partitions each unit's final contiguous byte buffer into a few contiguous ranges. Arrange each owner's source bytes in that order at checkpoint load time, then copy each range directly into its final destination in the slot.

- With four owners, an ordinary unit would need three remote range copies and one local range copy.
- No staging buffer or copy-out pass is required.
- Unlike global `flat` placement, each unit can distribute its source traffic across owners.
- Unlike `param`, this does not preserve per-parameter dimension-zero `Shard(0)` placement. Treat it as an explicit alternative to the requirement in DESIGN.md §17.2, retaining existing layouts for compatibility and comparison.
- Define alignment, padding, uneven ranges, and canonical ownership for tied tensors and tensors shared across units. Those cases can require extra ranges; do not promise at most one copy per owner universally or silently duplicate stored weights.

First benchmark the isolated transfer shape: three remote quarters plus one local quarter, all written directly into the final buffer. Then implement the layout if the result justifies it. Existing staging experiments do not measure this exact shape.

The packed layout already reduced operations from 24–28 to five, but its extra copy-out added about 0.85 ms per layer measured alone. Reducing operation count by adding another full memory pass is not sufficient.

**Decision:** retain the new layout only if it improves real-model pipelined latency or throughput at a reported memory budget. Test both a single worker and busy owners with aligned and staggered workers to expose source contention.

## 3. Test process/context interference

The owner submits NVSHMEM operations through `getmem_on_stream`; the worker computes in another process. This is a host-submitted transfer design, not fused device-initiated communication and computation.

Run the same configuration with MPS disabled and enabled, verifying that both owner and worker use the intended configuration. [NVIDIA's MPS documentation](https://docs.nvidia.com/deploy/mps/latest/architecture.html) describes time-slicing of compute-engine work across contexts without MPS. Copy-engine traffic has different concurrency behavior, so MPS is an experiment rather than a guaranteed fix.

If profiling implicates context scheduling, prototype transfer submission from the worker's CUDA context on a dedicated stream, starting with the peer backend. Preserve owner storage lifetime, readiness ordering, and completion-before-reuse. Moving NVSHMEM submission into workers requires revisiting its PE ownership and bootstrap assumptions; it is not just moving a Python call.

**Decision:** change process placement only if the controlled comparison demonstrates an end-to-end benefit. Do not attribute every delay to separate processes: the existing single-copy experiment already shows useful cross-process overlap.

## 4. Reduce host coordination and slot-reuse delays

Prioritize these changes when profiling shows host submission gaps or delayed slot availability:

- Piggyback the previous release on the next acquire. [owner.py](src/paramplane/owner.py) already accepts this, while [client.py](src/paramplane/client.py) currently sends separate synchronous acquire and release requests. Flush final releases and preserve exception handling, event lifetimes, credits, and fairness.
- Precompute stable metadata and reuse safe tensor views or adapter bindings where repeated construction is significant. Keep generation-sensitive state distinct.
- Compare two versus three slots. An extra slot may hide the delay before the owner observes a reader's completion, but costs another layer-sized allocation.
- Measure the completion-polling delay before tuning it. Preserve the protection against a dead worker permanently stalling an owner's CUDA stream; do not replace polling with unconditional waits on foreign events.

**Decision:** retain changes that remove measured critical-path gaps without breaking bounded memory, fairness, or lifetime guarantees. More buffering is not a free improvement.

## 5. Increase useful work per fetch

Where latency and memory constraints permit, compare larger token blocks or batches. They reuse fetched weights for more computation. Consider retaining selected layers or reusing a materialization across compatible requests when the memory budget and independent scheduling contract permit it.

Increasing unit size can amortize request overhead, but does not automatically improve the ratio of weight bytes to computation. Deeper prefetch cannot eliminate a bandwidth limit or contention for shared GPU resources.

Keep the existing fp32 reference arithmetic for controlled comparisons. Evaluate an optimized inference forward separately, with its own numerical validation and resident baseline; do not silently change precision to claim a transport improvement. Faster arithmetic can make weight delivery proportionally harder to hide.

**Decision:** select block size, batching, and residency using end-to-end useful throughput, latency, and physical memory consumption.

## Validation and stopping criteria

- Change one major factor at a time and retain the current flat, per-parameter, and resident baselines.
- Record source revision or hash, GPU topology, library versions, process/MPS configuration, slots, block size, worker schedule, and physical memory use.
- Repeat measurements and report spread. Separate cold startup from steady state and profiler runs from timing runs.
- Run relevant byte reconstruction, numerical parity, readiness, delayed-reader, slot reuse, worker/owner loss, and bounded-memory checks for each implementation change. Resolve correctness failures before expanding performance testing.
- Evaluate overlap against otherwise identical serial streaming. Evaluate deployment value against resident execution at the same GPU and memory budget.
- Prefer `shared_resident` or `replicated` wherever weights and required worker state fit and those modes win. Streaming can be valuable for capacity even when it does not improve throughput; report that tradeoff explicitly.

The first implementation candidate is direct per-layer range placement without staging, informed by profiling. MPS, same-context submission, control-path changes, and additional slots remain separate experiments with independently measured outcomes.
