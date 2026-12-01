# paramplane

ParamPlane is a runtime that decouples frozen model parameters from execution. It shares and streams weights to independent PyTorch workers, managing placement, materialization and prefetching across GPU topologies.

**Shared parameters, independent execution.** Owner processes hold a checkpoint's weights; independent worker processes build their own model objects, states and controllers and map (or stream) those weights instead of loading private copies. The contracts are in [DESIGN.md](DESIGN.md); this file says what is implemented and what has actually been run.

## Modes

| mode | owners | what a worker does | status |
|---|---|---|---|
| `shared_resident` | one, with the full checkpoint | maps the owner's memory once; no per-layer traffic | implemented; tested on GPUs |
| `replicated` | one per device, each with the full checkpoint | attaches to the owner of its own device | implemented; tested on four H200s |
| `sharded_stream` | one per device, each with a share of every parameter (layout `param`, the default) or a byte range (layout `flat`) | leases whole units that its device's owner materializes from all owners into a bounded slot pool; transfers ordered against computation by events (delivery `event`, the default) or by device synchronization (`sync`); depth-one prefetch; transfer backend `peer` (default) or `nvshmem` | every layout x delivery x backend combination tested and measured across 2, 3, 4 and 8 A100s (see below); the first version's `flat` + `sync` also on 8 H200s |
| `private_reference` | none | loads its own copy (explicit parity reference) | implemented |

## Quick start

```bash
pip install -e .            # needs only torch and numpy; safetensors / transformers / mamba-ssm are optional extras
python examples/single_gpu.py                      # one owner, three worker processes, one copy of the weights
python examples/two_gpu.py --mode sharded_stream --devices cuda:0 cuda:1
```

```python
# owner (or: paramplane serve --checkpoint DIR --endpoint E --mode shared_resident --devices cuda:0)
from paramplane import Service, Placement
Service.from_checkpoint("/checkpoints/model", Placement.shared_resident("cuda:0")).serve("/run/user/1000/paramplane/model.sock")

# any worker process
from paramplane import Client, adapters
with Client.connect("/run/user/1000/paramplane/model.sock", device="cuda:0", expected_checkpoint=digest) as client:
    model = client.wrap(adapters.huggingface(config, ModelClass), execution="model")
    out = model(input_ids)          # the model's own forward; activations and state are this worker's
```

Multi-GPU: `Placement.replicated(["cuda:0", "cuda:1"])` or `Placement.sharded_stream(["cuda:0", "cuda:1"], buffer_bytes_per_device=...)` with `units=adapters.prefix_units(["model.embed_tokens", "model.layers.*", "lm_head"])`; or give `devices=[...]` and an ordered list of allowed `modes` and read `service.plan.reasons`. `paramplane inspect` prints the plan without starting anything (`--layout-json FILE` also writes where every piece of every tensor is stored); `paramplane status E --verify` checks the owners' bytes; `paramplane stop E`.

**NVSHMEM transfer backend** (optional): `Placement.sharded_stream(devices, backend="nvshmem")` reads the other owners' shards with one-sided NVSHMEM gets from their symmetric heaps instead of mapped peer allocations. It needs `pip install nvshmem4py-cu13 cuda-core` (or the `cu12` build) next to the `nvidia-nvshmem` library PyTorch already installs; no `mpirun` or launcher (the owners bootstrap the NVSHMEM job among themselves), one owner per physical GPU, one host. Workers are unchanged and never join the NVSHMEM job. Everything else (layouts, event delivery, slots, the client API) is identical, so the two backends can be compared like for like.

The first version's sharded path stays available for comparison: `Placement.sharded_stream(devices, layout="flat", delivery="sync")`, or `--layout flat --delivery sync` on the command line. The two choices are independent (`flat` + `event` and `param` + `sync` also run), so that a layout effect and a synchronization effect can be measured separately.

```python
# a custom forward with streamed units (event delivery)
with client.use("model.layers.3", hint="model.layers.4") as w:      # returns once the transfer is submitted; the hint prefetches the next unit
    h = block(h, w)                                                  # enqueued on the current stream, which waits on the device for the transfer
# leaving the block records a completion event; the slot is overwritten only after it. Nothing waited on the host.
with client.use("model.layers.4", streams=[side]) as w: ...          # any other stream that reads the weights must be declared
```

## What the package guarantees, and how

- **One identity.** A manifest records every tensor's name, stored dtype, shape, byte range, sha256 and a GPU-computable checksum, the ties, the units and the recorded metadata. Clients pass `expected_checkpoint`; owners, peers and clients compare identities at every attachment.
- **Bytes as stored.** Each tensor keeps the dtype its checkpoint file records (read per tensor, not through an automatic dtype). Transport converts nothing. Tied tensors are stored once; a tie is declared or comes from shared storage, never from equal values.
- **Shared weights, private state.** Only weight bytes are shared. Position rules, controllers, recurrent and attention state and derived values are built by each worker. With the generic adapter every buffer is a private copy in each worker, also when the checkpoint stores it; only buffers the caller declares immutable (`shared_buffers=[...]`) are bound to the shared memory. An output that is a view of the weights is refused.
- **A worker computes on its owner's device.** Devices are matched by GPU UUID; binding weights from another device is refused.
- **Bounded memory in streaming.** A fixed pool of slots; equal requests share one transfer; a working set is reserved atomically (`use_many`); a session holds at most `credits_per_session` units; excess demand waits up to a timeout and then fails with `CapacityExceeded`; prefetch never blocks and gives way to demand; a request that has waited longer than `starvation_wait` is served before newer requests may join a live generation. Owners report their allocator state, and the benchmarks reject a run in which it grew.
- **Per-parameter shards (layout `param`).** Each tensor is split along dimension 0 as FSDP2 / DTensor `Shard(0)` does (rank r holds rows `[r*c, (r+1)*c)`, `c = ceil(rows / n)`); a unit therefore draws from every owner. Tensors below `min_shard_bytes` (64 KiB) stay whole on one owner per unit and travel as one range; nothing is replicated; tied tensors are stored once. The layout is a pure function of the manifest, versioned, with its own identity that owners compare at start. Its equality with DTensor is tested against `Shard._split_tensor` and against a real three-process `DeviceMesh`; no request ever calls DTensor or a collective.
- **Readiness before use, completion before reuse.** With `delivery="event"`: an owner submits a unit's copies to transfer streams, records an interprocess ready event after them and only then publishes the lease; the worker's compute stream waits for that event on the device. A release carries the worker's completion event; the owner overwrites the slot only after it has observed that event complete (and after its own previous transfer into the slot, also a cancelled one). No device-wide synchronization happens between acquire and release; both sides count their synchronizations and the tests and benchmarks assert zero. With `delivery="sync"` both steps are device synchronizations, as in the first version. A dropped connection frees a slot only when the worker process is verified gone; otherwise the slot is quarantined, also when the worker had released it but its completion is unknown.
- **A dead process must not hang a live one.** A CUDA stream that waits on another process's event never resumes if that process dies before the event completes (reproduced here; see DESIGN.md §17.7). So an owner's device streams wait only on the owner's own events, and the workers' completion events are polled by a scheduler thread: a killed worker cannot stall the owner. The reverse case cannot be avoided when the worker's stream waits on the device for a transfer: a watchdog in the worker reports the loss of the owner on stderr, or ends the process (`Client.connect(..., on_owner_loss="exit")`), instead of leaving it hung silently.
- **Visible failure.** Startup is transactional (the cohort file appears only when every owner is ready). The loss of an owner ends the cohort, whether the service blocks in `serve()` or was started with `start()`: a supervisor unpublishes it and stops the other owners, and a sharded owner that sees a peer disappear refuses every further request by itself. Nothing falls back to private copies, fewer devices or another mode. Connecting, authenticating, sending and receiving each have a deadline; after a timeout the channel is closed.
- **The checkpoint is the one the manifest describes.** At load every tensor an owner touches is checked whole against the manifest, also when only part of it belongs to that owner's range; a checkpoint that changed after the manifest was built does not start.
- **Immutability is a contract, not a wall.** Shared GPU memory is writable by every process that maps it. The package never writes it, adapters refuse `.to()`, casts, `load_state_dict`, `train()`, `state_dict()`, and `verify` detects a persistent change. That is detection, not isolation.

## Adapters

- `adapters.module(factory)` / `adapters.huggingface(config, ModelClass)`: an ordinary `nn.Module` with its own arithmetic (`execution="model"`). Resident modes bind everything once; streaming binds each unit's tensors during the call of the submodule that owns them and leaves them unbound otherwise, so a model that reads a child's weight from outside that child's call fails clearly instead of computing with a stale weight. Only the plain forward is covered (`generate()` is not advertised).
- `adapters.bamba_stepping(config)`: an explicit stepping forward for Bamba checkpoints (`execution="fp32_reference"`): weights in the stored half precision, upcast at use, fp32 activations and state, a stream consumed in blocks with carried state, and the Mamba scan exposed so that a controller can set the step size. Migrated from the research harness this package came from.

## What has been run

Three machines, all with torch 2.13 + CUDA 13: a laptop GPU (RTX 3080 Ti, 16 GB), a node with 8 x NVIDIA A100-SXM4-40GB connected by NVLink (NCSA Delta), and a VM with 8 x NVIDIA H200 (first version only).

### This version (0.2: per-parameter layout, event delivery, NVSHMEM backend) — 8 x A100

**The evidence of record is one validation run**, `benchmarks/results/a100_run_20261130T205318Z/`, produced by `benchmarks/validate.sh` with `BACKENDS="peer nvshmem"`. `COMPLETE.json` was written after every stage succeeded and passed `benchmarks/accept.py`. The package source hash in every provenance file of the run (`9dd56f43…`) is this working tree's. The node had no git checkout, so the run is tied to that hash, not to a commit. NVSHMEM 3.4.5 with nvshmem4py 0.4.1.

What the directory also shows, so that nothing is hidden: the Bamba stage needed five invocations. Four failed before producing results, each for a reason in the benchmark script or the machine, not in the package, and each log is kept (`bamba_failed_*.log`): the library's reference forward cannot run on a CPU; the fp32 reference model does not fit one 40 GB GPU (it is now split over two); the benchmark's own process still held GPU memory when the concurrent runs started (they now start in a fresh process); and the script estimated a worker's memory wrongly (it now measures it). The single-worker matrix was run to completion four times with the same outcome each time; the report holds the last. The tests and the synthetic stage ran once.

| stage | result in that run |
|---|---|
| Tests | **182 passed, 0 failed, none skipped** in 800 s: the host-backend and single-GPU cases, and every multi-GPU case on both transfer backends (exact bytes on 2, 3 and 8 owners in all four layout x delivery combinations; a transfer published before it completes and read after; an overwrite that follows a delayed reader; independent schedules on two owners with a third idle; NVSHMEM workers and model parity; owners exit with code 0) |
| Teardown | 0 CUDA lifetime warnings, 0 aborts in all logs |
| Synthetic, 12 GiB checkpoint, 24 units of 512 MiB, 4 slots (`synthetic.py`) | 82 configurations accepted: every materialized tensor carries the manifest's checksum, owners intact, no owner allocation grew, no slot quarantined, 0 device-wide synchronizations on the event path |
| Bamba-9B-v2, 18.2 GiB fp16, 34 units, 2 slots (`bamba_real.py`) | 33 single-worker configurations and 11 concurrent ones accepted: logits and 24 generated tokens **identical** (`torch.equal`) to resident in all 33; largest logit difference to the library's own fp32 forward 4e-4, same top token at every position; separate worker processes within 8e-4 of resident with the same top tokens |

**Synthetic checkpoint: one matrix product per 512 MiB unit, so the workload is dominated by transfers.** Products per second, all workers together, mean ± spread over 5 passes; one worker per owner, every owner busy:

| 8 owners | peer | NVSHMEM |
|---|---|---|
| per-parameter, event, depth 0 / 1 | 2169 ± 91 / 2136 ± 178 | 1990 ± 102 / 2018 ± 71 |
| flat, event | 1859 ± 541 / 1822 ± 368 | 1903 ± 452 / 1957 ± 436 |
| per-parameter, sync | 1768 ± 144 / 1954 ± 108 | 1851 ± 109 / 1960 ± 117 |
| flat, sync (the first version's path) | 1573 ± 242 / 1461 ± 212 | 1368 ± 211 / 1459 ± 127 |
| replicated (a full copy per GPU), for scale | 16745 ± 4020 | |

- *Event against synchronous delivery* (same layout, backend, depth): event is faster in all 12 peer pairs over 2, 4 and 8 owners, by 1.09x to 1.57x; several of the smaller ratios are inside the spread.
- *Per-parameter against flat layout*: 1.12x to 1.35x faster at 4 and 8 owners; neutral at 2 owners (0.94x to 1.14x).
- *Prefetch depth 1 against 0*: no effect with event delivery (0.98x to 1.02x): the worker's host thread already runs ahead of its device, so the next transfer overlaps the current computation without a hint. With synchronous delivery 1.03x to 1.15x at 2 and 4 owners.
- *NVSHMEM against peer*: 0.83x to 1.37x, mostly inside the spread. No consistent difference on this workload.
- *Two workers per owner, staggered, new path against the first version's*: 0.84x at 2 owners, 1.07x at 4, 1.14x at 8. Not a consistent gain.
- *Against a resident copy*: streaming is about 7 times slower per unit here (3.4 ms against 0.49 ms). When a full copy fits every GPU, `replicated` is the right mode for this workload by a wide margin.
- Trace of one pass (`synthetic_trace.json`, 8 owners): 98.7 % of the transfer time overlapped computation on the same device. That is a statement about ordering, not a gain: see the comparisons above for what it bought.
- Physical memory per GPU (nvidia-smi), 12 GiB checkpoint: replicated 14.4 GiB; sharded over 8 owners 10.0 GiB, of which 1.5 GiB is the shard and 2.0 GiB the slot pool. The rest is CUDA contexts: every owner process holds a context on every owner GPU. At 8 owners that fixed cost is larger than the shard.

**Bamba-9B-v2, one worker, 1,536 tokens in blocks of 64, three passes.** Milliseconds per token (spread 0.001 to 0.03):

| | 2 owners | 4 owners |
|---|---|---|
| shared resident, one GPU | 2.364 | |
| peer, per-parameter, event, depth 0 / 1 | 3.189 / 3.191 | 3.447 / 3.439 |
| peer, flat, event | 3.364 / 3.343 | 3.527 / 3.510 |
| peer, per-parameter, sync | 3.386 / 3.294 | 3.739 / 3.704 |
| peer, flat, sync (the first version's path) | 3.567 / 3.472 | 3.755 / 3.623 |
| NVSHMEM, per-parameter, event | 3.102 / 3.089 | 3.024 / 3.032 |
| NVSHMEM, flat, event | 2.998 / 2.964 | 2.982 / 2.938 |
| NVSHMEM, per-parameter, sync | 3.547 / 3.277 | 3.828 / 3.208 |
| NVSHMEM, flat, sync | 3.574 / 3.050 | 3.803 / 3.025 |

- Streaming costs 24 % (NVSHMEM, flat, event, 4 owners) to 62 % more time per token than a resident copy. The first version's path costs 47 % to 59 %; the new default (peer, per-parameter, event) 35 % to 46 %.
- On this model NVSHMEM is faster than the peer copies with event delivery in every pair (3 % to 16 %), unlike on the synthetic workload. With NVSHMEM the flat layout is slightly ahead of the per-parameter one (1 % to 4 %); with peer copies the per-parameter layout is ahead (2 % to 5 %). The layout that wins depends on the backend.
- Prefetch again changes nothing with event delivery and helps with synchronous delivery (up to 20 % with NVSHMEM).

**Bamba-9B-v2, concurrent workers (separate processes), tokens per second of all workers:**

| configuration | tokens / s | per worker | GPU memory in use |
|---|---|---|---|
| one worker, its own private copy, one GPU | 410 | 410 | 32.7 GiB |
| one worker on a shared resident copy, one GPU | 410 | 410 | 32.7 GiB |
| 4 GPUs, shards, one worker each, peer, per-parameter, event | 782 ± 39 | 205 to 209 | 23.3 GiB each |
| the same with NVSHMEM | 1184 ± 16 | 296 to 312 | 24.5 to 25.7 GiB each |
| the same with the first version's path (peer, flat, sync) | 812 ± 36 | 203 to 219 | 22.4 GiB each |
| 4 GPUs, shards, workers at different rates (blocks of 64, 48, 96, 32), peer, event | 618 ± 27 | 154 to 307 | 23.3 GiB each |
| the same with NVSHMEM | 811 ± 15 | 203 to 381 | 24.5 GiB each |
| the same with the first version's path | 642 ± 14 | 160 to 328 | 22.4 GiB each |
| one GPU with a worker, three idle source owners: peer event / NVSHMEM event / first version | 282 / 307 / 269 | | 23.3 GiB + 3 x 10.2 |

- With every owner busy, a worker on shards runs at half (peer) to three quarters (NVSHMEM) of the speed it has alone on a resident copy. Four GPUs with four resident copies would give about 4 x 410 tokens per second, and a resident copy with one worker fits a 40 GB card: **on this machine, for this model, `replicated` beats streaming in throughput.** What streaming buys is memory: 9 GiB less per GPU.
- With peer copies, the new path is **not** faster than the first version's when all four owners are busy (782 ± 39 against 812 ± 36), and its parameter-wait tail is worse (p99 71 ms against 7 ms). With NVSHMEM it is 46 % faster than the first version's path. With one busy owner and idle sources the new peer path is 5 % faster.
- No worker starved in any run; with different block sizes the per-worker rates differ as the block sizes do.
- **A Bamba worker takes 13.1 GiB of its GPU, not 3 GiB.** PyTorch's allocator accounts for 3 to 5 GiB of it. About 10 GiB is allocated outside PyTorch by the `mamba_ssm` Triton chunk-scan kernel on its first call (measured in isolation: 566 MiB before the call, 10,850 MiB after). The "worker peak 3.0 GiB" in the first version's results below was the allocator's figure and understates the real cost by that amount. It is a property of that kernel, the same in every placement.
- Capacity on a 40 GB card, by the script's estimate: one resident copy and two workers need about 50 GiB and were not attempted; shards and two workers need about 39.7 GiB against 39.1 GiB free and were not attempted in this run. They were then attempted in a separate run (`benchmarks/results/a100_two_workers_20261130/`, same source, not part of the validated run): they fit, using 35.5 to 38.8 GiB per GPU, and nothing ran out of memory.

| 4 GPUs, shards, **two workers per GPU** (8 workers) | tokens / s | per worker | GPU memory in use |
|---|---|---|---|
| peer, per-parameter, event | 1068 ± 81 | 135 to 145 | 36.3 GiB each |
| NVSHMEM, per-parameter, event | 1203 ± 60 | 152 to 164 | 37.6 to 38.8 GiB each |
| peer, flat, sync (the first version's path) | 1004 ± 90 | 125 to 133 | 35.5 GiB each |
| workers at different rates: peer event / NVSHMEM event / first version | 666 ± 118 / 845 ± 278 / 838 ± 217 | 92 to 219 | |

- **This is the capacity case of DESIGN.md §17.6**: two Bamba workers per 40 GB GPU are impossible with a resident copy (about 50 GiB) and run on shards. Its throughput cost is reported with it: 8 workers on shards complete 1000 to 1200 tokens per second, fewer than the roughly 1640 that four resident copies with one worker each would (4 x 410, computed from the one-GPU measurement, not measured as a 4-GPU run). The second worker per GPU adds 37 % with peer copies (782 to 1068) and nothing with NVSHMEM (1184 to 1203): two processes share one GPU's compute without MPS. On this hardware the capacity gain does not become a throughput gain.
- With workers at different rates the spread between passes is large (up to ± 278) and the three paths cannot be ranked.

**How much of a transfer the overlap hides** (`benchmarks/results/a100_trace_4layers_20261201/`, a separate short run: the first four layers, a block of 64 tokens, 4 owners). Measured alone, bringing a 531 MiB layer takes 2.0 to 2.6 ms from another GPU (1.2 to 1.3 ms from the same GPU) and computing with it takes 4.64 ms: communication is 0.40 to 0.49 of computation at this block size. Pipelined, the four layers take 25.6 ms with peer copies against a serial sum of 26.7 ms and 18.3 ms resident: only about 1 ms of 8 ms of transfers is hidden. NVSHMEM with the flat layout hides 3.5 of 7.7 ms. The trace shows a layer's computation stretching from 4.64 to about 7 ms while the next transfer runs: the two overlap in time and slow each other by nearly the transfer's length. The owner and the worker are separate processes that share the GPU without MPS; that this is the cause was not tested. The "98.7 % of transfer time overlapped computation" above is therefore true of the timeline and misleading about the benefit.

**The packed (FSDP2-style) layout does not help** (`benchmarks/results/a100_trace_4layers_packed_20261201/`). `layout="packed"` does what FSDP2 does after its all-gather: equal padded shards, one block per owner and unit, one transfer per source owner into a staging buffer and one fused copy-out, 5 device operations per layer instead of 24 to 28. It is exact and passes every test on one and several GPUs with both backends. On the same four layers it is slower: 29.8 ms pipelined with peer copies and 28.6 ms with NVSHMEM, against 25.6 / 25.4 ms for the per-parameter layout and 25.1 / 22.8 ms for the flat one. The copy-out is a second pass over the bytes (0.85 ms per 531 MiB layer) and is not hidden. A synthetic check gave 2.2 ms added per unit for staging plus copy-out whichever process does the copy-out, against 0.5 ms for one direct copy. The layout stays available and is not the default.

**Optimization experiments after the validated run (2026-12-01; plan and decision rules in [OPTIMIZATION.md](OPTIMIZATION.md)).** Each folder under `benchmarks/results/` has a README with the numbers, the spread and the caveats; all are single runs on the A100 node.

- `a100_mps_20261201/`, `a100_range_20261201/`: **MPS recovers most of the missing overlap; changing the shard geometry does not.** On the four-layer trace MPS shortens the pipelined forward by 2.3 to 5.3 ms, to within 0.8 to 1.0 ms of a cold-pipeline reference computed from the same run for every unstaged layout (resident 18.2 ms, per-parameter 21.2 to 21.4, flat 20.4). The package's 74 GPU tests pass with MPS on; nothing more is claimed about MPS compatibility. A fourth layout, `range` (each unit cut into one direct contiguous range per owner), is exact and **experimental**: it shows no end-to-end benefit with or without MPS, although an isolated synthetic test predicted one.
- `a100_busy_20261201/`: **all four owners busy**, against replicated measured at the same occupancy (1557 tokens per second aligned). Streaming reaches 63 to 80 % of it without MPS (NVSHMEM 19 to 29 % ahead of peer copies) and 88 to 90 % with MPS, where layouts and backends no longer differ; with workers at different rates 56 to 72 % and 82 to 85 %. Replicated stays ahead wherever a copy fits; streaming saves 7 to 10 GiB per GPU. **These runs pin every worker to a CPU core of its own**: unpinned, worker processes on different GPUs slowed each other by up to half through host scheduling alone, so the concurrent-worker throughputs of the validated run above and of the two-workers run were measured under that effect and may be understated (their correctness checks are unaffected; the single-worker results are unaffected).
- `a100_nsys_20261201/`: **Nsight Systems profile.** Without MPS the loss is in the worker's own kernels, which occupy the device 1.9 to 6.6 ms longer for the same four layers while an owner works on the same GPU; the gaps between kernels do not grow. With MPS that stretch is 0.2 to 0.6 ms. The packed layout's copy-out is a kernel of the owner on the worker's GPU: it shows up as a readiness wait and as competition for compute.

**Things the run showed about NVSHMEM**, beyond the numbers: owners that the service spawns can form an NVSHMEM job without a launcher (unique-id bootstrap over the control channel); a one-sided get can write straight into the ordinary CUDA allocation that workers map through CUDA IPC; an event recorded on the stream after the get completes after the bytes have arrived, so the event protocol needs no change; every NVSHMEM call must be made with the owner's GPU as the thread's current device or the library aborts the process; an owner's first get costs about 0.3 s once.

### Laptop (one GPU)

`pytest --cuda`: 142 passed, 23 skipped (the multi-GPU and NVSHMEM cases); without `--cuda` 130 pass on the host backend. Two controls were run by hand there: with the readiness wait removed, 3 of 3 reads of a stalled transfer were wrong; with a reader's side stream not declared, 3 of 3 reads were wrong. The benchmark scripts have single-GPU smoke modes (`synthetic.py --shared-device`, `bamba_real.py --smoke`); their timings mean nothing and are kept only as fixtures for the acceptance-rule tests (`tests/data/`).

### First version (flat layout, synchronous delivery) — 8 x H200

`pytest` ran 50 tests without CUDA; `pytest --cuda` added 5 single-GPU and 8 multi-GPU cases.

**The evidence of record for that version is one validation run on the H200 VM**, `benchmarks/results/h200_run_20261129T035501Z/`, produced by `benchmarks/validate.sh` (fail-fast; `COMPLETE.json` is written only when every stage succeeded). It holds the raw test log, both reports, the logs, and a provenance file: source hash `d646cf50…` (equal to this working tree's when it was copied back), library versions, the eight GPU UUIDs and the command lines. The VM had no git checkout, so the run is tied to the source hash, not to a commit. Earlier reports in `benchmarks/results/` are from older source and are kept as history only.

| stage | result in that run |
|---|---|
| Tests | **63 passed** in 215 s on 8 x H200 (all CPU, single-GPU and multi-GPU cases; none skipped) |
| Teardown | 0 CUDA "producer terminated before all shared tensors released" warnings in all logs (the previous run had 3 to 4: owners used to exit while peers still mapped their memory; shutdown is now two-phase) |
| 16 GiB synthetic checkpoint, 8 GPUs (`synthetic.py`) | every unit of every placement carries the manifest's checksum (the exactness evidence); owners intact; the scalar output fingerprint agrees across devices and placements. One worker process per owner, one matrix product per 512 MiB unit: resident 0.26 ms per unit, replicated x8 0.25 ms; sharded x2 / x4 / x8 1.64 / 2.27 / 2.39 ms without prefetch, 1.45 / 2.14 / 2.03 ms with depth one; source per GPU 8 / 4 / 2 GiB plus a 1 GiB slot pool. Manifest 91 s |
| Bamba-9B-v2 (`bamba_real.py`) | 407 tensors, 18.2 GiB, all fp16, 34 units. 1,536 tokens: loss 3.41087 for the library's own fp32 forward and for the adapter; largest logit difference 6e-4; same top token at every position; logits and 24 generated tokens identical (`torch.equal`) for resident and sharded over 2 and 4 GPUs, with and without prefetch. The research forward the adapter was ported from, on its own private copy: identical at block sizes 64, 256 and 1,536. Time per token at block 64: resident 1.03 ms; sharded x2 1.99 ms (1.79 with prefetch); sharded x4 2.20 ms (1.92). Worker peak 3.0 GiB; source per GPU 18.2 / 9.1 / 4.6 GiB. Manifest 102 s |

These timings are one run on one machine with NVLink between the GPUs and one access pattern; they are measurements, not a claim about other hardware or workloads. They are tied to source hash `d646cf50…`, which is not this working tree: they say nothing about the per-parameter layout or event delivery, and they are not a re-validation of the flat / synchronous path as it is implemented now (it runs through the same new transport and layout code).

**Review history.** An independent review after the first H200 run reproduced seven defects on CPU (owner loss not enforced by `start()`, stored mutable buffers shared, outputs aliasing a released slot, split tensors not checked against the manifest, unbounded connection and authentication, ambient autocast in the fp32 forward, biased Bamba configurations accepted); a follow-up found two residual cases (alias inspection stopped at a nesting depth; a trickled answer could outlast the timeout) and a shutdown-ordering defect (owners exiting while peers still mapped their memory). None concerned the normal transfer path. All are fixed, each with a regression test (`tests/unit/test_review_20261128.py`, and the teardown tests under `tests/cuda/`).

## Status of the next-stage plan (DESIGN.md §17)

| step | state |
|---|---|
| S0 baseline | the flat + synchronous path is a row of every comparison in the A100 run, from the same source |
| S1 layout | done: versioned per-parameter layout, packing, reconstruction map, DTensor equivalence; byte parity on 2, 3 and 8 GPUs |
| S2 asynchronous peer path | done: ready / completion interprocess events, asynchronous copies on explicit streams, with either layout; lifetime and failure tests on one and several GPUs; no device-wide synchronization on the request path |
| S3 concurrent workloads | done: credits, demand priority, coalescing, cancellation, starvation guard, statistics and traces; real-model workers aligned, at different rates and with idle sources. More than one worker per GPU on the real model: see the capacity note above |
| S4 NVSHMEM | done on one host: same layout and completion contract, same tests, like-for-like comparison with peer transfers. Multi-node NVSHMEM transports are not used or tested |
| S5 evidence | one source-pinned run on 8 x A100 with the numerical gates enforced. Not repeated on another machine; the H200 machine has not run this version |

**Reading of the performance question (§17.6).** The engineering goals hold on this machine: exact bytes, bounded memory, independent progress, no synchronization on the event path. A throughput gain from the new path over the first version's is measured for single workers (5 % to 11 % fewer milliseconds per token on the real model with peer copies, 13 % to 22 % with NVSHMEM) and is absent or negative for peer copies with every owner busy. No configuration of streaming matches a resident copy in throughput where a resident copy fits; the case for streaming on this hardware is memory, and the measured saving is 9 GiB per GPU on an 18.2 GiB model because per-process contexts and the slot pool take back part of what the shards save.

## Not done, not verified

- **One machine, one run.** The A100 results are one validation run on one node with NVLink. They are not repeated, and the H200 machine has not run this version. The saved H200 evidence is the first version's.
- **Several workers per GPU on the real model** (the reason to share weights on one device) could not be measured against a resident copy on 40 GB cards: a Bamba worker takes 13 GiB, so a resident copy leaves room for one. It needs a larger GPU or a model whose kernels allocate less.
- **Peer copies under contention.** With all owners busy the event path's parameter-wait tail is ten times the synchronous path's and its throughput no better. The cause is not established (candidates: the per-copy stream barriers of PyTorch's cross-device copy, and the polling of readers' completion events).
- **Context overhead.** Every owner holds a CUDA context on every owner GPU (0.4 to 0.5 GiB each), with both backends. Processes were also seen holding contexts on GPUs outside a placement (about 0.4 GiB per process on unused GPUs in the 2-owner runs); where they are created has not been traced.
- **The NVSHMEM backend is single-host**: `NVSHMEM_REMOTE_TRANSPORT=none`, a direct GPU-to-GPU path between every pair of owners, one owner per physical GPU. The library ends the process on an error instead of raising; teardown is collective, so an owner that died leaves the others to be ended by the service's timeout.
- **A reporting error in the saved synthetic report**: `slot_pool_bytes_per_owner` is 0 there; the pool was 4 slots of 512 MiB. The script is corrected; the saved report is left as written.
- **Owner loss with a transfer in flight leaves the worker's stream waiting forever.** The watchdog makes that visible (a message, or exit code 71); it cannot repair the stream. The watchdog finds the owner by process id, so worker and owner must share a process-id namespace.
- **A worker that reads weights on an undeclared stream is not protected**: readiness and completion cover the stream that is current when the block is entered and the streams passed in `streams=[...]`. The adapters here use the current stream only.
- **Loading the per-parameter layout is slower**: every owner reads every tensor it holds a piece of, whole, to check it against the manifest (the transient GPU copy is one tensor at a time). With n owners the checkpoint is read n times (from the page cache after the first).
- **Stream sharing beyond 32 streams per device.** A sharded owner uses slots x owners transfer streams; PyTorch serves streams from a pool of 32 per device and shares them beyond that. Results are unaffected; transfers of different slots may then queue behind each other.
- **The control path is a Python socket round trip** per acquire and per release (the prefetch hint now rides on the acquire). At small units this, not the transfer, bounds the rate.
- **Prefetch depth is 0 or 1.** With event delivery and a worker whose host thread runs ahead of its device, depth 0 already overlaps the next transfer with the current computation; depth 1 matters when the host waits for each unit's result.
- **Transfer backends**: one-sided peer copies and NVSHMEM gets, both between GPUs of one host; every owner process must see every owner GPU. The FSDP2 collective reference is not implemented and is rejected by name. NCCL was considered for the one-sided path and not used: its send / receive needs a matching call at the source owner for every request, which is what the design excludes. GPUs without a direct peer path were not tested.
- **Manifest building is slow**: about 190 MB/s (it hashes every tensor once at service start); the manifest can be passed in to avoid repeating it.
- **Nemotron-H** has no adapter here; the generic adapter's streaming mode has only been exercised on small models.
- **Triton kernels and the current device.** A Triton kernel runs on the process's current CUDA device; the Bamba adapter sets it, and a caller of other Triton code on a GPU other than `cuda:0` must do the same (the library's own Bamba forward fails otherwise). `TRITON_F32_DEFAULT=ieee` must be set before Triton loads for exact fp32 kernels: without it the library's forward moves by 0.065 in its largest logit on the test text (the adapter's result does not depend on it).
- MPS is neither required nor tested with this package. Separate processes can differ by about 1e-7 in logits on identical weights (a property of the GPU matrix library, present without sharing): bit-for-bit claims are made within one process.
- Differences from DESIGN.md: one aligned byte arena for all dtypes instead of per-dtype groups; every slot has the size of the largest unit; the service always starts owners as spawned processes; the owner polls readers' completion events instead of ordering its streams after them on the device (§17.7 gives the reason).
