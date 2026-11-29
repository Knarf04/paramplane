# paramplane

ParamPlane is a runtime that decouples frozen model parameters from execution. It shares and streams weights to independent PyTorch workers, managing placement, materialization and prefetching across GPU topologies.

**Shared parameters, independent execution.** Owner processes hold a checkpoint's weights; independent worker processes build their own model objects, states and controllers and map (or stream) those weights instead of loading private copies. The contracts are in [DESIGN.md](DESIGN.md); this file says what is implemented and what has actually been run.

## Modes

| mode | owners | what a worker does | status |
|---|---|---|---|
| `shared_resident` | one, with the full checkpoint | maps the owner's memory once; no per-layer traffic | implemented; tested on GPUs |
| `replicated` | one per device, each with the full checkpoint | attaches to the owner of its own device | implemented; tested on four H200s |
| `sharded_stream` | one per device, each with a byte range | leases whole units that its device's owner materializes from all ranges into a bounded slot pool; depth-one prefetch | implemented; tested across 2, 3 and 8 H200s |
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

Multi-GPU: `Placement.replicated(["cuda:0", "cuda:1"])` or `Placement.sharded_stream(["cuda:0", "cuda:1"], buffer_bytes_per_device=...)` with `units=adapters.prefix_units(["model.embed_tokens", "model.layers.*", "lm_head"])`; or give `devices=[...]` and an ordered list of allowed `modes` and read `service.plan.reasons`. `paramplane inspect` prints the plan without starting anything; `paramplane status E --verify` checks the owners' bytes; `paramplane stop E`.

## What the package guarantees, and how

- **One identity.** A manifest records every tensor's name, stored dtype, shape, byte range, sha256 and a GPU-computable checksum, the ties, the units and the recorded metadata. Clients pass `expected_checkpoint`; owners, peers and clients compare identities at every attachment.
- **Bytes as stored.** Each tensor keeps the dtype its checkpoint file records (read per tensor, not through an automatic dtype). Transport converts nothing. Tied tensors are stored once; a tie is declared or comes from shared storage, never from equal values.
- **Shared weights, private state.** Only weight bytes are shared. Position rules, controllers, recurrent and attention state and derived values are built by each worker. With the generic adapter every buffer is a private copy in each worker, also when the checkpoint stores it; only buffers the caller declares immutable (`shared_buffers=[...]`) are bound to the shared memory. An output that is a view of the weights is refused.
- **A worker computes on its owner's device.** Devices are matched by GPU UUID; binding weights from another device is refused.
- **Bounded memory in streaming.** A fixed pool of slots; equal requests share one transfer; a working set is reserved atomically (`use_many`); excess demand waits up to a timeout and then fails with `CapacityExceeded`; prefetch never blocks and gives way to demand.
- **Readiness before use, completion before reuse.** In this version both are synchronous: a slot is published only after the device finished the copies, and a worker releases a lease only after its own device work finished. A dropped connection frees a slot only when the worker process is verified gone; otherwise the slot is quarantined.
- **Visible failure.** Startup is transactional (the cohort file appears only when every owner is ready). The loss of an owner ends the cohort, whether the service blocks in `serve()` or was started with `start()`: a supervisor unpublishes it and stops the other owners, and a sharded owner that sees a peer disappear refuses every further request by itself. Nothing falls back to private copies, fewer devices or another mode. Connecting, authenticating, sending and receiving each have a deadline; after a timeout the channel is closed.
- **The checkpoint is the one the manifest describes.** At load every tensor an owner touches is checked whole against the manifest, also when only part of it belongs to that owner's range; a checkpoint that changed after the manifest was built does not start.
- **Immutability is a contract, not a wall.** Shared GPU memory is writable by every process that maps it. The package never writes it, adapters refuse `.to()`, casts, `load_state_dict`, `train()`, `state_dict()`, and `verify` detects a persistent change. That is detection, not isolation.

## Adapters

- `adapters.module(factory)` / `adapters.huggingface(config, ModelClass)`: an ordinary `nn.Module` with its own arithmetic (`execution="model"`). Resident modes bind everything once; streaming binds each unit's tensors during the call of the submodule that owns them and leaves them unbound otherwise, so a model that reads a child's weight from outside that child's call fails clearly instead of computing with a stale weight. Only the plain forward is covered (`generate()` is not advertised).
- `adapters.bamba_stepping(config)`: an explicit stepping forward for Bamba checkpoints (`execution="fp32_reference"`): weights in the stored half precision, upcast at use, fp32 activations and state, a stream consumed in blocks with carried state, and the Mamba scan exposed so that a controller can set the step size. Migrated from the research harness this package came from.

## What has been run

Two machines: a laptop GPU (RTX 3080 Ti, 16 GB) and a VM with 8 x NVIDIA H200 (144 GB each), both with torch 2.13 + CUDA 13. `pytest` runs 50 tests without CUDA; `pytest --cuda` adds 5 single-GPU and 8 multi-GPU cases (skipped with fewer than two GPUs).

**The evidence of record is one validation run on the H200 VM**, `benchmarks/results/h200_run_20261129T035501Z/`, produced by `benchmarks/validate.sh` (fail-fast; `COMPLETE.json` is written only when every stage succeeded). It holds the raw test log, both reports, the logs, and a provenance file: source hash `d646cf50…` (equal to this working tree's when it was copied back), library versions, the eight GPU UUIDs and the command lines. The VM had no git checkout, so the run is tied to the source hash, not to a commit. Earlier reports in `benchmarks/results/` are from older source and are kept as history only.

| stage | result in that run |
|---|---|
| Tests | **63 passed** in 215 s on 8 x H200 (all CPU, single-GPU and multi-GPU cases; none skipped) |
| Teardown | 0 CUDA "producer terminated before all shared tensors released" warnings in all logs (the previous run had 3 to 4: owners used to exit while peers still mapped their memory; shutdown is now two-phase) |
| 16 GiB synthetic checkpoint, 8 GPUs (`synthetic.py`) | every unit of every placement carries the manifest's checksum (the exactness evidence); owners intact; the scalar output fingerprint agrees across devices and placements. One worker process per owner, one matrix product per 512 MiB unit: resident 0.26 ms per unit, replicated x8 0.25 ms; sharded x2 / x4 / x8 1.64 / 2.27 / 2.39 ms without prefetch, 1.45 / 2.14 / 2.03 ms with depth one; source per GPU 8 / 4 / 2 GiB plus a 1 GiB slot pool. Manifest 91 s |
| Bamba-9B-v2 (`bamba_real.py`) | 407 tensors, 18.2 GiB, all fp16, 34 units. 1,536 tokens: loss 3.41087 for the library's own fp32 forward and for the adapter; largest logit difference 6e-4; same top token at every position; logits and 24 generated tokens identical (`torch.equal`) for resident and sharded over 2 and 4 GPUs, with and without prefetch. The research forward the adapter was ported from, on its own private copy: identical at block sizes 64, 256 and 1,536. Time per token at block 64: resident 1.03 ms; sharded x2 1.99 ms (1.79 with prefetch); sharded x4 2.20 ms (1.92). Worker peak 3.0 GiB; source per GPU 18.2 / 9.1 / 4.6 GiB. Manifest 102 s |

These timings are one run on one machine with NVLink between the GPUs and one access pattern; they are measurements, not a claim about other hardware or workloads. On the laptop GPU the same source gives 55 passed and 5 skipped (the multi-GPU cases).

**Review history.** An independent review after the first H200 run reproduced seven defects on CPU (owner loss not enforced by `start()`, stored mutable buffers shared, outputs aliasing a released slot, split tensors not checked against the manifest, unbounded connection and authentication, ambient autocast in the fp32 forward, biased Bamba configurations accepted); a follow-up found two residual cases (alias inspection stopped at a nesting depth; a trickled answer could outlast the timeout) and a shutdown-ordering defect (owners exiting while peers still mapped their memory). None concerned the normal transfer path. All are fixed, each with a regression test (`tests/unit/test_review_20261128.py`, and the teardown tests under `tests/cuda/`).

## Next stage

The active goal is [per-parameter sharding and overlapped one-sided delivery](DESIGN.md#17-next-stage-per-parameter-sharding-and-overlapped-one-sided-delivery), approved 2026-11-28. This is planned work, not part of the validated implementation above:

- FSDP2-style per-parameter shards with a DTensor-compatible layout; independent workers use one-sided materialization rather than collective unsharding.
- CUDA IPC ready/completion events, safe generation-based buffer reuse, and next-unit prefetch overlapping current-unit compute without device-wide synchronization in the normal path.
- Bounded concurrent requests, coalescing, demand priority and progress with staggered workers or idle source owners.
- A peer-transfer implementation first, then an optional NVSHMEM backend; measured real-model throughput, memory and wait latency, with profiler evidence for overlap.
- The single-GPU `shared_resident` mode remains independently usable without distributed dependencies or per-layer gathers.

The design sets implementation order, correctness gates and performance acceptance. The current flat/synchronous path remains a comparison baseline. No new GPU campaign is launched by this roadmap update.

## Not done, not verified

- **Many workers on a real checkpoint.** The real-model run used one worker per configuration; throughput against the number of concurrent workers (the reason to share weights at all) is not measured. With one worker, sharded streaming costs 65 to 100 % more time per token than a resident copy on this model.
- **Event-based readiness and completion (design M5) is not implemented**: device-level synchronization at each lease boundary instead; prefetch depth is 0 or 1.
- **Transfer backends**: only one-sided peer copies between GPUs of one host, and every owner process must see every owner GPU. NVSHMEM and the FSDP2 collective reference are not implemented and are rejected by name. GPUs without a direct peer path were not tested.
- **Manifest building is slow**: about 190 MB/s (it hashes every tensor once at service start); the manifest can be passed in to avoid repeating it.
- **Nemotron-H** has no adapter here; the generic adapter's streaming mode has only been exercised on small models.
- **Triton kernels and the current device.** A Triton kernel runs on the process's current CUDA device; the Bamba adapter sets it, and a caller of other Triton code on a GPU other than `cuda:0` must do the same (the library's own Bamba forward fails otherwise). `TRITON_F32_DEFAULT=ieee` must be set before Triton loads for exact fp32 kernels: without it the library's forward moves by 0.065 in its largest logit on the test text (the adapter's result does not depend on it).
- MPS is neither required nor tested with this package. Separate processes can differ by about 1e-7 in logits on identical weights (a property of the GPU matrix library, present without sharing): bit-for-bit claims are made within one process.
- Differences from DESIGN.md, chosen for the first version: one aligned byte arena for all dtypes instead of per-dtype groups; every slot has the size of the largest unit; the service always starts owners as spawned processes.
