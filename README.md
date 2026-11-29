# paramplane

ParamPlane is a runtime that decouples frozen model parameters from execution. It shares and streams weights to independent PyTorch workers, managing placement, materialization and prefetching across GPU topologies.

**Shared parameters, independent execution.** Owner processes hold a checkpoint's weights; independent worker processes build their own model objects, states and controllers and map (or stream) those weights instead of loading private copies. The contracts are in [DESIGN.md](DESIGN.md); this file says what is implemented and what has actually been run.

## Modes

| mode | owners | what a worker does | status |
|---|---|---|---|
| `shared_resident` | one, with the full checkpoint | maps the owner's memory once; no per-layer traffic | implemented; tested on one GPU |
| `replicated` | one per device, each with the full checkpoint | attaches to the owner of its own device | implemented; tested on the host-memory backend only |
| `sharded_stream` | one per device, each with a byte range | leases whole units that its device's owner materializes from all ranges into a bounded slot pool; depth-one prefetch | implemented; tested on the host-memory backend and with two owners on **one** physical GPU |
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
- **Shared weights, private state.** Only weight bytes are shared. Position rules, controllers, recurrent and attention state, mutable buffers and derived values are built by each worker.
- **A worker computes on its owner's device.** Devices are matched by GPU UUID; binding weights from another device is refused.
- **Bounded memory in streaming.** A fixed pool of slots; equal requests share one transfer; a working set is reserved atomically (`use_many`); excess demand waits up to a timeout and then fails with `CapacityExceeded`; prefetch never blocks and gives way to demand.
- **Readiness before use, completion before reuse.** In this version both are synchronous: a slot is published only after the device finished the copies, and a worker releases a lease only after its own device work finished. A dropped connection frees a slot only when the worker process is verified gone; otherwise the slot is quarantined.
- **Visible failure.** Startup is transactional (the cohort file appears only when every owner is ready). The loss of an owner ends the cohort. Nothing falls back to private copies, fewer devices or another mode by itself.
- **Immutability is a contract, not a wall.** Shared GPU memory is writable by every process that maps it. The package never writes it, adapters refuse `.to()`, casts, `load_state_dict`, `train()`, `state_dict()`, and `verify` detects a persistent change. That is detection, not isolation.

## Adapters

- `adapters.module(factory)` / `adapters.huggingface(config, ModelClass)`: an ordinary `nn.Module` with its own arithmetic (`execution="model"`). Resident modes bind everything once; streaming binds each unit's tensors during the call of the submodule that owns them and leaves them unbound otherwise, so a model that reads a child's weight from outside that child's call fails clearly instead of computing with a stale weight. Only the plain forward is covered (`generate()` is not advertised).
- `adapters.bamba_stepping(config)`: an explicit stepping forward for Bamba checkpoints (`execution="fp32_reference"`): weights in the stored half precision, upcast at use, fp32 activations and state, a stream consumed in blocks with carried state, and the Mamba scan exposed so that a controller can set the step size. Migrated from the research harness this package came from.

## What has been run

| level | evidence |
|---|---|
| CPU contract tests (`pytest`, 37 tests, no CUDA) | manifest (ties, mixed dtypes, scalar / integer / boolean / empty tensors, identity, safetensors), slot lifecycle, placement and planner, and through real owner processes: resident, replicated and three-owner sharded reconstruction in any order, an idle remote owner, coalescing, a full pool that still releases and admits, atomic sets, prefetch use / cancel / demand priority, duplicate and stale requests, a dead worker, a dropped connection, owner loss, transactional startup, module-adapter parity and refusals |
| Single GPU (`pytest --cuda`, 4 tests; RTX 3080 Ti Laptop, 16 GB, torch 2.13 + CUDA 13) | three independent worker processes map one owner's weights with 0 bytes allocated for them; resident = private bit for bit in one process; two owners on the one GPU: exact unit reconstruction checked on the GPU, three streaming workers on two slots; Bamba stepping adapter on a random five-layer Bamba against the module's own fp32 forward, and identical logits and generated tokens across resident / sharded and prefetch depth 0 / 1, for native RoPE, YaRN, a step-size controller and another block size; the Hugging Face adapter runs the model's own forward without a weight copy |

## Not done, not verified

- **No run on two physical GPUs.** The machine this was written on has one. A cross-device copy between owners, UUID routing between real devices and `replicated` on GPUs are untested. The peer backend needs every owner process to see every owner GPU.
- **No real checkpoint has been served by this package yet** (multi-GB safetensors, Bamba-9B-v2, Nemotron-H); manifest building hashes the whole checkpoint once at service start. No throughput measurement exists.
- **Event-based readiness and completion (design M5) is not implemented**: device-level synchronization at each lease boundary instead; prefetch depth is 0 or 1.
- **Transfer backends**: only one-sided peer copies. NVSHMEM and the FSDP2 collective reference are not implemented and are rejected by name.
- **Nemotron-H** has no adapter here (its custom model code was not available to check tensor names); the generic adapter's streaming mode has only been exercised on small models.
- MPS is neither required nor tested with this package. Separate processes can differ by about 1e-7 in logits on identical weights (a property of the GPU matrix library, present without sharing): bit-for-bit claims are made within one process.
- Differences from DESIGN.md, chosen for the first version: one aligned byte arena for all dtypes instead of per-dtype groups; every slot has the size of the largest unit; the service always starts owners as spawned processes.
