# ParamPlane design and implementation plan

Version 0.4 · 2026-11-30 · §17.8 added: multi-GPU validation on 8 x A100 and the NVSHMEM backend; §17.7 (status and deviations) and the original handoff retained

**Shared parameters, independent execution.**

ParamPlane separates frozen model parameter ownership, placement and delivery from the computation that consumes those parameters. A model is loaded by persistent owner processes. Independent workers construct their own model objects and execute their own forwards, while the runtime supplies the required weights through shared local storage or bounded materialization from remote shards.

The first release must provide a useful **single-GPU shared-resident mode**. Multi-GPU streaming extends that working foundation. Persistent caching of previously used layers is optional and is not part of the initial design. Prefetching, sharing concurrent reads, and safe buffer reuse are core features.

**Current next-stage goal: [§17 — per-parameter sharding and overlapped one-sided delivery](#17-next-stage-per-parameter-sharding-and-overlapped-one-sided-delivery).** Sections 1–16 retain the initial design and handoff; §17 sets the development priority after the first H200 validation. Proposed contracts are not claims of implementation: [§17.7](#177-implementation-status-and-deviations-2026-11-29) records what of §17 exists in code and where it differs. See [README.md](README.md) for implemented features and saved validation evidence.

## 1 Purpose and scope

The intended workload is several independent inference or research workers using the same frozen checkpoint. Workers may use different inputs, forward modifications, sequence lengths, controllers, recurrent states and generation schedules. They need not request the same layer at the same time.

Success means reducing duplicate weight storage and increasing useful completed work within a measured memory budget, while preserving each worker's declared computation. Communication bandwidth and the number of processes that fit are supporting measurements, not the performance objective.

Initial scope:

- Linux, NVIDIA CUDA, one host, one or more GPUs, and trusted local worker processes.
- Frozen dense PyTorch models, with explicit model adapters and Hugging Face integration for supported architectures.
- One computation GPU per worker. Owner GPUs store weights; their number does not determine the number of workers.
- Independent worker progress, static checkpoint identity, and explicit execution precision.
- One checkpoint per owner cohort initially. Multiple independent cohorts may coexist only within explicitly assigned resources.

Execution is inference-only. Backward is unsupported even when weights are frozen: computing gradients with respect to inputs can require retaining weights beyond a forward. Run supported calls under inference mode and reject requests for gradient-bearing execution explicitly.

Deferred: training and optimizer state, mutable shared weights, online checkpoint replacement, tensor/pipeline parallel execution of one worker, automatic request batching, multi-node deployment, quantized/custom tensor storage, CUDA Graph capture and `torch.compile` compatibility. These require separate contracts; weight sharding alone does not provide them. MPS is an optional deployment configuration, not a dependency or a guarantee of concurrent speedup.

## 2 Core invariants

1. **One immutable identity.** A session pins checkpoint content, configuration, adapter and numerical policy. A mutable model name is not sufficient identity.
2. **Shared weights, private state.** Activations, KV caches, SSM states, convolution tails, RNG state, position rules, controllers and mutable buffers belong to each worker.
3. **Preserved representation.** Transport preserves each stored tensor's dtype and values. Any conversion or derived tensor is explicit and recorded.
4. **Readiness before use.** A worker cannot consume a materialization before its transfer completes on the relevant GPU streams.
5. **Completion before reuse.** Logical release does not authorize overwriting memory until every reader's GPU work has completed.
6. **Bounded memory.** Active materializations, outstanding transfers, prefetch reservations and private casts are accounted for. Busy workers cannot silently grow a full-model cache.
7. **Independent progress.** The default sharded backend supports different per-owner request sequences. Collective backends explicitly coordinate collective order.
8. **Visible fallback.** Startup reports the selected mode and why. Failure cannot silently create private model copies, alter precision, or change topology during a run.
9. **Honest support.** Unsupported parameter access or model mutation fails clearly. A nominally successful wrapper that leaves hidden full weights or uses stale weights is unacceptable.

## 3 Architecture and terminology

```mermaid
flowchart LR
    C[Checkpoint and manifest] --> O0[Owner on GPU 0]
    C --> O1[Owner on GPU 1]
    O0 <--> T[Topology and transfer backend]
    T <--> O1
    O0 --> B0[Resident weights or materialization buffers]
    O1 --> B1[Resident weights or materialization buffers]
    B0 --> W0[Independent workers on GPU 0]
    B1 --> W1[Independent workers on GPU 1]
```

| Component | Responsibility |
|---|---|
| Checkpoint manifest | Tensor identities, layouts, aliases, content digests, configuration and source revision |
| Model adapter | Build a private model skeleton, define weight-use boundaries, bind parameters, classify buffers, and expose any valid next-unit hints |
| Placement planner | Map immutable storage ranges to owner devices and validate capacity and transport capabilities |
| Owner | Hold source weights or shards, publish local storage, service materialization requests, and retain allocations safely |
| Worker runtime | Acquire/bind weights, arrange stream dependencies, submit prefetch hints, and release completed uses |
| Transport backend | Move declared byte ranges into local materialization buffers and provide completion tokens |
| Coordinator | Establish cohort identity, owner membership and startup/teardown; not a mandatory global scheduler for one-sided reads |

An **owner rank** is a member of a storage/communication group. A **worker ID** identifies an independent client; workers do not join an FSDP or NCCL collective for every forward. Multiple workers may attach to the same owner GPU. Owner and worker CUDA ordinals are local process identifiers; placement must match physical GPU UUIDs and host identity.

A **unit** is the parameter group required for an execution boundary, normally one transformer or SSM block. Embedding and output projection are units too. Units need not contain equal bytes. A **lease** authorizes use of a particular materialization generation. A **prefetch ticket** reserves or prepares future work without granting permission to read unfinished tensors.

## 4 Single GPU fallback and deployment modes

**Single-GPU support is mandatory, independently installable and tested before any multi-GPU backend. It is both the default for one GPU and the fallback when distributed facilities are unavailable.**

| Mode | Weight ownership and delivery | Intended use |
|---|---|---|
| `shared_resident` | One owner holds one full checkpoint on one GPU; local workers map its CUDA allocations | Required single-GPU mode and performance baseline |
| `replicated` | Each owner GPU holds a full checkpoint; its local workers share that copy | Simple multi-GPU mode when a full copy plus worker memory fits per GPU |
| `sharded_stream` | Owners hold shards; each requesting owner materializes only the units its local workers need | Reduce per-GPU source storage when replication is costly or does not fit |
| `private_reference` | One worker loads its own complete model without a service | Explicit debugging/parity reference; not a transparent fallback for a multi-worker campaign |

### Single GPU behavior

The owner loads weights once, publishes immutable allocation handles and stays alive for attached sessions. Each worker creates its own module structure and mutable state, then maps the resident weights once. There is no reason to gather or copy resident weights at each layer, or to add per-layer socket round trips in this mode. Session-level leases keep source allocations alive; GPU completion is still required before session teardown.

This mode must work without NVSHMEM, FSDP2, a distributed process group, `torchrun`, or MPS. Optional backend imports must not make the base installation fail. Use CUDA-safe process creation, such as `spawn`, rather than forking a process after CUDA initialization. CUDA tensor sharing requires the producer to remain alive while consumers retain access. [PyTorch multiprocessing guidance](https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html)

The complete checkpoint **and** the admitted workers' private memory must fit. If they do not, return an actionable capacity error. Sharding across one GPU cannot solve this. CPU offload/streaming is a possible later backend, not an implicit behavior of the fallback.

### Startup selection and failure

- An explicit mode is strict: if its requirements cannot be met, startup fails with the reason.
- An optional `auto` planner first evaluates memory reservations and backend availability. On one GPU it selects `shared_resident`. On multiple GPUs it prefers `replicated` when the declared worker budget fits; otherwise it proposes a supported `sharded_stream` plan.
- Automatic fallback is restricted to a caller-specified ordered list of modes and devices. The resolved plan is returned and logged before workers start. Selecting fewer GPUs is never silent.
- With no usable inter-GPU transport, independent replicated owners remain possible if memory fits. Single-GPU fallback is possible on an allowed device if its full capacity check passes.
- An owner/transport failure after startup invalidates affected sessions. Reconfiguration requires a new cohort and new run identity. It does not splice a different backend into an unfinished result.

## 5 Checkpoint representation and loading

The manifest is independent of FSDP2, CUDA IPC and any one model family. It records:

- A schema version, immutable checkpoint revision/content digest and model configuration digest.
- For each parameter and immutable buffer: canonical storage identity, model attribute names, dtype, shape, layout, offsets and byte ranges.
- Alias relationships and tied parameters, including aliases referenced by different execution units.
- Unit membership, maximum simultaneous parameter requirements and supported execution entry points.
- Model class and implementation/library version or code revision, adapter/version identity, and explicit transformations or derived constants. Pin separately versioned model code as well as the checkpoint.

The loader reads checkpoint tensors into their assigned storage while bounding CPU and GPU staging. Workers must not call an ordinary full-weight loader and then discard their private copy. Construct their structure on the meta device or through a validated empty-model factory, initialize private buffers deliberately, and bind shared values afterward.

Preserving source dtype means inspecting **each tensor**, not assuming everything is BF16 or relying solely on `dtype="auto"`. Hugging Face's automatic dtype selection can use model configuration or a checkpoint floating dtype; that is not a contract to preserve every tensor's original dtype. The native loader must use per-tensor metadata and reject unexplained conversions. [Transformers model loading](https://huggingface.co/docs/transformers/main_classes/model)

Canonicalize tied storage once. Do not infer ties merely because two tensors have equal values. Some checkpoint formats omit a tied name; the adapter must reconcile model-declared ties with stored tensors. The first implementation should support exact tied tensors and contiguous dense storage; reject unsupported overlapping/strided views until explicitly implemented. Integer and boolean immutable buffers need their own dtype-preserving path.

Separate the canonical checkpoint from execution-specific derived values. For example, computing `-exp(A_log.float())` is an adapter transformation, not byte-preserving loading. Derived values must be private or published as a separately identified immutable artifact with its recipe and precision recorded.

## 6 Model wrapping and adapter contract

The user-facing goal is to supply an ordinary model definition, select a topology, and run normal supported forward calls. The framework manages parameter availability at declared boundaries. It does not rewrite the scientific computation automatically.

A model adapter must provide:

1. A skeleton factory and binding map from manifest names to model attributes.
2. A complete inventory of parameter uses and mutable/immutable buffers.
3. Nonoverlapping execution boundaries with the full parameter working set required inside each boundary, including direct functional calls and cross-module weights.
4. Binding/unbinding behavior that preserves supported aliases and restores unavailable placeholders in streaming mode.
5. An execution-order hint for sequential models, or demand-only operation where the next unit is unknown.
6. Supported forward/generation entry points, numerical policies and tests against a resident reference.

Ordinary child-module hooks work when parameter accesses follow those module calls. Calling a child's `.forward()` directly, reading `child.weight` from the parent, custom kernels that capture pointers, and hidden parameter copies require explicit coverage. FSDP2 also relies on declared execution boundaries and forward hooks; using an ordinary module definition alone does not establish full compatibility. [FSDP2 execution contract](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

For streaming, unavailable parameters remain nonmaterialized placeholders; the adapter binds the required unit only for its use scope. Nested modules inside one boundary share that boundary's lease. A custom forward requiring several units together must declare one atomic working-set reservation before execution, rather than acquire another unit while indefinitely holding the first. Dynamic control flow may lose prefetch benefits but must retain correctness.

Shared weight storage is writable at the CUDA/PyTorch level. `requires_grad=False`, `eval()` and inference mode do not enforce immutability. Attached models must disallow weight replacement, in-place weight edits, `.to()`/dtype conversion of shared parameters, `load_state_dict`, embedding resizing and retie operations that invalidate the manifest. This is a trusted-worker contract, with debug integrity checks; arbitrary tensor mutation is not securely sandboxed.

No leased weight tensors, aliases/views of their storage, or captured pointers may escape a streaming lease. Outputs and private state must own independent storage; an adapter that returns a weight alias needs an explicit extended lifetime and is unsupported initially. One attached model instance executes one forward at a time initially; concurrent forwards use separate model instances/sessions. Tokenizers and configuration objects remain local. RoPE caches, generation caches and any buffer modified during forward are private even when registered as module buffers. Unknown buffer mutability defaults to private or unsupported.

Generation is a separate adapter capability: test repeated forwards, cache preparation, positions, and device/dtype discovery before advertising Hugging Face `generate()` compatibility. Placeholder parameters must not make model helpers route inputs to the meta device. Ordinary `.state_dict()` on an attached streaming model must fail clearly rather than return incomplete placeholders or leak live weight views; checkpoint export needs an explicit detached-copy operation. Block training-mode changes, lazy/uninitialized parameters and unsupported parameterizations/custom model code unless their behavior is covered by the adapter.

## 7 Numerical policy

Storage and execution precision are separate configuration axes:

| Policy | Required behavior |
|---|---|
| `storage="checkpoint"` | Preserve source representation per tensor; transport performs no arithmetic conversion |
| `execution="model"` | Run the supported model's reference arithmetic and kernel choices, with those settings recorded |
| `execution="fp32_reference"` | A validated adapter performs the declared FP32 operations, using temporary casts from compact stored weights |

The research use case is compact checkpoint weights, often BF16 or FP16, with FP32 intermediates and state. This must be implemented through an execution adapter. A generic wrapper or one autocast switch cannot promise FP32 behavior for arbitrary model internals and custom kernels. If an adapter cannot implement the requested policy, reject it rather than silently changing arithmetic.

Cast buffers, FP32 derived parameters, recurrent state and kernel scratch all count toward private or explicitly shared memory budgets. Do not persist a full FP32 model in every worker while claiming compact shared storage. Record TF32/matmul settings, autocast, reduction policy, relevant kernel/library versions and adapter identity. No transport backend may change these settings to obtain a speedup.

## 8 Streaming and prefetch lifecycle

The default streaming policy retains active and prefetched units only. Once a unit has no readers or outstanding reservations and all GPU work has completed, its buffer becomes reusable immediately. There is no mandatory history-based eviction policy.

Per owner, reserve reusable materialization slots from ordinary CUDA storage. Export handles once where practical, and reuse the allocations across unit generations. Reusing allocated memory does not mean retaining the previous unit's contents as a cache. A slot carries an allocation ID, generation, current unit ID and checkpoint identity.

```text
FREE -> RESERVED -> FILLING -> READY -> IN_USE -> RETIRING -> FREE
                                  \-> cancelled prefetch -> RETIRING
```

Multiple readers may attach to the same ready generation; `IN_USE` tracks all of them. Each request/reservation is identified independently. The implementation may combine states, but it must preserve these distinct obligations:

1. Reserve memory and a unit generation before starting transfers.
2. Coalesce concurrent requests for the same unit at the same owner. One transfer can serve several local workers.
3. Materialize local and remote ranges without modifying canonical source shards.
4. Publish a readiness token only after arranging the backend's required completion semantics.
5. The worker's compute stream waits on readiness, then executes the unit.
6. The worker records completion after its final use, removes bindings/views, and submits logical release plus the completion token.
7. Recycle only after every consumer and transfer completes, outstanding tickets are resolved, and all clients have relinquished permission to access that generation.

Process-local imported mappings of a stable allocation can remain registered for later generations; a mapped address is not permission to use an old view. Validate generation on every bind. Keep event objects alive until the owner acknowledges their completion, and never reuse an event in a way that makes a stale release refer to a new recording. The concrete cross-process event protocol must be validated on the supported CUDA/PyTorch versions. [CUDA event IPC APIs](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html)

A synchronous acquire/finish/release path is acceptable for the first correctness milestone. Asynchronous mode must use readiness and completion events rather than device-wide synchronization at each boundary. If a custom kernel uses additional streams, its adapter must join those streams before recording completion or report each required completion explicitly.

### Prefetch and admission

Start with depth one for a known sequential order: fetch unit `i+1` while computing unit `i`. Depth zero is the required comparator and compatibility mode. Prefetch is advisory, cancellable and lower priority than demand. Wrong hints must affect performance only.

Permit bounded outstanding tickets and in-flight leases; the prototype's single outstanding lease plus synchronous release is not the final overlap interface. Reserve capacity for the active working set and next request before admitting speculative work. A worker must be able to drop/cancel prefetch instead of deadlocking because speculation filled all slots. An in-flight cancelled transfer still owns its destination until completion.

Each owner schedules its local requests with bounded per-worker credits and starvation protection. Two-buffer operation describes one sequential worker, not a global bound for arbitrary workers at different layers. Admission considers the union of their live units; coalescing can reduce this union. Queue or reject excess work instead of growing memory without limit.

Queued acquisitions must not block release, completion, cancellation or shutdown messages. Keep control processing live under backpressure; a full pool must still be able to retire its existing users and admit the next demand.

## 9 Multi GPU placement and transport

The first topology is a single host with explicitly enumerated owner GPUs. Inspect physical GPU identity, usable capacity, peer-access capability and interconnect connectivity. Do not assume that two H200s have a particular NVLink configuration. Pin a placement manifest before publishing readiness.

For the initial implementation, begin with balanced byte ranges across owners, grouped by storage dtype and preserving canonical alias identity. The next stage in §17 adds per-parameter sharding and retains the flat layout as a comparison path. Each local consumer receives a full execution unit reconstructed from those ranges. This is parameter storage sharding; a unit's matrix multiplication still runs on the worker's own GPU. Heterogeneous capacity and arbitrary topology optimization can follow after the two-GPU case is correct.

| Backend | Request semantics | Role |
|---|---|---|
| Local CUDA IPC | Map resident or materialized local allocations | Required delivery path for all local workers |
| CUDA peer transfer | Requesting owner copies published peer ranges when topology permits | Candidate first single-host sharded backend |
| NVSHMEM get | Requesting owner retrieves published remote shard ranges without matching per-request remote calls | Candidate for asynchronous sharded owners; optional dependency |
| FSDP2 collective reference | A coordinator orders every gather consistently across participating owners | Correctness/reference backend with explicit global coordination |

The transport interface should expose capabilities, publication, asynchronous materialization into a supplied destination, completion and drain. The scheduler sees completion tokens, not backend-specific allocation internals. A collective backend additionally declares that materializations require a global sequence; the interface must not pretend it supports independent per-owner schedules.

For example, owner 0 may need layer 3 while owner 1 needs layer 17. One-sided reads allow those demands to be independent. An FSDP2 implementation must order both gathers consistently across its group, and may materialize unneeded units elsewhere. Do not let arbitrary workers call `unshard()` independently. Do not export raw FSDP unsharded storage after `reshard()` can invalidate it; a reference backend needs durable export storage and must account for the transient copy. [FSDP2 materialization APIs](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

For NVSHMEM, publish immutable symmetric source buffers during coordinated setup. Per-request `get` does not require a matching remote request, but operation/stream completion remains explicit. [NVSHMEM RMA](https://docs.nvidia.com/nvshmem/api/latest/api/language_bindings/python/rma.html) Symmetric allocation and freeing are collective; use a deterministic compatible layout, including padding where required, and coordinated teardown. [NVSHMEM memory management](https://docs.nvidia.com/nvshmem/api/latest/api/language_bindings/python/memory_management.html)

Use ordinary local CUDA allocations for worker-exported materializations initially. Do not assume a DLPack view of NVSHMEM memory is automatically compatible with the chosen CUDA IPC exporter. NVSHMEM participants are the owners, not all worker processes. Initial validation must include an owner with no local work while another owner fetches its shards.

## 10 Capacity and scheduling model

Let `W` be canonical checkpoint bytes, `S_g` the shard bytes on GPU `g`, `B_g` its materialization/prefetch allocation budget, `X_g` temporary transfer/workspace bytes, and `P_j` each worker's private peak including casts and state.

```text
single GPU shared resident: M ~= W   + sum(P_j) + X + runtime overhead
replicated on GPU g:        M ~= W   + sum(P_j on g) + X_g + runtime overhead
sharded on GPU g:           M ~= S_g + B_g + sum(P_j on g) + X_g + runtime overhead
balanced shards:           S_g ~= W / number_of_owners
```

Account separately for padding, allocator reservations, CUDA contexts, communication-library memory and any staging that coexists with source or export allocations. A logical buffer budget is not a total-HBM guarantee. Reserve worker headroom using declared sequence/batch limits and measured adapter peaks, then enforce owner allocation limits and monitor actual device usage. Increasing sequence length may invalidate a previous concurrency admission.

The largest unit, often the embedding or output head, must fit. If it cannot, reject the plan or require a separately validated subdivision adapter; do not silently allocate beyond the budget. Retaining all gathered units would approach `S_g + W` before worker memory and is not the default fallback.

Sharing weights does not share activations or eliminate cast cost. A replicated resident backend may outperform sharding when memory permits. Backend choice should minimize total campaign time or cost under the required memory/precision constraints, rather than maximize bytes transferred.

## 11 Process protocol and failures

Control messages carry a protocol version, cohort incarnation, worker session, request ID, unit ID, generation and expected checkpoint identity. Allocation handles and readiness tokens are capability data, separate from the tensor manifest. Map local CUDA ordinals to verified physical devices at attachment. Use restricted local sockets/credentials and trusted clients; do not expose Python pickle deserialization to untrusted network callers.

Startup is transactional: validate dependencies and topology, load/verify sources, establish handles, then publish readiness atomically. CPU-only clients must be able to inspect a plan/status without initializing CUDA. Requests have bounded connect, authentication, send and response waits; a response-only timeout is insufficient. Retried control messages must be idempotent and must not create duplicate transfers or leases.

Graceful shutdown first rejects new sessions/requests, drains transfers and readers, closes imported handles, then frees owner allocations and communication resources. A timeout or missing heartbeat is not evidence that a GPU has stopped reading. On uncertain completion, quarantine the affected slot/session rather than reusing memory. Do not reclaim a buffer solely because a lease deadline elapsed.

An owner crash invalidates its dependent workers. In sharded mode, losing any source owner invalidates the cohort's dependent sessions; automatic reconstruction/replay is deferred. Client failure may pin storage until supervised teardown proves references and GPU activity are gone. Recovery is explicit and does not fabricate valid completed results.

Expose errors such as `CapacityExceeded`, `UnsupportedModel`, `UnsupportedPrecision`, `BackendUnavailable`, `IdentityMismatch`, `StaleGeneration` and `OwnerLost`, with enough context to resolve them. Keep integrity checks distinct from process isolation: hashes detect some mutations, but are not proof that shared memory was never temporarily modified.

## 12 Proposed public interface

Separate service setup from worker attachment. These sketches describe the intended user experience; API names can be refined without weakening the contracts above.

```python
# Owner launcher: mandatory single-GPU configuration.
from paramplane import Service, Placement

service = Service.from_checkpoint(
    checkpoint="/checkpoints/model",
    placement=Placement.shared_resident(device="GPU-uuid"),
    storage="checkpoint",
)
service.serve(endpoint="/run/user/1000/paramplane/model.sock")
```

```python
# Independent worker: adapter builds the model without loading private weights.
from paramplane import Client, adapters

with Client.connect(endpoint, device="cuda:0", expected_checkpoint=digest) as client:
    model = client.wrap(
        adapter=adapters.huggingface(config, model_class=ModelClass),
        execution="model",
        prefetch_depth=1,  # unused in fully resident mode
    )
    output = model(**inputs)  # supported standard forward; state is worker-local
```

```python
# Optional multi-GPU placement; launched as a coordinated owner cohort.
placement = Placement.sharded_stream(
    devices=["GPU-uuid-0", "GPU-uuid-1"],
    backend="nvshmem",       # or a validated peer-transfer backend
    buffer_bytes_per_device=buffer_budget,
)
```

Expose an explicit `use(unit_id)` context for custom forwards, with the same readiness and completion semantics as wrapping. Also provide atomic `use_many(unit_ids)`, or require a declared composite unit, for simultaneous dependencies; do not implement this as nested blocking acquisitions. Expose `prefetch(unit_id)` as a hint. Resident mode may keep bindings for a session; streaming mode invalidates them after each use. An `inspect` or dry-run command reports modes, capacities, supported precision and fallback choices without launching a model computation.

Keep `execution="fp32_reference"` an adapter capability, not an unconditional generic argument that appears to work for every model. Attaching several workers with different valid execution policies is allowed; source weights remain identical and private scratch is budgeted separately.

## 13 Observability and validation

Every session report records checkpoint/manifest identity, resolved placement/backend, owner incarnation and devices, model implementation identity, adapter/version, numerical policy and library versions. Report source bytes, active/reserved materialization bytes, transfer bytes, coalesced requests, queue/fetch/compute times, prefetch usefulness, cancellations and peak device memory. Count shared physical allocations once when describing storage savings; allocator statistics alone may not capture imported memory and other contexts.

Validation proceeds from exact transport checks to arithmetic and finally useful throughput:

| Level | Required evidence |
|---|---|
| CPU contract tests | Alias manifest, exact reconstruction, mixed dtype including scalar/integer buffers, atomic reservations, bounded queues, stale IDs, idempotence, cancellation and release progress while the pool is full |
| Single-GPU integration | Independently launched workers truly share owner allocations; one checkpoint load; private state isolation; resident/private numerical parity; clean drain and owner-loss behavior |
| Model compatibility | Tiny sequential model, tied embedding/head model, dynamic demand path, direct functional weight access, and a registered real architecture; gradient requests and unsupported operations fail clearly |
| Two-GPU transport | Exact reconstructed bytes with different request orders, repeated generations, simultaneous readers, an idle remote owner and no global request lockstep in a one-sided backend |
| Asynchronous lifetime | Delayed transfer, delayed compute on another stream, cancellation during transfer, early Python scope exit, duplicate release, stale event/generation and worker disconnect |
| End-to-end execution | Same inputs/seeds/state and numerical policy versus resident reference; logits, generated tokens and recurrent/KV state where applicable |
| Performance | Resident private copies versus shared resident, then replicated versus sharded; prefetch off/on; completed jobs per hour, wall time, memory and transfer cost |

For identical deterministic execution, require exact parity where justified; otherwise declare tolerances before comparing and investigate deviations. Transport itself must reconstruct bytes exactly. Do not combine a precision change with a transport comparison. Report numerical correctness separately from model task quality and throughput.

An overlap claim requires a trace showing transfer and compute overlap and a useful end-to-end comparison; separate CUDA streams alone are not evidence. Measure cold load, warm attachment and steady-state execution separately. Start with one and two workers before increasing concurrency within the measured budget. No fixed throughput gain is assumed.

CPU tests should run in ordinary CI without CUDA libraries for optional backends. CUDA tests are explicitly marked and opt-in. Planning estimate for the first tiny synthetic checks is minutes, roughly under five minutes on one idle GPU and five to ten on two, excluding installation; real-model runs need estimates from measured step times. This document launches no hardware jobs and does not authorize interference with existing experiments.

## 14 Implementation milestones

| Milestone | Deliverable | Acceptance and stop condition |
|---|---|---|
| M0 Contracts | Manifest, adapter interfaces, placement plans and fake/CPU backend | Complete CPU tests for identity, aliases, dtype and lifecycle; unsupported cases rejected |
| M1 Single GPU fallback | Shared-resident owner and independent worker attachment, explicit private reference | Tiny CUDA parity, real physical sharing, private state isolation and safe lifetime; no distributed dependencies |
| M2 Model integration | One ordinary transformer adapter and one explicit custom-forward adapter, with model execution policy | End-to-end parity and no hidden worker full-weight copy; advertise only tested architectures |
| M3 Multiple resident GPUs | Replicated owners, physical-device routing and startup fallback planner | Same interface across one/two GPUs; different worker speeds and request orders; no accidental cross-device binding |
| M4 Sharded streaming | One asymmetric single-host backend, bounded buffers, demand-only operation | Exact two-GPU reconstruction and lifetime tests, including idle owner; stop on any alias/generation corruption |
| M5 Prefetch and overlap | Event-based readiness/completion, depth-one prefetch, cancellation and coalescing | Stress lifetime tests plus measured overlap; retain depth-zero path when prefetch does not help |
| M6 Packaging and comparison | Installable package, examples, backend capability matrix and reproducible benchmark report | Single-GPU install remains lightweight; claims restricted to validated hardware/models and measured improvements |

Use CUDA peer transfer or NVSHMEM for M4 according to validated availability and topology. Do not implement every transport simultaneously. The FSDP2 reference may help validate reconstruction, but is not a prerequisite for shipping M1 and does not replace the independent-request requirement of M4.

Retain the simpler replicated/shared-resident mode when sharding or prefetch does not improve the target workload. If IPC sharing or adapter parity is wrong, fix that before pursuing performance. A larger worker count with worse completed work per hour does not pass the performance comparison.

## 15 Suggested repository layout

```text
paramplane/
  pyproject.toml
  README.md
  DESIGN.md
  src/paramplane/
    manifest.py          # identity, tensor layout and aliases
    placement.py         # owner topology and capacity plans
    owner.py             # source lifetime and local service
    client.py            # sessions and binding interface
    lifecycle.py         # reservations, generations and completion
    scheduler.py         # bounded demand and prefetch queues
    precision.py         # declared execution-policy metadata
    adapters/            # generic contracts and supported model adapters
    backends/            # CPU test, local IPC, optional peer/NVSHMEM
    diagnostics.py
  tests/unit/
  tests/cuda/
  examples/single_gpu.py
  examples/two_gpu.py
  benchmarks/
```

Keep optional backend dependencies in extras and import them lazily. Pin and publish the tested CUDA, PyTorch and communication-library compatibility matrix. Keep the core independent of the originating research controllers and datasets. Existing forward code may be integrated as a separate adapter; it must not become a hidden requirement for ordinary model usage.

## 16 Existing prototype and handoff cautions

The originating checkout is `/home/frank/Code/universal-position-interpolation`, source snapshot `c7fc0fd`. Reuse its contracts/tests where helpful, then adapt them to this design:

| Source | Useful starting point | Required qualification |
|---|---|---|
| `code/hybrid/hyserve.py` | Single-GPU owner and local CUDA tensor sharing | Add proper draining, physical-device validation and bounded requests; shared tensors remain writable |
| `code/hybrid/hyshard_backend.py` | Actual FSDP2 unit gathering and durable export copies | Collective reference only; account for duplicate staging and avoid exposing invalidated FSDP storage |
| `code/hybrid/hyshard.py` and `hyshard_state.py` | Owner/client protocol, identities, bounded residency and failure cases | Global mirrored LRU and one outstanding lease are prototype choices; replace with local streaming reservations and async completion |
| `code/hybrid/hyshard_hybrid.py` | Explicit custom forward with private recurrent/KV/controller state | Research-specific transformed pack, not generic native checkpoint loading; alias deduplication and general HF wrapping remain absent |
| `code/hybrid/test_hyshard*.py` | CPU adapter, collective and service contract tests | CPU tests do not validate CUDA IPC lifetimes, NVSHMEM, GPU overlap or production throughput |

The research pack promotes some values to FP32 and derives others; preserving that pack's dtype is not the same as preserving every checkpoint tensor. Its export also duplicates aliases across units. Neither behavior should silently become the generic ParamPlane representation.

The recorded prototype has 17 passing CPU tests and no validated NVSHMEM implementation or multi-GPU performance result. Its reference document is `doc/rebuild/sharded_weight_owner_20261128.md`. Do not copy the claim that CPU parity establishes GPU readiness. Preserve the originating experiments and their settings during extraction.

The initial handoff began with M0 and M1 so the single-GPU example worked independently. The active next stage is now §17; every later backend remains behind the same explicit ownership and execution contracts. No name or architectural abstraction by itself establishes novelty; the reusable package and measured benefits must carry that claim.

## 17 Next stage: per-parameter sharding and overlapped one-sided delivery

**Status: active development goal, approved 2026-11-28. S1–S4 are implemented; they are tested and measured on one 8 x A100 node (§17.8). The measurements do not support a general performance-success claim (§17.8).** This section sets the next stage after the initial H200 validation. It extends M4 and completes the intended M5 contract; the original implementation sequence and prototype notes above remain historical context.

**Goal:** provide a distributed parameter service in which independent GPU workers fetch FSDP2-style parameter shards on demand, overlap delivery with computation through CUDA events, and use bounded memory. Demonstrate the benefit in completed real-model work under a fixed GPU/memory budget. Preserve the independently usable single-GPU shared-resident fallback.

The systems contribution to establish is independent request scheduling with explicit communication/computation dependencies, resource accounting and measurable throughput. Neither adopting DTensor nor adding NVSHMEM alone establishes a contribution or a speedup. Same-host NVLink results do not establish cross-node RDMA performance.

### 17.1 Starting point and scope

The source baseline for this plan is `5f10201`. Its sharded placement divides the whole checkpoint arena into contiguous byte ranges (`placement.shard_ranges`); `owner._fill` reconstructs requested units with peer copies. Owners exchange source mappings at startup, so a source owner does not execute a matching per-layer gather. Readiness and release still use device synchronization in `owner._fill` and `client.use_many`. Depth-one prefetch exists, but the fine-grained event path does not.

The saved eight-H200 validation is tied to the runtime hash recorded in `benchmarks/results/h200_run_20261129T035501Z/`, subsequently pinned by `bdff8e0`. That evidence covers the earlier synchronous paths. It does not certify the new stage or independently validate changes made afterward. The existing real-model benchmarks used one worker per configuration; concurrent real-model throughput remains to be established.

Required scope: frozen weights, Linux/CUDA, one host, independent workers each computing on one GPU, static source placement, existing supported adapters and unchanged arithmetic. Keep the current flat layout and synchronous path available as explicit comparison modes. No persistent cache of completed layers is required: keep active materializations and bounded prefetch, then reuse their allocations.

### 17.2 Parameter layout and DTensor boundary

Replace the flat-checkpoint default for the new backend with a versioned **per-parameter layout**. Start with a one-dimensional owner mesh and dimension-zero sharding of eligible dense parameters, following FSDP2's default layout. A tensor's rows are distributed across owners, so a typical execution unit draws from several source GPUs. This distributes potential source traffic; it does not guarantee saturation of every link. [FSDP2 sharding](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

- Record each canonical tensor's global shape/dtype, shard dimension, owner-local offsets, valid extents, alignment/padding, alias map and unit reconstruction map. Define deterministic treatment of uneven dimensions, empty shards, scalars and small tensors; any replication must be explicit and charged to the memory budget.
- Preserve stored bytes exactly, including mixed dtypes and tied embedding/output weights. Do not upcast canonical storage or duplicate tied tensors because they appear in multiple units.
- Pack compatible local pieces for a unit into contiguous transfer ranges where useful. The packing map must reconstruct the canonical tensor layout; report and budget any destination unpacking or extra staging. Avoid a separate tiny transfer per parameter when batching is possible.
- Use DTensor/DeviceMesh for layout representation and interoperability where appropriate; keep the native manifest independently readable. Prove a small native-layout/DTensor shard equivalence case. General distributed-checkpoint format support is a separate feature, not implied by this check.
- Only owners participate in an owner mesh. Workers do not join collective groups for each forward. The request path must not invoke `DTensor.full_tensor()`, Shard-to-Replicate redistribution, or FSDP unsharding: those require collective participation. ParamPlane supplies its own one-sided materialization. [DTensor materialization](https://docs.pytorch.org/docs/2.15/distributed.tensor.html)

### 17.3 Event-based materialization and leases

Fine-grained readiness and completion are required, not an optional optimization. Introduce an asynchronous backend contract returning a completion token for **all** local and remote pieces of a materialization. Begin with explicit CUDA peer-copy streams. Merely adding `non_blocking=True` is not the completion protocol.

For each slot generation:

1. Reserve capacity and the generation before submitting any transfer. Local source reads and remote copies must all belong to its dependency graph.
2. Submit copies on explicit transfer streams. Join their completion on a readiness stream and enqueue recording of an interprocess, non-timing ready event.
3. Publish the slot, generation and ready-event handle only after that record call has been issued. The CPU need not wait for GPU completion. A worker may bind the views, but every consuming compute stream must first wait on readiness.
4. After the final weight use, join any adapter side streams and record a completion event for that reader's lease. Remove bindings and send logical release with the event identity. Returning from Python or sending release is not proof of GPU completion.
5. Retire the generation only after all readers, transfers and reservations are accounted for. Any next overwrite must be ordered after every completion dependency; a dependent reuse may be enqueued without a host/device-wide wait.
6. Retain IPC objects and event identities until their users have acknowledged retirement. Start with distinct ready events per generation and completion events per lease. Re-recording or pooling an event is permitted only after the previous generation's consumers can no longer observe it. Uncertain reader completion quarantines the slot.

CUDA permits waiting on an event that was never recorded to succeed immediately; record-before-publication is therefore an explicit protocol invariant. A PyTorch event supports IPC and stream waits, but the package must validate its cross-process lifecycle on supported versions. [CUDA event ordering](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html), [PyTorch event IPC](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html)

No device-wide synchronization in the normal asynchronous acquire/compute/release path. Startup, integrity inspection, conservative debug mode and final drain may synchronize. Required stress cases include delayed transfer, delayed side-stream reads, multiple readers, rapid slot generations, stale/duplicate messages, cancellation during transfer, worker disconnect and owner loss. Cancellation never frees a destination while a transfer can still write it.

### 17.4 Independent progress, scheduling and transport

Demonstrate owner 0 serving layer 4 while owner 1 serves layer 19 and owner 2 has no local worker but still supplies source shards. No per-request matching call at the remote owner, global layer barrier or common worker sequence is allowed. Owners remain alive and maintain valid published allocations.

Use bounded per-worker request credits and per-owner transfer/slot budgets. Coalesce simultaneous requests for the same local unit generation, prioritize demand over speculative prefetch, and prevent starvation. Release, completion and cancellation processing must remain live when demand is queued. Begin with prefetch depth zero and one; arbitrary depth or a cache policy is not a stage requirement.

Bound the union of workers' live units explicitly. Different workers asking for every layer must produce backpressure, not an automatic full-model materialization. Track bytes and contention by source/destination; packing and striping can improve transfer efficiency, but fan-out, destination bandwidth, HBM traffic and compute contention can still limit throughput.

**Transport order:** first make the event protocol work with the existing same-host peer mechanism. Then add an optional NVSHMEM get backend behind the same completion-token contract. Owners publish immutable symmetric source buffers with coordinated setup/allocation/teardown; workers stay outside the NVSHMEM group. Stream submission alone is not remote-operation completion: implement the selected API's completion semantics before recording readiness. [NVSHMEM CUDA interaction](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html)

Keep worker-visible destination slots in ordinary CUDA IPC-compatible allocations initially. Do not assume DLPack interoperability makes symmetric allocations exportable through the current IPC mechanism. Unsupported transport/topology combinations fail visibly. Multi-node transport and heterogeneous topology optimization are follow-on work; the first target is measured same-host behavior.

### 17.5 Deliverables and execution order

| Step | Deliverable | Completion evidence |
|---|---|---|
| S0 Baseline | Pin source, supported topology, numerical policy, memory budgets and current synchronous measurements | Exact transport/model reference and one-/multi-worker baseline; startup and steady-state times separated |
| S1 Layout | Versioned per-parameter sharding, packing and reconstruction, with the flat layout retained | Exact CPU reconstruction for edge cases; two-GPU byte parity; DTensor layout equivalence; alias/dtype preservation |
| S2 Async peer path | Ready/done IPC events, per-generation leases, asynchronous copies and bounded depth-one prefetch | Lifetime/failure stress tests, independent request schedules and no hot-path device-wide sync; output parity |
| S3 Concurrent workloads | Credits, demand priority, coalescing, cancellation and observability | Aligned and staggered real-model workers progress within budget; no starvation or silent memory growth; overlap trace |
| S4 Optional NVSHMEM | Alternate get transport using the same layout and completion contract | Same correctness/independence gates and a like-for-like comparison to peer transfer; no NVSHMEM dependency for base use |
| S5 Evidence and release | Reproducible reports, capability matrix, examples and limitations | Source-pinned artifacts, numerical gates enforced, measured throughput/memory/wait latency, and documented fallback |

S1 and S2 are separable implementation changes so layout and synchronization effects can be measured independently. S2's event protocol must also be testable with the old flat layout. S4 follows a working peer path; its absence does not block a correct useful S0–S3 release. Keep failed or neutral performance comparisons in the report.

### 17.6 Performance acceptance and stopping rules

Use the same model, inputs, execution precision, work amount and physical resource budget for each comparison. Establish exact byte reconstruction and predeclared numerical acceptance first. Start with one and two workers; raise concurrency only within measured memory capacity. The minimum comparison set is:

- Private copies versus shared resident on one GPU; replicated resident versus streaming when both fit.
- Flat versus per-parameter placement with synchronization and workload held fixed.
- Synchronous versus event-based peer delivery, then prefetch depth zero versus one, with layout held fixed.
- Aligned requests versus staggered/different-rate workers, plus an idle source owner. Include concurrent workers on a real supported checkpoint.
- If implemented, peer versus NVSHMEM with the same layout, slots and schedules. A coordinated collective reference is useful for aligned workloads; it must not be presented as an independent-request service.

Report completed jobs/tokens per second, end-to-end wall time, physical GPU memory (including source, slots, contexts and private state), parameter-wait latency including tail latency, per-worker progress/fairness, transfer bytes, coalescing and prefetch hit/cancel counts. Repeat steady-state comparisons and show variability. Save profiler traces with transfer, wait and compute ranges; account for packing/unpacking time. An overlap trace alone does not demonstrate a throughput gain.

Engineering completion requires correctness, bounded memory and independent progress. A performance-success claim additionally requires a reproducible useful-work improvement at a fixed resource budget, or a quantified capacity gain for a workload that the resident baseline cannot fit, with its throughput cost reported. Do not invent a target speedup or count extra runnable processes as success. If sharding or prefetch loses on a workload, retain resident/replicated or depth-zero mode for that workload. Stop performance work on any byte/parity/lifetime failure and resolve it before expansion.

The single-GPU fallback must still load one checkpoint once, map it into multiple independent workers and perform no layer gathers. Its install and execution must not require NVSHMEM, FSDP2, a DTensor process group or `torchrun`. Test private state, parity, clean drain and a concurrent-worker workload. No silent mode change, precision change or private-copy fallback is permitted.

This update authorizes the next-stage design, not a GPU campaign or changes to the running hybrid experiments. Estimate the smallest synthetic GPU check before execution, then use its measured cost to budget real-model comparisons. Do not rent/restart machines or disrupt queued jobs for this stage without the corresponding authorization. A future release/résumé claim should name the measured hardware and benefits; multi-node, RDMA, arbitrary-model and production-reliability claims stay out until separately demonstrated.

### 17.7 Implementation status and deviations (2026-11-29)

Written after the first implementation of S1–S3 (package version 0.2.0), tested on the host backend and one GPU. The contracts of §17.1–17.6 stand; this section records decisions the implementation made and one contract it had to restrict.

**Deviation: an owner's device streams never wait on a worker's event.** §17.3 step 5 allows a dependent reuse to be enqueued without a host wait, which suggests ordering the owner's transfer stream after the readers' completion events on the device. Measured on the development GPU (torch 2.13, CUDA 13): a stream that waits on an imported interprocess event **never resumes when the recording process is killed before the event completes** (still waiting after 10 s; the imported event's query stays false). With device-side ordering, one killed worker would therefore stall its slot's transfer stream for ever, and with it every later reader of that slot. The implementation splits the dependency graph by who recorded the event:

- the owner's own events (the previous transfer into the slot, including a cancelled or failed one) are ordered on the device by the transfer streams, as §17.3 describes;
- the readers' completion events are polled (a non-blocking query) by a scheduler thread in the owner, which submits the next transfer into a slot only once all of them are complete. A reserved generation whose transfer is not yet submitted is `FILLING` and not published; its acquire request waits (bounded by the acquire timeout) and costs nothing if it gives up.

No device-wide or host-blocking wait is on the request path, and a dead worker is handled by the existing rule (process verified gone: its events are dropped; connection lost but process alive: quarantine). The cost is the polling latency before a dependent transfer is submitted (the thread yields, then sleeps 50 µs between rounds); it is reported per run as `deferred_fills` / `deferred_seconds`. The worker side keeps the device-side wait on the ready event that §17.3 requires. There the same hazard exists in the other direction (owner dies with a transfer in flight) and cannot be removed without giving up the device-side wait; it is made visible by a watchdog (stderr message, optional process exit 71) and documented as a limit. Whether polling costs measurable throughput against device-side ordering is an open measurement; the device-side variant should not be enabled without a liveness story for dead readers.

**Event lifetime rules as implemented.** Distinct ready event per generation and one completion event per release. An exported event is destroyed by its creator only after (a) it has completed and (b) the importer has let go: workers drop imported ready events before they send the release; the owner acknowledges completion events in its next answer to that session, after observing them complete, and the worker destroys them then. A ready event stays among its slot's dependencies until the next transfer has been ordered after it.

**Layout decisions (§17.2).** Schema 1 of the per-parameter layout: dimension-0 shards with DTensor's chunk rule; a 0-dimensional tensor counts as one row; tensors below `min_shard_bytes` (default 64 KiB) are kept whole on a home owner chosen per unit (unit index modulo owners) so that a unit's small tensors form one contiguous transfer; `min_shard_bytes=0` reproduces DTensor's placement for every tensor; empty tensors have no piece; no replication. The slot layout is unchanged and independent of the source layout, so reconstruction needs no destination unpacking or staging: per unit there is one copy per (split tensor, owner) plus one merged range per run of adjacent whole tensors. Merging is restricted to true tensor boundaries: an earlier, looser rule let a merged range's padding overwrite another owner's bytes of a split tensor, which the exact-reconstruction test caught. DTensor is used only in tests (equivalence with `Shard(0)` in process and on a three-rank gloo mesh); the package does not import it.

**Scheduling decisions (§17.4).** Credits per session (`credits_per_session`, default the pool size); new slots in arrival order; coalescing onto live generations, except that once the oldest queued request has waited `starvation_wait` (0.25 s) newer requests without held leases stop joining live generations ahead of it; demand takes back generations only prefetch holds; a prefetch may reserve a slot whose previous reader is unfinished (deferred, free to cancel) but not one with a cancelled transfer still in flight, so speculation cannot chain transfers. Per-slot transfer streams (one per remote source) keep a slot that waits for a slow reader from delaying another slot.

**Not done.** S4 (NVSHMEM); any multi-GPU run of this code; every measurement of §17.6. The benchmark scripts produce the §17.6 comparison set (private / shared resident; replicated / streaming; flat / param; sync / event; depth 0 / 1; aligned / staggered; idle sources; concurrent real-model workers), repeated passes with spread, wait-latency percentiles, physical memory and a transfer / compute trace, and their acceptance rules gate correctness and bounded memory only. On one GPU they were run in smoke mode, which exercises the scripts and nothing else.

**To check first on the multi-GPU machine.** (1) The cross-device copy path under explicit streams: PyTorch enqueues a cross-device copy on the source device's current stream behind a barrier on the destination device's current stream; the transport sets both. The tests `test_cross_device_*` and `test_independent_schedules_with_an_idle_source_owner` exist for this and have not run. (2) That the flat + synchronous path, now routed through the same transport, still reproduces the first version's results. (3) Only then the performance comparisons; a loss or a neutral result stays in the report.

### 17.8 Multi-GPU validation and the NVSHMEM backend (2026-11-30)

Written after one validation run of package source `9dd56f43…` on 8 x A100-SXM4-40GB with NVLink (`benchmarks/results/a100_run_20261130T205318Z/`; numbers and their qualifications are in README.md). It supersedes the "not done" and "to check first" paragraphs of §17.7 where they conflict.

**What was checked of §17.7's list.** (1) The cross-device copy path under explicit streams works: the cross-device event tests and the independent-schedule test with an idle owner pass with both transfer backends. (2) The flat + synchronous path through the new transport gives exact bytes and resident-identical model outputs; it was not compared numerically with the first version's H200 timings (another machine). (3) The performance comparisons were run and are reported, including the ones that came out neutral or negative.

**S4: NVSHMEM as a second transfer backend, and why not NCCL.** NCCL's point-to-point and collective operations need a matching call on every participating rank; serving a one-sided read through it would put a per-request action at the source owner, which §17.4 excludes. NVSHMEM's `get` needs none. The backend (`backends/nvshmem.py`) keeps the transport contract of §9 unchanged and differs from the peer backend only in where the source lives and how a remote piece is read:

- one PE per owner; the job is bootstrapped without a launcher (owner 0 creates the unique id, the others fetch it over the existing control channel, all call the collective init). This required the owner to listen before it loads; start-up is now open → joint transport setup → load → peer check → ready;
- each owner loads into one symmetric allocation of the same size on every owner (the largest part of the layout; the difference is padding and is charged to the plan);
- a remote piece is `getmem_on_stream(slot address + offset, symmetric address + offset, n, pe, stream)` into the ordinary CUDA slot allocation that workers map through CUDA IPC. §9's caution about exporting symmetric memory does not arise: nothing symmetric is exported to a worker. On one host the get is enqueued on the given stream, so the completion token is built from stream events exactly as for peer copies, and S2's event protocol, leases and tests apply unchanged;
- constraints found by running it: every NVSHMEM call needs the owner's GPU as the calling thread's current device (the library aborts the process otherwise); `NVSHMEM_REMOTE_TRANSPORT=none`; errors end the process instead of raising; teardown is collective.

Scope: one host, one owner per physical GPU. This is not the multi-node transport the original goal statement had in mind for NVSHMEM, and same-host results say nothing about it (§17 preamble).

**Performance acceptance (§17.6), as measured on this machine.**

- Engineering completion holds: exact reconstruction, bounded owner memory, independent progress with idle sources, no device-wide synchronization on the event path, on 2 to 8 GPUs with both backends.
- Event delivery against synchronous delivery, per-parameter against flat placement, and NVSHMEM against peer copies each show gains in some comparisons and none or a loss in others; which layout wins depends on the backend, and the peer event path is no faster than the first version's path when every owner is busy. Prefetch depth one adds nothing to event delivery, for the reason §17.7 predicted (a worker's host thread runs ahead of its device).
- Streaming never matches a resident copy in throughput where a resident copy fits. On the real model it costs 24 % to 62 % more time per token for one worker.
- The capacity case exists and is quantified: two Bamba workers per 40 GB GPU do not fit beside a resident copy and do run on shards; the eight workers then complete fewer tokens per second than four resident copies with one worker each would. By the rule of §17.6 this is a capacity result with its throughput cost reported, not a performance-success claim, and the recommendation of §14 stands: keep `replicated` / `shared_resident` where a copy fits.

**Corrections to earlier statements.** A Bamba worker takes about 13 GiB of its GPU, of which about 10 GiB is allocated outside PyTorch by the `mamba_ssm` Triton chunk scan on first use; the first version's 3.0 GiB was the allocator's figure. Memory planning must use measured process memory (§10 already says allocator statistics are not enough). With many owners the per-process CUDA contexts (every owner on every owner GPU) are a fixed cost of the same order as the shards for a model of this size: sharding over more owners saves less than `W / owners` suggests.

**Open after this run.** The cause of the peer event path's long parameter-wait tail under contention; whether device-side ordering of readers' events (the deviation of §17.7) would change it; contexts created on GPUs outside a placement; several workers per GPU against a resident copy on a GPU large enough to hold both; a repeat on a second machine.
