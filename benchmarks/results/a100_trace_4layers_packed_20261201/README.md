# The packed (FSDP2-style) layout on the 4-layer trace (8 x A100 node, 2026-12-01)

Same measurement as `../a100_trace_4layers_20261201/` (Bamba-9B-v2, layers 0 to 3, 531 MiB each, a block of 64 tokens, 4 owners,
one worker, event delivery, 20 passes), with the `packed` layout added: FSDP2's scheme, one-sided. Every owner's shards of a
unit are one block; a unit is one transfer per source owner into a staging buffer and one fused copy-out
(`torch.split_with_sizes_copy`) into the slot: 5 device operations per layer instead of 24 to 28.
Package source of this run: the working tree with the packed layout (not the validated run's hash). One run on one machine.

Milliseconds, medians:

| | ops per layer | transfer per layer, alone | 4 layers: serial sum | pipelined | resident |
|---|---|---|---|---|---|
| peer, per-parameter | 24 to 28 | 2.00 to 2.11 | 26.81 | 25.58 | 18.27 |
| peer, flat | 1 to 2 | 1.22 / 2.47 | 25.96 | 25.13 | 18.27 |
| **peer, packed** | 5 | 2.84 to 2.88 | 29.96 | **29.78** | 18.27 |
| NVSHMEM, per-parameter | 24 to 28 | 2.18 to 2.27 | 27.38 | 25.43 | 18.27 |
| NVSHMEM, flat | 1 to 2 | 1.29 / 2.58 | 26.29 | 22.79 | 18.27 |
| **NVSHMEM, packed** | 5 | 3.05 to 3.10 | 30.84 | **28.63** | 18.27 |

**The packed layout is slower.** Its transfer is 0.85 ms longer per layer measured alone (the copy-out is a second pass over the
531 MiB), and pipelined it hides nothing with peer copies (29.78 against 29.96) and 2.2 ms with NVSHMEM. Fewer operations did not
remove the cost; the expectation that it would was wrong.

**Who does the copy-out does not matter** (`contention_who_copies_out.py`, synthetic: a 528 MiB unit, the computation is 4.89 ms
of small kernels in one process, another process plays the owner). Cost over the computation alone, i.e. what the unit's
delivery adds to the forward:

| shape | added |
|---|---|
| A: owner stages 4 quarters and does the copy-out (the packed layout as built) | 2.28 ms |
| B: owner stages, the computing process does the copy-out after its computation | 2.21 ms |
| C: owner stages the 3 remote quarters, the computing process copies the local quarter and does the copy-out | 2.23 ms |
| D: one remote copy of the whole unit straight to its place, no staging | 0.50 ms |

Staging plus copy-out costs about 2.2 ms per unit wherever the copy-out runs; a single direct copy costs 0.5 ms. What is cheap is
bytes arriving once, in few operations, directly where they are used. Splitting every tensor's rows over all owners (FSDP2's
placement) forces one of the two expensive shapes: many direct pieces (per-parameter layout) or staging and a second pass (packed).
