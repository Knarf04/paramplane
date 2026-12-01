# Two workers per GPU on shards (8 x A100-40GB, 2026-11-30)

A separate run, **not part of the validated run** `../a100_run_20261130T205318Z/` and not covered by its `COMPLETE.json`. Same node,
same package source (hash `9dd56f43…`), same checkpoint and single-worker results (the report starts from that run's report; only
its `concurrent` section was produced here).

Why it exists: the validated run's script estimated that a shard, the slot pool and two Bamba workers need 39.7 GiB of a GPU with
39.1 GiB free, and skipped those configurations. The estimate is conservative, so they were attempted here
(`bamba_real.py --phase concurrent --workers 2 --slots 2 --attempt-within 1.1`). All ran; none ran out of memory.

The acceptance rules were applied by the script (`"rejected": []`): worker logits within the cross-process tolerance of resident with
the same top tokens, owners intact, no slot quarantined, no owner allocation grown, no device-wide synchronization on the event path.
