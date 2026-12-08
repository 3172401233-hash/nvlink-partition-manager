# nvlink-partition-manager

Validate NVLink partitions, rank peer sets, and communicator reconstruction.

This is a deterministic, dependency-free simulation built on Node.js 24 and
`node:test`. It models partition changes as offline events and never creates a
real NCCL communicator.

## Layout

- `lib/topology.js` — ranks, NVLink links, link/rank failures, connectivity.
- `lib/partition.js` — `PartitionPlan` validation, peer sets, ring all-reduce
  throughput model.
- `lib/communicator.js` — simulated communicator with generation guard,
  rendezvous all-reduce, in-flight abort, and an audit ledger.
- `lib/manager.js` — `PartitionManager`: event-driven reconfiguration,
  communicator reconstruction, recovery SLA enforcement, rollback.
- `lib/training.js` — `DataParallelTrainer`: deterministic gradients, weight
  updates committed only after a verified collective, plus a reference step.
- `lib/errors.js` — typed errors (`StaleCommunicatorError`,
  `CommunicatorAbortedError`, `RecoverySLAError`, ...).

## Correctness guarantees

- **Communicator/version consistency.** Every communicator is bound to a
  partition generation. A reconfiguration bumps the generation, aborts all
  in-flight collectives on the old communicators, and builds fresh
  communicators from the new peer sets. Any send on a stale or aborted
  communicator is rejected with `ERR_STALE_COMMUNICATOR` before data moves.
- **Zero erroneous collectives.** Aborted rounds never commit a result, and
  weight updates are applied only after the all-reduce resolves, so no wrong
  gradient is ever produced. `PartitionManager.audit().zeroErrorCollectives`
  stays true across repeated reconfigurations.
- **Recovery throughput SLA.** Reconstructed groups must reach at least 75%
  (`slaRatio`) of the best throughput ever recorded for that exact member set;
  otherwise the candidate plan is rejected (and topology events rolled back)
  without touching live communicators.
- **Restart / partial topology.** Failed ranks shrink or split groups along
  reachable connected components; restarted ranks rebuild groups explicitly.
  Single-rank groups require no network.
- **Determinism.** Gradients come from a seeded PRNG; replaying the same event
  sequence yields identical reduced tensors and weights.

## Events

`handleEvent` accepts offline events:

- `{ type: "repartition", groups }`
- `{ type: "link-down" | "link-up", from, to, groups? }`
- `{ type: "rank-down" | "rank-restart", rank, groups? }`

When `groups` is omitted, the manager derives connected survivor groups from
the current plan. `onRoundFull(cb)` provides a deterministic injection point
for a partition event while a collective is fully rendezvoused but not yet
committed.

## Run

```bash
npm test
```
