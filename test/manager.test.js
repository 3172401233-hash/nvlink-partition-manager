import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  PartitionError,
  PartitionManager,
  PartitionPlan,
  RecoverySLAError,
  StaleCommunicatorError,
  Topology,
  createMeshTopology,
} from "../lib/index.js";

function setupManager(rankCount = 8, groupSize = 4, options = {}) {
  const topology = createMeshTopology(rankCount, 10);
  const groups = [];
  for (let start = 0; start < rankCount; start += groupSize) {
    groups.push(
      Array.from({ length: groupSize }, (_, offset) => start + offset),
    );
  }
  const manager = new PartitionManager(topology, groups, options);
  return { topology, groups, manager };
}

describe("PartitionManager lifecycle", () => {
  it("rejects invalid initial plans and builds one communicator per group", () => {
    const topology = createMeshTopology(4);
    assert.throws(() => new PartitionManager(topology, [[0, 1]]), PartitionError);
    const manager = new PartitionManager(topology, [[0, 1], [2, 3]]);
    assert.equal(manager.generation, 1);
    assert.equal(manager.allCommunicators().length, 2);
    const comm = manager.communicatorFor(1);
    assert.deepEqual(comm.members, [0, 1]);
    assert.equal(comm.generation, 1);
  });

  it("rebuilds communicators on every repartition and aborts old ones", async () => {
    const { manager } = setupManager(8, 4);
    const oldComm = manager.communicatorFor(0);
    manager.onRoundFull(() =>
      manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3, 4, 5, 6, 7]] }),
    );
    const inFlightPromises = [0, 1, 2, 3].map((rank) =>
      oldComm.allReduce(rank, Float64Array.of(1)),
    );
    inFlightPromises.forEach((promise) => promise.catch(() => {}));
    const inFlight = Promise.all(inFlightPromises);

    assert.equal(manager.generation, 2);
    assert.equal(oldComm.state, "aborted");
    await assert.rejects(inFlight, /cancelled by a partition event/);
    await assert.rejects(
      oldComm.allReduce(0, Float64Array.of(1)),
      (error) => error instanceof StaleCommunicatorError,
    );
    const newComm = manager.communicatorFor(0);
    assert.notEqual(newComm.id, oldComm.id);
    assert.deepEqual(newComm.members, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert.equal(newComm.isCurrent(), true);
    assert.deepEqual(newComm.peerSet(0), [1, 2, 3, 4, 5, 6, 7]);
  });

  it("rejects plans that leave active ranks unassigned without mutating state", () => {
    const { manager } = setupManager(4, 2);
    const generation = manager.generation;
    assert.throws(
      () => manager.handleEvent({ type: "repartition", groups: [[0, 1]] }),
      /active rank 2 is not assigned/,
    );
    assert.equal(manager.generation, generation);
  });

  it("rolls back link-down events whose fallback plan is disconnected", () => {
    const topology = new Topology(
      [0, 1, 2, 3],
      [
        { from: 0, to: 1 },
        { from: 2, to: 3 },
      ],
    );
    const manager = new PartitionManager(topology, [[0, 1], [2, 3]]);
    assert.throws(
      () =>
        manager.handleEvent({
          type: "repartition",
          groups: [[0, 1, 2, 3]],
        }),
      /not fully connected/,
    );
    assert.equal(manager.generation, 1);
  });

  it("handles rank-down by shrinking the group and rank-restart by rebuilding", () => {
    const { topology, manager } = setupManager(4, 4);
    manager.handleEvent({ type: "rank-down", rank: 3 });
    assert.equal(manager.generation, 2);
    assert.deepEqual(manager.communicatorFor(0).members, [0, 1, 2]);
    assert.equal(manager.communicatorFor(3), null);

    manager.handleEvent({
      type: "rank-restart",
      rank: 3,
      groups: [[0, 1, 2, 3]],
    });
    assert.equal(manager.generation, 3);
    assert.deepEqual(manager.communicatorFor(3).members, [0, 1, 2, 3]);
  });

  it("handles partial topology recovery with explicit groups", () => {
    const topology = createMeshTopology(4, 10);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const baseline = manager.communicatorFor(0).throughput;

    topology.failLink(0, 1);
    topology.failLink(0, 2);
    manager.handleEvent({
      type: "repartition",
      groups: [[0, 3], [1, 2]],
    });
    assert.equal(manager.generation, 2);
    assert.deepEqual(manager.communicatorFor(0).members, [0, 3]);

    topology.restoreLink(0, 1);
    topology.restoreLink(0, 2);
    manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3]] });
    assert.equal(manager.generation, 3);
    assert.equal(manager.communicatorFor(0).throughput, baseline);
  });

  it("exposes canRecoverWith as a non-mutating dry run", () => {
    const topology = createMeshTopology(4);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const check = manager.canRecoverWith([[0, 1], [2, 3]]);
    assert.deepEqual(check, { ok: true });
    assert.equal(manager.generation, 1);
    const bad = manager.canRecoverWith([[0, 1, 2]]);
    assert.equal(bad.ok, false);
    assert.ok(bad.error instanceof PartitionError);
  });
});

describe("recovery throughput SLA", () => {
  it("accepts a recovered group at or above 75% of pre-failure throughput", () => {
    const topology = createMeshTopology(8, 10);
    const manager = new PartitionManager(topology, [Array.from({ length: 8 }, (_, i) => i)]);
    const baseline = manager.communicatorFor(0).throughput;

    // Fail five of the 28 links; the mesh stays connected and the mean
    // per-link bandwidth (23/28 of baseline) clears the 75% SLA.
    manager.handleEvent({ type: "link-down", from: 0, to: 1 });
    manager.handleEvent({ type: "link-down", from: 2, to: 3 });
    manager.handleEvent({ type: "link-down", from: 4, to: 5 });
    manager.handleEvent({ type: "link-down", from: 6, to: 7 });
    manager.handleEvent({ type: "link-down", from: 0, to: 4 });
    const recovered = manager.communicatorFor(0).throughput;
    assert.ok(
      recovered / baseline >= 0.75,
      `ratio ${recovered / baseline} must be at least 0.75`,
    );
  });

  it("rejects a reconstruction below 75% and rolls the topology event back", () => {
    // Baseline group runs on 10-unit links; after the event every surviving
    // link carries only 1 unit, giving 10% of the baseline throughput.
    const topology = new Topology(
      [0, 1, 2, 3],
      [
        { from: 0, to: 1, bandwidth: 10 },
        { from: 0, to: 2, bandwidth: 10 },
        { from: 0, to: 3, bandwidth: 10 },
        { from: 1, to: 2, bandwidth: 10 },
        { from: 1, to: 3, bandwidth: 10 },
        { from: 2, to: 3, bandwidth: 10 },
      ],
    );
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]], { slaRatio: 0.75 });
    for (const [from, to] of [
      [0, 1],
      [0, 2],
      [0, 3],
      [1, 2],
      [1, 3],
    ]) {
      topology.restoreLink(from, to);
      topology.addLink(from, to, 1);
    }
    assert.throws(
      () =>
        manager.handleEvent({
          type: "link-down",
          from: 2,
          to: 3,
          groups: [[0, 1, 2, 3]],
        }),
      (error) => error instanceof RecoverySLAError,
    );
    assert.equal(topology.linkUp(2, 3), true, "link-down must be rolled back on SLA rejection");
    assert.equal(manager.generation, 1);
  });

  it("does not apply SLA to brand new member sets or single-rank groups", () => {
    const topology = createMeshTopology(6, 10);
    const manager = new PartitionManager(topology, [[0, 1, 2], [3, 4, 5]]);
    assert.doesNotThrow(() =>
      manager.handleEvent({ type: "repartition", groups: [[0, 1], [2, 3], [4, 5]] }),
    );
    assert.equal(manager.generation, 2);
  });
});

describe("PartitionManager audit", () => {
  it("keeps zero error collectives across repeated reconfigurations", async () => {
    const { manager } = setupManager(8, 4);
    const stale = manager.communicatorFor(0);
    manager.onRoundFull(() =>
      manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3], [4, 5, 6, 7]] }),
    );
    const waiterPromises = [0, 1, 2, 3].map((rank) =>
      stale.allReduce(rank, Float64Array.of(1)),
    );
    waiterPromises.forEach((promise) => promise.catch(() => {}));
    const waiter = Promise.all(waiterPromises);
    await assert.rejects(waiter);
    await assert.rejects(stale.allReduce(0, Float64Array.of(1)));

    const audit = manager.audit();
    assert.equal(audit.zeroErrorCollectives, true);
    assert.equal(audit.errorCollectives, 0);
    assert.ok(audit.abortedCollectives >= 1);
    assert.ok(audit.rejectedSends >= 1);
  });

  it("records every reconfiguration in the ledger with the new generation", () => {
    const { manager } = setupManager(4, 2);
    manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3]] });
    manager.handleEvent({ type: "repartition", groups: [[0], [1, 2, 3]] });
    const entries = manager.audit().ledger.filter((entry) => entry.kind === "reconfiguration");
    assert.deepEqual(entries.map((entry) => entry.generation), [1, 2, 3]);
  });

  it("accepts PartitionPlan instances directly", () => {
    const { manager } = setupManager(4, 2);
    const plan = new PartitionPlan([[0, 1, 2, 3]]);
    manager.applyPlan(plan);
    assert.equal(plan.generation, 2);
    assert.equal(manager.generation, 2);
  });
});
