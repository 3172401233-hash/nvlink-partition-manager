import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  PartitionError,
  PartitionPlan,
  Topology,
  allReduceThroughput,
  createMeshTopology,
  groupLinkStats,
} from "../lib/index.js";

describe("PartitionPlan", () => {
  it("rejects overlapping and empty groups", () => {
    assert.throws(() => new PartitionPlan([]), PartitionError);
    assert.throws(() => new PartitionPlan([[]]), PartitionError);
    assert.throws(
      () => new PartitionPlan([[0, 1], [1, 2]]),
      /appears in more than one partition group/,
    );
  });

  it("computes peer sets without the rank itself", () => {
    const plan = new PartitionPlan([[0, 1, 2], [3]]);
    assert.deepEqual(plan.peerSet(0), [1, 2]);
    assert.deepEqual(plan.peerSet(2), [0, 1]);
    assert.deepEqual(plan.peerSet(3), []);
    assert.equal(plan.peerSet(9), null);
  });

  it("requires every active rank to be assigned", () => {
    const topology = createMeshTopology(4);
    const plan = new PartitionPlan([[0, 1]]);
    assert.throws(() => plan.validate(topology), /active rank 2 is not assigned/);
  });

  it("rejects groups containing inactive or unknown ranks", () => {
    const topology = createMeshTopology(4);
    topology.failRank(3);
    assert.throws(() => new PartitionPlan([[0, 1, 2, 3]]).validate(topology), /inactive rank 3/);
    assert.throws(
      () => new PartitionPlan([[0, 1, 2], [9]]).validate(new Topology([0, 1, 2])),
      /unknown rank 9/,
    );
  });

  it("rejects disconnected groups over failed NVLink links", () => {
    const topology = new Topology(
      [0, 1, 2, 3],
      [
        { from: 0, to: 1 },
        { from: 2, to: 3 },
      ],
    );
    const plan = new PartitionPlan([[0, 1], [2, 3]]);
    assert.doesNotThrow(() => plan.validate(topology));
    const merged = new PartitionPlan([[0, 1, 2, 3]]);
    assert.throws(() => merged.validate(topology), /not fully connected/);
  });
});

describe("throughput model", () => {
  it("reports infinite throughput for single-rank groups", () => {
    const topology = createMeshTopology(4);
    assert.equal(allReduceThroughput(topology, [2]), Number.POSITIVE_INFINITY);
  });

  it("scales with available mean link bandwidth and drops to zero when split", () => {
    const topology = createMeshTopology(4, 10);
    const healthy = allReduceThroughput(topology, [0, 1, 2, 3]);
    assert.ok(healthy > 0);
    topology.failLink(0, 1);
    topology.failLink(0, 2);
    topology.failLink(0, 3);
    assert.equal(allReduceThroughput(topology, [0, 1, 2, 3]), 0);
  });

  it("counts up and down links inside a group", () => {
    const topology = createMeshTopology(4, 8);
    topology.failLink(0, 1);
    const stats = groupLinkStats(topology, [0, 1, 2, 3]);
    assert.equal(stats.upLinks, 5);
    assert.equal(stats.downLinks, 1);
    assert.equal(stats.meanBandwidth, 8);
  });
});
