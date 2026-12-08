import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { PartitionError, Topology, linkKey } from "../lib/index.js";

function diamondTopology() {
  return new Topology(
    [0, 1, 2, 3],
    [
      { from: 0, to: 1 },
      { from: 1, to: 2 },
      { from: 2, to: 3 },
      { from: 3, to: 0 },
    ],
  );
}

describe("Topology", () => {
  it("rejects empty and invalid rank sets", () => {
    assert.throws(() => new Topology([]), PartitionError);
    assert.throws(() => new Topology([-1]), PartitionError);
  });

  it("rejects self links and bad bandwidth", () => {
    const topology = new Topology([0, 1]);
    assert.throws(() => topology.addLink(0, 0), PartitionError);
    assert.throws(() => topology.addLink(0, 1, 0), PartitionError);
  });

  it("tracks link failures and restores them", () => {
    const topology = diamondTopology();
    assert.equal(topology.linkUp(0, 1), true);
    topology.failLink(0, 1);
    assert.equal(topology.linkUp(0, 1), false);
    assert.equal(topology.linkBandwidthOf(1, 0), 0);
    topology.restoreLink(1, 0);
    assert.equal(topology.linkUp(1, 0), true);
    assert.equal(linkKey(1, 0), "0:1");
  });

  it("tracks rank failures and restarts", () => {
    const topology = diamondTopology();
    topology.failRank(2);
    assert.equal(topology.isActive(2), false);
    assert.deepEqual(topology.activeRanks(), [0, 1, 3]);
    topology.restartRank(2);
    assert.equal(topology.isActive(2), true);
  });

  it("computes connected subgraphs over active links", () => {
    const topology = diamondTopology();
    topology.failLink(0, 1);
    topology.failLink(0, 3);
    assert.deepEqual(topology.connectedSubgraph([0, 1, 2, 3]), [0]);
    assert.deepEqual(topology.connectedSubgraph([1, 2, 3]), [1, 2, 3]);
    assert.equal(topology.isConnectedGroup([0, 1, 2, 3]), false);
    assert.equal(topology.isConnectedGroup([1, 2, 3]), true);
  });

  it("exposes a deterministic snapshot", () => {
    const topology = diamondTopology();
    topology.failLink(0, 1);
    const snapshot = topology.snapshot();
    assert.deepEqual(snapshot.rankIds, [0, 1, 2, 3]);
    assert.equal(snapshot.links.find((link) => link.from === 0 && link.to === 1).up, false);
  });
});
