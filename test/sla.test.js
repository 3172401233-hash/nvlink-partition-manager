import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  PartitionManager,
  RecoverySLAError,
  Topology,
  allReduceThroughput,
} from "../lib/index.js";

function topologyWithBandwidth(bandwidth) {
  const links = [];
  for (let from = 0; from < 4; from += 1) {
    for (let to = from + 1; to < 4; to += 1) {
      links.push({ from, to, bandwidth });
    }
  }
  return new Topology([0, 1, 2, 3], links);
}

describe("75% recovery throughput SLA", () => {
  it("models the ring all-reduce ratio from mean link bandwidth", () => {
    const healthy = topologyWithBandwidth(10);
    const recovered = topologyWithBandwidth(8);
    const baseline = allReduceThroughput(healthy, [0, 1, 2, 3]);
    const after = allReduceThroughput(recovered, [0, 1, 2, 3]);
    assert.ok(Math.abs(after / baseline - 0.8) < Number.EPSILON);
    assert.ok(after / baseline >= 0.75);
  });

  it("accepts a reconstruction at exactly the SLA boundary", () => {
    const baseline = topologyWithBandwidth(8);
    const manager = new PartitionManager(baseline, [[0, 1, 2, 3]], { slaRatio: 0.75 });
    // Replace the fabric with 75%-bandwidth links keeping the same members.
    const degraded = topologyWithBandwidth(6);
    manager.topology.linkBandwidth = degraded.linkBandwidth;
    assert.doesNotThrow(() =>
      manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3]] }),
    );
    const ratio =
      manager.communicatorFor(0).throughput / manager.baselineThroughput.get("0,1,2,3");
    assert.ok(Math.abs(ratio - 0.75) < Number.EPSILON);
  });

  it("rejects anything strictly below the boundary without changing generation", () => {
    const manager = new PartitionManager(topologyWithBandwidth(8), [[0, 1, 2, 3]], {
      slaRatio: 0.75,
    });
    const degraded = topologyWithBandwidth(5);
    manager.topology.linkBandwidth = degraded.linkBandwidth;
    assert.throws(
      () => manager.handleEvent({ type: "repartition", groups: [[0, 1, 2, 3]] }),
      (error) => error instanceof RecoverySLAError && error.details.violations[0].ratio < 0.75,
    );
    assert.equal(manager.generation, 1);
  });
});
