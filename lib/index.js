export {
  PartitionError,
  CommunicatorError,
  StaleCommunicatorError,
  CommunicatorAbortedError,
  InactiveRankError,
  RecoverySLAError,
} from "./errors.js";
export { Topology, linkKey } from "./topology.js";
export { PartitionPlan, allReduceThroughput, groupLinkStats } from "./partition.js";
export { Communicator } from "./communicator.js";
export { PartitionManager } from "./manager.js";
export { DataParallelTrainer, createRng } from "./training.js";
import { Topology } from "./topology.js";

// Convenience factory: a fully connected NVLink fabric with uniform links.
export function createMeshTopology(rankCount, bandwidth = 1) {
  const ranks = Array.from({ length: rankCount }, (_, index) => index);
  const links = [];
  for (let i = 0; i < rankCount; i += 1) {
    for (let j = i + 1; j < rankCount; j += 1) {
      links.push({ from: i, to: j, bandwidth });
    }
  }
  return new Topology(ranks, links);
}

// Convenience factory: equal-sized groups covering every active rank.
export function groupsOfSize(rankCount, size) {
  const groups = [];
  for (let start = 0; start < rankCount; start += size) {
    groups.push(
      Array.from({ length: Math.min(size, rankCount - start) }, (_, offset) => start + offset),
    );
  }
  return groups;
}
