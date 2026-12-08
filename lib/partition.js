import { PartitionError } from "./errors.js";
import { Topology, linkKey } from "./topology.js";

function normalizeGroups(groups) {
  if (!Array.isArray(groups) || groups.length === 0) {
    throw new PartitionError("partition must define at least one group");
  }
  return groups.map((group) => {
    if (!Array.isArray(group) || group.length === 0) {
      throw new PartitionError("every partition group must be a non-empty array");
    }
    const members = [...new Set(group.map(Number))].sort((a, b) => a - b);
    return members;
  });
}

export class PartitionPlan {
  constructor(groups, generation = 1) {
    this.generation = Number(generation);
    this.groups = normalizeGroups(groups);
    const seen = new Set();
    for (const group of this.groups) {
      for (const rank of group) {
        if (seen.has(rank)) {
          throw new PartitionError(`rank ${rank} appears in more than one partition group`);
        }
        seen.add(rank);
      }
    }
    this.groupOf = new Map();
    this.groups.forEach((group, index) => {
      for (const rank of group) {
        this.groupOf.set(rank, index);
      }
    });
  }

  groupFor(rank) {
    const index = this.groupOf.get(Number(rank));
    return index === undefined ? null : this.groups[index];
  }

  peerSet(rank) {
    const group = this.groupFor(rank);
    if (group === null) {
      return null;
    }
    return group.filter((member) => member !== Number(rank));
  }

  allRanks() {
    return this.groups.flat();
  }

  validate(topology) {
    if (!(topology instanceof Topology)) {
      throw new PartitionError("validation requires a Topology instance");
    }
    const activeRanks = topology.activeRanks();
    const activeSet = new Set(activeRanks);
    const planSet = new Set(this.allRanks());

    for (const rank of planSet) {
      if (!topology.hasRank(rank)) {
        throw new PartitionError(`group contains unknown rank ${rank}`, "ERR_UNKNOWN_RANK", { rank });
      }
      if (!activeSet.has(rank)) {
        throw new PartitionError(`group contains inactive rank ${rank}`, "ERR_RANK_INACTIVE", { rank });
      }
    }
    for (const rank of activeRanks) {
      if (!planSet.has(rank)) {
        throw new PartitionError(`active rank ${rank} is not assigned to any group`, "ERR_UNASSIGNED_RANK", {
          rank,
        });
      }
    }

    for (const group of this.groups) {
      if (group.length === 1) {
        continue;
      }
      const reachable = topology.connectedSubgraph(group);
      if (reachable.length !== group.length) {
        const missing = group.filter((rank) => !reachable.includes(rank));
        throw new PartitionError(
          `group [${group.join(", ")}] is not fully connected over active NVLink links`,
          "ERR_DISCONNECTED_GROUP",
          { group, unreachable: missing },
        );
      }
    }
  }

  toJSON() {
    return { generation: this.generation, groups: this.groups.map((group) => [...group]) };
  }
}

export function groupLinkStats(topology, members) {
  const set = new Set(members.map(Number));
  const bandwidths = [];
  let upLinks = 0;
  let downLinks = 0;
  for (const rank of set) {
    for (const other of set) {
      if (other <= rank) {
        continue;
      }
      const key = linkKey(rank, other);
      if (!topology.linkBandwidth.has(key)) {
        continue;
      }
      const bandwidth = topology.linkBandwidthOf(rank, other);
      if (bandwidth > 0) {
        upLinks += 1;
        bandwidths.push(bandwidth);
      } else {
        downLinks += 1;
      }
    }
  }
  const meanBandwidth =
    bandwidths.length === 0 ? 0 : bandwidths.reduce((sum, value) => sum + value, 0) / bandwidths.length;
  return { upLinks, downLinks, meanBandwidth };
}

// Ring all-reduce steady-state throughput for a connected group.
// A ring performs 2*(N-1)/N bandwidth units of useful transfer per unit time
// on the mean per-link bandwidth available inside the group. A single-rank
// group needs no network and is reported as infinite throughput.
export function allReduceThroughput(topology, members) {
  const group = [...new Set(members.map(Number))].sort((a, b) => a - b);
  if (group.length <= 1) {
    return Number.POSITIVE_INFINITY;
  }
  if (!topology.isConnectedGroup(group)) {
    return 0;
  }
  const { meanBandwidth } = groupLinkStats(topology, group);
  return (2 * (group.length - 1) * meanBandwidth) / group.length;
}
