import { PartitionError } from "./errors.js";

export function linkKey(a, b) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

export class Topology {
  constructor(ranks, links = [], options = {}) {
    const rankList = [...new Set(ranks)].map((rank) => Number(rank));
    if (rankList.length === 0) {
      throw new PartitionError("topology must contain at least one rank");
    }
    for (const rank of rankList) {
      if (!Number.isInteger(rank) || rank < 0) {
        throw new PartitionError(`invalid rank id: ${rank}`);
      }
    }
    this.rankIds = rankList.sort((a, b) => a - b);
    this.linkBandwidth = new Map();
    this.failedLinks = new Set();
    this.inactiveRanks = new Set();
    this.defaultLinkBandwidth = options.defaultLinkBandwidth ?? 1;
    for (const link of links) {
      this.addLink(link.from, link.to, link.bandwidth);
    }
  }

  hasRank(rank) {
    return this.rankIds.includes(Number(rank));
  }

  assertRank(rank) {
    if (!this.hasRank(rank)) {
      throw new PartitionError(`unknown rank: ${rank}`, "ERR_UNKNOWN_RANK", { rank });
    }
  }

  isActive(rank) {
    return this.hasRank(rank) && !this.inactiveRanks.has(Number(rank));
  }

  activeRanks() {
    return this.rankIds.filter((rank) => this.isActive(rank));
  }

  addLink(from, to, bandwidth = this.defaultLinkBandwidth) {
    from = Number(from);
    to = Number(to);
    this.assertRank(from);
    this.assertRank(to);
    if (from === to) {
      throw new PartitionError(`self link is not allowed on rank ${from}`, "ERR_INVALID_LINK", {
        from,
        to,
      });
    }
    if (!Number.isFinite(bandwidth) || bandwidth <= 0) {
      throw new PartitionError(`link bandwidth must be positive, got ${bandwidth}`, "ERR_INVALID_LINK", {
        from,
        to,
        bandwidth,
      });
    }
    this.linkBandwidth.set(linkKey(from, to), bandwidth);
  }

  linkExists(from, to) {
    return this.linkBandwidth.has(linkKey(from, to));
  }

  linkUp(from, to) {
    return this.linkExists(from, to) && !this.failedLinks.has(linkKey(from, to));
  }

  linkBandwidthOf(from, to) {
    const key = linkKey(from, to);
    const bandwidth = this.linkBandwidth.get(key);
    if (bandwidth === undefined || this.failedLinks.has(key)) {
      return 0;
    }
    return bandwidth;
  }

  failLink(from, to) {
    const key = linkKey(from, to);
    if (!this.linkBandwidth.has(key)) {
      throw new PartitionError(`unknown link: ${key}`, "ERR_UNKNOWN_LINK", { from, to });
    }
    this.failedLinks.add(key);
  }

  restoreLink(from, to) {
    const key = linkKey(from, to);
    if (!this.linkBandwidth.has(key)) {
      throw new PartitionError(`unknown link: ${key}`, "ERR_UNKNOWN_LINK", { from, to });
    }
    this.failedLinks.delete(key);
  }

  failRank(rank) {
    rank = Number(rank);
    this.assertRank(rank);
    this.inactiveRanks.add(rank);
  }

  restartRank(rank) {
    rank = Number(rank);
    this.assertRank(rank);
    this.inactiveRanks.delete(rank);
  }

  neighbors(rank) {
    rank = Number(rank);
    this.assertRank(rank);
    const result = [];
    for (const key of this.linkBandwidth.keys()) {
      const [a, b] = key.split(":").map(Number);
      if (!this.linkUp(a, b)) {
        continue;
      }
      if (a === rank) {
        result.push(b);
      } else if (b === rank) {
        result.push(a);
      }
    }
    return result.sort((a, b) => a - b);
  }

  connectedSubgraph(ranks) {
    const wanted = new Set(ranks.map(Number));
    const start = ranks.map(Number).find((rank) => this.isActive(rank));
    if (start === undefined) {
      return [];
    }
    const seen = new Set([start]);
    const queue = [start];
    while (queue.length > 0) {
      const current = queue.shift();
      for (const neighbor of this.neighbors(current)) {
        if (!wanted.has(neighbor) || !this.isActive(neighbor) || seen.has(neighbor)) {
          continue;
        }
        seen.add(neighbor);
        queue.push(neighbor);
      }
    }
    return [...seen].sort((a, b) => a - b);
  }

  isConnectedGroup(ranks) {
    const members = [...new Set(ranks.map(Number))].sort((a, b) => a - b);
    if (members.length === 0) {
      return false;
    }
    const reachable = this.connectedSubgraph(members);
    return reachable.length === members.length;
  }

  snapshot() {
    return {
      rankIds: [...this.rankIds],
      links: [...this.linkBandwidth.entries()].map(([key, bandwidth]) => {
        const [from, to] = key.split(":").map(Number);
        return { from, to, bandwidth, up: !this.failedLinks.has(key) };
      }),
      inactiveRanks: [...this.inactiveRanks].sort((a, b) => a - b),
    };
  }
}
