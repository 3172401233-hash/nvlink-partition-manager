import { Communicator } from "./communicator.js";
import { PartitionError, RecoverySLAError, StaleCommunicatorError } from "./errors.js";
import { PartitionPlan, allReduceThroughput } from "./partition.js";
import { Topology } from "./topology.js";

const DEFAULT_SLA_RATIO = 0.75;

export class PartitionManager {
  constructor(topology, initialPlan, options = {}) {
    if (!(topology instanceof Topology)) {
      throw new PartitionError("PartitionManager requires a Topology instance");
    }
    this.topology = topology;
    this.slaRatio = options.slaRatio ?? DEFAULT_SLA_RATIO;
    this.roundFullHooks = [];
    this._scheduler =
      options.scheduler ??
      (() =>
        new Promise((resolve) => {
          setImmediate(() => {
            resolve();
          });
        }));
    this.generation = 0;
    this.currentPlan = null;
    this.communicators = new Map();
    this.retiredCommunicators = [];
    this.generationOfCommunicator = new Map();
    this.ledger = [];
    // Baseline throughput keyed by the exact member set of a group. A group
    // keeps the best (full-fabric) throughput it has ever had; every later
    // reconstruction of that group must clear the recovery SLA.
    this.baselineThroughput = new Map();
    this.events = [];

    this._guard = (communicator) => {
      const ownerGeneration = this.generationOfCommunicator.get(communicator.id);
      if (ownerGeneration === undefined || ownerGeneration !== this.generation) {
        communicator.rejectedSends += 1;
        throw new StaleCommunicatorError({
          communicatorId: communicator.id,
          communicatorGeneration: communicator.generation,
          currentGeneration: this.generation,
        });
      }
      if (communicator.state !== "active") {
        communicator.rejectedSends += 1;
        throw new StaleCommunicatorError({
          communicatorId: communicator.id,
          communicatorGeneration: communicator.generation,
          currentGeneration: this.generation,
          reason: `communicator state is ${communicator.state}`,
        });
      }
    };

    if (initialPlan !== undefined) {
      this.applyPlan(initialPlan);
    }
  }

  static groupKey(members) {
    return [...new Set(members.map(Number))].sort((a, b) => a - b).join(",");
  }

  // Fires deterministically when every member of a collective has registered
  // but before the round commits: the only safe point to abort an in-flight
  // collective via a partition event.
  onRoundFull(callback) {
    this.roundFullHooks.push(callback);
  }

  _emitRoundFull(communicator) {
    for (const hook of this.roundFullHooks.splice(0)) {
      hook(communicator);
    }
  }

  _buildCommunicators(plan) {
    const built = new Map();
    const throughputs = new Map();
    for (const group of plan.groups) {
      const throughput = allReduceThroughput(this.topology, group);
      const key = PartitionManager.groupKey(group);
      throughputs.set(key, throughput);
      built.set(
        key,
        new Communicator({
          generation: this.generation,
          members: group,
          topology: this.topology,
          guard: this._guard,
          ledger: this.ledger,
          scheduler: this._scheduler,
          onRoundFull: (communicator) => this._emitRoundFull(communicator),
          throughput,
        }),
      );
    }
    return { built, throughputs };
  }

  _checkRecoverySLA(plan, throughputs, baseline) {
    const violations = [];
    for (const group of plan.groups) {
      if (group.length <= 1) {
        continue;
      }
      const key = PartitionManager.groupKey(group);
      const reference = baseline.get(key);
      const current = throughputs.get(key);
      if (reference === undefined || !Number.isFinite(reference) || reference <= 0) {
        continue;
      }
      const ratio = current / reference;
      if (ratio < this.slaRatio) {
        violations.push({
          group,
          baseline: reference,
          recovered: current,
          ratio,
          required: this.slaRatio,
        });
      }
    }
    if (violations.length > 0) {
      throw new RecoverySLAError({ violations });
    }
  }

  _validateCandidate(planInput) {
    const plan =
      planInput instanceof PartitionPlan
        ? planInput
        : new PartitionPlan(planInput, this.generation + 1);
    plan.validate(this.topology);
    const { throughputs } = this._buildCommunicators(plan);
    this._checkRecoverySLA(plan, throughputs, this.baselineThroughput);
    return { plan, throughputs };
  }

  // Dry-run helper: verifies a candidate plan (connectivity + recovery SLA)
  // without touching any live communicator.
  canRecoverWith(planInput) {
    try {
      this._validateCandidate(planInput);
      return { ok: true };
    } catch (error) {
      return { ok: false, error };
    }
  }

  applyPlan(planInput) {
    const { plan, throughputs } = this._validateCandidate(planInput);

    for (const communicator of this.communicators.values()) {
      communicator.abort("partition reconfiguration");
      this.retiredCommunicators.push(communicator);
    }

    this.generation += 1;
    plan.generation = this.generation;
    this.currentPlan = plan;
    const { built } = this._buildCommunicators(plan);
    this.communicators = new Map();
    this.generationOfCommunicator = new Map();
    for (const [key, communicator] of built) {
      this.communicators.set(key, communicator);
      this.generationOfCommunicator.set(communicator.id, this.generation);
      const throughput = throughputs.get(key);
      const reference = this.baselineThroughput.get(key);
      if (reference === undefined || throughput > reference) {
        this.baselineThroughput.set(key, throughput);
      }
    }

    this.ledger.push({
      kind: "reconfiguration",
      generation: this.generation,
      plan: plan.toJSON(),
      throughput: Object.fromEntries(throughputs),
    });
    return this.snapshot();
  }

  handleEvent(event) {
    if (event === null || typeof event !== "object" || typeof event.type !== "string") {
      throw new PartitionError("event must be an object with a string type", "ERR_INVALID_EVENT");
    }
    const mutating = new Set(["link-down", "link-up", "rank-down", "rank-restart"]);
    if (!mutating.has(event.type) && event.type !== "repartition") {
      throw new PartitionError(`unknown event type: ${event.type}`, "ERR_INVALID_EVENT", { event });
    }

    if (event.type === "repartition") {
      this.events.push(event);
      return this.applyPlan(event.groups);
    }

    this._mutateTopology(event);
    const groups = event.groups ?? this._fallbackGroups();
    try {
      this._validateCandidate(groups);
    } catch (error) {
      this._rollbackTopology(event);
      throw error;
    }
    this.events.push(event);
    return this.applyPlan(groups);
  }

  _mutateTopology(event) {
    switch (event.type) {
      case "link-down":
        this.topology.failLink(event.from, event.to);
        break;
      case "link-up":
        this.topology.restoreLink(event.from, event.to);
        break;
      case "rank-down":
        this.topology.failRank(event.rank);
        break;
      case "rank-restart":
        this.topology.restartRank(event.rank);
        break;
      default:
        break;
    }
  }

  _rollbackTopology(event) {
    switch (event.type) {
      case "link-down":
        this.topology.restoreLink(event.from, event.to);
        break;
      case "link-up":
        this.topology.failLink(event.from, event.to);
        break;
      case "rank-down":
        this.topology.restartRank(event.rank);
        break;
      case "rank-restart":
        this.topology.failRank(event.rank);
        break;
      default:
        break;
    }
  }

  _fallbackGroups() {
    const active = this.topology.activeRanks();
    const assigned = new Set();
    const groups = [];
    for (const group of this.currentPlan.groups) {
      const survivors = group.filter((rank) => active.includes(rank));
      for (const rank of survivors) {
        assigned.add(rank);
      }
      groups.push(...this._connectedChunks(survivors));
    }
    for (const rank of active) {
      if (!assigned.has(rank)) {
        groups.push([rank]);
      }
    }
    return groups;
  }

  // Splits the survivors of a previous group into chunks that are mutually
  // reachable over the currently active NVLink links, so a partially failed
  // fabric never gets a disconnected communicator.
  _connectedChunks(members) {
    const remaining = new Set(members);
    const chunks = [];
    while (remaining.size > 0) {
      const reachable = this.topology.connectedSubgraph([...remaining]);
      const chunk = reachable.filter((rank) => remaining.has(rank));
      if (chunk.length === 0) {
        const [seed] = [...remaining].sort((a, b) => a - b);
        chunks.push([seed]);
        remaining.delete(seed);
      } else {
        chunks.push(chunk);
        for (const rank of chunk) {
          remaining.delete(rank);
        }
      }
    }
    return chunks;
  }

  communicatorFor(rank) {
    const group = this.currentPlan.groupFor(rank);
    if (group === null) {
      return null;
    }
    return this.communicators.get(PartitionManager.groupKey(group)) ?? null;
  }

  allCommunicators() {
    return [...this.communicators.values(), ...this.retiredCommunicators];
  }

  audit() {
    const communicators = this.allCommunicators();
    const rejectedSends = communicators.reduce(
      (sum, communicator) => sum + communicator.rejectedSends,
      0,
    );
    const errorCollectives = communicators.reduce(
      (sum, communicator) => sum + communicator.errorCollectives,
      0,
    );
    const abortedCollectives = communicators.reduce(
      (sum, communicator) => sum + communicator.abortedCollectives,
      0,
    );
    return {
      generation: this.generation,
      errorCollectives,
      abortedCollectives,
      rejectedSends,
      zeroErrorCollectives: errorCollectives === 0,
      noStaleSends: rejectedSends === 0,
      communicators: communicators.map((communicator) => communicator.stats()),
      ledger: [...this.ledger],
    };
  }

  snapshot() {
    return {
      generation: this.generation,
      plan: this.currentPlan.toJSON(),
      communicators: this.allCommunicators().map((communicator) => ({
        id: communicator.id,
        generation: communicator.generation,
        members: [...communicator.members],
        throughput: communicator.throughput,
      })),
    };
  }
}
