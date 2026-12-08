import {
  CommunicatorAbortedError,
  InactiveRankError,
  StaleCommunicatorError,
} from "./errors.js";

export const nextTick = () =>
  new Promise((resolve) => {
    setImmediate(resolve);
  });

let nextCommunicatorId = 1;

export class Communicator {
  constructor({
    generation,
    members,
    topology,
    throughput,
    guard,
    ledger,
    onRoundFull,
    scheduler = nextTick,
  }) {
    this.id = `comm-${nextCommunicatorId++}`;
    this.generation = Number(generation);
    this.members = [...members].map(Number).sort((a, b) => a - b);
    this.topology = topology;
    this.throughput = throughput;
    this.state = "active";
    this.completedCollectives = 0;
    this.abortedCollectives = 0;
    this.errorCollectives = 0;
    this.rejectedSends = 0;
    this._guard = guard;
    this._ledger = ledger;
    this._scheduler = scheduler;
    this._onRoundFull = onRoundFull;
    this._round = null;
    this._pendingRound = null;
  }

  peerSet(rank) {
    return this.members.filter((member) => member !== Number(rank));
  }

  isCurrent() {
    try {
      this._guard(this);
      return true;
    } catch {
      return false;
    }
  }

  _assertCanSend(rank) {
    this._guard(this);
    rank = Number(rank);
    if (!this.members.includes(rank)) {
      this.rejectedSends += 1;
      throw new StaleCommunicatorError({
        communicatorId: this.id,
        generation: this.generation,
        rank,
        reason: "rank is not a member of this communicator",
      });
    }
    if (!this.topology.isActive(rank)) {
      this.rejectedSends += 1;
      throw new InactiveRankError({ communicatorId: this.id, rank });
    }
  }

  async allReduce(rank, input) {
    rank = Number(rank);
    if (!(input instanceof Float64Array) || input.length === 0) {
      throw new TypeError("allReduce requires a non-empty Float64Array");
    }
    this._assertCanSend(rank);

    if (this._round === null) {
      this._round = {
        length: input.length,
        values: new Map(),
        deferreds: new Map(),
        remaining: this.members.length,
        settled: false,
      };
    }
    const round = this._round;
    if (round.length !== input.length) {
      this.rejectedSends += 1;
      throw new StaleCommunicatorError({
        communicatorId: this.id,
        generation: this.generation,
        rank,
        reason: `tensor length ${input.length} does not match round length ${round.length}`,
      });
    }
    if (round.values.has(rank)) {
      this.rejectedSends += 1;
      throw new StaleCommunicatorError({
        communicatorId: this.id,
        generation: this.generation,
        rank,
        reason: "rank already submitted to this collective round",
      });
    }

    round.values.set(rank, new Float64Array(input));
    let deferredResolve;
    let deferredReject;
    const deferred = new Promise((resolve, reject) => {
      deferredResolve = resolve;
      deferredReject = reject;
    });
    deferred.catch(() => {});
    round.deferreds.set(rank, {
      resolve: deferredResolve,
      reject: deferredReject,
      promise: deferred,
    });
    round.remaining -= 1;

    if (round.remaining === 0) {
      this._round = null;
      this._pendingRound = round;
      this._onRoundFull?.(this);
      if (round.settled) {
        return round.deferreds.get(rank).promise;
      }
      await this._scheduler();
      if (round.settled) {
        return round.deferreds.get(rank).promise;
      }
      this._pendingRound = null;
      this._completeRound(round);
    }

    return round.deferreds.get(rank).promise;
  }

  _completeRound(round) {
    if (round.settled) {
      return;
    }
    const summed = new Float64Array(round.length);
    for (const values of round.values.values()) {
      for (let index = 0; index < values.length; index += 1) {
        summed[index] += values[index];
      }
    }
    const outputs = new Map();
    for (const rank of round.values.keys()) {
      outputs.set(rank, new Float64Array(summed));
    }
    round.settled = true;
    this.completedCollectives += 1;
    this._ledger.push({
      kind: "collective",
      outcome: "completed",
      communicatorId: this.id,
      generation: this.generation,
      members: [...this.members],
      participants: [...round.values.keys()].sort((a, b) => a - b),
      tensorLength: round.length,
      throughput: this.throughput,
    });
    for (const [rank, deferred] of round.deferreds) {
      deferred.resolve(outputs.get(rank));
    }
  }

  abort(reason = "partition reconfiguration") {
    if (this.state !== "active") {
      return;
    }
    this.state = "aborted";
    const round = this._round || this._pendingRound;
    this._round = null;
    this._pendingRound = null;
    if (round !== null && !round.settled) {
      this.abortedCollectives += 1;
      this._ledger.push({
        kind: "collective",
        outcome: "aborted",
        communicatorId: this.id,
        generation: this.generation,
        members: [...this.members],
        participants: [...round.values.keys()].sort((a, b) => a - b),
        reason,
      });
      const error = new CommunicatorAbortedError({
        communicatorId: this.id,
        generation: this.generation,
        reason,
      });
      round.settled = true;
      for (const deferred of round.deferreds.values()) {
        deferred.reject(error);
      }
    }
  }

  stats() {
    return {
      id: this.id,
      generation: this.generation,
      state: this.state,
      members: [...this.members],
      throughput: this.throughput,
      completedCollectives: this.completedCollectives,
      abortedCollectives: this.abortedCollectives,
      errorCollectives: this.errorCollectives,
      rejectedSends: this.rejectedSends,
    };
  }
}
