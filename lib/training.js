import { PartitionManager } from "./manager.js";
import { CommunicatorAbortedError } from "./errors.js";

// Deterministic, dependency-free PRNG (mulberry32). Replaying the same seed
// and event sequence produces identical training results.
export function createRng(seed) {
  let state = Number(seed) >>> 0;
  return function rng() {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

const INITIAL_SEED_SALT = 777;

export class DataParallelTrainer {
  constructor(manager, options = {}) {
    this.manager = manager;
    this.dimension = options.dimension ?? 4;
    this.learningRate = options.learningRate ?? 0.1;
    this.seed = options.seed ?? 20261209;
    // One shared replicated weight vector per (generation, member set).
    this.weights = new Map();
    this.stepIndex = 0;
    this.appliedUpdates = [];
    this.failedUpdates = [];
  }

  _weightKey(communicator) {
    return `${communicator.generation}:${PartitionManager.groupKey(communicator.members)}`;
  }

  _initialWeights(members) {
    const rng = createRng(this.seed + INITIAL_SEED_SALT + members[0]);
    return Float64Array.from({ length: this.dimension }, () => rng());
  }

  weightsFor(communicator) {
    const key = this._weightKey(communicator);
    let weights = this.weights.get(key);
    if (weights === undefined) {
      weights = this._inheritOrInitialize(communicator);
      this.weights.set(key, weights);
    }
    return weights;
  }

  _inheritOrInitialize(communicator) {
    const memberPart = PartitionManager.groupKey(communicator.members);
    // A recovered group resumes exactly the replicated model it had before the
    // failure, so prefer a weight vector with the identical member set.
    const exact = [...this.weights.entries()].filter(([key]) => key.endsWith(`:${memberPart}`));
    if (exact.length > 0) {
      const [, exactWeights] = exact[exact.length - 1];
      return new Float64Array(exactWeights);
    }

    let bestKey = null;
    let bestOverlap = 0;
    const memberSet = new Set(communicator.members);
    for (const [key, value] of this.weights) {
      const [generationPart, previousMemberPart] = key.split(":");
      if (Number(generationPart) >= communicator.generation) {
        continue;
      }
      const previousMembers = previousMemberPart.split(",").map(Number);
      const overlap = previousMembers.filter((rank) => memberSet.has(rank)).length;
      if (overlap > bestOverlap && value.length === this.dimension) {
        bestOverlap = overlap;
        bestKey = key;
      }
    }
    if (bestKey !== null) {
      return new Float64Array(this.weights.get(bestKey));
    }
    return this._initialWeights(communicator.members);
  }

  localGradient(rank, step) {
    const rng = createRng(this.seed + step * 1_000_003 + rank * 97);
    return Float64Array.from({ length: this.dimension }, () => rng() - 0.5);
  }

  // One data-parallel step for a single rank. The weight update is only
  // committed after the all-reduce succeeds; an aborted collective leaves the
  // replicated weights untouched, so no wrong gradient can ever be applied.
  async step(rank, options = {}) {
    rank = Number(rank);
    const communicator = this.manager.communicatorFor(rank);
    if (communicator === null) {
      throw new Error(`no communicator for rank ${rank}`);
    }
    const weightsBefore = new Float64Array(this.weightsFor(communicator));
    const gradient = this.localGradient(rank, this.stepIndex);

    let reduced;
    try {
      reduced = await communicator.allReduce(rank, gradient);
    } catch (error) {
      if (options.throwOnAbort || !(error instanceof CommunicatorAbortedError)) {
        throw error;
      }
      this.failedUpdates.push({
        step: this.stepIndex,
        rank,
        communicatorId: communicator.id,
        generation: communicator.generation,
        reason: error.code,
      });
      return { applied: false, reason: error.code, weights: weightsBefore };
    }

    const average = new Float64Array(reduced.length);
    for (let index = 0; index < reduced.length; index += 1) {
      average[index] = reduced[index] / communicator.members.length;
      weightsBefore[index] -= this.learningRate * average[index];
    }
    this.weights.set(this._weightKey(communicator), weightsBefore);
    const record = {
      step: this.stepIndex,
      rank,
      communicatorId: communicator.id,
      generation: communicator.generation,
      members: [...communicator.members],
      gradient: new Float64Array(gradient),
      reduced: new Float64Array(reduced),
      weights: new Float64Array(weightsBefore),
    };
    this.appliedUpdates.push(record);
    this.stepIndex += 1;
    return { applied: true, ...record };
  }

  // One synchronous data-parallel round across every active rank. Collectives
  // aborted by a mid-flight reconfiguration are retried on the freshly rebuilt
  // communicator; generations with no successful collective never update
  // weights.
  async runRound(options = {}) {
    const maxAttempts = options.maxAttempts ?? 3;
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      const startedGeneration = this.manager.generation;
      const ranks = this.manager.topology.activeRanks();
      const results = await Promise.all(
        ranks.map((rank) => this.step(rank, { throwOnAbort: true }).catch((error) => ({ error }))),
      );
      const failure = results.find((result) => result && result.error);
      if (failure === undefined) {
        return results;
      }
      if (!(failure.error instanceof CommunicatorAbortedError)) {
        throw failure.error;
      }
      if (this.manager.generation === startedGeneration) {
        throw failure.error;
      }
    }
    throw new Error(`training round did not converge after ${maxAttempts} attempts`);
  }

  // Independent reference computation of a training step for a member set.
  referenceStep(members, weights, step = this.stepIndex) {
    const sum = new Float64Array(this.dimension);
    for (const member of members) {
      const gradient = this.localGradient(member, step);
      for (let index = 0; index < gradient.length; index += 1) {
        sum[index] += gradient[index];
      }
    }
    const expectedWeights = new Float64Array(weights);
    for (let index = 0; index < sum.length; index += 1) {
      expectedWeights[index] -= (this.learningRate * sum[index]) / members.length;
    }
    return { reduced: sum, weights: expectedWeights };
  }
}
