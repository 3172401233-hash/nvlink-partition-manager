import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  CommunicatorAbortedError,
  DataParallelTrainer,
  PartitionManager,
  Topology,
  createMeshTopology,
} from "../lib/index.js";

function floatArraysEqual(actual, expected) {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index += 1) {
    assert.ok(
      Math.abs(actual[index] - expected[index]) < Number.EPSILON * 1e6,
      `at ${index}: ${actual[index]} !== ${expected[index]}`,
    );
  }
}

describe("DataParallelTrainer", () => {
  it("matches an independent reference computation", async () => {
    const topology = createMeshTopology(4);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const trainer = new DataParallelTrainer(manager, { dimension: 6 });
    const communicator = manager.communicatorFor(0);
    const initial = new Float64Array(trainer.weightsFor(communicator));

    await trainer.runRound();

    const reference = trainer.referenceStep([0, 1, 2, 3], initial, 0);
    const record = trainer.appliedUpdates.find((update) => update.rank === 0);
    floatArraysEqual(record.reduced, reference.reduced);
    floatArraysEqual(record.weights, reference.weights);
    floatArraysEqual(trainer.weightsFor(communicator), reference.weights);
    assert.equal(trainer.failedUpdates.length, 0);
  });

  it("applies identical weight updates to every replica in a group", async () => {
    const topology = createMeshTopology(4);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const trainer = new DataParallelTrainer(manager);
    await trainer.runRound();
    const outputs = trainer.appliedUpdates
      .filter((update) => update.step === 0)
      .map((update) => update.weights);
    for (const output of outputs.slice(1)) {
      floatArraysEqual(output, outputs[0]);
    }
  });

  it("never commits a gradient when the collective is aborted", async () => {
    const topology = createMeshTopology(4);
    const manager = new PartitionManager(topology, [[0, 1], [2, 3]]);
    const trainer = new DataParallelTrainer(manager);
    const communicator = manager.communicatorFor(0);
    const weightsBefore = new Float64Array(trainer.weightsFor(communicator));

    manager.onRoundFull(() =>
      manager.handleEvent({ type: "repartition", groups: [[0], [1], [2, 3]] }),
    );
    const waiter = Promise.all([trainer.step(0), trainer.step(1)]);
    const result = await waiter;

    assert.deepEqual(result.map((entry) => entry.applied), [false, false]);
    assert.ok(result.every((entry) => entry.reason === "ERR_COMMUNICATOR_ABORTED"));
    floatArraysEqual(trainer.weightsFor(communicator), weightsBefore);
    assert.equal(trainer.appliedUpdates.length, 0);
    assert.equal(trainer.failedUpdates.length, 2);
  });

  it("runRound retries aborted steps on the rebuilt communicator and stays correct", async () => {
    const topology = createMeshTopology(4);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const trainer = new DataParallelTrainer(manager, { dimension: 3 });
    const seedWeights = new Float64Array(
      trainer._initialWeights([0, 1, 2, 3]),
    );

    manager.onRoundFull(() =>
      manager.handleEvent({ type: "repartition", groups: [[0, 1], [2, 3]] }),
    );
    const round = trainer.runRound();
    const results = await round;

    assert.equal(manager.generation, 2);
    assert.equal(results.every((result) => result.applied), true);
    const groupA = manager.communicatorFor(0);
    const expectedA = trainer.referenceStep([0, 1], seedWeights, 0).weights;
    floatArraysEqual(trainer.weightsFor(groupA), expectedA);
    const groupB = manager.communicatorFor(2);
    const expectedB = trainer.referenceStep([2, 3], seedWeights, 0).weights;
    floatArraysEqual(trainer.weightsFor(groupB), expectedB);
  });

  it("keeps training correct after rank restart and partial link recovery", async () => {
    const topology = createMeshTopology(4, 10);
    const manager = new PartitionManager(topology, [[0, 1, 2, 3]]);
    const trainer = new DataParallelTrainer(manager, { dimension: 5 });

    await trainer.runRound();

    topology.failLink(0, 1);
    manager.handleEvent({ type: "rank-down", rank: 3, groups: [[0, 2], [1]] });
    await trainer.runRound();

    topology.restoreLink(0, 1);
    manager.handleEvent({ type: "rank-restart", rank: 3, groups: [[0, 1, 2, 3]] });
    const communicator = manager.communicatorFor(0);
    const inheritedBefore = new Float64Array(trainer.weightsFor(communicator));
    const stepBefore = trainer.stepIndex;
    await trainer.runRound();

    const reference = trainer.referenceStep(communicator.members, inheritedBefore, stepBefore);
    floatArraysEqual(trainer.weightsFor(communicator), reference.weights);
    assert.equal(manager.audit().zeroErrorCollectives, true);
  });
});

describe("chaos reconfiguration determinism", () => {
  function scenario() {
    const topology = createMeshTopology(8, 10);
    const manager = new PartitionManager(
      topology,
      [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
      ],
    );
    const trainer = new DataParallelTrainer(manager, { dimension: 4, seed: 4242 });
    return { topology, manager, trainer };
  }

  async function play() {
    const { topology, manager, trainer } = scenario();
    await trainer.runRound();

    const oldComm = manager.communicatorFor(0);
    manager.onRoundFull(() =>
      manager.handleEvent({
      type: "repartition",
      groups: [
        [0, 1, 2, 3, 4, 5, 6, 7],
      ],
      }),
    );
    const inFlightPromises = [0, 1, 2, 3].map((rank) =>
      oldComm.allReduce(rank, trainer.localGradient(rank, trainer.stepIndex)),
    );
    inFlightPromises.forEach((promise) => promise.catch(() => {}));
    const inFlight = Promise.all(inFlightPromises);
    await assert.rejects(inFlight, (error) => error instanceof CommunicatorAbortedError);
    assert.equal(oldComm.state, "aborted");
    await trainer.runRound();

    topology.failLink(0, 1);
    topology.failLink(4, 5);
    manager.handleEvent({
      type: "repartition",
      groups: [
        [0, 2, 3],
        [1, 4, 6],
        [5, 7],
      ],
    });
    await trainer.runRound();

    topology.restoreLink(0, 1);
    topology.restoreLink(4, 5);
    manager.handleEvent({
      type: "repartition",
      groups: [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
      ],
    });
    await trainer.runRound();

    const audit = manager.audit();
    return {
      generation: manager.generation,
      audit: {
        generation: audit.generation,
        errorCollectives: audit.errorCollectives,
        abortedCollectives: audit.abortedCollectives,
        rejectedSends: audit.rejectedSends,
        zeroErrorCollectives: audit.zeroErrorCollectives,
        communicators: audit.communicators.map((entry) => ({
          generation: entry.generation,
          state: entry.state,
          members: entry.members,
          throughput: entry.throughput,
          completedCollectives: entry.completedCollectives,
          abortedCollectives: entry.abortedCollectives,
          errorCollectives: entry.errorCollectives,
          rejectedSends: entry.rejectedSends,
        })),
        ledger: audit.ledger.map((entry) =>
          entry.kind === "reconfiguration"
            ? { kind: entry.kind, generation: entry.generation, plan: entry.plan }
            : {
                kind: entry.kind,
                outcome: entry.outcome,
                generation: entry.generation,
                members: entry.members,
                participants: entry.participants,
              },
        ),
      },
      weights: [...trainer.weights.entries()].map(([key, value]) => [key, Array.from(value)]),
      applied: trainer.appliedUpdates.map((update) => ({
        step: update.step,
        rank: update.rank,
        generation: update.generation,
        members: update.members,
        reduced: Array.from(update.reduced),
      })),
    };
  }

  it("produces identical results across repeated replays", async () => {
    const first = await play();
    const second = await play();
    assert.deepEqual(second, first);
    assert.equal(first.audit.zeroErrorCollectives, true);
    assert.equal(first.audit.errorCollectives, 0);
  });
});
