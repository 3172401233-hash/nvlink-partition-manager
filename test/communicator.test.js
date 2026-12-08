import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  Communicator,
  CommunicatorAbortedError,
  InactiveRankError,
  StaleCommunicatorError,
  createMeshTopology,
} from "../lib/index.js";

function makeCommunicator(topology, members, currentGeneration = 1) {
  const ledger = [];
  let ownerGeneration = currentGeneration;
  const communicator = new Communicator({
    generation: 1,
    members,
    topology,
    throughput: 5,
    guard: (target) => {
      if (ownerGeneration !== currentGeneration || target.state !== "active") {
        target.rejectedSends += 1;
        throw new StaleCommunicatorError({
          communicatorGeneration: target.generation,
          currentGeneration,
        });
      }
    },
    ledger,
  });
  return {
    communicator,
    ledger,
    bump() {
      currentGeneration += 1;
    },
  };
}

describe("Communicator", () => {
  it("completes an all-reduce once every member contributes", async () => {
    const topology = createMeshTopology(4);
    const { communicator } = makeCommunicator(topology, [0, 1, 2, 3]);
    const promises = [0, 1, 2, 3].map((rank) =>
      communicator.allReduce(rank, Float64Array.of(rank, rank + 10)),
    );
    const outputs = await Promise.all(promises);
    for (const output of outputs) {
      assert.deepEqual(Array.from(output), [0 + 1 + 2 + 3, 10 + 11 + 12 + 13]);
    }
    assert.equal(communicator.completedCollectives, 1);
    assert.equal(communicator.errorCollectives, 0);
  });

  it("reuses the communicator for consecutive rounds", async () => {
    const topology = createMeshTopology(2);
    const { communicator } = makeCommunicator(topology, [0, 1]);
    for (let round = 0; round < 3; round += 1) {
      const [a, b] = await Promise.all([
        communicator.allReduce(0, Float64Array.of(round)),
        communicator.allReduce(1, Float64Array.of(round * 2)),
      ]);
      assert.deepEqual(Array.from(a), [round * 3]);
      assert.deepEqual(Array.from(b), [round * 3]);
    }
    assert.equal(communicator.completedCollectives, 3);
  });

  it("supports single-rank communicators without network rendezvous", async () => {
    const topology = createMeshTopology(1);
    const { communicator } = makeCommunicator(topology, [0]);
    const output = await communicator.allReduce(0, Float64Array.of(42));
    assert.deepEqual(Array.from(output), [42]);
  });

  it("refuses sends from a stale communicator after a generation bump", async () => {
    const topology = createMeshTopology(2);
    const { communicator, bump } = makeCommunicator(topology, [0, 1]);
    bump();
    await assert.rejects(
      communicator.allReduce(0, Float64Array.of(1)),
      (error) => error instanceof StaleCommunicatorError,
    );
    assert.equal(communicator.rejectedSends, 1);
    assert.equal(communicator.isCurrent(), false);
  });

  it("refuses sends from non-members and inactive ranks", async () => {
    const topology = createMeshTopology(3);
    const { communicator } = makeCommunicator(topology, [0, 1]);
    await assert.rejects(
      communicator.allReduce(2, Float64Array.of(1)),
      (error) => error instanceof StaleCommunicatorError,
    );
    topology.failRank(1);
    await assert.rejects(
      communicator.allReduce(1, Float64Array.of(1)),
      (error) => error instanceof InactiveRankError,
    );
  });

  it("aborts an in-flight collective and never completes it", async () => {
    const topology = createMeshTopology(4);
    const { communicator, ledger } = makeCommunicator(topology, [0, 1, 2, 3]);
    const waiter = communicator.allReduce(0, Float64Array.of(1));
    communicator.abort("partition reconfiguration");
    await assert.rejects(waiter, (error) => error instanceof CommunicatorAbortedError);
    assert.equal(communicator.state, "aborted");
    assert.equal(communicator.abortedCollectives, 1);
    assert.equal(communicator.completedCollectives, 0);
    assert.equal(communicator.errorCollectives, 0);
    assert.equal(ledger.at(-1).outcome, "aborted");
    await assert.rejects(
      communicator.allReduce(0, Float64Array.of(1)),
      (error) => error instanceof StaleCommunicatorError,
    );
  });

  it("abort is idempotent and a completed round is not affected", async () => {
    const topology = createMeshTopology(2);
    const { communicator } = makeCommunicator(topology, [0, 1]);
    const output = await Promise.all([
      communicator.allReduce(0, Float64Array.of(1)),
      communicator.allReduce(1, Float64Array.of(2)),
    ]);
    assert.deepEqual(Array.from(output[0]), [3]);
    communicator.abort();
    communicator.abort();
    assert.equal(communicator.abortedCollectives, 0);
    assert.equal(communicator.completedCollectives, 1);
  });

  it("aborts a partially populated round and counts no error collective", async () => {
    const topology = createMeshTopology(4);
    const { communicator, ledger } = makeCommunicator(topology, [0, 1, 2, 3]);
    const first = communicator.allReduce(0, Float64Array.of(1));
    const second = communicator.allReduce(1, Float64Array.of(2));
    first.catch(() => {});
    second.catch(() => {});
    communicator.abort("link failure");
    await assert.rejects(first, (error) => error instanceof CommunicatorAbortedError);
    await assert.rejects(second, (error) => error instanceof CommunicatorAbortedError);
    assert.equal(communicator.completedCollectives, 0);
    assert.equal(communicator.abortedCollectives, 1);
    assert.equal(communicator.errorCollectives, 0);
    assert.deepEqual(ledger.at(-1).participants, [0, 1]);
  });
});
