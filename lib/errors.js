export class PartitionError extends Error {
  constructor(message, code = "ERR_INVALID_PARTITION", details = {}) {
    super(message);
    this.name = "PartitionError";
    this.code = code;
    this.details = details;
  }
}

export class CommunicatorError extends Error {
  constructor(message, code, details = {}) {
    super(message);
    this.name = "CommunicatorError";
    this.code = code;
    this.details = details;
  }
}

export class StaleCommunicatorError extends CommunicatorError {
  constructor(details = {}) {
    super(
      "communicator is stale: partition generation has moved on",
      "ERR_STALE_COMMUNICATOR",
      details,
    );
  }
}

export class CommunicatorAbortedError extends CommunicatorError {
  constructor(details = {}) {
    super(
      "communicator aborted: in-flight collective was cancelled by a partition event",
      "ERR_COMMUNICATOR_ABORTED",
      details,
    );
  }
}

export class InactiveRankError extends CommunicatorError {
  constructor(details = {}) {
    super("rank is not active in the current topology", "ERR_RANK_INACTIVE", details);
  }
}

export class RecoverySLAError extends PartitionError {
  constructor(details = {}) {
    super(
      "recovered communicator cannot satisfy the post-recovery throughput SLA",
      "ERR_SLA_THROUGHPUT",
      details,
    );
  }
}
