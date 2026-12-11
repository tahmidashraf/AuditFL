// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title AuditFLRegistry
/// @notice Session-scoped, access-controlled audit anchor for accountable
///         federated aggregation (replaces the unauthenticated BRACEAudit).
///         Per round the coordinator commits ONE 32-byte commitment C_t that
///         binds participants, signed updates, the declared aggregation rule
///         and configuration, per-client decisions, method witnesses, the
///         aggregate, the next model, and the previous round (see paper,
///         Round Commitment). On-chain state stays constant-size per round.
/// @dev    v1 dispute handling records challenges and blocks finalization;
///         adjudication is off-chain/governance. Staking/slashing is future work.
contract AuditFLRegistry {
    enum Status { NONE, COMMITTED, DISPUTED, FINALIZED }

    struct Session {
        address coordinator;
        bytes32 participantRoot;
        bytes32 aggregatorConfigHash;
        uint16  aggregatorId;
        uint64  challengeWindow;   // blocks
        uint64  lastRound;
        bytes32 lastCommitment;    // binds C_{t-1}; genesis commitment at creation
        bool    active;
    }

    struct Round {
        bytes32 commitment;
        uint64  committedAt;
        Status  status;
    }

    address public immutable governor;
    mapping(bytes32 => Session) public sessions;
    mapping(bytes32 => mapping(uint64 => Round)) public rounds;

    event SessionCreated(bytes32 indexed sessionID, address indexed coordinator);
    event RoundCommitted(bytes32 indexed sessionID, uint64 indexed round, bytes32 commitment);
    event RoundDisputed(bytes32 indexed sessionID, uint64 indexed round,
                        address indexed challenger, bytes32 evidenceHash);
    event RoundFinalized(bytes32 indexed sessionID, uint64 indexed round);
    event SessionPaused(bytes32 indexed sessionID);

    constructor() { governor = msg.sender; }

    modifier onlyCoordinator(bytes32 sid) {
        require(msg.sender == sessions[sid].coordinator, "unauthorized");
        _;
    }

    function createSession(bytes32 sid, bytes32 participantRoot, uint16 aggId,
                           bytes32 cfgHash, uint64 window,
                           bytes32 genesisCommitment) external {
        require(sessions[sid].coordinator == address(0), "session exists");
        sessions[sid] = Session(msg.sender, participantRoot, cfgHash, aggId,
                                window, 0, genesisCommitment, true);
        emit SessionCreated(sid, msg.sender);
    }

    function commitRound(bytes32 sid, uint64 round, bytes32 c,
                         bytes32 prevCommitment) external onlyCoordinator(sid) {
        Session storage s = sessions[sid];
        require(s.active, "paused");
        require(round == s.lastRound + 1, "out of order");
        require(prevCommitment == s.lastCommitment, "prev mismatch");
        require(rounds[sid][round].status == Status.NONE, "replay");
        rounds[sid][round] = Round(c, uint64(block.number), Status.COMMITTED);
        s.lastRound = round;
        s.lastCommitment = c;
        emit RoundCommitted(sid, round, c);
    }

    function dispute(bytes32 sid, uint64 round, bytes32 evidenceHash) external {
        Round storage r = rounds[sid][round];
        require(r.status == Status.COMMITTED, "not open");
        require(uint64(block.number) <= r.committedAt + sessions[sid].challengeWindow,
                "window closed");
        r.status = Status.DISPUTED;
        emit RoundDisputed(sid, round, msg.sender, evidenceHash);
    }

    function finalize(bytes32 sid, uint64 round) external {
        Round storage r = rounds[sid][round];
        require(r.status == Status.COMMITTED, "not committable");
        require(uint64(block.number) > r.committedAt + sessions[sid].challengeWindow,
                "window open");
        r.status = Status.FINALIZED;
        emit RoundFinalized(sid, round);
    }

    function pauseSession(bytes32 sid) external {
        require(msg.sender == governor, "only governor");
        sessions[sid].active = false;
        emit SessionPaused(sid);
    }
}
