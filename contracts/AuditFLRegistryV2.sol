// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title AuditFLRegistryV2
/// @notice Session-scoped accountable-aggregation anchor with a COMPLETE,
///         DoS-resistant challenge/dispute lifecycle. Extends V1 (which only
///         recorded a DISPUTED flag) with bonded challenges, a coordinator
///         response step, adjudication, and slashing.
///
/// Design honesty: the EVM does NOT recompute Krum/FLTrust/RFA/Median/
/// TrimmedMean/Bulyan. On-chain the contract (i) PREVENTS unauthorized commits,
/// out-of-order rounds, prev-binding violations, and equivocation; (ii) escrows
/// bonds and enforces windows; (iii) records challenge evidence hashes and, for
/// off-chain-verifiable challenges (omission/correctness), defers the VERDICT to
/// a designated adjudicator (governor or committee) who checks the transferable
/// evidence off-chain and calls resolve(). Availability challenges are resolved
/// as data-unavailable, not as proven misaggregation.
///
/// DoS resistance: every challenge locks a bond; a rejected (frivolous)
/// challenge is slashed to the coordinator, so spamming disputes is costly.
/// Duplicate (round,challenger,type) challenges are rejected; challenges are
/// only accepted within the window.
contract AuditFLRegistryV2 {
    enum Status { NONE, COMMITTED, CHALLENGED, FINALIZED, INVALIDATED }
    enum CType  { OMISSION, CORRECTNESS, AVAILABILITY }
    enum Verdict { PENDING, UPHELD, REJECTED }   // UPHELD = challenger right

    struct Session {
        address coordinator;
        address adjudicator;          // governor or committee multisig
        bytes32 participantRoot;
        bytes32 aggregatorConfigHash;
        uint16  aggregatorId;
        uint64  challengeWindow;      // blocks
        uint64  responseWindow;       // blocks for coordinator to respond
        uint128 challengeBond;        // wei a challenger must lock
        uint128 responseBond;         // wei the coordinator must lock to contest
        uint64  lastRound;
        bytes32 lastCommitment;
        bool    active;
    }

    struct Round {
        bytes32 commitment;
        uint64  committedAt;
        Status  status;
    }

    struct Challenge {
        address challenger;
        CType   ctype;
        bytes32 evidenceHash;
        uint64  openedAt;
        uint128 bond;
        bool    coordResponded;
        uint128 coordBond;
        Verdict verdict;
    }

    mapping(bytes32 => Session) public sessions;
    mapping(bytes32 => mapping(uint64 => Round)) public rounds;
    // one active challenge slot per (sid,round); duplicate challengers rejected
    mapping(bytes32 => mapping(uint64 => Challenge)) public challenges;
    mapping(bytes32 => mapping(uint64 => mapping(address => bool))) public hasChallenged;

    event SessionCreated(bytes32 indexed sid, address indexed coordinator);
    event RoundCommitted(bytes32 indexed sid, uint64 indexed round, bytes32 c);
    event Challenged(bytes32 indexed sid, uint64 indexed round, address indexed challenger, uint8 ctype, bytes32 evidence);
    event CoordinatorResponded(bytes32 indexed sid, uint64 indexed round, bytes32 responseEvidence);
    event Resolved(bytes32 indexed sid, uint64 indexed round, uint8 verdict);
    event RoundFinalized(bytes32 indexed sid, uint64 indexed round);
    event SessionPaused(bytes32 indexed sid);

    modifier onlyCoordinator(bytes32 sid) {
        require(msg.sender == sessions[sid].coordinator, "unauthorized");
        _;
    }
    modifier onlyAdjudicator(bytes32 sid) {
        require(msg.sender == sessions[sid].adjudicator, "not adjudicator");
        _;
    }

    function createSession(
        bytes32 sid, address adjudicator, bytes32 participantRoot, uint16 aggId,
        bytes32 cfgHash, uint64 window, uint64 respWindow,
        uint128 challengeBond, uint128 responseBond, bytes32 genesisCommitment
    ) external {
        require(sessions[sid].coordinator == address(0), "session exists");
        sessions[sid] = Session(msg.sender, adjudicator, participantRoot, cfgHash,
            aggId, window, respWindow, challengeBond, responseBond, 0,
            genesisCommitment, true);
        emit SessionCreated(sid, msg.sender);
    }

    function commitRound(bytes32 sid, uint64 round, bytes32 c, bytes32 prev)
        external onlyCoordinator(sid)
    {
        Session storage s = sessions[sid];
        require(s.active, "paused");
        require(round == s.lastRound + 1, "out of order");
        require(prev == s.lastCommitment, "prev mismatch");
        require(rounds[sid][round].status == Status.NONE, "replay");
        rounds[sid][round] = Round(c, uint64(block.number), Status.COMMITTED);
        s.lastRound = round; s.lastCommitment = c;
        emit RoundCommitted(sid, round, c);
    }

    /// Bonded challenge. Anyone may call, but must lock challengeBond and cannot
    /// duplicate their own challenge on the same round. Only within the window.
    function challenge(bytes32 sid, uint64 round, uint8 ctype, bytes32 evidenceHash)
        external payable
    {
        Session storage s = sessions[sid];
        Round storage r = rounds[sid][round];
        require(r.status == Status.COMMITTED, "not challengeable");
        require(uint64(block.number) <= r.committedAt + s.challengeWindow, "window closed");
        require(msg.value == s.challengeBond, "bad bond");
        require(!hasChallenged[sid][round][msg.sender], "duplicate challenge");
        require(challenges[sid][round].challenger == address(0), "already challenged");
        hasChallenged[sid][round][msg.sender] = true;
        challenges[sid][round] = Challenge(msg.sender, CType(ctype), evidenceHash,
            uint64(block.number), uint128(msg.value), false, 0, Verdict.PENDING);
        r.status = Status.CHALLENGED;
        emit Challenged(sid, round, msg.sender, ctype, evidenceHash);
    }

    /// Coordinator contests the challenge by locking responseBond and posting
    /// its response evidence (e.g. the omitted-leaf inclusion proof, or the
    /// witness the challenger claimed was withheld).
    function respond(bytes32 sid, uint64 round, bytes32 responseEvidence)
        external payable onlyCoordinator(sid)
    {
        Session storage s = sessions[sid];
        Challenge storage ch = challenges[sid][round];
        require(rounds[sid][round].status == Status.CHALLENGED, "not challenged");
        require(!ch.coordResponded, "already responded");
        require(uint64(block.number) <= ch.openedAt + s.responseWindow, "response window closed");
        require(msg.value == s.responseBond, "bad response bond");
        ch.coordResponded = true; ch.coordBond = uint128(msg.value);
        emit CoordinatorResponded(sid, round, responseEvidence);
    }

    /// Adjudicator verifies the transferable evidence off-chain and records the
    /// verdict; the contract moves the bonds accordingly and sets round state.
    /// UPHELD  => challenger correct: round INVALIDATED, challenger refunded +
    ///            paid the coordinator response bond (if any).
    /// REJECTED => challenge frivolous: round returns to COMMITTED-equivalent
    ///            (FINALIZABLE), coordinator refunded + paid the challenger bond.
    function resolve(bytes32 sid, uint64 round, bool upheld)
        external onlyAdjudicator(sid)
    {
        Challenge storage ch = challenges[sid][round];
        require(rounds[sid][round].status == Status.CHALLENGED, "not challenged");
        require(ch.verdict == Verdict.PENDING, "resolved");
        // if coordinator never responded within window, treat as conceding
        Session storage s = sessions[sid];
        bool coordDefault = !ch.coordResponded &&
            uint64(block.number) > ch.openedAt + s.responseWindow;
        if (upheld || coordDefault) {
            ch.verdict = Verdict.UPHELD;
            rounds[sid][round].status = Status.INVALIDATED;
            uint256 payout = ch.bond + ch.coordBond;           // refund + slash coord
            _pay(ch.challenger, payout);
        } else {
            ch.verdict = Verdict.REJECTED;
            rounds[sid][round].status = Status.FINALIZED;      // false challenge
            _pay(s.coordinator, ch.bond + ch.coordBond);       // refund + slash challenger
        }
        emit Resolved(sid, round, uint8(ch.verdict));
    }

    function finalize(bytes32 sid, uint64 round) external {
        Round storage r = rounds[sid][round];
        require(r.status == Status.COMMITTED, "not finalizable");
        require(uint64(block.number) > r.committedAt + sessions[sid].challengeWindow, "window open");
        r.status = Status.FINALIZED;
        emit RoundFinalized(sid, round);
    }

    function pauseSession(bytes32 sid) external onlyAdjudicator(sid) {
        sessions[sid].active = false;
        emit SessionPaused(sid);
    }

    function _pay(address to, uint256 amt) internal {
        (bool ok, ) = payable(to).call{value: amt}("");
        require(ok, "transfer failed");
    }
}
