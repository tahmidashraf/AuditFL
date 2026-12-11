// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title AuditFLRegistryV3
/// @notice Accountable-aggregation anchor. V3 fixes two V2 defects:
///  (1) SECOND-CHALLENGER GRIEFING (V2 allowed only one challenge slot per round,
///      so an attacker could front-run with weak evidence and block a stronger
///      challenge). V3 accepts up to MAX_CHALLENGES per round, deduplicated by
///      (challenger address) and (evidence hash), so distinct evidence and
///      distinct challenge types can always be submitted before the window
///      closes.
///  (2) INVALIDATION ROLLBACK (V2 advanced lastCommitment at commit time and did
///      not roll it back on an upheld challenge). V3 stores each round's
///      prevCommitment and, on invalidation, rolls lastRound/lastCommitment back
///      so the coordinator can re-commit a corrected round.
///
/// Honest scope: the EVM does NOT recompute Krum/FLTrust/RFA/Median/TrimmedMean/
/// Bulyan. Correctness and omission challenges carry transferable off-chain
/// evidence; the on-chain VERDICT is set by a designated adjudicator (assumption
/// A-ADJ). Availability challenges yield "unauditable", not proven misaggregation.
contract AuditFLRegistryV3 {
    enum Status { NONE, COMMITTED, CHALLENGED, FINALIZED, INVALIDATED }
    enum CType  { OMISSION, CORRECTNESS, AVAILABILITY }

    uint8 public constant MAX_CHALLENGES = 8;   // bounded queue -> bounded gas

    struct Session {
        address coordinator;
        address adjudicator;
        bytes32 participantRoot;      // immutable for the session (Issue 11)
        bytes32 aggregatorConfigHash;
        uint16  aggregatorId;
        uint64  challengeWindow;
        uint64  responseWindow;
        uint128 challengeBond;
        uint128 responseBond;
        uint64  lastRound;
        bytes32 lastCommitment;
        bool    active;
    }

    struct Round {
        bytes32 commitment;
        bytes32 prevCommitment;       // stored so invalidation can roll back
        uint64  committedAt;
        Status  status;
        uint8   nChallenges;
        bool    coordResponded;
        uint128 coordBond;
    }

    struct Challenge {
        address challenger;
        CType   ctype;
        bytes32 evidenceHash;
        uint128 bond;
        bool    resolved;
    }

    mapping(bytes32 => Session) public sessions;
    mapping(bytes32 => mapping(uint64 => Round)) public rounds;
    mapping(bytes32 => mapping(uint64 => Challenge[])) public challengeList;
    mapping(bytes32 => mapping(uint64 => mapping(address => bool))) public byAddr;
    mapping(bytes32 => mapping(uint64 => mapping(bytes32 => bool))) public byEvidence;

    event SessionCreated(bytes32 indexed sid, address indexed coordinator, address adjudicator);
    event RoundCommitted(bytes32 indexed sid, uint64 indexed round, bytes32 c);
    event Challenged(bytes32 indexed sid, uint64 indexed round, address indexed challenger, uint8 ctype, bytes32 evidence);
    event Responded(bytes32 indexed sid, uint64 indexed round, bytes32 responseEvidence);
    event RoundInvalidated(bytes32 indexed sid, uint64 indexed round, uint256 upheldIndex);
    event RoundFinalized(bytes32 indexed sid, uint64 indexed round);
    event SessionPaused(bytes32 indexed sid);

    modifier onlyCoordinator(bytes32 sid) {
        require(msg.sender == sessions[sid].coordinator, "unauthorized"); _;
    }
    modifier onlyAdjudicator(bytes32 sid) {
        require(msg.sender == sessions[sid].adjudicator, "not adjudicator"); _;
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
        emit SessionCreated(sid, msg.sender, adjudicator);
    }

    function commitRound(bytes32 sid, uint64 round, bytes32 c, bytes32 prev)
        external onlyCoordinator(sid)
    {
        Session storage s = sessions[sid];
        require(s.active, "paused");
        require(round == s.lastRound + 1, "out of order");
        require(prev == s.lastCommitment, "prev mismatch");
        Status st = rounds[sid][round].status;
        require(st == Status.NONE || st == Status.INVALIDATED, "occupied"); // recommit allowed
        rounds[sid][round] = Round(c, prev, uint64(block.number), Status.COMMITTED, 0, false, 0);
        s.lastRound = round; s.lastCommitment = c;
        emit RoundCommitted(sid, round, c);
    }

    /// Multiple bonded challenges per round (Issue 2): deduplicated by address and
    /// by evidence hash, bounded by MAX_CHALLENGES. A weak first challenge cannot
    /// block a distinct stronger one.
    function challenge(bytes32 sid, uint64 round, uint8 ctype, bytes32 evidenceHash)
        external payable
    {
        Session storage s = sessions[sid];
        Round storage r = rounds[sid][round];
        require(r.status == Status.COMMITTED || r.status == Status.CHALLENGED, "not challengeable");
        require(uint64(block.number) <= r.committedAt + s.challengeWindow, "window closed");
        require(msg.value == s.challengeBond, "bad bond");
        require(r.nChallenges < MAX_CHALLENGES, "queue full");
        require(!byAddr[sid][round][msg.sender], "dup challenger");
        require(!byEvidence[sid][round][evidenceHash], "dup evidence");
        byAddr[sid][round][msg.sender] = true;
        byEvidence[sid][round][evidenceHash] = true;
        challengeList[sid][round].push(Challenge(msg.sender, CType(ctype), evidenceHash,
            uint128(msg.value), false));
        r.nChallenges += 1;
        r.status = Status.CHALLENGED;
        emit Challenged(sid, round, msg.sender, ctype, evidenceHash);
    }

    function respond(bytes32 sid, uint64 round, bytes32 responseEvidence)
        external payable onlyCoordinator(sid)
    {
        Round storage r = rounds[sid][round];
        require(r.status == Status.CHALLENGED, "not challenged");
        require(!r.coordResponded, "already responded");
        require(uint64(block.number) <= r.committedAt + sessions[sid].challengeWindow
            + sessions[sid].responseWindow, "response window closed");
        require(msg.value == sessions[sid].responseBond, "bad response bond");
        r.coordResponded = true; r.coordBond = uint128(msg.value);
        emit Responded(sid, round, responseEvidence);
    }

    /// Adjudicator verdict (A-ADJ). upheldIndex = index of the winning challenge,
    /// or type(uint256).max for "all rejected". Upheld => round INVALIDATED and the
    /// chain pointer rolls back so a corrected round can be re-committed.
    function resolve(bytes32 sid, uint64 round, uint256 upheldIndex)
        external onlyAdjudicator(sid)
    {
        Session storage s = sessions[sid];
        Round storage r = rounds[sid][round];
        require(r.status == Status.CHALLENGED, "not challenged");
        Challenge[] storage cs = challengeList[sid][round];

        if (upheldIndex == type(uint256).max) {
            // all challenges frivolous: finalize, slash every challenger bond to coordinator
            uint256 pot = r.coordBond;
            for (uint256 i = 0; i < cs.length; i++) { pot += cs[i].bond; cs[i].resolved = true; }
            r.status = Status.FINALIZED;
            _pay(s.coordinator, pot);
            emit RoundFinalized(sid, round);
        } else {
            require(upheldIndex < cs.length, "bad index");
            // upheld: winner refunded + rewarded from coord bond + other challengers' bonds
            uint256 pot = r.coordBond;
            for (uint256 i = 0; i < cs.length; i++) {
                cs[i].resolved = true;
                if (i != upheldIndex) pot += cs[i].bond;   // other challengers slashed
            }
            _pay(cs[upheldIndex].challenger, cs[upheldIndex].bond + pot);
            r.status = Status.INVALIDATED;
            // roll back the chain pointer so the coordinator can re-commit round
            if (s.lastRound == round) { s.lastRound = round - 1; s.lastCommitment = r.prevCommitment; }
            emit RoundInvalidated(sid, round, upheldIndex);
        }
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

    function challengeCount(bytes32 sid, uint64 round) external view returns (uint256) {
        return challengeList[sid][round].length;
    }

    function _pay(address to, uint256 amt) internal {
        (bool ok, ) = payable(to).call{value: amt}("");
        require(ok, "transfer failed");
    }
}
