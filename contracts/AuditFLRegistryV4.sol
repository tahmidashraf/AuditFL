// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title AuditFLRegistryV4
/// @notice Adds ATTEMPT-INDEXED rounds so that invalidation preserves genuine
///         append-only history (V3 overwrote a mapping entry on re-commit, which
///         conflicted with the non-equivocation claim: the chain history still
///         held the invalidated attempt's commitment and events). In V4 each
///         (session, round) may have multiple attempts (s,t,a); at most one is
///         CANONICAL and FINALIZED, while all prior attempts remain auditable.
///         Non-equivocation is therefore stated correctly: at most one canonical
///         finalized attempt per logical round, not "one commitment ever."
///
/// Also keeps the V3 multi-challenge, DoS-resistant lifecycle and the
/// adjudicator-set verdict (assumption A-ADJ; the EVM does not recompute the
/// aggregators).
contract AuditFLRegistryV4 {
    enum Status { NONE, COMMITTED, CHALLENGED, FINALIZED, INVALIDATED }
    enum CType  { OMISSION, CORRECTNESS, AVAILABILITY }
    uint8 public constant MAX_CHALLENGES = 8;
    uint256 constant NONE_ATTEMPT = type(uint256).max;

    struct Session {
        address coordinator; address adjudicator;
        bytes32 participantRoot; bytes32 aggregatorConfigHash; uint16 aggregatorId;
        uint64 challengeWindow; uint64 responseWindow;
        uint128 challengeBond; uint128 responseBond;
        uint64 lastRound; bytes32 lastCommitment; bool active;
    }
    struct Attempt {
        bytes32 commitment; bytes32 prevCommitment; uint64 committedAt;
        Status status; uint8 nChallenges; bool coordResponded; uint128 coordBond;
    }
    struct Challenge {
        address challenger; CType ctype; bytes32 evidenceHash; uint128 bond; bool resolved;
    }

    mapping(bytes32 => Session) public sessions;
    // (sid, round, attempt) -> Attempt ; history is never overwritten
    mapping(bytes32 => mapping(uint64 => mapping(uint256 => Attempt))) public attempts;
    mapping(bytes32 => mapping(uint64 => uint256)) public attemptCount;      // how many attempts exist
    mapping(bytes32 => mapping(uint64 => uint256)) public canonicalAttempt;  // finalized attempt, or NONE_ATTEMPT
    mapping(bytes32 => mapping(uint64 => mapping(uint256 => Challenge[]))) public challengeList;
    mapping(bytes32 => mapping(uint64 => mapping(uint256 => mapping(address => bool)))) public byAddr;
    mapping(bytes32 => mapping(uint64 => mapping(uint256 => mapping(bytes32 => bool)))) public byEvidence;

    event SessionCreated(bytes32 indexed sid, address indexed coordinator, address adjudicator);
    event RoundCommitted(bytes32 indexed sid, uint64 indexed round, uint256 attempt, bytes32 c);
    event Challenged(bytes32 indexed sid, uint64 indexed round, uint256 attempt, address indexed challenger, uint8 ctype, bytes32 ev);
    event Responded(bytes32 indexed sid, uint64 indexed round, uint256 attempt, bytes32 ev);
    event RoundInvalidated(bytes32 indexed sid, uint64 indexed round, uint256 attempt, uint256 upheldIndex);
    event RoundFinalized(bytes32 indexed sid, uint64 indexed round, uint256 attempt);

    modifier onlyCoordinator(bytes32 sid){ require(msg.sender==sessions[sid].coordinator,"unauthorized"); _; }
    modifier onlyAdjudicator(bytes32 sid){ require(msg.sender==sessions[sid].adjudicator,"not adjudicator"); _; }

    function createSession(bytes32 sid,address adjudicator,bytes32 participantRoot,uint16 aggId,
        bytes32 cfgHash,uint64 window,uint64 respWindow,uint128 cBond,uint128 rBond,bytes32 genesis) external {
        require(sessions[sid].coordinator==address(0),"session exists");
        sessions[sid]=Session(msg.sender,adjudicator,participantRoot,cfgHash,aggId,window,respWindow,cBond,rBond,0,genesis,true);
        emit SessionCreated(sid,msg.sender,adjudicator);
    }

    /// Commit a new ATTEMPT for round = lastRound+1. On the first attempt of a
    /// round attempt==0; after an invalidation of the same logical round the
    /// coordinator commits attempt+1 (prior attempts stay on-chain, INVALIDATED).
    function commitRound(bytes32 sid,uint64 round,bytes32 c,bytes32 prev) external onlyCoordinator(sid){
        Session storage s=sessions[sid];
        require(s.active,"paused");
        require(round==s.lastRound+1,"out of order");
        require(prev==s.lastCommitment,"prev mismatch");
        uint256 a=attemptCount[sid][round];                 // next attempt index (append-only)
        require(a==0 || attempts[sid][round][a-1].status==Status.INVALIDATED,"round occupied");
        attempts[sid][round][a]=Attempt(c,prev,uint64(block.number),Status.COMMITTED,0,false,0);
        attemptCount[sid][round]=a+1;
        s.lastRound=round; s.lastCommitment=c;
        emit RoundCommitted(sid,round,a,c);
    }

    function _cur(bytes32 sid,uint64 round) internal view returns(uint256){
        uint256 a=attemptCount[sid][round]; require(a>0,"no attempt"); return a-1;
    }

    function challenge(bytes32 sid,uint64 round,uint8 ctype,bytes32 ev) external payable {
        Session storage s=sessions[sid]; uint256 a=_cur(sid,round);
        Attempt storage r=attempts[sid][round][a];
        require(r.status==Status.COMMITTED||r.status==Status.CHALLENGED,"not challengeable");
        require(uint64(block.number)<=r.committedAt+s.challengeWindow,"window closed");
        require(msg.value==s.challengeBond,"bad bond");
        require(r.nChallenges<MAX_CHALLENGES,"queue full");
        require(!byAddr[sid][round][a][msg.sender],"dup challenger");
        require(!byEvidence[sid][round][a][ev],"dup evidence");
        byAddr[sid][round][a][msg.sender]=true; byEvidence[sid][round][a][ev]=true;
        challengeList[sid][round][a].push(Challenge(msg.sender,CType(ctype),ev,uint128(msg.value),false));
        r.nChallenges+=1; r.status=Status.CHALLENGED;
        emit Challenged(sid,round,a,msg.sender,ctype,ev);
    }

    function respond(bytes32 sid,uint64 round,bytes32 ev) external payable onlyCoordinator(sid){
        uint256 a=_cur(sid,round); Attempt storage r=attempts[sid][round][a];
        require(r.status==Status.CHALLENGED,"not challenged");
        require(!r.coordResponded,"already responded");
        require(uint64(block.number)<=r.committedAt+sessions[sid].challengeWindow+sessions[sid].responseWindow,"resp window closed");
        require(msg.value==sessions[sid].responseBond,"bad response bond");
        r.coordResponded=true; r.coordBond=uint128(msg.value);
        emit Responded(sid,round,a,ev);
    }

    function resolve(bytes32 sid,uint64 round,uint256 upheldIndex) external onlyAdjudicator(sid){
        Session storage s=sessions[sid]; uint256 a=_cur(sid,round);
        Attempt storage r=attempts[sid][round][a];
        require(r.status==Status.CHALLENGED,"not challenged");
        Challenge[] storage cs=challengeList[sid][round][a];
        if(upheldIndex==NONE_ATTEMPT){
            uint256 pot=r.coordBond;
            for(uint256 i=0;i<cs.length;i++){pot+=cs[i].bond;cs[i].resolved=true;}
            r.status=Status.FINALIZED; canonicalAttempt[sid][round]=a;
            _pay(s.coordinator,pot); emit RoundFinalized(sid,round,a);
        } else {
            require(upheldIndex<cs.length,"bad index");
            uint256 pot=r.coordBond;
            for(uint256 i=0;i<cs.length;i++){cs[i].resolved=true; if(i!=upheldIndex) pot+=cs[i].bond;}
            _pay(cs[upheldIndex].challenger,cs[upheldIndex].bond+pot);
            r.status=Status.INVALIDATED;                    // attempt stays on-chain, auditable
            if(s.lastRound==round){s.lastRound=round-1; s.lastCommitment=r.prevCommitment;}
            emit RoundInvalidated(sid,round,a,upheldIndex);
        }
    }

    function finalize(bytes32 sid,uint64 round) external {
        uint256 a=_cur(sid,round); Attempt storage r=attempts[sid][round][a];
        require(r.status==Status.COMMITTED,"not finalizable");
        require(uint64(block.number)>r.committedAt+sessions[sid].challengeWindow,"window open");
        r.status=Status.FINALIZED; canonicalAttempt[sid][round]=a;
        emit RoundFinalized(sid,round,a);
    }

    function pauseSession(bytes32 sid) external onlyAdjudicator(sid){ sessions[sid].active=false; }
    function challengeCount(bytes32 sid,uint64 round,uint256 attempt) external view returns(uint256){
        return challengeList[sid][round][attempt].length;
    }
    function _pay(address to,uint256 amt) internal { (bool ok,)=payable(to).call{value:amt}(""); require(ok,"transfer failed"); }
}
