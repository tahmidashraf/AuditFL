// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title BRACEAudit
/// @notice Append-only on-chain anchor for the BRACE audit ledger. Each FL
///         round, the coordinator commits the 32-byte Merkle root of that
///         round's per-client (trust, reputation, weight) decision. Storing
///         each root in a fresh slot makes the ledger append-only; the event
///         lets off-chain verifiers index roots and check Merkle inclusion
///         proofs for any client/round. The measured steady-state cost is
///         ~49.3k gas/round on an EVM chain (see results/evm_gas.json), so the
///         on-chain footprint is independent of the number of clients K.
contract BRACEAudit {
    uint256 public round;                 // slot 0: round counter
    mapping(uint256 => bytes32) public roots; // round => Merkle root

    event RootCommitted(bytes32 indexed root, uint256 round);

    function commitRoot(bytes32 root) external {
        uint256 r = round + 1;
        round = r;
        roots[r] = root;                  // append-only write (new slot each round)
        emit RootCommitted(root, r);
    }
}
