"""RFC 6962-style Merkle tree (Certificate Transparency construction).

Replaces the previous tree, which (a) duplicated the last node at odd levels --
the CVE-2012-2459 pattern under which {A,B,C} and {A,B,C,C} share a root, making
the commitment ambiguous about duplicate submissions -- and (b) hashed leaves
and interior nodes with no domain separation.

Here:
  leaf hash     = SHA-256(0x00 || leaf_bytes)
  interior hash = SHA-256(0x01 || left || right)
  odd node      = promoted (split at the largest power of two < n), never duplicated.

Inclusion proofs and verification follow RFC 9162 section 2.1.3.
"""
import hashlib


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def leaf_hash(leaf: bytes) -> bytes:
    return _h(b"\x00" + leaf)


def _node(left: bytes, right: bytes) -> bytes:
    return _h(b"\x01" + left + right)


def _split(n: int) -> int:
    """Largest power of two strictly less than n (n >= 2)."""
    k = 1
    while k * 2 < n:
        k *= 2
    return k


def merkle_root(leaves) -> bytes:
    """Root over the ordered list of raw leaf byte-strings."""
    n = len(leaves)
    if n == 0:
        return _h(b"")          # MTH of the empty list, as in RFC 6962
    if n == 1:
        return leaf_hash(leaves[0])
    k = _split(n)
    return _node(merkle_root(leaves[:k]), merkle_root(leaves[k:]))


def inclusion_proof(index: int, leaves) -> list:
    """Audit path (list of sibling subtree hashes) for leaves[index]."""
    n = len(leaves)
    if not (0 <= index < n):
        raise IndexError(index)
    if n == 1:
        return []
    k = _split(n)
    if index < k:
        return inclusion_proof(index, leaves[:k]) + [merkle_root(leaves[k:])]
    return inclusion_proof(index - k, leaves[k:]) + [merkle_root(leaves[:k])]


def verify_inclusion(leaf: bytes, index: int, tree_size: int,
                     proof: list, root: bytes) -> bool:
    """RFC 9162 verification: recompute the root from a leaf and its path."""
    if index >= tree_size or tree_size < 1:
        return False
    fn, sn = index, tree_size - 1
    r = leaf_hash(leaf)
    for p in proof:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = _node(p, r)
            if not fn & 1:
                while fn & 1 == 0 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = _node(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root
