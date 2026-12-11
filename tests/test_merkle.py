"""RFC 6962 tree: exhaustive inclusion proofs + malleability regressions."""
import pytest

from src import merkle


def _leaves(n):
    return [f"leaf-{i}".encode() for i in range(n)]


@pytest.mark.parametrize("n", list(range(1, 34)))
def test_inclusion_all_indices(n):
    L = _leaves(n)
    root = merkle.merkle_root(L)
    for i in range(n):
        proof = merkle.inclusion_proof(i, L)
        assert merkle.verify_inclusion(L[i], i, n, proof, root), (n, i)


def test_wrong_leaf_rejected():
    L = _leaves(8)
    root = merkle.merkle_root(L)
    proof = merkle.inclusion_proof(3, L)
    assert not merkle.verify_inclusion(b"forged", 3, 8, proof, root)
    assert not merkle.verify_inclusion(L[3], 4, 8, proof, root)


def test_duplicate_leaf_changes_root():
    """Regression for the CVE-2012-2459 pattern: with the old duplicate-padding
    tree, {A,B,C} and {A,B,C,C} shared a root, so the commitment was ambiguous
    about duplicate submissions. The RFC 6962 construction must distinguish them."""
    L3 = [b"A", b"B", b"C"]
    L4 = [b"A", b"B", b"C", b"C"]
    assert merkle.merkle_root(L3) != merkle.merkle_root(L4)


def test_leaf_interior_domain_separation():
    """A 64-byte leaf equal to the concatenation of two child hashes must not
    collide with the interior node above those children."""
    a, b = merkle.leaf_hash(b"A"), merkle.leaf_hash(b"B")
    interior = merkle.merkle_root([b"A", b"B"])
    fake_leaf_root = merkle.merkle_root([a + b])
    assert interior != fake_leaf_root


def test_order_sensitivity():
    assert merkle.merkle_root([b"A", b"B"]) != merkle.merkle_root([b"B", b"A"])
