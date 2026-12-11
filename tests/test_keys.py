"""Signature binding: updates and receipts are bound to session, round, model."""
import numpy as np

from src import keys

S1, S2 = b"\x01" * 32, b"\x02" * 32
MH1, MH2 = b"\x03" * 32, b"\x04" * 32


def test_update_sign_verify_roundtrip():
    kp = keys.KeyPair()
    su = keys.sign_update(kp, S1, 5, MH1, 7, b"payload-bytes", 123)
    assert keys.verify_update(kp.pk, S1, 5, MH1, su)


def test_update_signature_bound_to_context():
    kp = keys.KeyPair()
    su = keys.sign_update(kp, S1, 5, MH1, 7, b"payload-bytes", 123)
    assert not keys.verify_update(kp.pk, S2, 5, MH1, su)     # other session
    assert not keys.verify_update(kp.pk, S1, 6, MH1, su)     # other round
    assert not keys.verify_update(kp.pk, S1, 5, MH2, su)     # other model
    other = keys.KeyPair()
    assert not keys.verify_update(other.pk, S1, 5, MH1, su)  # other key


def test_receipt_sign_verify_and_binding():
    coord = keys.KeyPair()
    r = keys.sign_receipt(coord, S1, 5, 7, b"\x05" * 32)
    assert keys.verify_receipt(coord.pk, S1, 5, r)
    assert not keys.verify_receipt(coord.pk, S1, 6, r)
    assert not keys.verify_receipt(coord.pk, S2, 5, r)
    r2 = dict(r); r2["status"] = keys.REJECT
    assert not keys.verify_receipt(coord.pk, S1, 5, r2)      # status is signed
