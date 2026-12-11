"""Ed25519 client/coordinator keys, signed updates, and signed receipts.

Message encodings are fixed-width and domain-separated so a signature is bound
to exactly one (session, round, model, payload) context -- replay into another
round, session, or chain fails verification.
"""
import hashlib
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)
from cryptography.exceptions import InvalidSignature

DS_UPDATE = b"AUDITFL-v1|update|"
DS_RECEIPT = b"AUDITFL-v1|receipt|"
ACCEPT, REJECT = 1, 0


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def _u64(x: int) -> bytes:
    return int(x).to_bytes(8, "big")


class KeyPair:
    def __init__(self):
        self._sk = Ed25519PrivateKey.generate()
        self.pk = self._sk.public_key().public_bytes_raw()

    def sign(self, msg: bytes) -> bytes:
        return self._sk.sign(msg)


def verify(pk: bytes, msg: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(pk).verify(sig, msg)
        return True
    except InvalidSignature:
        return False


# ---------------- signed update ----------------
def update_msg(session_id: bytes, rnd: int, model_hash: bytes,
               client_id: int, uq_hash: bytes, count: int) -> bytes:
    return (DS_UPDATE + session_id + _u64(rnd) + model_hash
            + _u64(client_id) + uq_hash + _u64(count))


def sign_update(kp: KeyPair, session_id: bytes, rnd: int, model_hash: bytes,
                client_id: int, uq: bytes, count: int):
    uq_hash = sha256(uq)
    sig = kp.sign(update_msg(session_id, rnd, model_hash, client_id, uq_hash, count))
    return {"client_id": client_id, "uq_hash": uq_hash, "count": count, "sig": sig}


def verify_update(pk: bytes, session_id: bytes, rnd: int, model_hash: bytes,
                  su: dict) -> bool:
    return verify(pk, update_msg(session_id, rnd, model_hash,
                                 su["client_id"], su["uq_hash"], su["count"]),
                  su["sig"])


# ---------------- signed receipt (omission-challenge evidence) ----------------
def receipt_msg(session_id: bytes, rnd: int, client_id: int,
                uq_hash: bytes, status: int) -> bytes:
    return (DS_RECEIPT + session_id + _u64(rnd) + _u64(client_id)
            + uq_hash + bytes([status]))


def sign_receipt(coord_kp: KeyPair, session_id: bytes, rnd: int,
                 client_id: int, uq_hash: bytes, status: int = ACCEPT):
    sig = coord_kp.sign(receipt_msg(session_id, rnd, client_id, uq_hash, status))
    return {"client_id": client_id, "uq_hash": uq_hash, "status": status, "sig": sig}


def verify_receipt(coord_pk: bytes, session_id: bytes, rnd: int, r: dict) -> bool:
    return verify(coord_pk, receipt_msg(session_id, rnd, r["client_id"],
                                        r["uq_hash"], r["status"]), r["sig"])
