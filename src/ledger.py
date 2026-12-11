"""Append-only Merkle-anchored audit ledger (simulates on-chain logging cost)."""
import hashlib, time, numpy as np

def H(b): return hashlib.sha256(b).digest()

def merkle_root(leaves):
    if not leaves: return H(b"")
    lvl=[H(l) for l in leaves]
    while len(lvl)>1:
        if len(lvl)%2: lvl.append(lvl[-1])
        lvl=[H(lvl[i]+lvl[i+1]) for i in range(0,len(lvl),2)]
    return lvl[0]

class AuditLedger:
    """Each round commits one 32-byte Merkle root chained to the previous block.
       Tracks compute time and storage so overhead can be reported honestly."""
    def __init__(self):
        self.chain=[]; self.prev=H(b"genesis")
        self.total_hash_time=0.0; self.total_leaf_bytes=0
    def commit_round(self, t, client_ids, update_vecs, trust, rep, weights):
        t0=time.perf_counter(); leaves=[]
        for cid,u,ts,rp,w in zip(client_ids,update_vecs,trust,rep,weights):
            leaf=(f"{t}|{cid}|".encode()+H(u.tobytes())
                  +f"|{ts:.6f}|{rp:.6f}|{w:.6f}".encode())
            leaves.append(leaf); self.total_leaf_bytes+=len(leaf)
        root=merkle_root(leaves)
        block_hash=H(self.prev+root+str(t).encode())
        self.chain.append(dict(round=t,root=root.hex(),prev=self.prev.hex()))
        self.prev=block_hash
        self.total_hash_time+=time.perf_counter()-t0
        return root.hex()
    def overhead(self):
        return dict(blocks=len(self.chain),
                    onchain_bytes=len(self.chain)*32,         # one 32B root per round
                    offchain_leaf_bytes=self.total_leaf_bytes,
                    total_hash_time_s=self.total_hash_time)
