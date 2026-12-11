"""Compile AuditFLRegistryV4.sol, measure gas on py-evm, and verify the
attempt-indexed history (Issue 4): an invalidated attempt AND its corrected
re-commit BOTH remain on-chain, with exactly one canonical finalized attempt per
logical round. Writes results/evm_gas_registry_v4.json.
"""
import json
import os

import solcx
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

SOLC = "0.8.24"; solcx.install_solc(SOLC)
src = open("contracts/AuditFLRegistryV4.sol").read()
art = next(iter(solcx.compile_source(src, output_values=["abi", "bin"], solc_version=SOLC,
                                     optimize=True, optimize_runs=200).values()))
abi, bytecode = art["abi"], art["bin"]
w3 = Web3(EthereumTesterProvider(EthereumTester(PyEVMBackend())))
coord, adj, c1, c2 = w3.eth.accounts[:4]
rc = w3.eth.wait_for_transaction_receipt(
    w3.eth.contract(abi=abi, bytecode=bytecode).constructor().transact({"from": coord, "gas": 6_000_000}))
reg = w3.eth.contract(address=rc["contractAddress"], abi=abi); deploy = rc["gasUsed"]
SID = b"\x11"*32; GEN = b"\x00"*32; BOND = w3.to_wei(0.01, "ether")
NONE = (1 << 256) - 1


def tx(fn, s, v=0, g=700_000): return w3.eth.wait_for_transaction_receipt(fn.transact({"from": s, "gas": g, "value": v}))
def rev(fn, s, v=0):
    try: h = fn.transact({"from": s, "gas": 700_000, "value": v})
    except Exception: return True
    return w3.eth.wait_for_transaction_receipt(h)["status"] == 0
def mine(n):
    for _ in range(n): w3.provider.ethereum_tester.mine_block()


g = {"deploy": deploy}
g["createSession"] = tx(reg.functions.createSession(SID, adj, b"\x22"*32, 3, b"\x33"*32, 50, 20, BOND, BOND, GEN), coord)["gasUsed"]
prev = GEN
for t in range(1, 5):
    c = bytes([t])*32; g["commitRound_steady"] = tx(reg.functions.commitRound(SID, t, c, prev), coord)["gasUsed"]; prev = c
# round 5, attempt 0: challenge -> upheld -> invalidated (attempt 0 stays on-chain)
tx(reg.functions.commitRound(SID, 5, b"\x50"*32, b"\x04"*32), coord)
g["challenge"] = tx(reg.functions.challenge(SID, 5, 1, b"\xE1"*32), c1, v=BOND)["gasUsed"]
tx(reg.functions.respond(SID, 5, b"\xDD"*32), coord, v=BOND)
tx(reg.functions.resolve(SID, 5, 0), adj)                       # uphold attempt 0 -> INVALIDATED

checks = {}
# attempt 0 preserved on-chain as INVALIDATED
a0 = reg.functions.attempts(SID, 5, 0).call()
checks["attempt0_preserved_invalidated"] = (a0[0] == b"\x50"*32 and a0[3] == 4)   # commitment kept, status INVALIDATED(4)
# chain pointer rolled back so round 5 can be re-committed as attempt 1
tx(reg.functions.commitRound(SID, 5, b"\x51"*32, b"\x04"*32), coord)
checks["attempt_count_is_2"] = (reg.functions.attemptCount(SID, 5).call() == 2)
a1 = reg.functions.attempts(SID, 5, 1).call()
checks["attempt1_committed"] = (a1[0] == b"\x51"*32 and a1[3] == 1)               # new attempt COMMITTED
# finalize attempt 1 -> it becomes the unique canonical attempt
mine(60)
tx(reg.functions.finalize(SID, 5), c2)
checks["canonical_attempt_is_1"] = (reg.functions.canonicalAttempt(SID, 5).call() == 1)
checks["both_attempts_on_chain"] = (reg.functions.attempts(SID, 5, 0).call()[0] == b"\x50"*32
                                    and reg.functions.attempts(SID, 5, 1).call()[0] == b"\x51"*32)
# security controls still hold
checks["unauthorized_commit_reverts"] = rev(reg.functions.commitRound(SID, 6, b"\x66"*32, b"\x51"*32), c1)
checks["out_of_order_reverts"] = rev(reg.functions.commitRound(SID, 9, b"\x99"*32, b"\x51"*32), coord)

results = {"compiler": f"solc {SOLC}", "gas": g, "security_checks": checks,
           "note": "attempt-indexed history: invalidated + corrected attempts both on-chain; one canonical finalized attempt"}
os.makedirs("results", exist_ok=True)
json.dump(results, open("results/evm_gas_registry_v4.json", "w"), indent=2)
print(json.dumps(results, indent=2)); print("\nALL PASS:", all(checks.values()))
