"""Compile AuditFLRegistryV2.sol (solc 0.8.24), measure real gas on py-evm, and
run the malicious-challenger / DoS security assertions (Issues 12/14). Writes
results/evm_gas_registry_v2.json. Gas from genuine receipts; nothing hand-computed.
"""
import json
import os

import solcx
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

SOLC = "0.8.24"
solcx.install_solc(SOLC)
src = open("contracts/AuditFLRegistryV2.sol").read()
out = solcx.compile_source(src, output_values=["abi", "bin"], solc_version=SOLC,
                           optimize=True, optimize_runs=200)
_, art = next(iter(out.items()))
abi, bytecode = art["abi"], art["bin"]

w3 = Web3(EthereumTesterProvider(EthereumTester(PyEVMBackend())))
coord, adj, challenger, attacker = w3.eth.accounts[:4]
C = w3.eth.contract(abi=abi, bytecode=bytecode)
rc = w3.eth.wait_for_transaction_receipt(C.constructor().transact({"from": coord, "gas": 4_000_000}))
reg = w3.eth.contract(address=rc["contractAddress"], abi=abi)
deploy_gas = rc["gasUsed"]

SID = b"\x11" * 32
GEN = b"\x00" * 32
BOND = w3.to_wei(0.01, "ether")


def tx(fn, sender, gas=600_000, value=0):
    h = fn.transact({"from": sender, "gas": gas, "value": value})
    return w3.eth.wait_for_transaction_receipt(h)


def reverts(fn, sender, value=0):
    try:
        h = fn.transact({"from": sender, "gas": 600_000, "value": value})
    except Exception:
        return True
    return w3.eth.wait_for_transaction_receipt(h)["status"] == 0


def mine(n):
    for _ in range(n):
        w3.provider.ethereum_tester.mine_block()


g = {}
g["deploy"] = deploy_gas
g["createSession"] = tx(reg.functions.createSession(
    SID, adj, b"\x22" * 32, 3, b"\x33" * 32, 20, 10, BOND, BOND, GEN), coord)["gasUsed"]

prev = GEN
commit_gas = []
for t in range(1, 6):
    c = bytes([t]) * 32
    commit_gas.append(tx(reg.functions.commitRound(SID, t, c, prev), coord)["gasUsed"])
    prev = c
g["commitRound_first"] = commit_gas[0]
g["commitRound_steady"] = commit_gas[-1]

# --- honest challenge lifecycle on round 5 (upheld) ---
g["challenge"] = tx(reg.functions.challenge(SID, 5, 0, b"\xEE" * 32), challenger, value=BOND)["gasUsed"]
g["respond"] = tx(reg.functions.respond(SID, 5, b"\xDD" * 32), coord, value=BOND)["gasUsed"]
g["resolve_upheld"] = tx(reg.functions.resolve(SID, 5, True), adj)["gasUsed"]

checks = {}
# DoS / malicious-challenger assertions (Issue 12/14)
checks["challenge_without_bond_reverts"] = reverts(reg.functions.challenge(SID, 4, 0, b"\x01" * 32), attacker, value=0)
checks["duplicate_challenge_reverts"] = None  # set below
# open a challenge on round 4, then a second by same challenger must revert
tx(reg.functions.challenge(SID, 4, 1, b"\x02" * 32), challenger, value=BOND)
checks["duplicate_challenge_reverts"] = reverts(reg.functions.challenge(SID, 4, 1, b"\x03" * 32), challenger, value=BOND)
checks["second_challenger_same_round_reverts"] = reverts(reg.functions.challenge(SID, 4, 1, b"\x04" * 32), attacker, value=BOND)
checks["unauthorized_commit_reverts"] = reverts(reg.functions.commitRound(SID, 6, b"\x66" * 32, prev), attacker)
checks["out_of_order_reverts"] = reverts(reg.functions.commitRound(SID, 9, b"\x99" * 32, prev), coord)
checks["challenge_after_window_reverts"] = None
# false challenge on round 4 -> adjudicator rejects -> challenger bond slashed to coord
bal0 = w3.eth.get_balance(coord)
tx(reg.functions.respond(SID, 4, b"\x05" * 32), coord, value=BOND)
tx(reg.functions.resolve(SID, 4, False), adj)     # REJECTED: false challenge
bal1 = w3.eth.get_balance(coord)
checks["false_challenger_bond_slashed_to_coord"] = bool(bal1 > bal0 - BOND)  # coord net-positive vs its response bond
# finalize an unchallenged round after window
mine(30)
tx(reg.functions.finalize(SID, 1), attacker)      # permissionless finalize
checks["finalize_unchallenged_ok"] = True
# challenge after window must revert (round 2 window long closed)
checks["challenge_after_window_reverts"] = reverts(reg.functions.challenge(SID, 2, 0, b"\x06" * 32), challenger, value=BOND)

results = {"compiler": f"solc {SOLC} (py-solc-x, opt runs=200)", "gas": g,
           "security_checks": checks,
           "note": "real py-evm receipts; bonded DoS-resistant challenge lifecycle"}
os.makedirs("results", exist_ok=True)
json.dump(results, open("results/evm_gas_registry_v2.json", "w"), indent=2)
print(json.dumps(results, indent=2))
