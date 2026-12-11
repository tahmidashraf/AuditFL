# AuditFL

Decision-level auditable aggregation for Byzantine-robust federated IoT intrusion detection.

Research code, smart contracts, tests and raw results for the manuscript

> M. T. A. Chowdhury, F. Ullah, *et al.* "AuditFL: Decision-Level Auditable Aggregation for Byzantine-Robust Federated IoT Intrusion Detection." Prepared for the *IEEE Internet of Things Journal*.

## Overview

Byzantine-robust aggregation rules (Krum, Multi-Krum, median, trimmed mean, Bulyan, FLTrust and others) protect a federated model from malicious clients, but they all trust the coordinator that runs them. AuditFL makes the coordinator's aggregation decision checkable.

1. Clients sign their updates with Ed25519 and receive signed receipts from the coordinator.
2. Updates are quantised to fixed point, and every aggregation rule is computed with deterministic integer kernels, so any party can recompute the result exactly.
3. Each round produces a 13-field commitment over the inputs, the decision (which clients were selected or weighted, and how) and the output, stored in an RFC 6962 Merkle tree. Only 32 bytes per round go on chain.
4. An independent auditor recomputes the round from the witness data and runs checks C1 to C10. A smart contract records sessions and rounds and supports challenges within a dispute window.

AuditFL audits the decision. It does not prove that clients trained honestly, and a coordinator that silently omits a client is caught only when the client holds a receipt.

## Results in brief

- **Detection of a cheating coordinator.** Up to ten deviation types (omission, duplication, altered updates, wrong weights, wrong selection, altered witness, wrong configuration, unrelated model, withheld payload and session replay) were injected into real federated rounds on four datasets (NSL-KDD, Edge-IIoTset, TON_IoT, CICIoT2023). All 2,160 deviations were detected, and none of the 240 honest rounds raised a false alarm (`results/*detection.json`).
- **Cost.** The final contract (`contracts/AuditFLRegistryV4.sol`) costs 129,986 gas per committed round at steady state and 1,814,702 gas to deploy, measured on py-evm (`results/evm_gas_registry_v4.json`). Fixed-point aggregation was statistically equivalent to floating point (TOST) for Multi-Krum and FLTrust, but not for FedAvg, where clipping changes the result (`results/v10_final.json`, `results/fp_mse.json`).
- **Robustness (10 seeds).** Rankings of the aggregation rules depend on the dataset. FLTrust was the most consistent rule on NSL-KDD and UNSW-NB15 but collapsed on the TON_IoT binary task. Binary Edge-IIoTset is trivially separable (a depth-1 tree reaches F1 = 1.0), so it is used only for the audit-layer experiments. Bulyan is reported only where it is defined (n ≥ 4f + 3).

## Repository layout

```
src/
  aggregators.py, quant_agg.py   float and fixed-point integer aggregation rules
  merkle.py                      RFC 6962 Merkle tree with domain separation
  keys.py                        Ed25519 signed updates and coordinator receipts
  roundrecord.py                 round commitment C_t
  audit.py                       independent auditor, checks C1-C10
  malicious_coordinator.py       deviation harness E1-E11, E15
  fl3.py, fl3_multi.py, fl_audited.py    audited federated training loops (PyTorch)
  data*.py                       loaders for NSL-KDD, UNSW-NB15, Edge-IIoTset, TON_IoT, CICIoT2023
contracts/          AuditFLRegistry V1-V4 (V4 is final: attempt-indexed rounds) and the earlier anchor
tests/              122 unit tests (Merkle, quantisation, rounding, overflow, signatures, Bulyan,
                    determinism, audit detection, audited FL loop)
run10.py, aggregate10.py, gen_tables10.py     10-seed robustness matrix, statistics and tables
run_*detection.py   coordinator-deviation detection per dataset
run_edge*.py, run_toniot*.py, run_multi.py    additional datasets and multiclass experiments
bench_*.py          overhead, memory, scaling and fixed-point error benchmarks
evm_gas_registry*.py    compile each contract version and measure gas on py-evm
verify_contract_smt.py  SMT (z3) checks of contract properties
results/            raw JSON results and logs of every experiment
```

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q tests      # 122 tests, a few seconds
```

## Data

Datasets are not included. `python download_data.py` fetches NSL-KDD and UNSW-NB15 into `data/`. Edge-IIoTset, TON_IoT (`Train_Test_Network.csv`) and CICIoT2023 must be downloaded from their publishers and placed in `data/` under the paths used in `src/data_*.py`.

## Reproducing

```bash
python run10.py              # 10-seed robustness matrix (long; resumable)
python aggregate10.py        # bootstrap CIs, Holm-corrected Wilcoxon, Cliff's delta, TOST
python gen_tables10.py       # tables in paper_tables_v10/
python run_detection.py      # NSL-KDD coordinator-deviation detection
python run_edge_detection.py; python run_toniot_detection.py; python run_ciciot_detection.py
python evm_gas_registry_v4.py
mkdir -p tables figures
python gen_detection_v2.py   # detection and gas tables in tables/
python make_plots.py         # figures in figures/plots/
```

## Citation

The citation will be updated once the paper is published.

```bibtex
@misc{chowdhury2026auditfl,
  author = {Chowdhury, Md. Tahmid Ashraf and Ullah, Fasee},
  title  = {AuditFL: Decision-Level Auditable Aggregation for Byzantine-Robust Federated IoT Intrusion Detection},
  year   = {2026},
  url    = {https://github.com/tahmidashraf/AuditFL}
}
```

## License

The code is released under the [MIT License](LICENSE).

## Contact

Md. Tahmid Ashraf Chowdhury, Department of Computing, Universiti Teknologi PETRONAS, Malaysia.
