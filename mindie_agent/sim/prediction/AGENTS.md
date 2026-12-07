# `mindie_agent/sim/prediction` — Unified Causal Prediction Spine

Inherits [`sim/AGENTS.md`](../AGENTS.md). Owns the 329K-line `CanonicalOriginSpine` lowering frozen scenarios through tensor sharding, 4-tier interconnect collectives, operator lowering, discrete-event timing, per-die memory accounting, and SLA/PD scheduling.

## Deeper Subtree Charters
- **[`operators/AGENTS.md`](operators/AGENTS.md)**: 20+ Ascend operator families, CANN ABI binding, `OwnerScheduleSpec`, and `SourceRef` provenance.
- **[`runtime/AGENTS.md`](runtime/AGENTS.md)**: Bounded-window discrete-event `Engine`, L2 sector residency, and C11 `engine-arena/2` parity.

## Spine & Subsystem Contracts
- **Single Prediction Spine**: Route `report`, `solve`, `export`, `matrix`, and optimization-ladder evaluations through `CanonicalOriginSpine` (`frontend/` -> `program/` -> `sharding/` & `collectives/` -> `operators/` & `execution/` -> `runtime/` -> `capacity/`, `scheduler/`, `disaggregated/`, `pd_connector/`, `offload/`).
- **Leaf Registry (`AG015-B`)**: Register typed physical descriptors in [`hub/leaf_registry.py`](../hub/leaf_registry.py) (`_DEFAULT_DESCRIPTORS`). Keep logical `OpSpec` builders in `frontend/`.
- **Exact Quotient-Remainder Sharding & 4-Tier Collectives**: Bind sharding axes to logical tensor dimensions via `AxisPartition` / `TensorShardingSpec` (`derive_reshard` quotient-remainder intersections) and model `SIO`, `HCCS`, `SuperPoD`, and `RoCE` collectives (`collectives/`) with ordered rank rails (`rail_id`) and physical transfer receipts.
- **Per-Die Resident Memory Ledger & Explicit Deployment Modes**: Compute deterministic `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, `allocation_digest`) prior to grid sweeps, and preserve explicit deployment contracts (`colocated`, `pd_disaggregated`, `pd_prefill`, `pd_decode`).

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 -m pytest -q tests/sim/prediction tests/sim/runtime
```
