# `mindie_agent/sim/prediction` — Physical Backend, Sharding & Discrete-Event Runtime

Inherits [`sim/AGENTS.md`](../AGENTS.md) and [`ir/AGENTS.md`](../ir/AGENTS.md). Owns the physical execution backend behind `DAG-FE-WALL`: `CanonicalOriginSpine`, SSA assembly helpers, forward SPMD sharding and 4-tier collectives, 22 governed operator families, per-die memory/cache accounting, discrete-event `Engine` timing, and serving/disaggregated schedulers.

## Deeper Subtree Charters
- **[`operators/AGENTS.md`](operators/AGENTS.md)**: 22 Ascend operator families (65 modules), CANN ABI binding, `OwnerScheduleSpec`, and `SourceRef` provenance.
- **[`runtime/AGENTS.md`](runtime/AGENTS.md)**: Bounded-window discrete-event `Engine`, directional L2 sector residency, and C11 `engine-arena/2` parity.

## Backend Boundaries & Compiler Contracts
- **`DAG-FE-WALL` & Clean-Sheet Dataflow**: `prediction/**` MUST NEVER import `mindie_agent.sim.frontend` (enforced statically by `check_sim_hub_dag.py`). It consumes verified [`LogicalModelGraph`](../ir/logical_graph.py) / `VerifiedLogicalProgram` (from `sim/frontend/` + `catalog/obligation_deriver.py` + `ir/conservation.py`) through `CanonicalOriginSpine` -> `ir/affine_legalize.py` + `hub/abi/` + `hub/lowering/` -> `operators/` + `execution/` (`leaf_replay.py`, `matrix_replay.py`, `operator_replay.py`) -> `runtime/` (`Engine` / C11 ABI v2) -> `EvaluatedOriginReceipt` -> `capacity/`, `scheduler/`, `disaggregated/`, `pd_connector/`, `offload/`.
- **Four Orthogonal Tensor Geometries & Unified `DTypeCode` (`AG024`, `AG025`, `AG027`)**: Preserve [`ir/tensor_geometry.py`](../ir/tensor_geometry.py) (`LogicalTensorGeom`, `AllocatedStorageGeom`, `AbiPhysicalViewGeom`, `StepAccessFootprint`) and `DTypeCode` exclusively (zero bare `Slot.of("<dtype>")`). Never hand-stitch parallel shape fields, read pre-baked cost scalars inside `hub/lowering/` or `operators/`, or revive deleted `prediction/frontend/` or `prediction/body_defaults.py` shells.
- **Single Affine Legalization & Complete Contracts (`AG023`, `AG026`, `AG027`)**: Route view/slice/transpose/cast/copy transitions through `AffinePortRealization` + [`affine_legalize.py`](../ir/affine_legalize.py) and def-use SSA rewrites. Register physical leaf descriptors in [`hub/leaf_registry.py`](../hub/leaf_registry.py) (`_DEFAULT_DESCRIPTORS`); declare complete `OpPortContract`, `NativeCallDeclaration`, and `OpAlgebraicSemantics` without synthetic/portless ops or untyped config bags.
- **Forward SPMD Sharding & Unified 4-Tier Collectives**: Bind sharding axes via `AxisPartition` / `TensorShardingSpec` (`derive_reshard`, `sharding/ports_helpers.py`, `sharding/ports_projection.py`, `semantic_regions.py`) and route all `SIO`/`HCCS`/`SuperPoD`/`RoCE` collectives (`collectives/directed_obligations.py`, `collectives/moe_transport.py`) and MC2 overlap through one shared Fabric/Port physics core (ordered `rail_id`, zero duplicated link/hop models).
- **Per-Die Memory & Ordered Launch Parity**: Preserve deterministic Stage-1 `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, `allocation_digest`) and explicit deployment roles (`colocated`, `prefill`, `decode`, `pd_prefill`, `pd_decode`, `pd_disaggregated`). Verify exact ordered launch parity ([`audit_stage_e_launch_parity.py`](../../../scripts/dev/audit_stage_e_launch_parity.py)) before accepting timing results; never tune constants against business traces.

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 -m pytest -q tests/sim/prediction tests/sim/runtime
```
