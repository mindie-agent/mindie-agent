# `mindie_agent/sim/prediction` — Unified Planning Compiler & Causal Prediction Spine

Inherits [`sim/AGENTS.md`](../AGENTS.md) and [`ir/AGENTS.md`](../ir/AGENTS.md). Owns `CanonicalOriginSpine`, lowering frozen scenarios through SSA logical graph construction, affine legalization, SPMD sharding and 4-tier collectives, ABI lowering, discrete-event timing, per-die memory accounting, and `optimization/` / SLA / PD search.

## Deeper Subtree Charters
- **[`operators/AGENTS.md`](operators/AGENTS.md)**: 20+ Ascend operator families, CANN ABI binding, `OwnerScheduleSpec`, and `SourceRef` provenance.
- **[`runtime/AGENTS.md`](runtime/AGENTS.md)**: Bounded-window discrete-event `Engine`, L2 sector residency, and C11 `engine-arena/2` parity.

## Spine & Compiler Contracts
- **Single Typed Dataflow**: Route `report`, `solve`, `export`, `matrix`, and `optimization/` evaluations through `CanonicalOriginSpine`: `SealedStackState` -> `ResolvedFeaturePlan` (+ Stage 1 `ResidentMemoryReceipt`) -> `VerifiedLogicalProgram` (`frontend/` + `program/` + `sharding/`/`collectives/` from `ResolvedFeaturePlan` + dynamic `StepRequest`/`RequestView`/`SpeculativeContract`) -> `PhysicalKernelPlan` (`AffineLegalize` + SSA rewrites + `hub/abi_resolver.py` + `hub/lowering.py`) -> `LeafExecutionProgram` (`operators/` + `execution/`) -> `EvaluatedOriginReceipt` (`runtime/` -> `capacity/`, `scheduler/`, `disaggregated/`, `pd_connector/`, `offload/`).
- **SSA Frontend Construction & `OpSpec` Retirement**: New and migrated builders in `frontend/` MUST pass typed SSA `TensorValue` handles (`Value -> Node -> Value` with pure `infer_outputs` rules and explicit multi-output `(payload, scale)` ports) targeting [`LogicalOpNode`](../ir/logical_graph.py), retiring legacy 41-field `OpSpec`. Never hand-stitch parallel shape fields (`semantic/local/padded/launch/input/output_shape`), and never add new reads of `OpSpec.{flops,hbm_bytes,mte2_bytes,mte3_bytes,vector_ops}` inside `hub/lowering.py` or `operators/`.
- **Single Affine Legalization & Unified SSA Rewriting**: Route all view/slice/transpose/cast/copy transitions through `AffinePortRealization` + [`affine_legalize.py`](../ir/affine_legalize.py) (`INV-AFFINE-BIT-LEGALIZATION`); MUST NOT hand-emit `Slice`/`ViewCopy`/`TensorMove` or `if rows <= 1` patches in `frontend/`. Perform graph fusions, decompositions, and `optimization/` witness edits via one def-use `replace_all_uses` rewriter rather than ad-hoc `list[OpSpec]` loops.
- **Complete Contracts & Zero Lossy Lowering (`AG015-B`)**: Register physical leaf descriptors in [`hub/leaf_registry.py`](../hub/leaf_registry.py) (`_DEFAULT_DESCRIPTORS`). Declare complete `OpPortContract`, `NativeCallDeclaration`, and `OpAlgebraicSemantics` (`VectorSemantics` SSA / `AffineTransfer`); never fabricate synthetic ports or portless (`outputs=()`) ops in `hub/abi_resolver.py`/`hub/lowering.py`, collapse compute/gate/norm/index ops into `elementwise_generic` or flat `declared_work`, or dispatch on `recipe=`, `op_id` suffixes, `stage_id` substrings, or untyped `runtime.metadata`.
- **Forward SPMD Sharding & Unified 4-Tier Collectives**: Bind sharding axes to logical tensor dimensions via `AxisPartition` / `TensorShardingSpec` (`derive_reshard` quotient-remainder intersections, propagating forward rather than post-hoc annotation in `ports.py`) and route all `SIO`/`HCCS`/`SuperPoD`/`RoCE` collectives and MC2 comm-compute overlap through one shared Fabric/Port physics core (ordered rank rails `rail_id`, zero duplicated bandwidth/hop models across `prediction/collectives/` and `operators/`).
- **Per-Die Resident Memory, Deployment Modes & P0 Parity**: Compute deterministic `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, `allocation_digest`) prior to sweeps, preserve explicit deployment contracts (`colocated`, `pd_disaggregated`, `pd_prefill`, `pd_decode`), and verify exact ordered launch parity ([`audit_stage_e_launch_parity.py`](../../../scripts/dev/audit_stage_e_launch_parity.py)) + non-cancelling per-op L1 error before step-APE tuning.

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 -m pytest -q tests/sim/prediction tests/sim/runtime
```
