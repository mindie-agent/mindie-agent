# `mindie_agent/sim` — Clean-Sheet Ascend Planning Compiler & Causal Simulator

Inherits [root `AGENTS.md`](../../AGENTS.md). Isolated CPU-only **no-codegen Ascend planning compiler** and discrete-event simulator (`L0..L5b`) powering silicon-faithful causal prediction, counterfactual `ModelingComparison`, and detached `CausalExplainMap` attribution. Never performs codegen or live tensor execution.

## Scoped Subtree Charters (3-Level Hierarchy)
- **L2 Subsystems**: [ir](ir/AGENTS.md) (SSA/Physical/Execution dialects & closed types), [prediction](prediction/AGENTS.md) (physical backends & `CanonicalOriginSpine`), [catalog](catalog/AGENTS.md) (models, quant, `obligation_deriver.py`, `_data/`), [export](export/AGENTS.md) (read-only `.xlsx`/`.html`/trace/brief).
- **L3 Heavyweight Cores**: [prediction/operators](prediction/operators/AGENTS.md) (22 operator families, 65 modules & ABI templates), [prediction/runtime](prediction/runtime/AGENTS.md) (discrete-event `Engine` & C11 `engine-arena/2`).

## Core Engine Invariants (`AG001..AG027`, `DAG-FE-WALL`, `SIM-PURITY-01`)
- **Isolation & Single Primitive SSOT**: Import only `contracts/`, `core/`, and `sim/` (`scripts/ci/check_monorepo_isolation.py`). Keep [`primitives/schema.py`](primitives/schema.py) (`PrimitiveTable`) as the sole hardware capacity/rate table (`AG019`) targeting Ascend (`A2`, dual-die `A3`, `A5`) and neutral `TARGET_BACKEND` (`AG015-C`).
- **Bijection, `DAG-FE-WALL` & Acyclic Dispatch (`AG014..AG016`)**: Keep every `.py`/`.c`/`.h`/`.json` under `mindie_agent/sim/` mapped 1:1 in [`mindie-sim.md`](../../docs/architecture/mindie-sim.md) / [`.en.md`](../../docs/architecture/mindie-sim.en.md) and reachable from [`__init__.py`](__init__.py) or [`hub/leaf_registry.py`](hub/leaf_registry.py). Enforce `DAG-FE-WALL` (`ir/`, `schema/`, `catalog/`, `resolve/`, `hub/`, `prediction/`, `modeling/`, `observations/` MUST NOT import `sim/frontend/`), `SIM-PURITY-01` (`catalog/obligation_deriver.py` MUST NOT import `sim/frontend/`), public cross-package APIs (`AG016`), and zero model-name branching (`AG014`).
- **Host Safety, Sealed Assets & License (Hard)**: Gate sweeps via Pre-Flight ETA + flat `BoundedMapPool` v2 (`mindie-sim-heartbeat/1` on `stderr`), use semantic `UPPER_SNAKE_CASE` constants (`check_no_magic_numbers.py`), seal `_data/*.json` in `scripts/ci/l4_asset_deltas.json` (`check_data_sha256.py`), stamp Mulan PSL v2 headers, and MUST NEVER copy/vendor proprietary CANN SDK code or headers (`check_cann_firewall.py`).

## Clean-Sheet Single-Graph Compilation Chain & Permanent Ratchets (`AG021..AG027`)
- **Unidirectional Typed Dataflow (Zero Legacy Shells)**:
  1. **L0 Intent (`spec/`)**: `SimulationSpec` (6 orthogonal groups + `ExpertOverrides` + `UNSET`), sole zero-execution 6-in-1 `from_launch()` (`--from-script`), structured `SimDiagnosticError`;
  2. **L2 Declarative Resolution (`resolve/` + `_data/stacks/*.json`)**: `resolve_scenario()` -> static `ResolvedScenario` + Stage-1 `ResidentMemoryReceipt` (`resolve/memory.py`); `resolve_step()` -> dynamic `ResolvedStep`;
  3. **L5a Micro-Capsule Frontend ([`frontend/driver.py`](frontend/driver.py))**: 15 mechanism micro-capsules emit pure-SSA `LogicalModelGraph` with **four orthogonal tensor geometries** ([`ir/tensor_geometry.py`](ir/tensor_geometry.py): `LogicalTensorGeom`, `AllocatedStorageGeom`, `AbiPhysicalViewGeom`, `StepAccessFootprint`);
  4. **Independent Conservation Gate**: [`catalog/obligation_deriver.py`](catalog/obligation_deriver.py) + [`ir/conservation.py`](ir/conservation.py) (`SourceObligationLedger`, `admit_logical_graph` -> `VerifiedLogicalProgram`; frontend never self-certifies);
  5. **Physical Backends**: `ir/affine_legalize.py` + `ir/graph_rewriter.py` -> `hub/abi/` (9 modules, `<= 12`) + `hub/lowering/` (15 pure-SSA modules, `<= 16`, incl. `contraction_operands.py` & `ssa_helpers.py`) -> `hub/leaf_registry.py` + `prediction/operators/` (22 families) -> `prediction/runtime/` `Engine` / C11 `engine-arena/2` -> `EvaluatedOriginReceipt`;
  6. **Surfaces**: Counterfactual `ModelingComparison` (`ir/comparison.py`, `modeling/comparison.py`, `agent/`), hash-isolated [`CausalExplainMap`](explain/trace_map.py) (`explain/` imports L0 only), read-only `export/` (`AG018`), and 9 canonical CLI subcommands (`cli/`: `explain`, `predict`, `compare`, `reconcile`, `sweep`, `catalog`, `calibrate`, `ceiling`, `formula-score`).
- **Closed Typing & Zero-Shell Bans (`AG023..AG027`)**: Unify precision on `DTypeCode` (zero bare `Slot.of("<dtype>")`); ban concrete dataclass subclassing in `ir/` and `operators/`. MUST NOT reintroduce deleted shells (`compose/`, `public/`, `stacks/`, `prediction/frontend/`, monolithic `schema/{case,scenario,stack}.py`, `prediction/body_defaults.py`), `hub/{abi,lowering}/` sibling private imports, `source_recipe`/`temp_legacy`, hand-stitched parallel shape fields (`AG025`), hand-emitted `Slice`/`ViewCopy`/`TensorMove` (`AG023`), pre-baked cost-scalar reads (`AG024`), or untyped config bags (`AG026`).

## Full-Stack Truth, Blind Physics & Blocking Parity Gates
- **Full-Stack Penetration & Blind Physics**: Trace `vllm` + `vllm-ascend` (`resolve/` + `frontend/`) -> `torch_npu` + CANN `aclnn` (`_data/abi/` + `hub/abi/`) -> open kernel repos (`prediction/operators/`), anchored bottom-up by real `kernel_details.csv`. Derive rates strictly from independently measured primitives (`P01..P20`); never tune constants against business traces.
- **Ordered Launches & Honest Accuracy**: Verify exact launch order, signatures, and stream topology via [`audit_stage_e_launch_parity.py`](../../scripts/dev/audit_stage_e_launch_parity.py) or `mindie sim explain --against-trace` before accepting timings. Report non-cancelling L1 op error alongside step APE; keep hardware floors, replayed `ModelingComparison` gains, and untested headroom distinct.

## Verification
Run Sim commands, type checks, and governance gates in the task server checkout; never fall back to the workstation.
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 scripts/ci/check_sim_decouple.py --phase b4_strict
python3 scripts/ci/sim/check_no_magic_numbers.py --base HEAD~1
python3 scripts/ci/check_docs_and_agents.py
```
