# `mindie_agent/sim` — Ascend Planning Compiler & Causal Performance Simulator

Inherits [root `AGENTS.md`](../../AGENTS.md). Isolated CPU-only **no-codegen Ascend planning compiler** and discrete-event simulator (`L0..L5b` + `DEV`) serving both 1:1 silicon-faithful causal simulation and `optimization/` opportunity discovery (fusion, elimination, SPMD/PD/SLA co-design). Never performs codegen or live tensor execution.

## Scoped Subtree Charters (3-Level Hierarchy)
- **L2 Subsystems**: [ir](ir/AGENTS.md) (SSA/Physical/Execution dialects & closed types), [prediction](prediction/AGENTS.md) (`CanonicalOriginSpine`), [catalog](catalog/AGENTS.md) (models, quant, `_data/`), [stacks](stacks/AGENTS.md) (`RuntimeStackAdapter`), [export](export/AGENTS.md) (read-only `.xlsx`/`.html`/trace/brief).
- **L3 Heavyweight Cores**: [prediction/operators](prediction/operators/AGENTS.md) (20+ operator families & ABI templates), [prediction/runtime](prediction/runtime/AGENTS.md) (discrete-event `Engine` & C11 `engine-arena/2`).

## Core Engine Invariants (`AG001..AG020`)
- **Isolation & Single Primitive SSOT**: Import only `contracts/`, `core/`, and `sim/` (`scripts/ci/check_monorepo_isolation.py`). Keep [`primitives/schema.py`](primitives/schema.py) (`PrimitiveTable`) as the sole hardware capacity/rate table (`AG019`) targeting Ascend (`A2`, dual-die `A3`, `A5`) and neutral `TARGET_BACKEND` (`AG015-C`).
- **Bijection & Acyclic Dispatch (`AG014..AG016`)**: Keep every `.py`/`.c`/`.h`/`.json` under `mindie_agent/sim/` mapped 1:1 in [`mindie-sim.md`](../../docs/architecture/mindie-sim.md) / `.en.md` and reachable from [`__init__.py`](__init__.py) or [`hub/leaf_registry.py`](hub/leaf_registry.py). Follow `L0 -> L5b` DAG edges (`check_sim_hub_dag.py`), import peers via public APIs (`AG016`), and branch strictly on orthogonal structural traits (`AG014`, never model names or piggybacked fields).
- **Host Safety, Sealed Assets & License (Hard)**: Gate sweeps via Pre-Flight ETA + flat `BoundedMapPool` v2 (`mindie-sim-heartbeat/1` on `stderr`), use semantic `UPPER_SNAKE_CASE` constants (`check_no_magic_numbers.py`), seal `_data/*.json` in `scripts/ci/l4_asset_deltas.json` (`check_data_sha256.py`), stamp Mulan PSL v2 headers, and MUST NEVER copy/vendor proprietary CANN SDK code or headers (`check_cann_firewall.py`).

## Planning Compiler Spine & Legacy Retirement (Subtraction-First)
- **Single Typed Dataflow (No Boundary Leakage)**:
  1. `ModelSpec + HardwareSpec + SealedStackState` (`stacks/` + `hub/feature_resolver.py`, typed `StackReleasePin` + `CannVersionSpec.build_patch` for strict RC vs Nightly isolation) -> `ResolvedFeaturePlan` (freeze all policies once; `ResidentMemoryReceipt` forks directly from Stage 1);
  2. `ResolvedFeaturePlan` + dynamic `(StepRequest, RequestView, SpeculativeContract)` -> `VerifiedLogicalProgram` (`frontend/`: SSA `TensorValue` forward shape/scale propagation targeting `LogicalOpNode`, complete `AffinePortRealization`, `NativeCallDeclaration`, `OpAlgebraicSemantics`, `SourceObligationLedger`; retire legacy 41-field `OpSpec`);
  3. `VerifiedLogicalProgram` -> `PhysicalKernelPlan` (`AffineLegalize` + unified SSA `replace_all_uses` rewrites + `hub/abi_resolver.py` + `hub/lowering.py`: `PhysicalKernelOp` + `device_kernel_expansion`, zero synthetic ports or `OpSpec` cost-scalar reads);
  4. `PhysicalKernelPlan` -> `LeafExecutionProgram` (`operators/<family>/leaf.py`: `LeafStageSpec`, `PipePlacement`, `PipeCapTerm`, `PrimitiveTable`) -> `EvaluatedOriginReceipt` (`runtime/` `Engine` / C11 `engine-arena/2`) & `optimization/` search.
- **Closed Typing, Flat Unions & Composition**: Follow [`ir/AGENTS.md`](ir/AGENTS.md) — ban raw `str` for dtypes (`DTypeCode`), closed enums/pipes/layouts/roles (`Literal`/`StrEnum`/`PipeName`/`OpFamilyId`), and core domain IDs (`NodeId`/`PortName`/`SymbolName`). Ban ALL concrete dataclass subclassing in `sim/ir/` and `operators/` (only `ValidatedDomainId` and private `_*Fields` mixins may inherit); organize leaves strictly by operator domain (no language pseudo-family like `triton/`), composing pure SPMD/Triton (`evaluate_triton_program`) and `VectorSemantics` (`vector_term_stages`) helpers directly into `LeafExecutionProgram`.
- **Banned Legacy Patterns & Zero Lossy Lowering (Delete, Never Extend)**: MUST NOT add or retain frontend hand-stitched multi-copy shapes, hand-emitted `Slice`/`ViewCopy`/`TensorMove` or `if rows <= 1` glue patches (route through `AffinePortRealization`), `OpSpec.{flops,hbm_bytes,mte2_bytes,mte3_bytes,vector_ops}` reads in `hub/lowering.py` or `operators/`, ad-hoc `list[OpSpec]` rewriters, string dispatch (`recipe=`, `op_id` suffixes, `stage_id` substrings, regexes), untyped `runtime.metadata`/`.metadata` bags, synthetic/portless (`outputs=()`) ops, `_declared_stages()`, zero-floor bypasses, `elementwise_generic` / flat `declared_work` collapse stripping SFU/reduction/indexing semantics, or hand-filled `core_type` execution branches. Never drop `OpAlgebraicSemantics` on `PhysicalKernelOp` or silently rewrite precision in `hub/lowering.py`.

## Full-Stack Truth, Blind Physics & Blocking Parity Gates
- **Full-Stack Penetration Before Coding**: Trace `vllm` (inherited `forward()`, scheduler, spec-decode, quant) + `vllm-ascend` overrides (`stacks/` + `frontend/`) -> `torch_npu`/`op-plugin` + CANN `aclnn` `device_kernel_expansion` (`_data/abi/` + `hub/abi_resolver.py`) -> open-source kernel repos (`cann/ops-*`, `catlass`, `fla-npu`, `deepinfer`, `tilelang-ascend`, `vllm-ascend csrc`, `triton`) (`operators/<family>/leaf.py`), anchored bottom-up by real `kernel_details.csv`. Never invert causality from `config.json`.
- **Blind Physics & P0 Ordered-Launch / L1 Gates**: Derive leaves strictly from open-source schedules + `PrimitiveTable` (`P01..P18`) without feeding model target latency ranges or fitted multipliers. Exact ordered launch parity ([`audit_stage_e_launch_parity.py`](../../scripts/dev/audit_stage_e_launch_parity.py) / ordered silicon oracles — always slicing `kernel_details.csv` via `mindie_agent.profiler.reconcile.ingest`, never hand-rolled CSV slicers) blocks P1 timing work; report per-op non-cancelling L1 error `sum(|sim_op - obs_op|) / sum(obs_op)` alongside step APE.

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity
python3 scripts/ci/check_sim_decouple.py --phase b4_strict
python3 scripts/ci/sim/check_no_magic_numbers.py --base HEAD~1
python3 scripts/ci/check_docs_and_agents.py
```
