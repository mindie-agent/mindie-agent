# `mindie_agent/sim/ir` — Planning Compiler IR & Closed Type System

Inherits [`sim/AGENTS.md`](../AGENTS.md). Defines the single canonical IR dialects, algebraic semantics, affine legalization contracts, and closed domain types shared by simulation, graph rewrites, and `optimization/` discovery (planning compiler only — never codegen or tensor execution).

## Three-Dialect Single-SSA Separation (`AG027`)
- **Logical SSA Dialect (`LogicalOpNode`, `TensorSpec`, `TensorValue`, `OpAlgebraicSemantics`, `VerifiedLogicalProgram`)**: Sole hardware-agnostic SSA logical graph with single-source tensor geometry, explicit multi-output ports (e.g. `(payload, scale)`), and `SourceObligationLedger`. Locked by `AG027` to hold **zero** legacy dual-track operator shells, **zero** pre-baked cost scalars (`flops`, `hbm_bytes`, `mte2_bytes`, `mte3_bytes`, `vector_ops`), **zero** target ABI symbols, **zero** `source_recipe`/`temp_legacy` tags, and **zero** parallel hand-stitched shape fields (`semantic/local/padded/launch/input/output_shape`).
- **Physical Lowered Dialect (`PhysicalKernelOp`, `PhysicalKernelPlan`, `PhysicalTensorLayout`, `AffineTransfer`)**: Target ABI-bound, layout-legalized, case-free pure-bytes replayable plan (`INV-PURE-BYTES-REPLAY`, `INV-CASE-FREE-REPLAY`). Preserves `OpAlgebraicSemantics` losslessly from Stage 2.
- **Execution Dialect (`LeafExecutionProgram`, `LeafStageSpec`, `PipePlacement`, `PipeCapTerm`, `PipeWorkTerm`)**: Hardware-pipe DAG over `PrimitiveTable` (`P01..P18`) and `service_mode_rates_per_s` feeding `runtime/Engine` and `optimization/`. Derive `LeafExecutionProgram.core_type` solely as a read-only property from `stages`/`total_work` (never hand-filled per leaf), and declare typed pipe/stage roles on `LeafStageSpec` so downstream attribution (`hub/roofline.py`) never matches `stage_id` substrings or `core_type`.

## SSA Propagation, Affine Legalization & Closed Typing
- **Forward SSA Shape/Scale/Sharding Propagation**: Represent tensor edges as typed SSA `TensorValue` handles carrying `(producer, port, shape, strides, dtype, sharding)`. Core primitives derive outputs via pure `infer_outputs(inputs, params)` transfer rules so downstream ops (`allgather`, `matmul`, `quantize`, `narrow`, `vector_ssa`) inherit exact rank, scale planes, and contiguity automatically.
- **Single Affine Legalization Boundary (`INV-AFFINE-BIT-LEGALIZATION`)**: [`affine_legalize.py`](affine_legalize.py) (`BitAffineLayout`, `AffinePortRealization`, `legalize_affine_edge`) is the sole owner of zero-copy view aliasing (`extent <= 1` or contiguous -> `AliasZeroCopyWitness`) vs glue materialization (`Slice`, `ViewCopy`, `TensorMove`, `AsStrided`, `Cast`).
- **Zero Stringly-Typed IR & Unified `DTypeCode` (`AG022`, `AG027`)**: Ban raw `str` on IR records and bare `Slot.of("<dtype>")` literals everywhere in `sim/`:
  - dtypes/formats -> unify on `DTypeCode` (`NumericFormat`, `ScaleFormat`, `WeightOffsetFormat` in `op_enums.py` MUST NOT duplicate raw dtype `Literal`s);
  - closed enums/modes/roles/phases/layouts/pipes/ops -> use `Literal` / `StrEnum` / `PipeName` / `OpFamilyId` / `StepPhase` / `StackReleasePin` / `CollectiveKind` / `TensorBindingKind`;
  - core graph/port/symbol/region references -> use `ValidatedDomainId` (`NodeId`, `PortName`, `SymbolName`, `RegionId`, `KernelId`, `AxisName`, `StageId`).
  - Raw `str` is allowed **only** for opaque SHA-256 digests, human diagnostic prose, or external source/evidence references.
- **Flat Closed Unions & Zero Concrete Subclassing (`AG021-INH`)**: Define all `OpAlgebraicSemantics`, `LeafKernelSpec`, and `LeafExecutionProgram` variants solely in `sim/ir/` as flat closed unions / composed `@dataclass(frozen=True, slots=True)` records. Ban ALL concrete dataclass inheritance inside `sim/ir/` and cross-layer subclassing from `operators/`; only `ValidatedDomainId` newtypes and private `_*Fields` mixins may inherit.
- **4-End Formal Closure**: Preserve `INV-*` bijection with Lean 4 (`formal/`), independent oracles (`tests/sim/spec_oracle/`), and [`mindie-sim-closure-spec.md`](../../../docs/architecture/mindie-sim-closure-spec.md), plus `sim.canonical_wire/2` extensionality (`INV-CANONICAL-WIRE-BIJECTION`, `INV-TOTAL-STRUCTURAL-EQ`).

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/check_sim_typecheck.py --base HEAD~1
python3 scripts/check_lean_no_sorry.py
python3 -m pytest -q tests/sim/spec_oracle tests/sim/runtime/test_formal_lean_locks.py
```
