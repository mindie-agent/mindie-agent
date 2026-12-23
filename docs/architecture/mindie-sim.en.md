# Causal Performance Simulator Architecture (MindIE-Sim)

[简体中文](./mindie-sim.md) · **English** · [System Architecture](../architecture.en.md) · [Agent Integration](./agent-integration.en.md) · [CLI & MCP Reference](../cli-and-mcp.en.md) · [Glossary](../glossary.en.md)

Before deploying a hundred-billion-parameter MoE, multimodal VLM, or Diffusion/DiT model on an Ascend cluster, infrastructure engineers and AI coding agents face three high-stakes questions: **Will this checkpoint and KV cache actually fit per die? Which parallel topology and Prefill-Decode (`PD`) disaggregation split meets our TTFT / TPOT latency SLAs? And where is wall-clock step time truly going—Cube compute, HBM bandwidth, HCCS/RoCE collectives, or host launch bubbles—and which configuration change delivers the largest verified gain on real silicon?**

`mindie_agent.sim` (CLI `mindie sim` / `mindie-agent sim`) is a **runtime-agnostic, first-principles, single-graph sovereign causal performance simulator** built for both AI coding agents and performance engineers. Running on **pure CPU with zero `torch`/`torch_npu` device context, zero weight tensor loading, and zero physical NPU leases**, it drives step and service prediction, counterfactual intervention comparisons, ordered trace reconciliation, topology grid sweeps, and bidirectional causal explanation on one unified discrete-event `Engine` and one sealed `PrimitiveTable`.

---

## 1. Design Goals & Clean-Sheet Single-Graph Compilation Chain

Rather than fitting empirical per-model multipliers or back-solving kernel parameters from end-to-end latency residuals, `mindie_agent.sim` cleanly separates three orthogonal dimensions:
1. **Structural Fidelity**: Preserves native model layers `0..L-1` (including speculative draft heads and heterogeneous hybrid blocks), four orthogonal tensor geometries, explicit data-movement costs, C-ABI bindings, stream/event DAG dependencies, and on-chip buffer capacities (`L1 Buffer`, `L0A`, `L0B`, `L0C`, `UB`, `L2 Cache`).
2. **Causal Timing**: Advances all compute units, memory controllers, and interconnect links on a single discrete-event clock governed by true predecessor readiness and shared-resource contention, with independent step-boundary source-obligation verification before and after compilation.
3. **Calibration vs. Blind Generalization**: Operates directly from nominal silicon specifications when uncalibrated; when custody-verified silicon calibration bundles are supplied, updates only declared primitive service curves while keeping held-out shapes and topologies strictly blind for generalization grading.

Stage E admission exposes three explicit `AdmissionTier` levels: `certified_shipping` (default, anchored by the sealed five-tuple ledger `_data/certification/five_tuple_ledger.json` binding model family, quantization, hardware SKU, stack/CANN version, and verified workload scope; archived A2 targets are outside shipping certification), `structural_probe` (explicit structural probing with distinct provenance), and `counterfactual_hypothesis` (controlled counterfactual intervention and ceiling exploration). Unsealed onboarding gaps are recorded as `DIAGNOSTIC_UNSEALED` and rejected fail-closed by execution and export entrypoints.

### 1.1 Single-Graph Sovereign Compilation Chain & `DAG-FE-WALL` Isolation Firewall

The model and platform commands (`explain`, `predict`, `compare`, `reconcile`, `sweep`, `catalog`, `calibrate`, `ceiling`) and the high-level Python SDK flow through one unidirectional, immutable **single-graph sovereign compilation chain**:

```mermaid
flowchart LR
    SPEC["L0 Intent Spec<br/>sim/spec/ SimulationSpec<br/>6 Orthogonal Groups + ExpertOverrides + UNSET<br/>from_launch() Zero-Execution Static Importer"]
    RES["L2 Static & Dynamic Resolution<br/>sim/resolve/<br/>ResolvedScenario + ResidentMemoryReceipt<br/>ResolvedStep + _data/stacks/*.json"]
    FE["L5a Micro-Capsule Frontend<br/>sim/frontend/ (DAG-FE-WALL Isolated)<br/>Pure-SSA LogicalModelGraph<br/>+ 4 Orthogonal Tensor Geometries"]
    OBL["Independent Conservation Audit<br/>catalog/obligation_deriver.py (SIM-PURITY-01)<br/>+ ir/conservation.py<br/>-> VerifiedLogicalProgram"]
    BE["Physical Backends & Discrete-Event Engine<br/>ir/affine_legalize + hub/abi + hub/lowering<br/>-> hub/leaf_registry + prediction/operators<br/>-> prediction/runtime Engine (C11 ABI v2)"]
    CMP["Counterfactuals & Service Prediction<br/>ir/comparison ModelingComparison<br/>sim/agent/ + sim/modeling/<br/>sim/export/ Zero-Math Deliverables"]
    EXP["Detached Causal Explain Side-Table<br/>sim/explain/ CausalExplainMap<br/>1:N / N:1 Bidirectional Attribution<br/>+ --against-trace First-Divergence Diff"]

    SPEC --> RES --> FE --> OBL --> BE
    BE --> CMP
    BE --> EXP
```

- **Frontend Isolation Firewall (`DAG-FE-WALL`)**: Enforced statically by `scripts/ci/check_sim_hub_dag.py` (`BACKEND_FRONTEND_IMPORT_FORBIDDEN`) — `ir/`, `schema/`, `catalog/`, `resolve/`, `hub/`, `prediction/`, `modeling/`, and `observations/` are strictly forbidden from importing `sim/frontend/`. The frontend sits strictly above resolution and physical backends, preventing any frontend leakage into backend physics.
- **Independent Source-Obligation Conservation (`SIM-PURITY-01`)**: `catalog/obligation_deriver.py` independently derives `SourceObligationLedger` purely from catalog facts and the declared `StepBoundary` without importing `sim/frontend/`; `ir/conservation.py:admit_logical_graph` then verifies compute, parameter access, state updates, and event invariants so the frontend can never self-certify its own graph.
- **Four Orthogonal Tensor Geometries (`ir/tensor_geometry.py`)**: Decouples mathematical compute dimensions, resident memory pools, CANN ABI parameter views, and per-step indexed access footprints into four flat frozen IR records:
  1. `LogicalTensorGeom`: Hardware- and ABI-agnostic mathematical dimensions, `DTypeCode`, and valid token count;
  2. `AllocatedStorageGeom`: Resident memory pool backing a tensor or paged cache bank (`pool_dims`, `layout`, `block_size`/`num_blocks`, `storage_scope`);
  3. `AbiPhysicalViewGeom`: Exact tensor dimensions, strides, offset, and `aliases_full_pool` flag presented across the CANN `aclnn` ABI boundary;
  4. `StepAccessFootprint`: Actual per-step logical elements, active tokens, paged blocks/tiles, and `indexing_kind` touched (forbidding full-pool dense billing on aliased caches, with zero pre-baked cost scalars).

---

## 2. DaVinci Hardware Primitives, On-Chip Memory & Four-Tier Interconnects

### 2.1 Single Hardware Primitive Rate Source of Truth (`PrimitiveTable`)

All simulation, counterfactual comparisons, and primal-dual lower-bound certificates consume one canonical hardware rate table—`mindie_agent/sim/primitives/schema.py:PrimitiveTable` (statically enforced by `AG019` banning parallel capacity structs). Shipped immutable assets (`_data/primitives/*.json` and `_data/profiles/ascend.json`) cover `Ascend 910B (A2)`, `Ascend 910C (A3)` (dual-Die SKUs `9362` and `9382`), and `Ascend 950DT / 950PR (A5)`, while `custom_hardware.py` and `hardware_derivation.py` derive custom SKUs by coherently scaling HBM bandwidth bands and AIC compute peaks from architectural templates:

- **Multi-Pipe Execution & Shared Pipe Modes**: Models `Cube` (matrix engines), `Vector` (SIMD vector pipes), `MTE1` / `MTE2` / `MTE3` (data movement engines), `Fixpipe` (accumulator quant/dequant writeback), `Scalar`, `AICPU`, `SDMA`, and the `STARS` hardware descriptor queue (separating idle-to-busy first-issue latency from minimum kernel completion floors). `Device.service_modes` maps register-issue slots and UB-to-UB copies onto shared physical vector pipes rather than treating them as unbounded independent resources.
- **On-Chip Memory & Directional Sector-Interval L2 Residency**: Enforces `L1 Buffer`, `L0A`, `L0B`, `L0C`, and `UB` capacity ceilings across full and tail tiles; `prediction/runtime/{memory_physics,l2_residency,engine_submit}.py` tracks directional (`read`/`write`) `(die, allocation, version, sector_interval)` residency across `L2 Cache`, charging blocking first-line HBM round-trip latency (RTT) strictly upon proven cold read misses at task admission.
- **Host PCIe / Root-Complex DMA Modeling**: For weight prefetching, KV offloading, and `Engram` table lookups, `prediction/offload/policy.py` tracks full-duplex `H2D`/`D2H` per-die channels alongside shared `RootComplexKey` ceilings, keeping calibrated service rates distinct from physical PCIe bus limits.
- **Engram and PLE table placement** follows `opt.engram_cpu_offload`. Set it to `true` for host memory or `false` for device HBM. Scales move with the table. Gates and projections stay on the device. When omitted, Sim keeps BF16 and host FP8 tables on the host and device INT8 and MXFP8 tables on the device. `predict` and `sweep` use the same placement to calculate per-device weights and HBM headroom.

Select `Ascend950DT_9572` for 28 AICs, 56 AIVs, 7 AI CPUs, 96 GiB of HBM and 128 MiB of L2. The generic `950dt` alias still selects `Ascend950DT_9582`. `_data/profiles/ascend.json` records the nominal device specifications and inherits some bandwidth and latency assumptions from the 9582. The `_data/primitives/manifest.json` entry for the 9572 points to its own `arch35_a5_950dt_9572.json` file. Check `provenance.fitted_metrics` for the measurements that passed validation. Each of the 20 classes has at least one validated metric. Check individual data types and payload sizes separately. P15 distinguishes prequeued small kernels from tasks inside a captured graph. P17 uses a captured 4×4 FP32 SVD as a proxy for AI CPU overhead. P18 fits two-rank BF16 AllGather within a node for 1 to 32 MiB payloads. Smaller messages are outside its scope. Eight-rank AllToAll was measured separately and excluded from the fit.

Run `python3 -m pytest -q tests/sim/test_9572.py` from the repository root to recompute 43 measured metrics and 2 fitted communication parameters from the sanitized samples in `tests/sim/fixtures/ascend950dt_9572/`. The two-rank AllGather fit uses the median of 24 timings per message size. Independent checks at 1.5, 3, 6, 12 and 24 MiB cover only this communication path.

### 2.2 Four-Tier Interconnect Hierarchy & Exact-Payload Collectives

Distributed communication spans all four physical Ascend interconnect tiers—intra-package dual-Die (`SIO`), intra-node scale-up (`HCCS` / `HCCS_SW` / PCIe), superpod direct fabric (`SuperPoD` / UB-Direct), and inter-node scale-out (`RoCE` / RDMA):
1. **Axis-Bound Quotient/Remainder Sharding (`schema/parallel.py`, `ir/linear_sharding.py`, `prediction/sharding/ports_{helpers,projection}.py`)**: `AxisPartition` and `TensorShardingSpec` bind partitioned dimensions to logical tensor axes; `derive_reshard` computes exact per-rank `divmod` slice intervals and 2D transpose rectangle intersections once—preserving asymmetric Expert Parallelism (`EP`) peer splits without lossy average-rank approximations.
2. **Round-Accurate Multi-Rail Collectives (`prediction/collectives/`, including `directed_obligations.py` and `moe_transport.py`)**: Models `ring`, bidirectional `double_ring`, `halving_doubling`, `tree`, `hierarchical_2d`, and `direct`/mesh collectives over ordered communicator rank tuples and selected NIC rails (`rail_id`), emitting one JSON-safe evaluated physical transport receipt that preserves separate physical peak ceilings and empirical service rates.

---

## 3. Model Catalog, Quantization Contracts, Declarative Resolution & Micro-Capsule Frontend

### 3.1 Built-In Model Catalog, Workload Profiles & Streaming Quantization

`mindie_agent/sim/catalog/` and `_data/model_configs/*.json` ship **51 packaged JSON model architecture configs** paired with **90 curated checkpoint entries** in `_data/checkpoints/curated_checkpoints.json` (spanning `DeepSeek-V3/V3.2/V4`, `Qwen3/3.5/3.6/3.8/4`, `Kimi-K2/K2.5/K3`, `GLM-4.5/5.1/5.3`, `Gemma-4`, `Llama-3.1`, `MiniMax-M2/M3`, `HunyuanVideo DiT`, and standalone draft models), alongside **5 realistic session workload profiles** under `_data/workloads/*.json` (`agentx`, `code_agent`, `long_context_rag`, `reasoning_r1`, `sharegpt`), directly from `config.json` and quantization descriptors without loading weights:
- **Attention & Sequence State Blocks**: MHA / GQA / sliding-window attention, Multi-head Latent Attention (`MLA` and absorbed Paged-MLA), Dynamic Sparse Lightning Indexers (`DSA`), gated linear attention & recurrent state transitions (`GDN` / `KDA`), Prefill/Decode Context Parallelism (`PCP` / `DCP`), and `mHC` hyper-connection residuals;
- **Feed-Forward, Sparse & Multimodal Blocks**: Dense SwiGLU/GeGLU MLPs, fine-grained routed `MoE` (including multistream shared-expert overlap and EPLB expert load-balancing maps), `Engram` memory layers, speculative decoding (`MTP`, `EAGLE`, `EAGLE3`, `DFlash`, `DFlash2`, `DSpark`), vision encoders (ViT), and Diffusion Transformer (`DiT`) denoising steps;
- **Bounded-Memory Streaming Quantization (`CheckpointQuantMap`)**: Streams `> 50 MiB` ModelSlim `quant_model_description*.json` manifests and HuggingFace `quantization_config` descriptors (`BF16`, `FP16`, `W8A8`, `W8A8_DYNAMIC`, `FP8`, `MXFP8`, `MXFP4`, `W4A8`, `HIF8`, including per-layer and per-expert exceptions) in $O(\text{unique patterns})$ memory; unknown quantization tags fail closed immediately rather than silently falling back to float.

### 3.2 Declarative Specification & Resolution (`sim/spec/` & `sim/resolve/`)

Legacy imperative stack shells and composition wrappers have been physically removed and replaced by two declarative pure-function layers:
- **`sim/spec/` (L0 Intent Layer)**: `SimulationSpec` organizes user intent into six orthogonal groups (`HardwareTarget`, `ParallelSpec`, `RuntimeEnv`, `OptimizationSpec`, `SpeculationSpec`, `WorkloadSpec`) plus explicit `ExpertOverrides` and the three-state `UNSET` sentinel. `spec/launch.py:from_launch()` is the sole 6-in-1 zero-execution static launch importer (supporting `vllm serve` / `vllm-ascend`, `sglang`, `mindie-service`, `serve.sh`, argv sequences, JSON/YAML manifests, and Profiler `capture_meta`), producing `(SimulationSpec, CompositionReceipt)` while explicitly classifying every unconsumed flag (never silently dropping arguments) and raising structured `SimDiagnosticError` with canonical field guidance for unknown keys, retired aliases, or invalid values.
- **`sim/resolve/` (L2 static and dynamic resolution)** uses the declarative profiles in `_data/stacks/*.json` and the `stack_rules*.py` matrices. `resolve_scenario()` freezes a `ResolvedScenario` and `compute_resident_memory()` produces the Stage 1 per-die `ResidentMemoryReceipt`. `resolve_deployment()` binds the software, weight layouts and cache ABIs once per scenario. `resolve_step()` and `resolve_step_request()` bind ordered requests, DP placement, capture geometry and state versions for each step. The source tree and installed package share the `stack_hooks.py` entry point.

### 3.3 Micro-Capsule Frontend (`sim/frontend/`) & Single-SSA Physical Lowering Core

`mindie_agent/sim/frontend/` comprises 21 focused mechanism micro-capsules and driver modules (`attn_gqa.py`, `attn_linear.py`, `attn_mla.py`, `attn_mla_cache.py`, `attn_mla_indexer.py`, `ffn_moe.py`, `ffn_moe_comm.py`, `ffn_quant.py`, `norm_residual.py`, `quantization.py`, `speculation.py`, `speculation_cache.py`, `speculation_verify.py`, `spmd.py`, `spmd_cp.py`, `diffusion.py`, `step_boundary.py`, `common.py`, `modes.py`, `driver.py`, `__init__.py`), enforcing zero model-name branching (`AG014`) and the `DAG-FE-WALL` isolation boundary:
- **Draft state and row counts** follow typed predicates on `DraftSpec`, `LayerPlan`, and `SpmdPlan`. `speculation_verify.py` resolves verification policy. For shared compressed KV, `speculation_cache.py` projects the context once, then normalizes, optionally rotates, and stores each layer’s slice. A control edge orders the embedding entry after the last store. DSpark layers using FlashComm1 sequence parallelism gather rows before attention and reduce-scatter after the output projection. The FFN and shared experts process local rows. The draft publishes its output after gathering and removing padding.
- **Single-Graph Assembly & Post-Lowering Capture Audit**: `frontend/driver.py` assembles pure-SSA `LogicalModelGraph` (`LogicalOpNode` unified on `DTypeCode`, zero bare `Slot.of("<dtype>")`) across `prefill`, `decode`, `verify`, and `denoise` phases and multi-replica DP, emitting a detached 4-stage explain trace alongside `PostLoweringCaptureAudit` after ABI/lowering compilation.
- **Physical Lowering & 22 Governed Operator Families**: After independent admission via `catalog/obligation_deriver.py` + `ir/conservation.py`, `ir/affine_legalize.py` and `ir/graph_rewriter.py` legalize affine views and rewrite SSA def-use graphs. `hub/abi/` (9 table-driven modules, soft ceiling `<= 12`, zero sibling private imports, driven by `_data/abi/abi_schema_manifest.json` and generational `cann_abi_matrix_{a2,a3,a5}.json`) resolves CANN ABIs; `hub/lowering/` (15 pure-SSA modules, soft ceiling `<= 16`, zero sibling private imports, including `contraction_operands.py` and `ssa_ops.py`) produces `PhysicalKernelPlan`; `hub/leaf_registry.py` binds plans to 22 operator families (66 modules, including `triton` and `templates/`) under `prediction/operators/`; and `hub/evaluator.py` submits `LeafExecutionProgram` to the discrete-event `Engine`. Permanent zero-tolerance ratchets `AG026` and `AG027` lock the single-SSA closure and closed typing against regression. For grouped matrix multiplication, `prediction/operators/grouped_moe/panels.py` computes tiles, data transfers and scale traffic per expert and Cube core. `grouped_moe/leaf.py` handles descriptors, unpacking and output stores.

---

## 4. Discrete-Event Causal Engine & C11 Arena Acceleration (`engine-arena/2`)

### 4.1 Finite-Window Discrete-Event Execution & Per-Die Memory Ledger

`hub/evaluator.py` submits lowered leaf programs to `mindie_agent/sim/prediction/runtime/engine.py`, bounding runtime memory to $O(\text{active tasks} + \text{active pipeline windows} + \text{in-flight requests})$:
- **Lazy Per-Core Expansion**: Pending operators retain compact graph dependencies and expand per-core `PipelineProgram` stages only when predecessor tensors, stream order, and submission slots are ready—so inactive layers never materialize idle core pipelines;
- **Per-Die Resident Memory Ledger (`ResidentMemoryLedger` / `resolve/memory.py`)**: Derives exact weight bytes from matrix geometry, quantization formats, and shard ownership at Stage 1, combining heterogeneous per-layer KV/recurrent state caches, graph-capture pools, collective buffers, and simultaneous layer workspaces into a `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, and deterministic `allocation_digest`) that catches OOM-infeasible placements upfront while preserving full failure diagnostics in sweeps.

### 4.2 Zero-Dependency C11 Arena Accelerator (ABI v2)

For large topology sweeps, multi-turn request cohorts, and counterfactual batches, `prediction/runtime/` embeds a pure-C11 arena accelerator (`_engine_accel.c` and `_engine_accel_{abi,core,coupled,rates,submit,terms}.h`, contract `ABI_VERSION = 2` / `engine-arena/2` in `accel_abi.py`):
- **Bitwise `binary64` Probe Verification**: At load time, `msim_abi_probe` validates struct packing and IEEE-754 `binary64` arithmetic cells against golden constants so the C11 arena and pure-Python `Engine` produce matching event trajectories;
- **20–60× Sweep Acceleration with Explicit Fallback**: Compiles automatically on demand into `$MINDIE_CACHE_HOME` using the host C toolchain; when no C compiler is present, the runtime falls back cleanly to the pure-Python `Engine` while recording an explicit `DegradedReason` receipt.

### 4.3 Pre-Flight ETA Admission, `BoundedMapPool` v2 & Zero-Contamination Heartbeats

To prevent large topology sweeps from exhausting memory, thrashing swap, or stranding orphan worker processes on developer laptops (such as 16 GiB hosts or unaccelerated environments), simulator execution enforces three host-safety layers:

1. **Pre-Flight ETA Admission (`runtime_advisor.py`)**: Before dispatching multi-candidate grids (`mindie sim sweep` and `mindie sim ceiling`), stdlib probes inspect cgroup v1/v2 CPU quotas, available RAM, swap / Windows commit-charge pressure (`ok` / `elevated` / `critical`), and verified C11 step readiness (`c11_active`). If estimated local ETA exceeds `120 s` on an unaccelerated or constrained host (or pressure reaches `critical` with `candidate_count > 1`), execution halts upfront with exit code `3`, `status: "local_compute_insufficient"`, `decision: "offload_recommended"`, and concrete remedies (remote offload, narrowing the grid, or explicit `--allow-slow-local` / `--budget-s <seconds>` / `MINDIE_SIM_BUDGET_S`).
2. **`BoundedMapPool` v2 Bounded Memory & Cross-OS `<= 2 s` Zero-Orphan Cleanup (`sweep/mapreduce.py`)**: Each workflow runs strictly one flat worker pool (zero nested pools), bounding workers by `min(cpu, ram_budget_workers, tasks, 32)`—capping small-RAM hosts (`<= 16 GiB`) at `<= 2` workers with `max_tasks_per_child` recycling (`16` on `<= 32 GiB` hosts, `32` on larger hosts) and throttling under `>= 80%` / `4 GiB` swap saturation. OS-native parent-death watchdogs—**macOS `kqueue` (`KQ_FILTER_PROC` / `NOTE_EXIT`)**, **Windows nested Win32 Job Objects (`KILL_ON_JOB_CLOSE`) + `OpenProcess`/`WaitForSingleObject`**, and **Linux `PR_SET_PDEATHSIG(SIGKILL)` + `pidfd_open` (with raw `SYS_pidfd_open=434` fallback)**—guarantee deterministic **`<= 2 s` child cleanup with `0` orphan processes** upon `SIGINT`/`SIGTERM` or parent exit.
3. **`stderr`-Only Progress Heartbeats (`mindie-sim-heartbeat/1`)**: Structured progress frames (`stage`, `completed`, `total`, `elapsed_s`, `eta_s`, `active_workers`, `rss_mb`, `c11_active`) emit strictly to `stderr` (suppressible via `MINDIE_DFX_HEARTBEAT=0`), guaranteeing **`0` stdout contamination** under `--json` / `--stdout-only`, and bridge cleanly into MCP `notifications/progress` when `_meta.progressToken` is supplied.

---

## 5. Silicon Calibration, Five-Bucket Attribution & Profiling Reconciliation

Although `mindie_agent.sim` and `mindie_agent.profiler` never import each other directly, shared stdlib contracts connect them into a closed **Simulation <-> Silicon Reconciliation Loop**:

1. **Custody-Verified User Calibration Bundles (`calibration/` & `contracts/calibration_custody.py`)**: `mindie sim calibrate --fit <capture.json> --out <dir>` and `mindie workflow calibrate-stack` fit and seal user-space calibration bundles under `$MINDIE_DATA_HOME/calibrations/` (never mutating immutable package `_data/`). Bundle verification (`mindie sim calibrate --bundle <dir>`) checks target architecture, SHA-256 custody digests, and fabric qualification—rejecting cross-SKU overlays with exit code `2` unless explicitly opted in.
2. **Ordered Launch & Four-Layer Reconciliation (`reconciliation/` & `explain/diff_trace.py`)**: `mindie sim reconcile --trace <kernel_details.csv>` (and optional `--case` / `--capture` / `--kernel-csv` 4-layer reconciliation) together with `mindie sim explain --against-trace <csv>` grade predictions against matched `msprof` silicon evidence:
   - **Ordered First-Divergence Attribution (`TraceDiffReport`)**: Compares predicted kernels in exact launch order against observed `kernel_details.csv` to pinpoint the first structural, order, geometry, stream, or signature divergence and trace it back to the governing `SimulationSpec` field;
   - **Five-Bucket Exposed Share Parity (`FiveBucketShareParity`)**: Audits percentage-point alignment across `cube`, `vector`, `hbm`, `comm`, and `host` exposed wall-clock buckets simultaneously;
   - **Signed Counterfactual Delta & Topology Rank Grading (`CounterfactualDeltaVerdict` / `TopologyRankVerdict`)**: Confirms that intervention deltas and candidate parallel placements align in direction and ranking with live hardware measurements.

Profiler loads the export services on demand through `integrations/profiler_adapter.py`. `sim.agent.read_profiler_case` reads the declared SKU, parallel placement and speculative decoding settings. `resolve_profiler_step` checks admission before compilation. The deployment capacity check uses the request with the largest combined input and output length. Step replay retains each request's context and replica assignment. Replay a structural probe with `mindie sim predict --step --from-script case.json --admission-tier structural_probe`. Diagnostic cases cannot be used for production predictions.

`sim.agent.project_profile_structure` seals the graph identity with the digest function supplied by Profiler. With `expand_calls=False` it exports only the logical graph. Only graphs with expanded kernel calls carry an execution digest and support timing comparisons. `compare_profile_cohorts` checks the graph digest and step geometry before matching the physical plan and receipt by full occurrence key. A cohort with unequal execution costs reports a prediction failure.

Holdout evaluation reuses the admitted physical plan and changes only the primitive table binding. Each kernel must retain its replica, pipeline stage, device, operator identity and family across the two evaluations. Fitting and holdout data must come from separate measurement sources.

---

## 6. Counterfactual Exploration (`ModelingComparison`), Detached Causal Explain Map & Dual Bounds

### 6.1 Controlled Counterfactual Exploration (`ModelingComparison` & `sim/agent/`)

`mindie_agent/sim/ir/comparison.py`, `modeling/comparison.py`, and `agent/{compare,intervene,evaluator,analysis,api,expert,efficiency}.py` power agent-first counterfactual exploration:
- **Single-Engine Controlled Replay (`ModelingComparison`)**: Evaluates single-factor interventions (`--arm name:field=val`) and combined interventions (`--combine combo:arm1+arm2`) against a baseline `SimulationSpec` through the full compilation chain on the exact same `Engine` and workload, capturing `IncrementalMatrixEntry`, `IncrementalGainBreakdown`, `PruningAuditEntry`, and `MinimalNpuExperiment` recommendations without additive speedup extrapolation.
- **Explicit Deployment Role Contracts (`schema/scenario_contracts.py` & `WorkloadSpec.role`)**: Binds explicit serving roles (`colocated`, `prefill`, `decode`, `pd_prefill`, `pd_decode`, `pd_disaggregated`) with fail-closed validation of `ttft_slo_ms` and `tpot_slo_ms`, modeling cross-pool `PDConnector` KV transfer, cache reservation, and backpressure under `pd_disaggregated`.

The solver reads each overlay through the public `sim.calibration` package. `load_calibration_bundle` checks the manifest, `load_bound_primitives` verifies the bound table and `calibrated_solver_hardware` applies the declared hardware changes. For the selected step, `sim.agent.project_efficiency` reads the evaluated receipt. An explicit change to the step geometry goes through `sim.agent.evaluate_efficiency` with the bound model and hardware.

`sim.agent.inspect_checkpoint` accepts a resolved `ModelSpec`, a directory, a model identifier or an inline configuration. The model advisor reads parameter counts and resident bytes from this checkpoint. Efficiency analysis preserves hardware and runtime settings from a bound scenario. A standalone model object requires an explicit SKU.

Before emitting P/D launch scripts, the integration layer checks the winning configuration, pool bindings and feasibility receipt. It independently parses the scripts with `from_launch` and verifies parallel axes, roles and runtime settings. Scripts with a checkpoint placeholder or an external proxy dependency carry `template` status. Supply the required path, proxy executable and endpoints before deployment.

### 6.2 Detached Bidirectional `CausalExplainMap` & Resource Dual Bounds

- **Hash-Isolated `CausalExplainMap` (`sim/explain/trace_map.py`)**: Maintains a pure read-only side-table graph across six ordered stages (`spec_field -> policy_decision -> logical_op -> physical_kernel -> engine_event -> bottleneck`), supporting `1:N` expansions and `N:1` fusions without double-counting durations. It is **completely detached from `LogicalOpNode.provenance`** so editing human explanation prose never perturbs canonical IR digests. Callers can query forward impact from any Spec field (`--spec-field`) or trace backward root causes from any kernel or bottleneck (`--kernel-id`, `--bottleneck`).
- **Single-Execution Resource Bounds (`modeling/bounds.py`, `modeling/linear_program.py`, `ir/modeling_contracts.py`)**: Derives hardware lower bounds and dependency critical paths from the same `Engine` execution receipt, checking dual certificates and path witnesses via `check_bound_certificate` / `check_farkas_dual`; reads served by L2 incur zero compulsory HBM traffic, cleanly separating theoretical hardware floors, replayed gains, and untested headroom.

---

## 7. Zero-Math Read-Only Export Pipeline, 9 Canonical CLI Subcommands & Python SDK

`mindie_agent/sim/export/` is governed by a strict **Zero-Export-Math invariant** (`AG018`, statically banning secondary physics re-derivation or hidden re-runs), projecting sealed receipts into human- and agent-ready deliverables:

| Deliverable / Surface | Primary Audience | Key Capabilities & Guarantees |
| --- | --- | --- |
| **Bilingual Comparison Workbooks (`*_en.xlsx` & `*_zh.xlsx`)** | Capacity & Performance Architects | Zero-dependency ECMA-376 workbooks across 7 canonical sheets (`Summary & Ceiling`, `Kernel Breakdown & Regions`, `HBM & KV Memory`, `Pending & Provenance`, `Reconciliation_msprof`, `SLA Concurrency Ramp`, `Per-Op Trajectory & ABI`) with pre-populated cached formula values |
| **Zero-CDN Interactive Workbench (`.html`)** | Engineering Design Reviews | Self-contained offline HTML report with 7 interactive visual panels (Exposed Latency, Ceiling Waterfall, Ascend Log-Log Roofline, Per-Die HBM Wall, Multi-Stream Schedule, SLA Concurrency Ramp, and Per-Op Trajectory) and zero external CDN requests |
| **2-Tier Causal Timeline (`trace_view.json`)** | Kernel & Scheduling Engineers | `msprof` / Perfetto-compatible two-tier timeline (`< 25 MB` cap): **Tier-A** covers host/CANN dispatch, Ascend Hardware, HCCL/SDMA/AICPU services, and hardware counters; **Tier-B** renders intra-kernel DaVinci pipe lanes (`AICube`, `AIVec`, `MTE1–3`, `Fixpipe`, `Scalar`) |
| **AI-Agent Decision Brief (`agent_brief.json`)** | **AI Coding Agents** | Token-compact structured JSON digest (`< 8 KB`); MCP replies exceeding `8,192 B` spill atomically into `.runs/<run_id>/` behind SHA-256 verified `4,096 B` `read_artifact` chunks |
| **9 Canonical CLI Subcommands & Uniform I/O (`sim/cli/`)** | Developers & Automation | Scenario commands accept `--from-script` via `from_launch()`. All commands share `--format text\|md\|json`, atomic `--out`, `--json` (`mindie.result/1`), zero-spill `--stdout-only`, and `--schema` (`mindie-cli-schema/1`); unknown fields and retired aliases raise structured `SimDiagnosticError` (exit code `2`) |

Detached replay uses a `PhysicalKernelPlan`, the original `StepRequest` and an `EvaluatedOriginReceipt`. `project_sealed_winner` checks the plan, deployment and workload digests along with request scope, admission mode, geometry and explicit replica assignments. It joins ports, ABI evidence and durations by the full `occurrence_key`. Duplicate, missing or cross-plan evidence raises an error. Reading the report requires no reconstruction of a `Case` or further evaluation.

The installed wheel exposes `builtin` in the `mindie_agent.sim.bootstrap` entry point group. The installation gate loads and calls `register_stack_hooks` in isolation, then verifies the returned `StackHooks`, default stack and hardware backend.

### 9 Canonical CLI Subcommands & Python SDK Entrypoints

```bash
# 1. Bidirectional causal attribution and ordered trace first-divergence diff
mindie sim explain --from-script ./serve.sh --hardware a3 --phase decode --bs 16 --ctx 4096 --spec-field opt.fused_mc2
mindie sim explain --model qwen3-32b --hardware a3 --tp 4 --against-trace ./kernel_details.csv --format md --out ./explain.md

# 2. Single-step latency/bottleneck prediction (--step, default) or serving KPIs (--service)
mindie sim predict --model qwen3-32b --hardware a3 --tp 4 --step --phase decode --bs 32 --ctx 8192 --format json
mindie sim predict --model qwen3-32b --hardware a3 --num-devices 8 --tp 4 --dp 2 --service --tpot-slo-ms 25 --stdout-only --json

# 3. Controlled counterfactual arms and combined interventions (ModelingComparison)
mindie sim compare --model deepseek-v3.2 --hardware a3 --num-devices 16 --tp 2 --dp 8 --ep 16 \
  --arm mc2:opt.fused_mc2=1 --arm eplb:opt.force_eplb=true --combine both:mc2+eplb --format md

# 4. Reconcile predicted physical kernels against an observed trace or 4-layer capture
mindie sim reconcile --model qwen3-32b --hardware a3 --tp 4 --trace ./kernel_details.csv --json

# 5. Sweep parallel/batch/quant grids preserving OOM & failure records (with --budget-s pre-flight admission)
mindie sim sweep --model qwen3-32b --hardware a3 --num-devices 8 --tp-grid 2,4,8 --batch-grid 8,16,32 --mode step --budget-s 60

# 6. Inspect built-in models, Ascend SKUs, presets, and quant recipes; inspect or fit calibration bundles
mindie sim catalog --hardware
mindie sim catalog qwen3-32b --format json
mindie sim calibrate --sku Ascend910_9362

# 7. Stateless multi-SKU / colocated-vs-PD Pareto ceiling solver, 4D efficiency, and < 8 KB agent_brief
mindie sim ceiling --model qwen3-32b --skus Ascend910B4,Ascend910_9392 --devices-grid 4,8 \
  --deployment-mode compare_colocated_vs_pd --format json --stdout-only
```

Programmatic callers import clean-sheet typed entrypoints directly from `mindie_agent.sim`: `SimulationSpec`, `from_launch`, `UNSET`, `resolve_scenario`, `resolve_step`, `compute_resident_memory`, `compile_step`, `predict`, `analyze`, `compare`, `explain`, `reconcile`, `sweep`, `intervene`, `expert`, `CausalExplainMap`, `SimDiagnosticError`, and `CanonicalOriginSpine`.

### Scoring a single kernel from mathematics

`formula-score` needs a hardware SKU and a formula. It runs on the CPU without a checkpoint, trace or NPU. Pass a UTF-8 file on the execution host or an inline JSON object. This example describes a BF16 matrix product and compares it with a sample time of 330 µs.

```bash
mindie sim formula-score --hardware Ascend950DT_9582 --measured-us 330 --format json \
  --formula-json '{"name":"projection","inputs":[{"name":"x","shape":[4096,4096],"dtype":"bf16"}],"weights":[{"name":"w","shape":[4096,4096],"dtype":"bf16"}],"outputs":[{"name":"y","shape":[4096,4096],"dtype":"bf16"}],"stages":[{"inputs":["x","w"],"einsum":"mk,nk->mn","output":"y","tile_m":128,"tile_n":128}]}'
```

Python callers can import `FormulaTensorSpec`, `ContractionStage`, `VectorStage`, `FormulaKernelSpec`, `evaluate_formula_kernel` and `score_measured_kernel` from `mindie_agent.sim.api`. Both `FormulaKernelSpec.from_math` and `build_formula_kernel_from_math` build the same immutable ledger. Use an ordered list of stages with one producer per tensor. The alternative explicit form accepts `equations`, `matrix_flops` pairs such as `[["bf16",137438953472]]`, `vector_ops_fp32` and `fixpipe_bytes`. A document that mixes hand-supplied arithmetic counts with stages is rejected.

- `modeling/formula_math.py` derives twice the product of free and reduction extents for a binary contraction. `precision` selects the Cube mode and the destination dtype defines FIX writeback. `mk,enk->mn` selects one expert per packed row. `emk,enk->emn` allows padding. Use `expert_token_distribution` for valid rows or `active_groups` for equal work. The maximum active expert load divided by its mean supplies the skew estimate. Each row pays its own packed tail and MX scale for every group of 32.
- Vector stages count scalar operations, including comparisons and one operation per transcendental. The counts describe the declared algorithm. For example, top-k defaults to repeated selection. Set `topk_method` to `tournament` for a padded binary tree with winner-path updates. A weighted sum uses one multiply per element and one fewer addition per row. For `elementwise`, specify `ops_per_element` when more than one operation is required.
- Internal values in `intermediates` stay on chip under the default `sram_verified=true` tiling assumption. Supply `sram_working_set_bytes` for a known tile, or set `sram_verified=false` to use peak live intermediate bytes. Explicit limits constrain the participating UB and L1 budget. Overflow charges one HBM store and one load per spilled value and records a diagnostic. Set `spill_on_sram_overflow=false` to reject overflow.
- `modeling/formula_supply.py` resolves the die's nominal peaks and the bundled primitive table. A bare Python `Device` keeps its declared physical bus unless a table is supplied explicitly. `modeling/formula.py` takes the maximum physical service time over Cube, FIX, vector, directional HBM, optional MTE2/MTE3, L2 and link work. Shared Cube modes serialize. `l_star_us` equals `resource_limit_us`. Only `projected_us` includes calibrated service, P01 cold transfers, integer tile waves, skew, the launch floor and P13 barriers. It estimates execution under the declared workload and may overstate an on-chip transfer when only an aggregate FIX calibration is available.
- `modeling/formula_scorecard.py` reports arithmetic intensity, the Cube-to-HBM ridge, per-pipe floors, achieved rates and the ratio of measured time to the physical bound. Vector operations count toward total work. MFU counts Cube FLOPs against the dominant precision peak and is zero for a pure vector kernel. MBU uses the read/write mix of compulsory bytes. Unmeasured metrics serialize as `null`. A headroom ratio describes an upper bound on potential speedup.

The wire vocabulary in `schema/roofline.py` and the CLI share two tiers. A physical bound above 102% of measured time fails first. Below 15 µs of physical work, measurements up to 1.5 times the projection pass, up to 2 times warn and larger ratios fail. For larger kernels the following fractions apply.

| Dominant resource | Metric | `deepseek_strict` | `standard` | Warning interval below target |
| --- | --- | --- | --- | --- |
| Cube | MFU | 0.90 | 0.85 | 0.05 |
| HBM | MBU | 0.55 | 0.50 | 0.07 |
| FIX, vector, link, explicit copy or L2 | Physical bound / measured time | 0.70 | 0.60 | None |

Both `fail_below_bar` and `fail_physics_inversion` return exit code 3 with the scorecard intact. `pass`, `warn_headroom` and `unmeasured` return 0.

---

## 8. Machine-Checked Architecture Ownership Manifest (`AG015-A`)

`AG015-A` in `scripts/ci/sim/check_arch_governance.py` assigns every governed simulator file (`.py`, `.c`, `.h`, or `.json`) to exactly one subsystem. The 17 subsystem IDs and their `allowed_edges` must match the solid nodes and arrows in the canonical Mermaid diagram immediately below. Each arrow points from importer to dependency, and every runtime cross-subsystem import requires an allowed edge. Both language versions share the exact byte-for-byte manifest JSON and dependency graph.

The Sim pre-gate (`scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity`) enforces the full module import DAG, strict L3 leaf purity, `DAG-FE-WALL` (banning backend imports of `sim/frontend/`), and `SIM-PURITY-01` (banning `catalog/obligation_deriver.py` from importing `sim/frontend/`), requiring zero cyclic strongly connected components (SCCs) across the Hub and leaf groups.

### L0 IR, Four-Layer Tensor Geometry & Total Typing

- `ir/tensor_geometry.py` defines the four orthogonal tensor geometry contracts (`LogicalTensorGeom`, `AllocatedStorageGeom`, `AbiPhysicalViewGeom`, `StepAccessFootprint`), isolating mathematical dimensions, resident pools, ABI parameter views, and per-step access footprints.
- `ir/conservation.py` and `catalog/obligation_deriver.py` own independent step-boundary source obligations (`SourceObligationLedger`, `StepBoundary`, `admit_logical_graph`, `VerifiedLogicalProgram`) verified prior to physical lowering.
- `ir/comparison.py` and `modeling/comparison.py` define controlled single-engine counterfactual comparison contracts (`ModelingComparison`, `IncrementalMatrixEntry`, `MinimalNpuExperiment`), while `explain/trace_map.py` defines the hash-isolated `CausalExplainMap`.
- `ir/op_semantics.py` defines `OpAlgebraicSemantics` as a closed 12-branch union; `ir/leaf_specs.py` defines `AicpuCommKernelSpec` as the standalone 12th variant of the closed `LeafKernelSpec` union.
- `ir/window_lag.py` defines `TransferOffloadSemantics` and `PositiveLagWindowSpec`, stating four credit-lag and cut axioms for positive-lag windows.
- `ir/bindings.py` defines the bijective tagged wire codec `sim.canonical_wire/2` (`$slot`, `$f64`, `$tuple`, `$type`), enforced by `TT09_CODEC_BIJECTION` requiring unconditional emission of declared and inherited fields in `canonical_fields()` and forbidding `compare=False` in `ir/`.
- `ir/comm_group_algebra.py` defines ordered mixed-radix rank-lattice fibers in `("tp", "pcp", "pp", "dp")` order; `ir/subgraph_conservation.py` defines `SemanticWorkItem` and `SubgraphConservationReceipt`; `ir/graph_rewriter.py` provides controlled def-use SSA rewriting primitives preserving topological order and state ownership.

<!-- ag015:architecture-manifest:start -->
```json
{
  "schema": "mindie-sim.ag015-architecture-manifest/1",
  "bilingual_mirror_required": true,
  "subsystems": [
    {
      "id": "L0_SCHEMA",
      "layer": "L0",
      "interface": "ir/tensor_geometry.py defines the four orthogonal tensor geometries; ir/conservation.py defines independent step-boundary obligations; ir/comparison.py and ir/modeling_contracts.py define read-only comparison and execution reports; schema/{runtime,scenario,stack}_*.py own decomposed typed contracts.",
      "selectors": [
        "mindie_agent/sim/schema/**",
        "mindie_agent/sim/_data/certification/*.json",
        "mindie_agent/sim/coverage/**",
        "mindie_agent/sim/ir/**"
      ],
      "allowed_edges": []
    },
    {
      "id": "L0_SPEC",
      "layer": "L0",
      "interface": "spec/types.py owns pure-intent SimulationSpec (6 orthogonal groups + ExpertOverrides + UNSET); spec/launch.py owns unified 6-in-1 zero-execution from_launch(); spec/diagnostics.py owns structured SimDiagnosticError.",
      "selectors": [
        "mindie_agent/sim/spec/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L1_WORKLOAD",
      "layer": "L1",
      "selectors": [
        "mindie_agent/sim/workload/**",
        "mindie_agent/sim/_data/workloads/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L1_HW_PRIM_ABI",
      "layer": "L1",
      "interface": "The sealed ABI matrices distinguish scale-free BF16 Engram gathers from INT8 and MXFP8 gathers with a scale plane.",
      "selectors": [
        "mindie_agent/sim/backends/**",
        "mindie_agent/sim/primitives/**",
        "mindie_agent/sim/hardware_derivation.py",
        "mindie_agent/sim/custom_hardware.py",
        "mindie_agent/sim/_data/abi/*.json",
        "mindie_agent/sim/_data/primitives/*.json",
        "mindie_agent/sim/_data/profiles/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L1_CATALOG",
      "layer": "L1",
      "interface": "catalog/obligation_deriver.py derives step obligations independently under SIM-PURITY-01 without importing sim/frontend/.",
      "selectors": [
        "mindie_agent/sim/catalog/**",
        "mindie_agent/sim/model_catalog.py",
        "mindie_agent/sim/feature_mechanisms.py",
        "mindie_agent/sim/_data/model_configs/*.json",
        "mindie_agent/sim/_data/checkpoints/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI"
      ]
    },
    {
      "id": "L2_RESOLVE",
      "layer": "L2",
      "interface": "resolve/{scenario,step,memory,stack_rules,stack_solvers,quantization,deployment,stack_hooks}.py lower SimulationSpec into static ResolvedScenario, Stage-1 ResidentMemoryReceipt, and dynamic ResolvedStep using declarative _data/stacks/*.json profiles.",
      "selectors": [
        "mindie_agent/sim/resolve/**",
        "mindie_agent/sim/_data/stacks/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG"
      ]
    },
    {
      "id": "L2_HUB_RESOLVERS",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/hub/__init__.py",
        "mindie_agent/sim/hub/abi/__init__.py",
        "mindie_agent/sim/hub/abi/port_projection.py",
        "mindie_agent/sim/hub/abi/query_attention.py",
        "mindie_agent/sim/hub/abi/query_indexer.py",
        "mindie_agent/sim/hub/abi/resolver.py",
        "mindie_agent/sim/hub/abi/rule_engine.py",
        "mindie_agent/sim/hub/abi/signatures.py",
        "mindie_agent/sim/hub/abi/spec_loader.py",
        "mindie_agent/sim/hub/abi/types.py",
        "mindie_agent/sim/hub/abi_resolver.py",
        "mindie_agent/sim/hub/feature_resolver.py",
        "mindie_agent/sim/hub/hardware_env.py",
        "mindie_agent/sim/hub/quant_resolver.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG"
      ]
    },
    {
      "id": "L2_ENGINE_RUNTIME",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/runtime/**",
        "mindie_agent/sim/prediction/engine_periodic/**",
        "mindie_agent/sim/prediction/engine.py",
        "mindie_agent/sim/prediction/graph.py",
        "mindie_agent/sim/prediction/network/exposed_breakdown.py",
        "mindie_agent/sim/prediction/network/exposed_program.py",
        "mindie_agent/sim/prediction/network/metrics.py",
        "mindie_agent/sim/prediction/network/resource_attribution.py",
        "mindie_agent/sim/prediction/network/step_metrics.py",
        "mindie_agent/sim/prediction/network/unmodeled_gate.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_PROGRAM_SCHED",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/program/**",
        "mindie_agent/sim/prediction/scheduling/**",
        "mindie_agent/sim/prediction/values/**",
        "mindie_agent/sim/prediction/binding_provenance.py",
        "mindie_agent/sim/prediction/mechanism.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
        "mindie_agent/sim/prediction/results.py",
        "mindie_agent/sim/prediction/streams.py",
        "mindie_agent/sim/prediction/tensors.py",
        "mindie_agent/sim/prediction/lowering.py",
        "mindie_agent/sim/prediction/ssa/**",
        "mindie_agent/sim/prediction/ssa_builder.py",
        "mindie_agent/sim/prediction/structure_groups.py",
        "mindie_agent/sim/prediction/structure_types.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/superkernel_fusion.py",
        "mindie_agent/sim/prediction/ownership.py",
        "mindie_agent/sim/prediction/projections.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transactions.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_COLLECTIVES",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L2_COLLECTIVES",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/collectives/**",
        "mindie_agent/sim/prediction/communication.py",
        "mindie_agent/sim/prediction/topology.py",
        "mindie_agent/sim/prediction/sharding/local_tp.py",
        "mindie_agent/sim/prediction/sharding/ports_geometry.py",
        "mindie_agent/sim/prediction/sharding/ports_projection.py",
        "mindie_agent/sim/prediction/sharding/routing.py",
        "mindie_agent/sim/prediction/sharding/sequence_parallel.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_CAPACITY_OFFLOAD",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/capacity/**",
        "mindie_agent/sim/prediction/cache_path/**",
        "mindie_agent/sim/prediction/cache_execution/**",
        "mindie_agent/sim/prediction/offload/**",
        "mindie_agent/sim/prediction/cache_representation.py",
        "mindie_agent/sim/prediction/memory_traffic.py",
        "mindie_agent/sim/prediction/prefix_reads.py",
        "mindie_agent/sim/prediction/memory_accounting.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING"
      ]
    },
    {
      "id": "L3_OPERATORS_SHARDING",
      "layer": "L3",
      "selectors": [
        "mindie_agent/sim/prediction/operators/**",
        "mindie_agent/sim/prediction/execution/__init__.py",
        "mindie_agent/sim/prediction/execution/cohort.py",
        "mindie_agent/sim/prediction/execution/cohort_launch.py",
        "mindie_agent/sim/prediction/execution/cohort_native.py",
        "mindie_agent/sim/prediction/execution/cohort_reuse.py",
        "mindie_agent/sim/prediction/execution/cohort_traffic.py",
        "mindie_agent/sim/prediction/execution/context.py",
        "mindie_agent/sim/prediction/execution/decode_probe.py",
        "mindie_agent/sim/prediction/execution/dispatch.py",
        "mindie_agent/sim/prediction/execution/layer_runs.py",
        "mindie_agent/sim/prediction/execution/leaf_replay.py",
        "mindie_agent/sim/prediction/execution/matrix_replay.py",
        "mindie_agent/sim/prediction/execution/operator_replay.py",
        "mindie_agent/sim/prediction/execution/rank_ledger.py",
        "mindie_agent/sim/prediction/execution/serving_io.py",
        "mindie_agent/sim/prediction/execution/streams.py",
        "mindie_agent/sim/prediction/execution/submission.py",
        "mindie_agent/sim/prediction/execution/weight_prefetch.py",
        "mindie_agent/sim/prediction/scheduler/**",
        "mindie_agent/sim/prediction/fusion/__init__.py",
        "mindie_agent/sim/prediction/fusion/bridge.py",
        "mindie_agent/sim/prediction/fusion/control_rewrite.py",
        "mindie_agent/sim/prediction/fusion/graph.py",
        "mindie_agent/sim/prediction/fusion/pool.py",
        "mindie_agent/sim/prediction/sharding/__init__.py",
        "mindie_agent/sim/prediction/sharding/context_parallel.py",
        "mindie_agent/sim/prediction/disaggregated/**",
        "mindie_agent/sim/prediction/pd_connector/**",
        "mindie_agent/sim/prediction/__init__.py",
        "mindie_agent/sim/prediction/api.py",
        "mindie_agent/sim/prediction/body_evaluation.py",
        "mindie_agent/sim/prediction/call_builders.py",
        "mindie_agent/sim/prediction/evaluation.py",
        "mindie_agent/sim/prediction/feedforward.py",
        "mindie_agent/sim/prediction/graph_analysis.py",
        "mindie_agent/sim/prediction/implementation_selection.py",
        "mindie_agent/sim/prediction/operator_analysis.py",
        "mindie_agent/sim/prediction/rewrite.py",
        "mindie_agent/sim/prediction/semantic_regions.py",
        "mindie_agent/sim/prediction/structure.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/network/__init__.py",
        "mindie_agent/sim/prediction/network/analysis.py",
        "mindie_agent/sim/prediction/network/attribution.py",
        "mindie_agent/sim/prediction/network/capacity_window.py",
        "mindie_agent/sim/prediction/network/cost.py",
        "mindie_agent/sim/prediction/network/peaks.py",
        "mindie_agent/sim/prediction/network/sla.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L4_HUB_SPINE",
      "layer": "L4",
      "selectors": [
        "mindie_agent/sim/hub/evaluator.py",
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/hub/leaf_registry.py",
        "mindie_agent/sim/hub/lowering/__init__.py",
        "mindie_agent/sim/hub/lowering/abi_ports.py",
        "mindie_agent/sim/hub/lowering/abi_query.py",
        "mindie_agent/sim/hub/lowering/compile.py",
        "mindie_agent/sim/hub/lowering/contraction_operands.py",
        "mindie_agent/sim/hub/lowering/contractions.py",
        "mindie_agent/sim/hub/lowering/kernel_spec.py",
        "mindie_agent/sim/hub/lowering/physical_inputs.py",
        "mindie_agent/sim/hub/lowering/seal.py",
        "mindie_agent/sim/hub/lowering/semantics.py",
        "mindie_agent/sim/hub/lowering/specs_domain.py",
        "mindie_agent/sim/hub/lowering/specs_matrix_attn.py",
        "mindie_agent/sim/hub/lowering/ssa_ops.py",
        "mindie_agent/sim/hub/lowering/types.py",
        "mindie_agent/sim/hub/lowering/values.py",
        "mindie_agent/sim/hub/roofline.py",
        "mindie_agent/sim/hub/spine.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5B_MODELING_SOLVE_EXPORT_CLI"
      ]
    },
    {
      "id": "L5A_FRONTEND",
      "layer": "L5a",
      "interface": "Clean-sheet mechanism micro-capsules and driver isolated behind DAG-FE-WALL (zero incoming edges from L0..L4); emits pure-SSA LogicalModelGraph with 4 orthogonal tensor geometries.",
      "selectors": [
        "mindie_agent/sim/frontend/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L5B_EXPLAIN",
      "layer": "L5b",
      "interface": "Detached 1:N / N:1 CausalExplainMap and --against-trace first-divergence attribution; imports L0_SCHEMA only so explanation prose never perturbs IR hashes.",
      "selectors": [
        "mindie_agent/sim/explain/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L5B_MODELING_SOLVE_EXPORT_CLI",
      "layer": "L5b",
      "interface": "Counterfactual ModelingComparison, Agent API (agent/**), canonical 9-subcommand CLI (cli/**), sweeps, modeling bounds, and zero-math read-only export/**.",
      "selectors": [
        "mindie_agent/sim/modeling/**",
        "mindie_agent/sim/sweep/**",
        "mindie_agent/sim/solve.py",
        "mindie_agent/sim/reporting.py",
        "mindie_agent/sim/runtime_advisor.py",
        "mindie_agent/sim/sku_comparison.py",
        "mindie_agent/sim/export/**",
        "mindie_agent/sim/agent/**",
        "mindie_agent/sim/cli/**",
        "mindie_agent/sim/onboarding/**",
        "mindie_agent/sim/prediction/spine.py",
        "mindie_agent/sim/api.py",
        "mindie_agent/sim/dfx_trace.py",
        "mindie_agent/sim/__init__.py",
        "mindie_agent/sim/__main__.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_WORKLOAD",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L4_HUB_SPINE",
        "L5A_FRONTEND",
        "L5B_EXPLAIN",
        "L5_OBSERVATIONS_SSOT"
      ]
    },
    {
      "id": "L5_OBSERVATIONS_SSOT",
      "layer": "L5b",
      "selectors": [
        "mindie_agent/sim/observations/**",
        "mindie_agent/sim/structure/**",
        "mindie_agent/sim/cohort_accuracy.py",
        "mindie_agent/sim/study.py",
        "mindie_agent/sim/calibration/**",
        "mindie_agent/sim/reconciliation/**",
        "mindie_agent/sim/prediction/structure_graph.py",
        "mindie_agent/sim/prediction/structure_inputs.py",
        "mindie_agent/sim/prediction/structure_physical.py",
        "mindie_agent/sim/prediction/structure_scan.py",
        "mindie_agent/sim/prediction/structure_subgraph_abi.py",
        "mindie_agent/sim/prediction/structure_subgraphs.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING",
        "L4_HUB_SPINE",
        "L5A_FRONTEND",
        "L5B_MODELING_SOLVE_EXPORT_CLI"
      ]
    }
  ]
}
```
<!-- ag015:architecture-manifest:end -->

### Layered Subsystem Dependencies

```mermaid
flowchart TD
    L0_SCHEMA["L0_SCHEMA (L0)<br/>ir/** (tensor_geometry, conservation, comparison, modeling_contracts, graph_rewriter, unified DTypeCode), schema/** (runtime_*, scenario_*, stack_*, parallel, bench_matrix), coverage/**, _data/certification/*.json"]
    L0_SPEC["L0_SPEC (L0)<br/>spec/** (SimulationSpec 6 groups + ExpertOverrides + UNSET, unified 6-in-1 zero-execution from_launch, SimDiagnosticError, CompositionReceipt)"]
    L1_WORKLOAD["L1_WORKLOAD (L1)<br/>workload/**, _data/workloads/*.json<br/>Session workload profiles and bounded token-count ingress"]
    L1_HW_PRIM_ABI["L1_HW_PRIM_ABI (L1)<br/>backends/**, primitives/**, hardware_derivation.py, custom_hardware.py, _data/{abi,primitives,profiles}/*.json<br/>Ascend + Neutral Primitives ONLY (AG015-C), Single PrimitiveTable SSOT (AG019)"]
    L1_CATALOG["L1_CATALOG (L1)<br/>catalog/** (incl. obligation_deriver.py under SIM-PURITY-01), model_catalog.py, feature_mechanisms.py, _data/{model_configs,checkpoints}/*.json"]
    L2_RESOLVE["L2_RESOLVE (L2)<br/>resolve/** (scenario, step, memory, stack_rules*, stack_solvers, quantization, deployment, stack_hooks), _data/stacks/*.json<br/>Static ResolvedScenario, Stage-1 ResidentMemoryReceipt, dynamic ResolvedStep"]
    L2_HUB_RESOLVERS["L2_HUB_RESOLVERS (L2)<br/>hub/abi/** (9 table-driven modules, zero sibling private imports), hub/{abi_resolver,feature_resolver,hardware_env,quant_resolver}.py"]
    L2_ENGINE_RUNTIME["L2_ENGINE_RUNTIME (L2)<br/>prediction/{runtime,engine_periodic}/**, engine.py, graph.py, network/{exposed_*,metrics,resource_attribution,step_metrics,unmodeled_gate}.py<br/>Discrete-event Engine (Python + C11 ABI v2), directional L2 residency"]
    L2_PROGRAM_SCHED["L2_PROGRAM_SCHED (L2)<br/>prediction/{program,scheduling,values,ssa}/**, ssa_builder.py, binding_provenance.py, structure_types.py, structure_groups.py, fusion_regions.py"]
    L2_COLLECTIVES["L2_COLLECTIVES (L2)<br/>prediction/collectives/** (incl. directed_obligations.py, port_geometry.py, reshard_projection.py, moe_transport.py), sharding/{local_tp,ports_geometry,ports_projection,routing,sequence_parallel}.py, communication.py, topology.py"]
    L2_CAPACITY_OFFLOAD["L2_CAPACITY_OFFLOAD (L2)<br/>prediction/{capacity,cache_path,cache_execution,offload}/**, cache_representation.py, memory_traffic.py, prefix_reads.py, memory_accounting.py"]
    L3_OPERATORS_SHARDING["L3_OPERATORS_SHARDING (L3)<br/>prediction/operators/** (22 families, 66 modules), prediction/execution/** (incl. leaf_replay.py, matrix_replay.py), scheduler/**, fusion/**, disaggregated/**, pd_connector/**, semantic_regions.py"]
    L4_HUB_SPINE["L4_HUB_SPINE (L4)<br/>hub/lowering/** (15 pure-SSA modules incl. contraction_operands.py & ssa_ops.py), hub/{evaluator,graph_rewrite,leaf_registry,roofline,spine}.py"]
    L5A_FRONTEND["L5A_FRONTEND (L5a — DAG-FE-WALL)<br/>frontend/** (21 mechanism micro-capsule & driver modules; zero incoming edges from L0..L4)<br/>Pure-SSA LogicalModelGraph + 4 orthogonal tensor geometries"]
    L5B_EXPLAIN["L5B_EXPLAIN (L5b — Detached Explain Side-Table)<br/>explain/** (CausalExplainMap, --against-trace diff_trace.py, render.py)<br/>Imports L0_SCHEMA only; zero IR hash perturbation"]
    L5B_MODELING_SOLVE_EXPORT_CLI["L5B_MODELING_SOLVE_EXPORT_CLI (L5b)<br/>agent/**, cli/** (9 canonical commands), modeling/** (ModelingComparison & dual bounds), export/** (read-only AG018), sweep/**, solve.py, reporting.py, runtime_advisor.py, sku_comparison.py, onboarding/**"]
    L5_OBSERVATIONS_SSOT["L5_OBSERVATIONS_SSOT (L5b)<br/>observations/**, structure/**, calibration/**, reconciliation/**, prediction/structure_{graph,inputs,physical,scan,subgraph_abi,subgraphs}.py, cohort_accuracy.py, study.py"]

    subgraph RETIRED["Retired Pre-Rewrite Shells (Excluded from AG015-A Runtime Graph)"]
        W0_RET["Legacy dual-track operator shells, monolithic schema records, and pre-rewrite frontend/compose/stack/public wrappers were physically removed and locked out by AG026, AG027, and DAG-FE-WALL."]
    end

    L0_SPEC --> L0_SCHEMA
    L1_WORKLOAD --> L0_SCHEMA
    L1_HW_PRIM_ABI --> L0_SCHEMA
    L1_CATALOG --> L0_SCHEMA
    L1_CATALOG --> L1_HW_PRIM_ABI

    L2_RESOLVE --> L0_SCHEMA
    L2_RESOLVE --> L0_SPEC
    L2_RESOLVE --> L1_HW_PRIM_ABI
    L2_RESOLVE --> L1_CATALOG

    L2_HUB_RESOLVERS --> L0_SCHEMA
    L2_HUB_RESOLVERS --> L1_HW_PRIM_ABI
    L2_HUB_RESOLVERS --> L1_CATALOG

    L2_ENGINE_RUNTIME --> L0_SCHEMA
    L2_ENGINE_RUNTIME --> L2_PROGRAM_SCHED

    L2_PROGRAM_SCHED --> L0_SCHEMA
    L2_PROGRAM_SCHED --> L1_HW_PRIM_ABI
    L2_PROGRAM_SCHED --> L1_CATALOG
    L2_PROGRAM_SCHED --> L2_HUB_RESOLVERS
    L2_PROGRAM_SCHED --> L2_ENGINE_RUNTIME
    L2_PROGRAM_SCHED --> L2_COLLECTIVES
    L2_PROGRAM_SCHED --> L4_HUB_SPINE

    L2_COLLECTIVES --> L0_SCHEMA
    L2_COLLECTIVES --> L1_HW_PRIM_ABI
    L2_COLLECTIVES --> L1_CATALOG
    L2_COLLECTIVES --> L2_ENGINE_RUNTIME
    L2_COLLECTIVES --> L2_PROGRAM_SCHED

    L2_CAPACITY_OFFLOAD --> L0_SCHEMA
    L2_CAPACITY_OFFLOAD --> L1_CATALOG
    L2_CAPACITY_OFFLOAD --> L2_ENGINE_RUNTIME
    L2_CAPACITY_OFFLOAD --> L2_PROGRAM_SCHED
    L2_CAPACITY_OFFLOAD --> L2_COLLECTIVES
    L2_CAPACITY_OFFLOAD --> L3_OPERATORS_SHARDING

    L3_OPERATORS_SHARDING --> L0_SCHEMA
    L3_OPERATORS_SHARDING --> L1_HW_PRIM_ABI
    L3_OPERATORS_SHARDING --> L1_CATALOG
    L3_OPERATORS_SHARDING --> L2_HUB_RESOLVERS
    L3_OPERATORS_SHARDING --> L2_ENGINE_RUNTIME
    L3_OPERATORS_SHARDING --> L2_PROGRAM_SCHED
    L3_OPERATORS_SHARDING --> L2_COLLECTIVES
    L3_OPERATORS_SHARDING --> L2_CAPACITY_OFFLOAD
    L3_OPERATORS_SHARDING --> L4_HUB_SPINE

    L4_HUB_SPINE --> L0_SCHEMA
    L4_HUB_SPINE --> L1_HW_PRIM_ABI
    L4_HUB_SPINE --> L1_CATALOG
    L4_HUB_SPINE --> L2_RESOLVE
    L4_HUB_SPINE --> L2_HUB_RESOLVERS
    L4_HUB_SPINE --> L2_ENGINE_RUNTIME
    L4_HUB_SPINE --> L2_PROGRAM_SCHED
    L4_HUB_SPINE --> L2_COLLECTIVES
    L4_HUB_SPINE --> L2_CAPACITY_OFFLOAD
    L4_HUB_SPINE --> L3_OPERATORS_SHARDING
    L4_HUB_SPINE --> L5B_MODELING_SOLVE_EXPORT_CLI

    L5A_FRONTEND --> L0_SCHEMA
    L5A_FRONTEND --> L0_SPEC
    L5A_FRONTEND --> L1_CATALOG
    L5A_FRONTEND --> L2_RESOLVE
    L5A_FRONTEND --> L2_ENGINE_RUNTIME
    L5A_FRONTEND --> L2_PROGRAM_SCHED
    L5A_FRONTEND --> L2_COLLECTIVES
    L5A_FRONTEND --> L4_HUB_SPINE

    L5B_EXPLAIN --> L0_SCHEMA

    L5B_MODELING_SOLVE_EXPORT_CLI --> L0_SCHEMA
    L5B_MODELING_SOLVE_EXPORT_CLI --> L0_SPEC
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_WORKLOAD
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_HW_PRIM_ABI
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_CATALOG
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_RESOLVE
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_HUB_RESOLVERS
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_ENGINE_RUNTIME
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_PROGRAM_SCHED
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_COLLECTIVES
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_CAPACITY_OFFLOAD
    L5B_MODELING_SOLVE_EXPORT_CLI --> L3_OPERATORS_SHARDING
    L5B_MODELING_SOLVE_EXPORT_CLI --> L4_HUB_SPINE
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5A_FRONTEND
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5B_EXPLAIN
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5_OBSERVATIONS_SSOT

    L5_OBSERVATIONS_SSOT --> L0_SCHEMA
    L5_OBSERVATIONS_SSOT --> L0_SPEC
    L5_OBSERVATIONS_SSOT --> L1_HW_PRIM_ABI
    L5_OBSERVATIONS_SSOT --> L1_CATALOG
    L5_OBSERVATIONS_SSOT --> L2_RESOLVE
    L5_OBSERVATIONS_SSOT --> L2_HUB_RESOLVERS
    L5_OBSERVATIONS_SSOT --> L2_ENGINE_RUNTIME
    L5_OBSERVATIONS_SSOT --> L2_PROGRAM_SCHED
    L5_OBSERVATIONS_SSOT --> L2_COLLECTIVES
    L5_OBSERVATIONS_SSOT --> L3_OPERATORS_SHARDING
    L5_OBSERVATIONS_SSOT --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L5A_FRONTEND
    L5_OBSERVATIONS_SSOT --> L5B_MODELING_SOLVE_EXPORT_CLI

    W0_RET -. "physically removed" .-> L5A_FRONTEND

    style RETIRED fill:#fff0f0,stroke:#c00,stroke-dasharray: 5 5
    style W0_RET fill:#ffe0e0,stroke:#c00,stroke-dasharray: 5 5
```

---

## Further Reading

- [MindIE-Agent System Architecture](../architecture.en.md): Single-package acyclic layering, daemonless cluster coordination, and lazy cross-engine adapters.
- [AI-Agent Integration Architecture (AI-Agent-as-a-User)](./agent-integration.en.md): 9-host SSOT integration and compact `agent_brief.json` consumption workflows.
- [CLI, MCP Gateway & Knowledge Reference](../cli-and-mcp.en.md) · [Multi-Platform & Live Cluster Verification](../verification.en.md) · [Documentation Anti-Drift Governance](../doc-governance.en.md)
