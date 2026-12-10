# Causal Performance Simulator Architecture (MindIE-Sim)

[简体中文](./mindie-sim.md) · [System Architecture](../architecture.en.md) · [Agent Integration](./agent-integration.en.md) · [CLI & MCP Reference](../cli-and-mcp.en.md) · [Glossary](../glossary.en.md)

Before deploying a hundred-billion-parameter MoE, multimodal VLM, or Diffusion/DiT model on an Ascend cluster, infrastructure engineers and AI coding agents face three high-stakes questions: **Will this checkpoint and KV cache actually fit per die? Which parallel topology and Prefill-Decode (`PD`) disaggregation ratio meets our TTFT / TPOT latency SLAs at highest goodput? And where is wall-clock step time truly going—Cube compute, HBM bandwidth, HCCS/RoCE collectives, or host launch bubbles—relative to the theoretical silicon ceiling?**

`mindie_agent.sim` (CLI `mindie sim` / `mindie-agent sim`) is a **runtime-agnostic, first-principles, single-spine causal performance simulator** built for both AI coding agents and performance engineers. Running on **pure CPU with zero `torch`/`torch_npu` device context, zero weight tensor loading, and zero physical NPU leases**, it evaluates standalone operators, fused subgraphs, full-model forward passes, 4-stage optimization waterfalls, and full-grid SLA/PD Pareto frontiers on one unified discrete-event `Engine` and one sealed `PrimitiveTable`.

---

## 1. Design Goals & Five-Layer Causal Modeling Pipeline

Rather than fitting empirical per-model multipliers or back-solving kernel parameters from end-to-end latency residuals, `mindie_agent.sim` cleanly separates three orthogonal dimensions:
1. **Structural Fidelity**: Preserves native model layers `0..L-1` (including speculative draft heads and heterogeneous hybrid blocks), logical and physical tensor shapes/strides/layouts, explicit contiguous copy operators, C-ABI bindings, stream/event DAG dependencies, and on-chip buffer capacities (`L1 Buffer`, `L0A`, `L0B`, `L0C`, `UB`, `L2 Cache`).
2. **Causal Timing**: Advances all compute units, memory controllers, and interconnect links on a single discrete-event clock governed by true predecessor readiness and shared-resource contention, supporting both rapid screening recipes and detailed tiled pipeline schedules (`OwnerScheduleSpec`).
3. **Calibration vs. Blind Generalization**: Operates directly from nominal silicon specifications when uncalibrated; when custody-verified silicon calibration bundles are supplied, updates only declared primitive service curves while keeping held-out shapes and topologies strictly blind for generalization grading.

Stage E exposes three admission planes. Plane 1 defaults to `CERTIFIED_SHIPPING`. The sealed five-tuple ledger binds the model family and checkpoint fingerprint, effective quantization, SKU, stack pin and CANN version, and verified workload scope. An explicit `UNCERTIFIED_STRUCTURAL_PROBE` runs with its own provenance. Archived A2 targets are outside shipping certification.

Plane 2 uses `ideal-target` to model the hardware primitive envelope and emits `THEORETICAL_UPPER_BOUND`. Use `mindie sim headroom` to compare shipping-stack and ideal-target timings for the same workload and inspect the roofline floor. Pass `--admission-mode uncertified_structural_probe` for a structural comparison while shipping evidence is pending.

Plane 3 records onboarding gaps as `DIAGNOSTIC_UNSEALED`. Execution and export reject that provenance. The developer closure skill documents how to collect scoped evidence and audit a proposed ledger.

### 1.1 Five-Layer Causal Modeling Pipeline & Runtime Stack Firewall

Every CLI command (`report`, `solve`, `export`, `matrix`) and Python SDK call resolves inputs once through the **Unified Prediction Spine**, freezing an immutable scenario contract and physical plan before executing bottom-up across the **Five-Layer Causal Modeling Pipeline**:

```mermaid
flowchart LR
    subgraph L_IN["Inputs & Pluggable Stack Firewall"]
        CFG["Model Geometry & Streaming Quant Maps (56 Built-In Models + 5 Workload Profiles + safetensors / ModelSlim)"]
        HW["Ascend Silicon Profiles & Sealed Primitive Tables (A2 / A3 Dual-Die / A5 + Custom SKUs)"]
        STK["Pluggable Runtime Stack (RuntimeStackAdapter: vllm-ascend / diffusion-native / ideal-target / raw-eager)"]
    end

    SPINE["Unified Prediction Spine (Freeze Scenario Contract & Physical Kernel Plan)"]

    subgraph PIPELINE["Five-Layer Causal Modeling Pipeline"]
        STAGE1["Layer 1: Silicon Primitives & 4-Tier Fabric (Cube / Vector / MTE / HBM / SIO / HCCS / RoCE)"]
        STAGE2["Layer 2: Track A Operator Lowering (Frontend Graph, Hub ABI Resolution, L3 Leaves)"]
        STAGE3["Layer 3: Subgraph Fusion & Parallel Sharding (TP / DP / EP / PP / CP / SP & Multi-Stream Overlap)"]
        STAGE4["Layer 4: Full-Model Forward & Per-Die Memory Ledger (Native Layers 0..L-1 + ResidentMemoryReceipt)"]
        STAGE5["Layer 5: Service Workloads & SLA/PD Solvers (Colocated / PD Queues + 4-Stage Waterfall + L* Bounds)"]
        STAGE1 --> STAGE2 --> STAGE3 --> STAGE4 --> STAGE5
    end

    subgraph OUT["Zero-Math Read-Only Deliverables"]
        XLSX["Comparison Workbooks (.xlsx) & Offline Interactive Explorer (.html)"]
        TRC["msprof-Compatible Timelines (trace_view.json) & Bench Plans"]
        BRF["Compact AI-Agent Decision Digest (agent_brief.json)"]
    end

    CFG --> SPINE
    HW --> SPINE
    STK --> SPINE
    SPINE --> STAGE1
    STAGE5 --> XLSX
    STAGE5 --> TRC
    STAGE5 --> BRF
```

- **Core Physics <-> Runtime Stack Inversion-of-Control Firewall**: Core packages model universal graph semantics, sharding algebra, and DaVinci silicon physics without importing or branching on inference-framework specifics; all engine-specific rules live strictly behind `RuntimeStackAdapter` plugins under `mindie_agent/sim/stacks/`.

---

## 2. DaVinci Hardware Primitives, On-Chip Memory & Four-Tier Interconnects

### 2.1 Single Hardware Primitive Rate Source of Truth (`PrimitiveTable`)

All simulation, optimization waterfall stages, and primal-dual lower-bound certificates consume one canonical hardware rate table—`mindie_agent/sim/primitives/schema.py:PrimitiveTable` (enforced statically by architecture governance banning parallel capacity structs). Shipped immutable assets (`_data/primitives/*.json` and `_data/profiles/ascend.json`) cover `Ascend 910B (A2)`, `Ascend 910C (A3)` (including dual-Die SKUs), and `Ascend 950DT (A5)`, while `custom_hardware.py` and `--aic-count` / `--aiv-count` / `--hardware-derivation` derive custom SKUs by coherently scaling both HBM bandwidth bands and AIC compute peaks from architectural templates:

- **Multi-Pipe Execution & Shared Pipe Modes**: Models `Cube` (matrix engines), `Vector` (SIMD vector pipes), `MTE1` / `MTE2` / `MTE3` (data movement engines), `Fixpipe` (accumulator quant/dequant writeback), `Scalar`, `AICPU`, `SDMA`, and the `STARS` hardware descriptor queue (separating idle-to-busy first-issue latency from minimum kernel completion floors). `Device.service_modes` maps register-issue slots and UB-to-UB copies onto shared physical vector pipes rather than treating them as unbounded independent resources.
- **On-Chip Memory & Directional Sector-Interval L2 Residency**: Enforces `L1 Buffer`, `L0A`, `L0B`, `L0C`, and `UB` capacity ceilings across full and tail tiles; `prediction/runtime/{memory_physics,l2_residency,engine_submit}.py` tracks directional (`read`/`write`) `(die, allocation, version, sector_interval)` residency across `L2 Cache`, charging blocking first-line HBM round-trip latency (RTT) strictly upon proven cold read misses at task admission.
- **Host PCIe / Root-Complex DMA Modeling**: For weight prefetching, KV offloading, and `Engram` table lookups, `offload/policy.py` tracks full-duplex `H2D`/`D2H` per-die channels alongside shared `RootComplexKey` ceilings, keeping calibrated service rates distinct from physical PCIe bus limits.

### 2.2 Four-Tier Interconnect Hierarchy & Exact-Payload Collectives

Distributed communication spans all four physical Ascend interconnect tiers—intra-package dual-Die (`SIO`), intra-node scale-up (`HCCS` / `HCCS_SW` / PCIe), superpod direct fabric (`SuperPoD` / UB-Direct), and inter-node scale-out (`RoCE` / RDMA):
1. **Axis-Bound Quotient/Remainder Sharding (`schema/parallel.py`)**: `AxisPartition` and `TensorShardingSpec` bind partitioned dimensions to logical tensor axes; `derive_reshard` computes exact per-rank `divmod` slice intervals and 2D transpose rectangle intersections once—preserving asymmetric Expert Parallelism (`EP`) peer splits without lossy average-rank approximations.
2. **Round-Accurate Multi-Rail Collectives (`prediction/collectives/` )**: Models `ring`, bidirectional `double_ring`, `halving_doubling`, `tree`, `hierarchical_2d`, and `direct`/mesh collectives over ordered communicator rank tuples and selected NIC rails (`rail_id`), emitting one JSON-safe evaluated physical transport receipt that preserves separate physical peak ceilings and empirical service rates.

---

## 3. Model & Operator Catalogs, Quantization Contracts & Pluggable Stacks

### 3.1 56 Built-In Model Architectures, Workload Profiles & Streaming Quantization

`mindie_agent/sim/catalog/` and `_data/model_configs/*.json` ship **56 built-in catalog models** (`46` packaged JSON architecture configs + `10` curated checkpoint entries: `53` autoregressive LLM/VLMs, `1` DiT diffusion model, and `2` standalone draft models, spanning `DeepSeek-V3.2`, `Qwen3/3.5/3.6/3.8`, `Kimi-K2.5`, `GLM-4.5`, `Llama-3.1`, and `MiniMax-M2`), paired with **5 realistic session workload profiles** under `_data/workloads/*.json` (`agentx`, `code_agent`, `long_context_rag`, `reasoning_r1`, `sharegpt`) and structured prefix-cache session modeling (retiring the legacy scalar `--prefix-hit-rate` flag), directly from `config.json` and quantization descriptors without loading weights:
- **Attention & Sequence State Blocks**: MHA / GQA / sliding-window attention, Multi-head Latent Attention (`MLA` and absorbed Paged-MLA), Dynamic Sparse Lightning Indexers (`DSA`), gated linear attention & recurrent state transitions (`GDN` / `KDA`), Prefill Context Parallelism (`PCP`, `--pcp`), and `mHC` hyper-connection residuals;
- **Feed-Forward, Sparse & Multimodal Blocks**: Dense SwiGLU/GeGLU MLPs, fine-grained routed `MoE` (including shared-expert overlap and integer expert load-balancing slot maps), `Engram` memory layers, Multi-Token Prediction speculative heads (`MTP` `--mtp-tokens`, EAGLE / N-gram, including A5 speculative decode), vision encoders (ViT), and Diffusion Transformer (`DiT`) denoising steps;
- **Bounded-Memory Streaming Quantization (`CheckpointQuantMap`)**: Streams `> 50 MiB` ModelSlim `quant_model_description*.json` manifests and HuggingFace `quantization_config` metadata (`BF16`, `FP16`, `W8A8`, `FP8`, `MXFP8`, `MXFP4`, `W4A8`, `FlatQuant`, `AWQ`, `GPTQ`, including per-layer and per-expert exceptions) in $O(\text{unique patterns})$ memory; unknown quantization tags raise `ModelingError` immediately rather than silently falling back to float.

### 3.2 Governed Operator Families, CANN ABI Matrices & Stack Adapters

- **Ascend-Native Operator Families & Provenance**: `prediction/operators/` governs 20+ operator families (`attention`, `mla`, `paged_mla`, `mla_prolog`, `sparse_indexer`, `linear_attention`, `kda`, `recurrent`, `matrix`, `mx_quant_matrix`, `grouped_moe`, `moe_routing`, `moe_transport`, `mc2`, `collectives`, `hyper_connections`, `diffusion`, `rotary`, `causal_conv`, `sharedkv`, `vector`) alongside `templates/` (CATLASS periodic wave folding and TileLang / AscendC kernel templates). Every kernel binds generational sealed CANN ABI matrices (`_data/abi/cann_abi_matrix_{a2,a3,a5}.json`) and pinned `SourceRef` provenance; unmodeled hardware capabilities fail closed via structured `CapabilityGap` / `UnmodeledCapabilityError` records rather than fabricated timings.
- **Four Built-In Pluggable Runtime Stacks (`stacks/`)**:
  - **`vllm-ascend`**: Default stack for LLM/VLM workloads, encapsulating fusion passes, speculative decoding, `ACLGraph` capture-bucket lowering (`CaptureBucketRule`), per-layer index kernel page sizing (`CacheStateABI.kernel_block_size` decoupled from allocator `kv_block_size`), and static `serve.sh` launch-script parsing/rendering (`--from-script`, normalizing `FULL_DECODE_ONLY` wire configs via `STACK_HOOKS` and resolving local user-home HuggingFace checkpoints while emitting `<redacted>` across all outputs and error paths);
  - **`diffusion-native`**: Default stack for Diffusion/DiT workloads, modeling denoising timesteps, latent patches, VAE decode, and classifier-free guidance without inventing LLM KV caches;
  - **`ideal-target`**: Hardware-achievable target stack respecting on-disk checkpoint precision boundaries;
  - **`raw-eager`**: Unfused, eager-dispatch baseline stack for ablation and overhead attribution.

### 3.3 Single Track A Execution Core

The frontend builders in `prediction/frontend/` assemble the logical graph (`LogicalModelGraph`). `hub/lowering.py` builds the physical kernel plan. `hub/abi_resolver.py` resolves the CANN ABI, and `hub/leaf_registry.py` binds the plan to the L3 operator leaf implementations. The leaf package under `prediction/operators/` contains 51 Python modules. Its boundary is designed for pure kernel modeling from typed inputs. `hub/evaluator.py` submits the lowered leaf programs to the discrete-event `Engine` in `prediction/runtime/engine.py`.

Wave 4B retired the Track B operator shell and three legacy registries (`prediction/operators/registry.py`, `prediction/operators/diffusion/registry.py`, and `prediction/physical_recipe_registry.py`). It refactored `prediction/program/implementation_registry.py` into the L4 frontend binding table `prediction/frontend/software_bindings.py`. Of the five affected files in `prediction/execution/`, `runner.py`, `lazy_submit.py`, `lazy_dag.py`, and `state.py` were retired, and `split_barrier.py` moved to `prediction/runtime/split_barrier.py`. `AG015-B` uses `hub/leaf_registry.py:_DEFAULT_DESCRIPTORS` as the witness root for leaf reachability.

---

## 4. Discrete-Event Causal Engine & C11 Arena Acceleration (`engine-arena/2`)

### 4.1 Finite-Window Discrete-Event Execution & Per-Die Memory Ledger

The Track A evaluator submits the lowered programs to `mindie_agent/sim/prediction/runtime/engine.py`, which bounds runtime memory to $O(\text{active tasks} + \text{active pipeline windows} + \text{in-flight requests})$:
- **Lazy Per-Core Expansion**: Pending operators retain compact graph dependencies and expand per-core `PipelineProgram` stages only when predecessor tensors, stream order, and submission slots are ready—so inactive layers never materialize idle core pipelines;
- **Per-Die Resident Memory Ledger (`ResidentMemoryLedger`)**: Derives exact weight bytes from matrix geometry, quantization formats, and shard ownership, combining heterogeneous per-layer KV/recurrent state caches, graph-capture pools, collective buffers, and simultaneous layer workspaces into a `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, and deterministic `allocation_digest`) that prunes OOM-infeasible placements upfront.

### 4.2 Zero-Dependency C11 Arena Accelerator (ABI v2)

For large topology sweeps, multi-turn request cohorts, and Pareto sizing grids, `prediction/runtime/` includes an embedded pure-C11 arena accelerator (`_engine_accel.c` and `_engine_accel_{abi,core,coupled,rates,submit,terms}.h`, contract `ABI_VERSION = 2` / `engine-arena/2` in `accel_abi.py`):
- **Bitwise `binary64` Probe Verification**: At load time, `msim_abi_probe` validates struct packing and IEEE-754 `binary64` arithmetic cells against golden constants so the C11 arena and pure-Python `Engine` produce matching event trajectories;
- **20–60× Sweep Acceleration with Explicit Fallback**: Compiles automatically or via `mindie sim build-accel` using the host C toolchain (`mindie sim doctor --no-compile` checks readiness read-only without compiling); when no C compiler is present, the runtime falls back cleanly to the pure-Python `Engine` while recording an explicit `DegradedReason` receipt.

### 4.3 Pre-Flight ETA Admission, `BoundedMapPool` v2 & Zero-Contamination Heartbeats

To prevent large topology sweeps from exhausting memory, thrashing swap, or stranding orphan worker processes on developer laptops (such as 16 GiB hosts or unaccelerated environments), simulator execution enforces three host-safety layers:

1. **Pre-Flight ETA Admission (`runtime_advisor.py`)**: Before dispatching multi-candidate grids (`solve`, `sweep`, `sla`, `matrix`, `export`, `compare-skus`, and `workflow model-ceiling`), stdlib probes inspect cgroup v1/v2 CPU quotas, available RAM, swap / Windows commit-charge pressure (`ok` / `elevated` / `critical`), and verified C11 step readiness (`c11_active`). If estimated local ETA exceeds `120 s` on an unaccelerated or constrained host (or pressure reaches `critical` with `candidate_count > 1`), execution halts upfront with exit code `3`, `status: "local_compute_insufficient"`, `decision: "offload_recommended"`, and four concrete remedies (remote offload `--target auto`, local `mindie sim build-accel`, narrowing the grid, or explicit `--allow-slow-local` / `--budget-s <seconds>` / `MINDIE_SIM_BUDGET_S`).
2. **`BoundedMapPool` v2 Bounded Memory & Cross-OS `<= 2 s` Zero-Orphan Cleanup (`sweep/mapreduce.py`)**: Each workflow runs strictly one flat worker pool (zero nested pools), bounding workers by `min(cpu, ram_budget_workers, tasks, 32)`—capping small-RAM hosts (`<= 16 GiB`) at `<= 2` workers with `max_tasks_per_child` recycling (`16` on `<= 32 GiB` hosts, `32` on larger hosts) and throttling under `>= 80%` / `4 GiB` swap saturation. OS-native parent-death watchdogs—**macOS `kqueue` (`KQ_FILTER_PROC` / `NOTE_EXIT`)**, **Windows nested Win32 Job Objects (`KILL_ON_JOB_CLOSE`) + `OpenProcess`/`WaitForSingleObject`**, and **Linux `PR_SET_PDEATHSIG(SIGKILL)` + `pidfd_open` (with raw `SYS_pidfd_open=434` fallback)**—guarantee deterministic **`<= 2 s` child cleanup with `0` orphan processes** upon `SIGINT`/`SIGTERM` or parent exit.
3. **`stderr`-Only Progress Heartbeats (`mindie-sim-heartbeat/1`)**: Structured progress frames (`stage`, `completed`, `total`, `elapsed_s`, `eta_s`, `active_workers`, `rss_mb`, `c11_active`) emit strictly to `stderr` (suppressible via `--quiet` or `MINDIE_DFX_HEARTBEAT=0`), guaranteeing **`0` stdout contamination** under `--json` / `--stdout-only`, and bridge cleanly into MCP `notifications/progress` when `_meta.progressToken` is supplied.

---

## 5. Silicon Calibration, Five-Bucket Attribution & Profiling Reconciliation

Although `mindie_agent.sim` and `mindie_agent.profiler` never import each other directly, shared stdlib contracts connect them into a closed **Simulation <-> Silicon Reconciliation Loop**:

1. **Custody-Verified User Calibration Bundles (`calibration/` & `contracts/calibration_custody.py`)**: Multi-stage `mindie workflow calibrate-stack` runs write user-space bundles under `$MINDIE_DATA_HOME/calibrations/` (never mutating immutable package `_data/`). The loader verifies target architecture, SHA-256 custody digests, and fabric qualification—rejecting cross-SKU overlays with exit code `2` unless explicitly opted in.
2. **Unified Five-Bucket Reconciliation (`reconciliation/`)**: The integration bridge projects simulator data into the profiler's operator, layer, collective, and host-bubble reconciliation engine to grade `EvaluatedOriginReceipt` predictions against matched `msprof` silicon evidence:
   - **Five-Bucket Exposed Share Parity (`FiveBucketShareParity`)**: Audits percentage-point alignment across `cube`, `vector`, `hbm`, `comm`, and `host` exposed wall-clock buckets simultaneously;
   - **Signed Counterfactual Delta Grading (`CounterfactualDeltaVerdict`)**: Verifies that enabling a fusion, quantization, or sharding change moves simulated latency in the same signed direction and magnitude as paired hardware AB runs;
   - **Topology Rank Correlation (`TopologyRankVerdict`)**: Confirms that candidate parallel placements rank consistently between simulation and live cluster benchmarks.

---

## 6. Explicit Four-Mode Deployment, SLA/PD Pareto Solvers & Dual Bounds

### 6.1 Explicit Four-Mode `--deployment-mode` Contract

To prevent silent misconfiguration—such as evaluating a dedicated Decode pool under colocated assumptions or coercing an omitted TTFT budget to an arbitrary constant—`schema/scenario.py` requires one of four explicit deployment modes on every sizing and reporting run:

| `--deployment-mode` | Physical Pool Topology | `tpot_slo_ms` (Decode) | `ttft_slo_ms` (Prefill) | Mode-Specific Validation Rules |
| --- | --- | --- | --- | --- |
| **`colocated`** | Single colocated pool serving both Prefill and Decode | **Required** | Optional (stays explicitly unconstrained if omitted) | Rejects disaggregated KV-transfer or pre-populated decode assumptions |
| **`pd_disaggregated`** | Dedicated Prefill pool + dedicated Decode pool joint sizing | **Required** | Optional (stays explicitly unconstrained if omitted) | Simulates physical `PDConnector` KV transfer, destination cache reservation, and backpressure to sweep optimal P:D ratios |
| **`pd_prefill`** | Standalone Prefill pool | **Forbidden** (rejected fail-closed) | **Required** | Evaluates Prefill TTFT and throughput ceilings only |
| **`pd_decode`** | Standalone Decode pool | **Required** | **Forbidden** (rejected fail-closed) | Requires an explicit `ReadyStateAssumption` (pre-populated HBM or pooled DRAM/SSD restore bandwidth) |

### 6.2 Four-Stage Optimization Waterfall, Primal-Dual Lower Bounds (`L*`) & Co-Design

- **Four-Stage Causal Optimization Waterfall (`optimization/ladder.py`)**: Evaluates `Before -> Graph_cfg (ops_config) -> Graph_fwk (framework_python) -> Graph_After (kernel_dev_tune)` on the exact same `Engine` and `PrimitiveTable`, recomputing `ResidentMemoryReceipt` digests whenever buffer lifetimes or placements change.
- **Independent Primal-Dual Physical Lower Bounds (`rewrite/dual_cert.py` & `optimization/dual_bound.py`)**: Certifies `PrimitiveTable`-backed physical lower bounds `L*` across both `current_op` and `global_pre_lowering` scopes—accounting for directional sector-interval compulsory HBM cuts, host-origin `HostStaging` DMA cuts, and unavoidable cross-rank transport cuts. `DualTrackBoundSummary` cleanly separates remaining software/fusion headroom from irreducible silicon physics.
- **Actionable Kernel Co-Design Cards (`optimization/codesign.py`)**: Surfaces typed `CoDesignOpportunity` specs (`MegaFusionBound`, recurrent snapshot rings, absorbed KV projections, cross-tier offload) targeting open `TileLang / AscendC / Catlass` kernel development.

---

## 7. Zero-Math Read-Only Export Pipeline & CLI / SDK Surfaces

`mindie_agent/sim/export/` is governed by a strict **Zero-Export-Math invariant** (statically enforced so exporters never re-derive Roofline numbers, re-run simulations, or embed uncached physics formulas), projecting sealed receipts into human- and agent-ready deliverables:

| Deliverable / Surface | Primary Audience | Key Capabilities & Guarantees |
| --- | --- | --- |
| **Bilingual Comparison Workbooks (`*_en.xlsx` & `*_zh.xlsx`)** | Capacity & Performance Architects | Zero-dependency ECMA-376 workbooks emitted via `--lang both\|en\|zh` (default `both`) across 7 canonical sheets (`Summary & Ceiling`, `Kernel Breakdown & Regions`, `HBM & KV Memory`, `Pending & Provenance`, `Reconciliation_msprof`, `SLA Concurrency Ramp`, `Per-Op Trajectory & ABI`) with pre-populated cached formula values |
| **Zero-CDN Interactive Workbench (`.html`)** | Engineering Design Reviews | Self-contained offline HTML report with 7 interactive visual panels (L1/L2 Exposed Latency, 5-Level Ceiling Ladder & Waterfall, Ascend Log-Log Roofline, Per-Die HBM & Concurrency Wall, Multi-Stream Schedule, SLA Concurrency Ramp, and Per-Op Trajectory) and zero external CDN requests |
| **2-Tier Causal Timeline (`trace_view.json`)** | Kernel & Scheduling Engineers | `msprof` / Perfetto-compatible two-tier timeline (`< 25 MB` cap): **Tier-A** covers host/CANN dispatch, Ascend Hardware, HCCL/SDMA/AICPU services, Subgraph MSTX overlap, and hardware counters; **Tier-B** renders intra-kernel DaVinci pipe lanes (`AICube`, `AIVec`, `MTE1–3`, `Fixpipe`, `Scalar`) |
| **AI-Agent Decision Brief (`agent_brief.json`)** | **AI Coding Agents** | Token-compact structured JSON digest (`< 8 KB`) surfacing winning parallel placements, 4D efficiency metrics (`Cube_MFU / Vec_MFU / MBU / Link_Util`), and ranked optimization actions; MCP replies exceeding `8,192 B` spill behind SHA-256 verified `4,096 B` `read_artifact` chunks |
| **Atomic Generation Publish & Zero-Spill Mode** | Automation & Read-Only Callers | Staged, validated, and `fsync`-ed under `.runs/<run_id>/` with an atomic `artifact_manifest.json` (`mindie-sim.artifact-set/1`) pointer; `--stdout-only` disables all file writes and spills, returning inline `mindie.result/1` (`<= 16,384 B`) |
| **Multi-Model Operator Matrix (`matrix`)** | Kernel Library & Benchmark Teams | Cross-model operator coverage workbooks paired with deduplicated `bench-plan/2` microbenchmark specifications |

### Common CLI & Python SDK Entrypoints

```bash
# 1. Inspect golden quickstart examples and built-in hardware/model/quant catalogs
mindie sim quickstart
mindie sim catalog --hardware

# 2. One-shot topology solve + atomic bilingual export (*_en.xlsx, *_zh.xlsx, .html, 2-Tier trace_view.json, agent_brief.json)
mindie sim report --model qwen3-32b --hardware a3 --num-devices 8 --context 32k --deployment-mode colocated --tpot-ms 25 --lang both --out-dir ./sim_out

# 3. Read-only zero-spill budgeted solve (pure JSON on stdout; heartbeats strictly on stderr)
mindie sim solve --model qwen3-8b --hardware a3 --deployment-mode colocated --tpot-slo-ms 25 --budget-s 60 --stdout-only

# 4. Audit and optimize an existing serving launch script directly
mindie sim report --from-script ./serve.sh --hardware a3 --deployment-mode colocated --out-dir ./sim_from_script
```

Programmatic callers import typed entrypoints directly from `mindie_agent.sim.api` (`compose_case`, `evaluate_step`, `evaluate_service`, `optimize_ladder`, `solve_deployment`, `solve_sla`, `sweep_topology`, `certify_global_pre_lowering_bound`, and `build_export_bundle`).

---

## 8. Machine-Checked Architecture Ownership Manifest (`AG015-A`)

`AG015-A` in `scripts/ci/sim/check_arch_governance.py` assigns every governed simulator file (`.py`, `.c`, `.h`, or `.json`) to exactly one subsystem. The 16 subsystem IDs and their `allowed_edges` must match the solid nodes and arrows in the diagram. Each arrow points from importer to dependency, and every runtime cross-subsystem import requires an allowed edge. Both language versions share the same manifest JSON and dependency graph.

The Sim pre-gate enforces the full module import DAG with strict L3 leaf purity. The gate requires zero cyclic strongly connected components (SCCs) across the Hub and leaf groups. Run `python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity` to run the same check independently.

### L0 IR and Total Typing

- `ir/op_semantics.py` defines `OpAlgebraicSemantics` as a closed 12-branch union. In `ir/leaf_specs.py`, `AicpuCommKernelSpec` is the standalone 12th variant of the closed `LeafKernelSpec` union.
- `ir/window_lag.py` defines `TransferOffloadSemantics` and `PositiveLagWindowSpec`. The credit-lag and cut law states four axioms for positive-lag windows.
- `ir/bindings.py` defines the bijective tagged wire codec `sim.canonical_wire/2`, with `$slot`, `$f64`, `$tuple`, and `$type` tags. The `TT09_CODEC_BIJECTION` static gate checks these wire markers and requires `canonical_fields()` to emit inherited and declared dataclass fields unconditionally. In `ir/` it also forbids `compare=False`. In `schema/` it requires fields that participate in equality.
- `ir/comm_group_algebra.py` defines ordered mixed-radix rank-lattice fibers in `("tp", "pcp", "pp", "dp")` order. Its Fine-Grained TP guard rejects groups that cross pipeline stages.
- `ir/subgraph_conservation.py` defines the L0 `SemanticWorkItem`, `SubgraphDemandLedger`, and `SubgraphConservationReceipt` contracts. Positive demand for work and scale bytes must be backed by kernel declarations and evaluated leaf supply.
- `catalog/subgraph_obligations.py` derives subgraph demand independently under D1 isolation. Its MXFP `E8M0` accounting uses global pre-shard scale boxes and includes the full pairs touched by each box.
- `ir/graph_rewriter.py` provides controlled def-use SSA rewriting primitives (`replace_all_uses_with`, `replace_subgraph`, `rewire_port_contract`) for `LogicalOpNode` and `LogicalModelGraph`, preserving topological order, ports, and state ownership across frontend transforms and fusion witnesses.

<!-- ag015:architecture-manifest:start -->
```json
{
  "schema": "mindie-sim.ag015-architecture-manifest/1",
  "bilingual_mirror_required": true,
  "subsystems": [
    {
      "id": "L0_SCHEMA",
      "layer": "L0",
      "interface": "ir/stack_protocol.py declares stack hooks. ir/total_values.py owns total values. schema/json_wire.py and schema/overrides.py own JSON and overrides at ingress.",
      "selectors": [
        "mindie_agent/sim/schema/**",
        "mindie_agent/sim/_data/certification/*.json",
        "mindie_agent/sim/coverage/**",
        "mindie_agent/sim/ir/**"
      ],
      "allowed_edges": []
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
      "selectors": [
        "mindie_agent/sim/backends/**",
        "mindie_agent/sim/primitives/**",
        "mindie_agent/sim/hardware_derivation.py",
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
      "selectors": [
        "mindie_agent/sim/catalog/**",
        "mindie_agent/sim/model_catalog.py",
        "mindie_agent/sim/_data/model_configs/*.json",
        "mindie_agent/sim/_data/checkpoints/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI"
      ]
    },
    {
      "id": "L3_TEMPLATES",
      "layer": "L3",
      "selectors": [
        "mindie_agent/sim/templates/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_ENGINE_RUNTIME",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/runtime/**",
        "mindie_agent/sim/prediction/engine_periodic/**",
        "mindie_agent/sim/prediction/execution/capture_barriers.py",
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
        "L2_PROGRAM_SCHED",
        "L5A_COMPOSE_REWRITE",
        "L3_OPERATORS_SHARDING"
      ]
    },
    {
      "id": "L2_PROGRAM_SCHED",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/program/**",
        "mindie_agent/sim/prediction/scheduling/**",
        "mindie_agent/sim/prediction/values/**",
        "mindie_agent/sim/prediction/mechanism.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
        "mindie_agent/sim/prediction/results.py",
        "mindie_agent/sim/prediction/streams.py",
        "mindie_agent/sim/prediction/tensors.py",
        "mindie_agent/sim/prediction/lowering.py",
        "mindie_agent/sim/prediction/ssa_builder.py",
        "mindie_agent/sim/prediction/structure_groups.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/ownership.py",
        "mindie_agent/sim/prediction/projections.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transactions.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_COLLECTIVES",
        "L2_HUB_RESOLVERS",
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
      "ep_transport": ["frontend/expert_parallelism.py", "frontend/expert_overlap.py", "frontend/moe_transport_builders.py"],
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
        "mindie_agent/sim/prediction/sharding/ffn_rules.py",
        "mindie_agent/sim/prediction/frontend/**",
        "mindie_agent/sim/prediction/disaggregated/**",
        "mindie_agent/sim/prediction/pd_connector/**",
        "mindie_agent/sim/prediction/__init__.py",
        "mindie_agent/sim/prediction/api.py",
        "mindie_agent/sim/prediction/body_defaults.py",
        "mindie_agent/sim/prediction/call_builders.py",
        "mindie_agent/sim/prediction/evaluation.py",
        "mindie_agent/sim/prediction/feedforward.py",
        "mindie_agent/sim/prediction/graph_analysis.py",
        "mindie_agent/sim/prediction/implementation_selection.py",
        "mindie_agent/sim/prediction/operator_analysis.py",
        "mindie_agent/sim/prediction/rewrite.py",
        "mindie_agent/sim/prediction/structure.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/network/__init__.py",
        "mindie_agent/sim/prediction/network/analysis.py",
        "mindie_agent/sim/prediction/network/attribution.py",
        "mindie_agent/sim/prediction/network/capacity_window.py",
        "mindie_agent/sim/prediction/network/cost.py",
        "mindie_agent/sim/prediction/network/peaks.py",
        "mindie_agent/sim/prediction/network/sla.py",
        "mindie_agent/sim/compose/operator_defaults.py",
        "mindie_agent/sim/prediction/body_evaluation.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L5A_COMPOSE_REWRITE",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L4_STACKS",
      "layer": "L4",
      "bootstrap": "registry.py:register_stack_hooks owns discovery and wire.py owns legacy names",
      "selectors": [
        "mindie_agent/sim/stacks/**",
        "mindie_agent/sim/_data/stacks/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L5A_COMPOSE_REWRITE",
        "L2_HUB_RESOLVERS"
      ]
    },
    {
      "id": "L5A_COMPOSE_REWRITE",
      "layer": "L5a",
      "selectors": [
        "mindie_agent/sim/compose/__init__.py",
        "mindie_agent/sim/compose/inputs.py",
        "mindie_agent/sim/compose/runtime.py",
        "mindie_agent/sim/rewrite/**",
        "mindie_agent/sim/feature_mechanisms.py",
        "mindie_agent/sim/runtime_advisor.py",
        "mindie_agent/sim/sku_comparison.py",
        "mindie_agent/sim/custom_hardware.py",
        "mindie_agent/sim/compose/bindings.py",
        "mindie_agent/sim/compose/case.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L5B_OPT_SOLVE_EXPORT_CLI",
      "layer": "L5b",
      "selectors": [
        "mindie_agent/sim/optimization/**",
        "mindie_agent/sim/sweep/**",
        "mindie_agent/sim/solve.py",
        "mindie_agent/sim/reporting.py",
        "mindie_agent/sim/export/**",
        "mindie_agent/sim/cli/**",
        "mindie_agent/sim/public/**",
        "mindie_agent/sim/onboarding/**",
        "mindie_agent/sim/prediction/spine.py",
        "mindie_agent/sim/api.py",
        "mindie_agent/sim/dfx_trace.py",
        "mindie_agent/sim/__init__.py",
        "mindie_agent/sim/__main__.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_WORKLOAD",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5A_COMPOSE_REWRITE",
        "L5_OBSERVATIONS_SSOT",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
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
        "mindie_agent/sim/compose/structure_subgraphs.py",
        "mindie_agent/sim/prediction/structure_graph.py",
        "mindie_agent/sim/prediction/structure_inputs.py",
        "mindie_agent/sim/prediction/structure_physical.py",
        "mindie_agent/sim/prediction/structure_scan.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING",
        "L5A_COMPOSE_REWRITE",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L2_HUB_RESOLVERS",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/hub/__init__.py",
        "mindie_agent/sim/hub/abi_resolver.py",
        "mindie_agent/sim/hub/feature_resolver.py",
        "mindie_agent/sim/hub/hardware_env.py",
        "mindie_agent/sim/hub/quant_resolver.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L5A_COMPOSE_REWRITE"
      ]
    },
    {
      "id": "L4_HUB_SPINE",
      "layer": "L4",
      "selectors": [
        "mindie_agent/sim/hub/evaluator.py",
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/hub/leaf_registry.py",
        "mindie_agent/sim/hub/lowering.py",
        "mindie_agent/sim/hub/roofline.py",
        "mindie_agent/sim/hub/spine.py"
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
        "L3_OPERATORS_SHARDING",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L5A_COMPOSE_REWRITE"
      ]
    }
  ]
}
```
<!-- ag015:architecture-manifest:end -->

### Layered Subsystem Dependencies

```mermaid
flowchart TD
    L0_SCHEMA["L0_SCHEMA (L0)\nir/** (incl. ir/graph_rewriter.py), schema/** (incl. bench_matrix.py: CampaignCaseRecord cold_coverage_verified=False fail-closed default, CanonicalKernelKey, ReverseIndexEntry.occurrence_key), coverage/**\nServingStackAdapter and stack hooks (ir/stack_protocol.py), HardwareIngress, PhysicalRankMap, TensorPrecisionABI, CacheStateABI (kv_block_size + kernel_block_size), CaptureBucketRule (canonical mode/full/piecewise projection), StateSlotRef,\nSemanticRegion, ShardingIR (axis-bound AxisPartition/TensorShardingSpec, ReshardAction exact elems/packed width/per-axis intervals & transpose rect intersections + derive_reshard), commit_tokens_for_view (workload.py),\nDualTrackBoundSummary, PhysicalFeasibilityVerdict, ResolvedLayerGeometry, CANN 9.3"]

    L1_WORKLOAD["L1_WORKLOAD (L1)\nworkload/**, _data/workloads/*.json\nJoint session profiles and bounded token-count dataset ingress"]
    L1_HW_PRIM_ABI["L1_HW_PRIM_ABI (L1)\nbackends/**, primitives/**, hardware_derivation.py,\n_data/abi/*.json, _data/primitives/*.json, _data/profiles/*.json\nAscend + Neutral Primitives ONLY (0 NVIDIA/CUDA), Single PrimitiveTable SSOT (AG019), OperatorAbiValidator,\nprimitives/loader.py:resolve_gather_cold_bw (sealed P01_datacopy gather_v2_cold_surface), ascend_channels.py physical ceiling preserved separate from service overrides"]
    L1_CATALOG["L1_CATALOG (L1)\ncatalog/**, _data/model_configs/*.json, _data/checkpoints/*.json, model_catalog.py\nStreaming CheckpointQuantMap, curated_checkpoints.json, CacheStateABI Delegate, engram.py explicit transfer-mode binding (UVA vs pinned HostStaging),\npaired_sfa.py manager-block minimum, kernel-page divisibility & physical kernel-page ID expansion"]
    L3_TEMPLATES["L3_TEMPLATES (L3)\ntemplates/**\nFormulaKernelSpec, CATLASS/DSL Live+Static Periodic & Streaming Oracle, 216K/248K UB,\nCompact Row-Aligned Wave Repetition (fuse_region.py), dsl_catalog -> L0 commit_tokens_for_view (AG010)"]

    L2_ENGINE_RUNTIME["L2_ENGINE_RUNTIME (L2)\nprediction/{runtime,engine_periodic}/**, execution/capture_barriers.py, engine.py, graph.py + L2 metrics\nTrack A discrete-event Engine (Python and C11 ABI v2), EngineObserver,\nAdmissionMemoryView.{max,commit}_folded_read_periods, directional (die, alloc, ver, sector interval) admission preservation (retiring scalar ByteLedger ambiguity),\nAdmission-time exposed blocking cold read-miss first-line HBM RTT strictly in engine_submit.py (never warm hit/writeback), Exposed Metrics"]
    L2_PROGRAM_SCHED["L2_PROGRAM_SCHED (L2)\nprediction/program/**, scheduling, values, ssa_builder.py\nStreamOwners, LiveBufferSpec, RefillPipeline, PipelineProgram, Mechanism\nprediction/program/primitive_lowering.py lowers primitives including Sort32 and MrgSort4"]
    L2_COLLECTIVES["L2_COLLECTIVES (L2)\nprediction/collectives/**, sharding/{local_tp,routing,sequence_parallel}.py\nPhysical Directional Ports (host_solo:dir:dR), RootComplexKey, Uncapped Issuance,\nExact shard packing once, (owner, round) clockwise/reverse ring chunks, explicit rank-shard hierarchical_2d & selected-rail lookup,\nSingle JSON-safe physical invocation receipt (ordered communicator ranks in groups & invocation_id; sorted participants for set ops only; deduplicated per-source TX/RX/switch demands preserving pair-only traffic; dual physical directional ceiling vs matched service rate, zero P18 link-capacity overwrite/cross-scope fallback/unproven 280 GB/s cut; single boundary-matched startup publisher; ledger total_wire_bytes)"]
    L2_CAPACITY_OFFLOAD["L2_CAPACITY_OFFLOAD (L2)\nprediction/{capacity,cache_path,cache_execution,offload}/**\nResidentMemoryReceipt (current/reclaimable/peak + allocation_digest), Full-Duplex H2D/D2H,\noffload/policy.py:resolve_sku_host_dma_rates calibrated service rate & provenance separate from 64 GB/s physical die & RootComplexKey cuts"]

    L3_OPERATORS_SHARDING["L3_OPERATORS_SHARDING (L3)\nprediction/operators/** owns 51 leaf-package Python modules (incl. collectives/fabric_physics.py, mc2/{ep_dispatch_combine,megamoe,tp_mc2}.py) for kernel modeling.\nprediction/frontend/** builds the LogicalModelGraph and projects native operand ports.\nSharding, fusion, and scheduling include EP volume and exchange, Paged-MLA ABI, request-bound FIA, and source-selected owner tiles.\nexecution/submission.py owns STARS launch eligibility. execution/operator_replay.py returns evaluated fabric receipts and durations.\nnetwork/peaks.py deduplicates receipt demands by invocation, source, and resource before aggregating directional ceilings."]

    L4_STACKS["L4_STACKS (L4 — Core Firewall)\nstacks/**, _data/stacks/*.json (incl. checkpoint_registry.py)\nRuntimeStackAdapter, registry.py bootstraps stack hooks, vllm_ascend/wire.py translates legacy fields, diffusion-native, ideal-target, raw-eager,\nSource ABI selection, CaptureBucketRule and StarsSubmitPolicy per occurrence or captured segment,\nvllm_ascend/{adapter,quant_policy}.py publishes backend index kernel page in per-layer CacheStateABI.kernel_block_size"]

    L5A_COMPOSE_REWRITE["L5A_COMPOSE_REWRITE (L5a)\ncompose/{__init__,inputs,runtime}.py, rewrite/**, feature_mechanisms.py, custom_hardware.py\nProcess-Cache-Safe Compose (manager block divisibility + physical kernel-page ID expansion; compose/runtime.py unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config),\nPure Forward K2/K3 catalog_replay, Directional Interval-Union Compulsory HBM (rewrite/reload_bounds.py:compute_compulsory_hbm_cut),\nSingle Semantic-Origin Specialization DualCert (dual_cert.py: current_op + global_pre_lowering; HostStaging H2D + per-die/RootComplexKey compulsory cuts; route-specific global cuts only when unavoidable), Zero Reverse Pattern-Guessing (AG020),\nOne-way physical invocation receipt & clock-precision bound check (dual_cert.py, verify.py); ReshardAction semantic cut from one origin"]
    L5B_OPT_SOLVE_EXPORT_CLI["L5B_OPT_SOLVE_EXPORT_CLI (L5b)\noptimization/**, sweep/**, solve.py, reporting.py, export/{models,bundle,operator_matrix,matrix_writer,ooxml,*.py}, cli/{matrix,*.py}, public/**, onboarding/**, spine.py\nNeutral Spine (zero dup transport serializer; unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config), DualTrackBoundSummary,\nPlaced Per-Die ResidentGrantEntry Workspaces (fusion_witness/ladder), One-Way abi_attribution & framework_solver <- L3 Native Port Projectors (AG020), AG018-Pure Export,\nspine.py, reporting.py & export/{models,bundle}.py consume evaluated transport receipt, directional compute_compulsory_hbm_cut (no MTE proration) & HostStaging H2D/RootComplexKey cuts (retiring 5-slot fabric-last zeroing); operator_matrix.py exports BUILDER_TO_CANONICAL_FAMILY_MAP & structured geometry/ABI builder routing (inference/MLA attention, lightning_indexer, legal kv_kernel_block_size vs allocator, 2D vocab_embedding; no hardcoded ring/range(gsize))"]
    L5_OBSERVATIONS_SSOT["L5_OBSERVATIONS_SSOT (L5b)\nL5 observations/**, structure/**, calibration/**, reconciliation/** (incl. campaign_integrity.py), prediction/structure_*.py, study.py\nCANN 9.3 Profiler SSOT, Packaged mindie sim obs {scoreboard,subgraph-parity,bench-packets,reconcile-campaign,diff-campaigns},\ncampaign_reconcile.py sealed cache-alias resolution & CasePredictionReference binding (retiring replay_step_dag_us/L1-median step) consumed by verify_law5_silicon_bands.py with candidate-independent frozen M1/M2/M3b boundaries, cold L1 + same-Engine L2 + transitive Spine DAG check & witnessed ACTIVE=268/268 gate"]

    L2_HUB_RESOLVERS["L2_HUB_RESOLVERS (L2)\nhub/abi_resolver.py resolves CANN ABIs.\nHardware, feature, and checkpoint quantization resolution"]
    L4_HUB_SPINE["L4_HUB_SPINE (L4)\nTrack A: hub/lowering.py builds physical plans, leaf_registry.py binds L3 leaves,\nand evaluator.py submits programs to the Engine. AG015-B roots leaf reachability at _DEFAULT_DESCRIPTORS.\nGraph rewrites and roofline estimates"]

    subgraph RETIRED["Retired Shims & Legacy Modules (Excluded from AG015-A Runtime Graph)"]
        W0_RET["Wave 4B retired the Track B operator shell and three legacy registries.\nprediction/program/implementation_registry.py became the L4 binding table prediction/frontend/software_bindings.py.\nFive prediction/execution/ files retired or moved. runner.py, lazy_submit.py, lazy_dag.py, and state.py retired. split_barrier.py moved to prediction/runtime/split_barrier.py."]
    end

    L1_HW_PRIM_ABI --> L0_SCHEMA
    L1_CATALOG --> L0_SCHEMA
    L1_CATALOG --> L1_HW_PRIM_ABI
    L3_TEMPLATES --> L0_SCHEMA
    L3_TEMPLATES --> L2_ENGINE_RUNTIME
    L3_TEMPLATES --> L2_PROGRAM_SCHED

    L2_ENGINE_RUNTIME --> L0_SCHEMA
    L2_ENGINE_RUNTIME --> L2_PROGRAM_SCHED

    L2_PROGRAM_SCHED --> L0_SCHEMA
    L2_PROGRAM_SCHED --> L1_HW_PRIM_ABI
    L2_PROGRAM_SCHED --> L1_CATALOG
    L2_PROGRAM_SCHED --> L2_ENGINE_RUNTIME
    L2_PROGRAM_SCHED --> L2_COLLECTIVES
    L2_PROGRAM_SCHED --> L2_HUB_RESOLVERS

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

    L3_OPERATORS_SHARDING --> L0_SCHEMA
    L3_OPERATORS_SHARDING --> L1_HW_PRIM_ABI
    L3_OPERATORS_SHARDING --> L1_CATALOG
    L3_OPERATORS_SHARDING --> L3_TEMPLATES
    L3_OPERATORS_SHARDING --> L2_ENGINE_RUNTIME
    L3_OPERATORS_SHARDING --> L2_PROGRAM_SCHED
    L3_OPERATORS_SHARDING --> L2_COLLECTIVES
    L3_OPERATORS_SHARDING --> L2_CAPACITY_OFFLOAD

    L4_STACKS --> L0_SCHEMA
    L4_STACKS --> L1_HW_PRIM_ABI
    L4_STACKS --> L1_CATALOG

    L5A_COMPOSE_REWRITE --> L0_SCHEMA
    L5A_COMPOSE_REWRITE --> L1_HW_PRIM_ABI
    L5A_COMPOSE_REWRITE --> L1_CATALOG
    L5A_COMPOSE_REWRITE --> L3_TEMPLATES
    L5A_COMPOSE_REWRITE --> L2_ENGINE_RUNTIME
    L5A_COMPOSE_REWRITE --> L2_PROGRAM_SCHED
    L5A_COMPOSE_REWRITE --> L2_CAPACITY_OFFLOAD
    L5A_COMPOSE_REWRITE --> L3_OPERATORS_SHARDING
    L5A_COMPOSE_REWRITE --> L5B_OPT_SOLVE_EXPORT_CLI

    L1_WORKLOAD --> L0_SCHEMA
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_WORKLOAD
    L5B_OPT_SOLVE_EXPORT_CLI --> L0_SCHEMA
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_HW_PRIM_ABI
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_CATALOG
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_TEMPLATES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_ENGINE_RUNTIME
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_PROGRAM_SCHED
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_COLLECTIVES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_CAPACITY_OFFLOAD
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_OPERATORS_SHARDING
    L5B_OPT_SOLVE_EXPORT_CLI --> L5A_COMPOSE_REWRITE
    L5B_OPT_SOLVE_EXPORT_CLI --> L5_OBSERVATIONS_SSOT

    L5_OBSERVATIONS_SSOT --> L0_SCHEMA
    L5_OBSERVATIONS_SSOT --> L1_HW_PRIM_ABI
    L5_OBSERVATIONS_SSOT --> L1_CATALOG
    L5_OBSERVATIONS_SSOT --> L2_ENGINE_RUNTIME
    L5_OBSERVATIONS_SSOT --> L2_PROGRAM_SCHED
    L5_OBSERVATIONS_SSOT --> L2_COLLECTIVES
    L5_OBSERVATIONS_SSOT --> L3_OPERATORS_SHARDING
    L5_OBSERVATIONS_SSOT --> L5A_COMPOSE_REWRITE
    L5_OBSERVATIONS_SSOT --> L5B_OPT_SOLVE_EXPORT_CLI

    W0_RET -. "physically removed" .-> L3_OPERATORS_SHARDING

    style RETIRED fill:#fff0f0,stroke:#c00,stroke-dasharray: 5 5
    style W0_RET fill:#ffe0e0,stroke:#c00,stroke-dasharray: 5 5
    L5A_COMPOSE_REWRITE --> L2_HUB_RESOLVERS
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_HUB_RESOLVERS
    L5B_OPT_SOLVE_EXPORT_CLI --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L2_HUB_RESOLVERS
    L2_HUB_RESOLVERS --> L0_SCHEMA
    L2_HUB_RESOLVERS --> L1_HW_PRIM_ABI
    L2_HUB_RESOLVERS --> L1_CATALOG
    L4_HUB_SPINE --> L0_SCHEMA
    L4_HUB_SPINE --> L1_HW_PRIM_ABI
    L4_HUB_SPINE --> L1_CATALOG
    L4_HUB_SPINE --> L2_HUB_RESOLVERS
    L4_HUB_SPINE --> L2_ENGINE_RUNTIME
    L4_HUB_SPINE --> L2_PROGRAM_SCHED
    L4_HUB_SPINE --> L2_COLLECTIVES
    L4_HUB_SPINE --> L2_CAPACITY_OFFLOAD
    L4_HUB_SPINE --> L3_OPERATORS_SHARDING
    L2_CAPACITY_OFFLOAD --> L3_OPERATORS_SHARDING
    L2_ENGINE_RUNTIME --> L3_OPERATORS_SHARDING
    L2_ENGINE_RUNTIME --> L5A_COMPOSE_REWRITE
    L2_HUB_RESOLVERS --> L5A_COMPOSE_REWRITE
    L2_PROGRAM_SCHED --> L4_HUB_SPINE
    L3_OPERATORS_SHARDING --> L2_HUB_RESOLVERS
    L3_OPERATORS_SHARDING --> L4_HUB_SPINE
    L3_OPERATORS_SHARDING --> L5A_COMPOSE_REWRITE
    L4_HUB_SPINE --> L5A_COMPOSE_REWRITE
    L4_HUB_SPINE --> L5B_OPT_SOLVE_EXPORT_CLI
    L4_STACKS --> L2_HUB_RESOLVERS
    L4_STACKS --> L5A_COMPOSE_REWRITE
    L5A_COMPOSE_REWRITE --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L4_HUB_SPINE
```

---

## Further Reading

- [MindIE-Agent System Architecture](../architecture.en.md): Single-package acyclic layering, daemonless cluster coordination, and lazy cross-engine adapters.
- [AI-Agent Integration Architecture (AI-Agent-as-a-User)](./agent-integration.en.md): 8-host SSOT integration and compact `agent_brief.json` consumption workflows.
- [CLI, MCP Gateway & Knowledge Reference](../cli-and-mcp.en.md) · [Multi-Platform & Live Cluster Verification](../verification.en.md) · [Documentation Anti-Drift Governance](../doc-governance.en.md)
