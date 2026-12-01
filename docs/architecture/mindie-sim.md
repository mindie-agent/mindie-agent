# Architecture

`mindie-sim` is a **runtime-agnostic, hardware-neutral single-spine causal simulator**.
Public entry points include `mindie_agent.sim.api` (`compose_case`, `evaluate_step`,
`evaluate_three_tiers`, `optimize_ladder`, `evaluate_service`, `solve_sla`,
`sweep_topology`, `export_structure`), `mindie_agent.sim.solve.solve_deployment`,
`mindie_agent.sim.export`, and `mindie_agent.sim.predict`. Every supported workload domain
(LLM, VLM, Diffusion/DiT), hardware generation, and deployment mode executes on
the same discrete-event `prediction.runtime.engine.Engine` and one immutable
`PrimitiveTable`. There is no separate GPU, A3, PD, target-projection, or
calibrated engine.

The intended level is analytical resource/phase modeling plus causal event
simulation. Timing is approximate. Correct structure does not require reproducing
kernel instructions or a compiler schedule. Choose detail by repeated cost,
heldout trends and decision stability; see `modeling-fidelity.md` for the
industry comparison, refinement policy and current calibration limits.

## Single-spine layering & `Core <-> RuntimeStackAdapter` firewall

Core packages (L0–L3 plus generic solver, rewrite, and export frameworks) are
100% runtime-agnostic and follow a strict acyclic unidirectional DAG enforced by
`AG010` (layer ordering + package SCC checks):

| Layer | Canonical Subsystems (`ag015:architecture-manifest`) | Input -> Output | Responsibility |
| --- | --- | --- | --- |
| **L0 Contracts & Pure Metadata** | `L0_SCHEMA`: `schema/**`, `observed_contracts/**`, `public/errors.py`, `coverage/**` | validated inputs -> frozen `ScenarioContract`, `CheckpointQuantMap`, `SLAContract`, `DeploymentMode`, `TensorPrecisionABI`, `CacheStateABI` (`schema/stack.py`, separating allocator `kv_block_size` from backend-selected per-layer `kernel_block_size`), `CaptureBucketRule` (`schema/stack.py`, single canonical projection of capture mode, full keys, and piecewise keys), `StateEffect`, `StateSlotRef`, `SemanticRegion` / `SemanticRegionGraph`, `ShardingIR` (`schema/parallel.py`: axis-bound `AxisPartition` / `TensorShardingSpec` binding sharded dimensions to coordinates, exact-payload `ReshardAction` carrying original element count, packed width, partition geometry, and asymmetric peer splits via `derive_reshard` per-axis quotient/remainder intervals & exact transpose rectangle intersections + `peer_slices`), canonical `commit_tokens_for_view` (`schema/workload.py`), `BoundScope`, `DualTrackBoundSummary`, `EngineeringAttributionRecord`, `PhysicalFeasibilityVerdict`, `ResolvedLayerGeometry` (`resolve_layer_geometry`), `OwnerScheduleSpec`, `CoDesignOpportunity`, `AbiQueryKey`, `PhysicalRankMap`, `BenchPlanV2`, `BenchEnvFingerprint`, `CampaignManifest`, `CampaignCaseRecord` (`cold_coverage_verified` fail-closed default `False` requiring positive per-acquisition eviction proof), `CanonicalKernelKey`, `ReverseIndexEntry.occurrence_key()`, `OperatorMatrixManifest`, `UnmodeledCapabilityError`, CANN 9.3 pure `observed_contracts` | Immutable domain types, explicit 4-mode deployment & role-SLA validation, single-source zero-duplication `SemanticRegion` / axis-bound exact-payload `ShardingIR` / per-layer `CacheStateABI` (`kv_block_size` vs `kernel_block_size`) / single `CaptureBucketRule` projection / `commit_tokens_for_view` / `DualTrackBoundSummary` / `PhysicalFeasibilityVerdict` / `ResolvedLayerGeometry` contracts, deterministic digests, pure coverage/error/CANN-contract & fail-closed cross-repo bench-matrix vocabulary (`CampaignCaseRecord` with `cold_coverage_verified=False` default, `CanonicalKernelKey`, `ReverseIndexEntry.occurrence_key()`); zero runtime-vendor imports |
| **L1 Hardware, Primitives & Catalog** | `L1_HW_PRIM_ABI` (`backends/**`, `primitives/**`, `hardware_derivation.py`, `_data/abi/*.json`, `_data/primitives/*.json`), `L1_CATALOG` (`catalog/**`, `model_configs/*.json`, `model_catalog.py`) | native `config.json` / `> 50 MiB` streamed ModelSlim or HF quant metadata + curated checkpoints (`curated_checkpoints.json`) -> `ModelSpec`, `CheckpointQuantMap`, `Hardware`, `PrimitiveTable`, `resolve_gather_cold_bw` (`primitives/loader.py`), `OperatorAbiValidator` (`backends/abi_registry.py`), sealed `_data/abi/cann_abi_matrix_{a2,a3,a5}.json` | Ascend + hardware-neutral primitive/ABI facts (zero shipping NVIDIA/CUDA profiles or GPU kernels), single hardware primitive rate SSOT (`primitives/schema.py:PrimitiveTable`, enforced by `AG019` banning parallel capacity table structs), shared sealed-surface interpolation (`primitives/loader.py:resolve_gather_cold_bw` over `P01_datacopy.parameters.gather_v2_cold_surface`), physical channel ceiling preservation in `backends/ascend_channels.py` (effective-rate overrides never overwrite physical link/host peak), `OperatorAbiValidator` ABI catalog contract, read-only streaming quantization descriptors, `CacheStateABI` delegation, explicit semantic-dimension & executed transfer-mode binding (`catalog/engram.py`: UVA gather vs pinned `HostStaging`), and `catalog/paired_sfa.py` manager-block minimum, kernel-page divisibility, and physical kernel-page ID expansion |
| **L2 Unified Engine, Program, Collectives & Memory** | `L2_ENGINE_RUNTIME` (`prediction/{runtime,engine_periodic}/**`, `execution/capture_barriers.py`, `engine.py`, `graph.py`, L2 `network/{exposed_*,metrics,resource_attribution,roofline_graph,step_metrics,unmodeled_gate}.py`), `L2_PROGRAM_SCHED` (`prediction/program/**`, `prediction/{scheduling,values}/**`, `fusion/ports.py`, core L2), `L2_COLLECTIVES` (`prediction/collectives/**`, `sharding/{local_tp,routing,sequence_parallel}.py`), `L2_CAPACITY_OFFLOAD` (`prediction/{capacity,cache_path,cache_execution,offload}/**`) | lowered `GraphIR` + injected lowering/quant plans -> `StepEvaluation`, `LayerRunProgram`, `StreamExposureResult`, `ResidentMemoryReceipt` (`usable`, `current_live`, `reclaimable`, `historical_peak`, deterministic `allocation_digest`), directional `(die, allocation, version, sector interval)` admission records, `HostStaging` service/physical host-DMA rates (`offload/policy.py`), single canonical JSON-safe evaluated physical invocation transport receipt (`prediction/collectives/{protocol,band_plan}.py`) | Single hardware-neutral `Engine` (`Python == C11 ABI v4`, bitwise binary64 `_try_apply_live_read_skip`) + `PrimitiveTable`, formal `EngineObserver` Protocol, addressed read-only `AdmissionMemoryView.{preview_access,max_folded_read_periods,commit_folded_read_periods}` + completion-time L2 settlement preserving directional (`read`/`write`) `(die, allocation, version, sector interval)` geometry from bound access through `memory_physics.py`, `l2_residency.py`, and `engine_submit.py` (retiring scalar-only `ByteLedger` compulsory HBM ambiguity) plus admission-time exposed blocking cold read-miss first-line HBM RTT evaluation strictly in `engine_submit.py` (never on warm hits or writebacks), per-slot/gen `RefillPipeline`, unified physical directional host-DMA (`host_solo:{dir}:d{rank}`) & `RootComplexKey` with `offload/policy.py:resolve_sku_host_dma_rates` publishing calibrated service rate & provenance separately from the `64.0 GB/s` physical die cut, exact quotient/remainder per-rank shard packing once, `(owner, round)`-indexed clockwise/reverse ring chunks, explicit rank-shard aggregation in `hierarchical_2d`, & selected-rail resolution across `ring`, `halving_doubling`, `tree`, `hierarchical_2d`, and `direct`/mesh (`prediction/collectives/{protocol,band_plan,topology}.py`), and single evaluated physical invocation transport receipt publication (`protocol.py:publish_evaluated_transport_receipt` & `BandCollectivePlan`: ordered communicator ranks inside serialized `groups` & `invocation_id` with sorted `participants` for set ops only, deduplicated per-source per-physical-resource TX/RX/switch demands preserving pair-only traffic, dual directional physical ceiling vs matched service rate publication with zero empirical `P18` link-capacity overwrite, zero cross-scope `P18` fallback, zero unproven A5 `280 GB/s` compulsory die-injection cut, single boundary-matched startup publisher with eager host sync outside device-step helper, and transfer-ledger `total_wire_bytes`) |
| **L3 Operator Families, Kernel Templates, Graph Execution & Sharding** | `L3_TEMPLATES` (`templates/**`, K2 CATLASS live/static periodic folding + streaming causal oracle / K3 DSL / FusedRegion compact row-aligned wave lowering), `L3_OPERATORS_SHARDING`: `prediction/{operators,frontend,scheduler,disaggregated,pd_connector}/**`, L3 `prediction/execution/*.py`, `observations/resource_services.py`, `fusion/{__init__,bridge,control_rewrite,graph,pool}.py`, `sharding/{__init__,context_parallel,ffn_rules}.py`, `compose/operator_defaults.py`, `graph_analysis.py`, `rewrite.py`, `transforms.py`, L3 `network/{__init__,analysis,attribution,capacity_window,cost,peaks,sla}.py`, core L3 builders | `OpSpec` + geometry -> `KernelBinding`, `OwnerScheduleSpec`, `FormulaKernelSpec`, `Program`, `SemanticRegion` projection & rank-local `ReshardAction` (`moe_transport_exchange.py:project_ep_exchange_action` -> `frontend/ports.py`), canonical paged-MLA ABI (`operators/paged_mla/common.py:resolve_paged_mla_native_abi`), forward native port projectors (`linear_attention/common.py:project_native_gdn_ports`, `moe_transport_exchange.py:project_native_dispatch_ports`), `PhysicalFeasibilityVerdict`, `CohortReplay`, `ServingStep`, `PDHandoff`, Roofline/SLA analysis | Governed single-rank Ascend/hardware-neutral kernels (`TARGET_BACKEND` + pinned `SourceRef`; zero GPU/CUDA or dead `custom_framework/*` kernels), pure physical feasibility & K2/K3 CATLASS/DSL/compact row-wave `templates/fuse_region.py` builders (both `templates/dsl_catalog.py` and `recover_ssm_work.py` consume L0 `schema/workload.py:commit_tokens_for_view` obeying `AG010`, zero `templates -> operators` edge), single-source rank-local `ReshardAction` & `SemanticRegion` publication, single canonical paged-MLA ABI owner, forward native GDN/DispatchV2 port projectors, manager-to-kernel-page geometry binding (`compose/operator_defaults.py`, `mla/mla_epilogs.py` -> `sparse_indexer/common.py` preserving CANN `<= 1024`-row guard), single `P15` STARS first-issue & replay launch eligibility owner (`execution/submission.py` honoring `includes_min_kernel`, zero duplicate raw `P15` reads in operator leaves), extended native padded/tail `Sort32`/`MrgSort4` lowering (`execution/primitive_lowering.py`), one-way physical invocation transport receipt consumption (`execution/runner.py` zero duplicate serializer; `execution/operator_replay.py` evaluating standalone L1 & fabric collectives on the exact executed invocation/ordered communicator and returning the evaluated transport receipt alongside duration; `network/peaks.py:step_transport_bound_ms` unioning repeated `(invocation, source, resource)` contributions then summing distinct contributions per physical resource strictly at the receipt's directional physical ceilings—retiring aggregate per-invocation `max`, `service_ms` fallback, and caller `resource_rates` physical-ceiling overrides—with full `OpOccurrence` dependency keys and transfer-ledger `total_wire_bytes`), L3 `operators/recipe_book.py` assembly, cohort/graph replay, causal serving scheduler & per-chunk `PDConnector`, distributed CP/FFN sharding |
| **L4 Pluggable Runtime Stacks (Firewall)** | `L4_STACKS`: `stacks/**` | `(ModelSpec, CheckpointQuantMap, Hardware, ParallelSpec)` -> `ResolvedStackOptions`, `RuntimeQuantPlan`, `StackLoweringPlan`, per-layer `CacheStateABI.kernel_block_size`, optional `LaunchConfigCodec` | Encapsulates all inference-engine specifics behind `RuntimeStackAdapter` (`mindie-sim.stack-adapter/1`), custom JSON manifests, and `mindie_agent.sim.stacks` entry points (`vllm-ascend`, `diffusion-native`, `ideal-target`, `raw-eager`); publishes backend-selected index kernel page in per-layer `CacheStateABI.kernel_block_size` (`stacks/vllm_ascend/{adapter,quant_policy}.py`) and validates resolved manager/kernel page geometry; domain-aware default routing; never imports L5 (`compose/`, `rewrite/`, `export/`) |
| **L5a Composition & Rewrite Algebra** | `L5A_COMPOSE_REWRITE`: `compose/{__init__,inputs,runtime}.py`, `rewrite/**`, `feature_mechanisms.py`, `runtime_advisor.py`, `sku_comparison.py`, `custom_hardware.py` | frozen `ScenarioContract` -> process-cache-safe `Case`, `(replica, op_id)`-scoped `RewritePlan` `/2`, `AppliedPlan`, pure forward K2/K3 `catalog_replay` bindings, directional compulsory HBM cuts (`rewrite/reload_bounds.py:compute_compulsory_hbm_cut`), `OptimalityCertificate` (`dual_cert.py`, single semantic-origin specialization across `BoundScope` in `{current_op, global_pre_lowering}`) | Case composition (`compose/__init__.py` resolving manager block satisfying both recurrent-state minimum and kernel-page divisibility and sharing manager-to-kernel-page ID expansion across key view, block table, and capacity receipt; `compose/runtime.py` unconditionally consuming `schema/stack.py:CaptureBucketRule`'s canonical mode/full/piecewise projection and normalizing `graph_buckets` alias and `compilation_config` capture fields without truthiness gating), neutral synthetic `custom_hardware.py` builder, canonical GraphIR rewrites, pure forward K2/K3 executable `catalog_replay` binding/replay (zero reverse pattern-guessing, enforced by `AG020`), structural commutativity & documented clock-precision transport-bound verification (`verify.py`), directional `(die, allocation, version, sector interval)` interval-union compulsory HBM certification (`rewrite/reload_bounds.py:compute_compulsory_hbm_cut`), `PrimitiveTable`-only primal-dual certification with single semantic-origin specialization (`build_global_pre_lowering_inputs` -> `build_dual_inputs_from_scenario(..., semantic_origin=...)`) consuming evaluated physical invocation transport receipts one-way, carrying `HostStaging` H2D + per-die and per-shared-`RootComplexKey` compulsory cuts (pre-lowering charging H2D strictly when semantic host-origin placement requires it across feasible alternatives), admitting route-specific transport cuts into `L_global_pre_lowering` strictly when unavoidable across feasible alternatives (`dual_cert.py`), separator-keyed PP causal event DAG, unified interval coverage & lossless cast identity, physical operand contraction disjointness/K-injectivity, and exact-witness Eq.7 verification (zero `rewrite -> optimization` SCC, zero `abi_registry` imports) |
| **L5b Optimization, Solvers, Spine, Export, CLI & Profiler SSOT** | `L5B_OPT_SOLVE_EXPORT_CLI` (`optimization/**` incl. `fusion_witness.py`, `ladder.py`, `abi_attribution.py` & `framework_solver.py`, `sweep/**`, `solve.py`, `reporting.py`, `export/**` pure read-only view enforced by `AG018` incl. `models.py`, `bundle.py`, `operator_matrix.py` & `matrix_writer.py`, `cli/**` incl. `cli/matrix.py`, `public/**`, `onboarding/**`, `prediction/spine.py`, `api.py`, `dfx_trace.py`, `__init__.py`, `__main__.py`), `L5_OBSERVATIONS_SSOT` (L5 `observations/*.py`, `structure/**`, `structure_values/**`, `structure_*.py`, `subgraph_math.py`, `cohort_accuracy.py`, `study.py`) | frozen `ScenarioContract` & captures -> `DeploymentOutcome`, `CoDesignOpportunity`, `DualTrackBoundSummary`, `EngineeringAttributionRecord`, 4-sheet `.xlsx` / outward `msprof` multi-file matrix package (`Operator_Breakdown.xlsx`, `scaling_explorer.html`) / `BenchPlanV2` / `agent_brief.json` / `trace_view.json` / `digest.md`, Stage-4 onboarding receipts, packaged `mindie-sim matrix` & `mindie-sim obs {scoreboard,subgraph-parity,bench-packets,reconcile-campaign,diff-campaigns}`, `CasePredictionReference`, `mindie-model-structure/1` | Hardware-neutral `PredictionSpine` (zero hardcoded vendor `stack_id`, zero L3->L4 `stacks` import, zero duplicate transport serializer; one-way consumer of collective-owned physical invocation transport receipts; unconditional consumer of `schema/stack.py:CaptureBucketRule`'s canonical mode/full/piecewise projection normalizing `graph_buckets`/`compilation_config` without truthiness gating), `reporting.py` evaluation-to-export orchestrator, full-grid SLA/PD Pareto solvers, `PrimitiveTable`-backed dual-track bounds (`certify_global_pre_lowering_bound`, `BoundScope` in `{current_op, global_pre_lowering}` + `DualTrackBoundSummary`), forward `SemanticRegion` multi-replica `fusion_witness` with placed per-die `ResidentGrantEntry` workspaces (`WitnessCandidate.placed_hbm_workspaces`) & lossless capability memoization, strict one-way read-only `abi_attribution` & `framework_solver` consuming L3 forward native port projectors (`project_native_gdn_ports`, `project_native_dispatch_ports`, zero parallel `_BoundaryContext`, enforced by zero-allowlist `AG020`), per-stage `ResidentMemoryReceipt` digest recomputation, exact `(replica, stage, rank, op_id)` `OpOccurrence` region attribution, `AG018`-pure read-only 4-sheet & multi-model operator matrix export (`export/{models,bundle}.py` projecting single evaluated transport receipts via L3 `network/peaks.py`, directional compulsory HBM via `rewrite/reload_bounds.py:compute_compulsory_hbm_cut` without `MTE2`/`MTE3` scalar proration, and `HostStaging` H2D + per-shared-`RootComplexKey` cuts retiring the 5-slot fabric-last zeroing assumption; `export/operator_matrix.py` retiring hardcoded `"ring"` & synthetic `range(gsize)` participants, publishing canonical `BUILDER_TO_CANONICAL_FAMILY_MAP` + exact dense/grouped ABI bindings, and enforcing structured plan-compiler geometry & ABI builder routing—decode/inference attention to `fused_infer_attention`/`block_sparse_attention_c8` (never training `fusion_attention`), MLA decode to `absorbed_mla`, explicit structured `lightning_indexer`/`paged_mla_geometry`/`indexed_attention_geometry`/`attention_tensor_view` and 2D `vocab_embedding` geometry, and legal CANN `kv_kernel_block_size` (`<= 512`/`1024`) separate from allocator `kv_allocator_block_size`), CLI/SDK entrypoints, packaged bench-packet & campaign reconciliation (`observations/campaign_reconcile.py` resolving cache aliases to sealed source acquisitions, retiring `replay_step_dag_us` / L1-median `measured_step_us`, and binding `CasePredictionReference` clock/rank/timed-node contracts consumed directly by `scripts/verify_law5_silicon_bands.py` with candidate-independent frozen M1/M2/M3b acquisition boundaries, direct `CampaignCaseRecord`/`CanonicalKernelKey`/`ReverseIndexEntry.occurrence_key()`, cold L1 + same-`Engine` L2 replay + transitive Spine DAG cross-check, evaluated fabric receipts, and falsifiable witnessed-execution `ACTIVE=268/268` gate), and cross-repo `mindie-profiler` SSOT |

The L2 `hub/feature_resolver.py` resolves a frozen feature plan from Stage 1 weight quantization, the stack manifest, and the hardware and ABI snapshots. Cache and state ABI resolution consumes that plan in Stage 3. Feature launch settings belong to `FeatureRequestOptions`, while `RuntimeEnvSemantics` owns the CANN release, installed providers and HCCL execution mode. `hub/abi_resolver.py` uses the sealed v2 ABI matrix and the registry's joint input and output verifier when supplied with typed invocation ports. The built-in stack manifests use `mindie-sim.stack-manifest/2`.

`mindie_agent/sim/hub/leaf_registry.py` indexes typed leaf physics by ABI implementation,
family and feature ownership. `mindie_agent/sim/hub/roofline.py` derives kernel cuts from
directional DRAM service and summarizes utilization over wall-clock intervals. The L4
lowerer passes ordered tensor ports to ABI verification before it freezes the physical plan.

The hub DAG classifies `sim/ir/` and `sim/schema/` as L0. The `sim/ir/feature_plan.py`
contracts carry resolved feature choices and execution evidence. The `sim/ir/memory_ledger.py`
contracts account for weights, state planes, persistent buffers and transient workspace per die.
`sim/schema/workload.py` supplies prefix splitting and the chunked prefill token budget.
`sim/ir/leaf_linkage.py` defines the first-token commit boundary and typed capture eligibility.
The step receipt records host dispatch work and exposed host bubbles separately. `StepCaptureSummary`
records step-wide capture metadata alongside per-kernel capture lineage.

The shared standard-library contracts in `mindie_agent/contracts/cann_abi.py` and
`mindie_agent/contracts/calibration_custody.py` define CANN release windows and offline
calibration custody. The hub DAG permits these imports from `sim/ir/`, and the monorepo
isolation gate checks the shared package's dependency boundary.


`sim/primitives/custody.py` re-exports the shared verifier. The simulator loader
binds verified artifacts and accepts canonical Ascend SKU identifiers in sealed
v1 bundles. It checks target architecture, quarantined A3 drivers, artifact hashes,
and fabric qualification before applying overlays.

`sim/_data/primitives/` ships one manifest and five sealed P01–P20 tables, checked
by `scripts/ci/check_primitives_purity.py`. The A5 DT table supplies TileLang UB
ceilings and physical vector rates to `primitives/tilelang.py`. Composite silicon
anchors live in `tests/fixtures/falsification/tilelang_a5_anchors.json`. The A5 PR
table declares `Ascend950PR_9579` and `Ascend950PR_958b` as uncalibrated. A3 P18
records carry separate SIO and intra-node HCCS evidence. The 9382 P01 binding
retains the distinction between L2-allocating probes and 128-byte HBM bursts.


Model labels and source revisions are provenance. Physical work does not branch
on them. Family adapters decode native configurations into structural records;
they contain no latency correction tables. Hardware profiles are data, not
alternate execution algorithms.

## Machine-Checked Architecture Ownership Manifest (`AG015-A`)

<!-- ag015:architecture-manifest:start -->
```json
{
  "schema": "mindie-sim.ag015-architecture-manifest/1",
  "bilingual_mirror_required": false,
  "subsystems": [
    {
      "id": "L0_SCHEMA",
      "layer": "L0",
      "selectors": [
        "mindie_agent/sim/schema/**",
        "mindie_agent/sim/public/errors.py",
        "mindie_agent/sim/coverage/**",
        "mindie_agent/sim/ir/**"
      ],
      "allowed_edges": []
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
        "L1_HW_PRIM_ABI",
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
        "mindie_agent/sim/prediction/network/roofline_graph.py",
        "mindie_agent/sim/prediction/network/step_metrics.py",
        "mindie_agent/sim/prediction/network/unmodeled_gate.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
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
        "mindie_agent/sim/prediction/fusion/ports.py",
        "mindie_agent/sim/prediction/values/**",
        "mindie_agent/sim/prediction/mechanism.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
        "mindie_agent/sim/prediction/results.py",
        "mindie_agent/sim/prediction/streams.py",
        "mindie_agent/sim/prediction/tensors.py",
        "mindie_agent/sim/prediction/source_program_service.py",
        "mindie_agent/sim/prediction/lowering.py",
        "mindie_agent/sim/prediction/structure_groups.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/instructions.py",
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
        "L2_CAPACITY_OFFLOAD",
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
        "L1_HW_PRIM_ABI",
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
        "mindie_agent/sim/prediction/execution/lazy_dag.py",
        "mindie_agent/sim/prediction/execution/lazy_submit.py",
        "mindie_agent/sim/prediction/execution/operator_replay.py",
        "mindie_agent/sim/prediction/execution/rank_ledger.py",
        "mindie_agent/sim/prediction/execution/runner.py",
        "mindie_agent/sim/prediction/execution/serving_io.py",
        "mindie_agent/sim/prediction/execution/split_barrier.py",
        "mindie_agent/sim/prediction/execution/state.py",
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
        "mindie_agent/sim/prediction/physical_recipe_registry.py",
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
      "selectors": [
        "mindie_agent/sim/stacks/**",
        "mindie_agent/sim/_data/stacks/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_PROGRAM_SCHED",
        "L3_OPERATORS_SHARDING",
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
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L4_STACKS",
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
        "mindie_agent/sim/public/__init__.py",
        "mindie_agent/sim/public/api.py",
        "mindie_agent/sim/public/api_support.py",
        "mindie_agent/sim/public/contracts.py",
        "mindie_agent/sim/public/environment.py",
        "mindie_agent/sim/public/formula_sdk.py",
        "mindie_agent/sim/public/values.py",
        "mindie_agent/sim/public/workflow_facade.py",
        "mindie_agent/sim/onboarding/**",
        "mindie_agent/sim/prediction/spine.py",
        "mindie_agent/sim/api.py",
        "mindie_agent/sim/dfx_trace.py",
        "mindie_agent/sim/__init__.py",
        "mindie_agent/sim/__main__.py",
        "mindie_agent/sim/public/calibration_bundle.py",
        "mindie_agent/sim/public/calibration_reconciliation.py",
        "mindie_agent/sim/public/origin.py",
        "mindie_agent/sim/public/reporting.py",
        "mindie_agent/sim/public/sdk.py",
        "mindie_agent/sim/public/structure.py",
        "mindie_agent/sim/public/version.py",
        "mindie_agent/sim/public/workflow_catalog.py",
        "mindie_agent/sim/public/workflow_efficiency.py",
        "mindie_agent/sim/public/workflow_experiments.py",
        "mindie_agent/sim/public/workflow_launch.py",
        "mindie_agent/sim/public/workflow_screen.py"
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
        "L3_OPERATORS_SHARDING",
        "L4_STACKS",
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
        "mindie_agent/sim/observations/__init__.py",
        "mindie_agent/sim/observations/acquisition.py",
        "mindie_agent/sim/observations/bench_packets.py",
        "mindie_agent/sim/observations/campaign_reconcile.py",
        "mindie_agent/sim/observations/captures.py",
        "mindie_agent/sim/observations/comparison.py",
        "mindie_agent/sim/observations/multilevel.py",
        "mindie_agent/sim/observations/scoreboard.py",
        "mindie_agent/sim/observations/subgraph_parity.py",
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
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L4_STACKS",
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
        "L3_TEMPLATES",
        "L4_STACKS",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L5A_COMPOSE_REWRITE"
      ]
    }
  ]
}
```
<!-- ag015:architecture-manifest:end -->

### UML-1-AMEND

```mermaid
flowchart TD
    L0_SCHEMA["L0_SCHEMA (L0)\nir/**, schema/** (incl. bench_matrix.py: CampaignCaseRecord cold_coverage_verified=False fail-closed default, CanonicalKernelKey, ReverseIndexEntry.occurrence_key), public/errors.py, coverage/**\nHardwareIngress, PhysicalRankMap, TensorPrecisionABI, CacheStateABI (kv_block_size + kernel_block_size), CaptureBucketRule (canonical mode/full/piecewise projection), StateSlotRef,\nSemanticRegion, ShardingIR (axis-bound AxisPartition/TensorShardingSpec, ReshardAction exact elems/packed width/per-axis intervals & transpose rect intersections + derive_reshard), commit_tokens_for_view (workload.py),\nDualTrackBoundSummary, PhysicalFeasibilityVerdict, ResolvedLayerGeometry, CANN 9.3"]

    L1_HW_PRIM_ABI["L1_HW_PRIM_ABI (L1)\nbackends/**, primitives/**, hardware_derivation.py,\n_data/abi/*.json, _data/primitives/*.json, _data/profiles/*.json\nAscend + Neutral Primitives ONLY (0 NVIDIA/CUDA), Single PrimitiveTable SSOT (AG019), OperatorAbiValidator,\nprimitives/loader.py:resolve_gather_cold_bw (sealed P01_datacopy gather_v2_cold_surface), ascend_channels.py physical ceiling preserved separate from service overrides"]
    L1_CATALOG["L1_CATALOG (L1)\ncatalog/**, _data/model_configs/*.json, _data/checkpoints/*.json, model_catalog.py\nStreaming CheckpointQuantMap, curated_checkpoints.json, CacheStateABI Delegate, engram.py explicit transfer-mode binding (UVA vs pinned HostStaging),\npaired_sfa.py manager-block minimum, kernel-page divisibility & physical kernel-page ID expansion"]
    L3_TEMPLATES["L3_TEMPLATES (L3)\ntemplates/**\nFormulaKernelSpec, CATLASS/DSL Live+Static Periodic & Streaming Oracle, 216K/248K UB,\nCompact Row-Aligned Wave Repetition (fuse_region.py), dsl_catalog -> L0 commit_tokens_for_view (AG010)"]

    L2_ENGINE_RUNTIME["L2_ENGINE_RUNTIME (L2)\nprediction/{runtime,engine_periodic}/**, execution/capture_barriers.py, engine.py, graph.py + L2 metrics\nEngine (Python == C11 ABI v4, _try_apply_live_read_skip), EngineObserver,\nAdmissionMemoryView.{max,commit}_folded_read_periods, directional (die, alloc, ver, sector interval) admission preservation (retiring scalar ByteLedger ambiguity),\nAdmission-time exposed blocking cold read-miss first-line HBM RTT strictly in engine_submit.py (never warm hit/writeback), Exposed Metrics"]
    L2_PROGRAM_SCHED["L2_PROGRAM_SCHED (L2)\nprediction/program/**, scheduling, values, fusion/ports.py\nStreamOwners, LiveBufferSpec, RefillPipeline, PipelineProgram, RecipeBook, Mechanism"]
    L2_COLLECTIVES["L2_COLLECTIVES (L2)\nprediction/collectives/**, sharding/{local_tp,routing,sequence_parallel}.py\nPhysical Directional Ports (host_solo:dir:dR), RootComplexKey, Uncapped Issuance,\nExact shard packing once, (owner, round) clockwise/reverse ring chunks, explicit rank-shard hierarchical_2d & selected-rail lookup,\nSingle JSON-safe physical invocation receipt (ordered communicator ranks in groups & invocation_id; sorted participants for set ops only; deduplicated per-source TX/RX/switch demands preserving pair-only traffic; dual physical directional ceiling vs matched service rate, zero P18 link-capacity overwrite/cross-scope fallback/unproven 280 GB/s cut; single boundary-matched startup publisher; ledger total_wire_bytes)"]
    L2_CAPACITY_OFFLOAD["L2_CAPACITY_OFFLOAD (L2)\nprediction/{capacity,cache_path,cache_execution,offload}/**\nResidentMemoryReceipt (current/reclaimable/peak + allocation_digest), Full-Duplex H2D/D2H,\noffload/policy.py:resolve_sku_host_dma_rates calibrated service rate & provenance separate from 64 GB/s physical die & RootComplexKey cuts"]

    L3_OPERATORS_SHARDING["L3_OPERATORS_SHARDING (L3)\nprediction/{operators,frontend,scheduler,fusion,disaggregated,pd_connector}/**, L3 execution/*.py, network/peaks.py, compose/operator_defaults.py\nAscend/Neutral Kernels (TARGET_BACKEND + SourceRef), Pure Physical Feasibility & K2/K3 Builders,\nRank-Local ReshardAction (project_ep_exchange_action -> frontend/ports), Paged-MLA ABI (paged_mla/common.py),\nForward Native Port Projectors (project_native_gdn_ports, project_native_dispatch_ports), recover_ssm_work -> L0 commit_tokens_for_view,\nSingle STARS P15 launch eligibility owner (execution/submission.py honoring includes_min_kernel) & extended Sort32/MrgSort4 lowering (execution/primitive_lowering.py),\nRequest-bound FIA and source-selected owner tiles; mla_epilogs.py -> sparse_indexer/common.py kernel-page ABI (<=1024-row guard),\nOne-way transport receipt consumer (runner.py zero dup serializer; operator_replay.py returns evaluated fabric receipt + duration; peaks.py unions (invocation, source, resource) then sums per resource strictly at receipt directional physical ceilings, retiring service_ms/caller overrides, OpOccurrence keys)"]

    L4_STACKS["L4_STACKS (L4 — Core Firewall)\nstacks/**, _data/stacks/*.json (incl. W2a checkpoint_registry.py)\nRuntimeStackAdapter, vllm-ascend (Z-WIRE-4), diffusion-native, ideal-target, raw-eager,\nSource ABI selection, CaptureBucketRule and StarsSubmitPolicy per occurrence or captured segment,\nvllm_ascend/{adapter,quant_policy}.py publishes backend index kernel page in per-layer CacheStateABI.kernel_block_size"]

    L5A_COMPOSE_REWRITE["L5A_COMPOSE_REWRITE (L5a)\ncompose/{__init__,inputs,runtime}.py, rewrite/**, feature_mechanisms.py, custom_hardware.py\nProcess-Cache-Safe Compose (manager block divisibility + physical kernel-page ID expansion; compose/runtime.py unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config),\nPure Forward K2/K3 catalog_replay, Directional Interval-Union Compulsory HBM (rewrite/reload_bounds.py:compute_compulsory_hbm_cut),\nSingle Semantic-Origin Specialization DualCert (dual_cert.py: current_op + global_pre_lowering; HostStaging H2D + per-die/RootComplexKey compulsory cuts; route-specific global cuts only when unavoidable), Zero Reverse Pattern-Guessing (AG020),\nOne-way physical invocation receipt & clock-precision bound check (dual_cert.py, verify.py); ReshardAction semantic cut from one origin"]
    L5B_OPT_SOLVE_EXPORT_CLI["L5B_OPT_SOLVE_EXPORT_CLI (L5b)\noptimization/**, sweep/**, solve.py, reporting.py, export/{models,bundle,operator_matrix,matrix_writer,ooxml,*.py}, cli/{matrix,*.py}, public/**, onboarding/**, spine.py\nNeutral Spine (zero dup transport serializer; unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config), DualTrackBoundSummary,\nPlaced Per-Die ResidentGrantEntry Workspaces (fusion_witness/ladder), One-Way abi_attribution & framework_solver <- L3 Native Port Projectors (AG020), AG018-Pure Export,\nspine.py, reporting.py & export/{models,bundle}.py consume evaluated transport receipt, directional compute_compulsory_hbm_cut (no MTE proration) & HostStaging H2D/RootComplexKey cuts (retiring 5-slot fabric-last zeroing); operator_matrix.py exports BUILDER_TO_CANONICAL_FAMILY_MAP & structured geometry/ABI builder routing (inference/MLA attention, lightning_indexer, legal kv_kernel_block_size vs allocator, 2D vocab_embedding; no hardcoded ring/range(gsize))"]
    L5_OBSERVATIONS_SSOT["L5_OBSERVATIONS_SSOT (L5b)\nL5 observations/{bench_packets,campaign_reconcile,*.py}, structure/**, calibration/**, reconciliation/**, prediction/structure_*.py, study.py\nCANN 9.3 Profiler SSOT, Packaged mindie-sim obs {scoreboard,subgraph-parity,bench-packets,reconcile-campaign,diff-campaigns},\ncampaign_reconcile.py sealed cache-alias resolution & CasePredictionReference binding (retiring replay_step_dag_us/L1-median step) consumed by verify_law5_silicon_bands.py with candidate-independent frozen M1/M2/M3b boundaries, cold L1 + same-Engine L2 + transitive Spine DAG check & witnessed ACTIVE=268/268 gate"]

    L2_HUB_RESOLVERS["L2 Hub Resolvers\nHardware, ABI, feature and checkpoint quantization"]
    L4_HUB_SPINE["L4 Hub Spine\nLeaf registry, lowering, graph rewrites, roofline and evaluator"]

    subgraph RETIRED["WAVE-0 + STEP 5 + TODO2 + PASS 4 RETIRED (Excluded from AG015-A Runtime Nodes)"]
        W0_RET["Retired Code & Data (-50 Code/Data Files, -19,241 .py LOC + 16 GPU Fixtures/Tests)\nassembly, wave_*, engine_plan, legacy fusion/*, migration/*, _dual_obligations,\nkernel_synthesis, nvidia.{py,json}, data/measurements/gpu/*, 13 GPU + 7 custom_framework,\ntools/{_fleet_400k_reconcile,bench_packets,bench_plan_builders,bench_plan_parallel,export_subgraph_bench_plan}.py,\nPass 4: rewrite/algebra.py (-3,430L), rewrite/_oracle_prefetch.py (-247L)"]
    end

    L1_HW_PRIM_ABI --> L0_SCHEMA
    L1_CATALOG --> L0_SCHEMA
    L1_CATALOG --> L1_HW_PRIM_ABI
    L3_TEMPLATES --> L0_SCHEMA
    L3_TEMPLATES --> L1_HW_PRIM_ABI
    L3_TEMPLATES --> L2_ENGINE_RUNTIME
    L3_TEMPLATES --> L2_PROGRAM_SCHED

    L2_ENGINE_RUNTIME --> L0_SCHEMA
    L2_ENGINE_RUNTIME --> L1_HW_PRIM_ABI
    L2_ENGINE_RUNTIME --> L1_CATALOG
    L2_ENGINE_RUNTIME --> L2_PROGRAM_SCHED
    L2_ENGINE_RUNTIME --> L2_COLLECTIVES
    L2_ENGINE_RUNTIME --> L2_CAPACITY_OFFLOAD

    L2_PROGRAM_SCHED --> L0_SCHEMA
    L2_PROGRAM_SCHED --> L1_HW_PRIM_ABI
    L2_PROGRAM_SCHED --> L1_CATALOG
    L2_PROGRAM_SCHED --> L2_ENGINE_RUNTIME
    L2_PROGRAM_SCHED --> L2_COLLECTIVES
    L2_PROGRAM_SCHED --> L2_CAPACITY_OFFLOAD

    L2_COLLECTIVES --> L0_SCHEMA
    L2_COLLECTIVES --> L1_HW_PRIM_ABI
    L2_COLLECTIVES --> L1_CATALOG
    L2_COLLECTIVES --> L2_ENGINE_RUNTIME
    L2_COLLECTIVES --> L2_PROGRAM_SCHED

    L2_CAPACITY_OFFLOAD --> L0_SCHEMA
    L2_CAPACITY_OFFLOAD --> L1_HW_PRIM_ABI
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
    L4_STACKS --> L2_PROGRAM_SCHED
    L4_STACKS --> L3_OPERATORS_SHARDING

    L5A_COMPOSE_REWRITE --> L0_SCHEMA
    L5A_COMPOSE_REWRITE --> L1_HW_PRIM_ABI
    L5A_COMPOSE_REWRITE --> L1_CATALOG
    L5A_COMPOSE_REWRITE --> L3_TEMPLATES
    L5A_COMPOSE_REWRITE --> L2_ENGINE_RUNTIME
    L5A_COMPOSE_REWRITE --> L2_PROGRAM_SCHED
    L5A_COMPOSE_REWRITE --> L2_COLLECTIVES
    L5A_COMPOSE_REWRITE --> L2_CAPACITY_OFFLOAD
    L5A_COMPOSE_REWRITE --> L3_OPERATORS_SHARDING
    L5A_COMPOSE_REWRITE --> L4_STACKS
    L5A_COMPOSE_REWRITE --> L5B_OPT_SOLVE_EXPORT_CLI

    L5B_OPT_SOLVE_EXPORT_CLI --> L0_SCHEMA
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_HW_PRIM_ABI
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_CATALOG
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_TEMPLATES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_ENGINE_RUNTIME
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_PROGRAM_SCHED
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_COLLECTIVES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_CAPACITY_OFFLOAD
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_OPERATORS_SHARDING
    L5B_OPT_SOLVE_EXPORT_CLI --> L4_STACKS
    L5B_OPT_SOLVE_EXPORT_CLI --> L5A_COMPOSE_REWRITE
    L5B_OPT_SOLVE_EXPORT_CLI --> L5_OBSERVATIONS_SSOT

    L5_OBSERVATIONS_SSOT --> L0_SCHEMA
    L5_OBSERVATIONS_SSOT --> L1_HW_PRIM_ABI
    L5_OBSERVATIONS_SSOT --> L1_CATALOG
    L5_OBSERVATIONS_SSOT --> L3_TEMPLATES
    L5_OBSERVATIONS_SSOT --> L2_ENGINE_RUNTIME
    L5_OBSERVATIONS_SSOT --> L2_PROGRAM_SCHED
    L5_OBSERVATIONS_SSOT --> L2_COLLECTIVES
    L5_OBSERVATIONS_SSOT --> L2_CAPACITY_OFFLOAD
    L5_OBSERVATIONS_SSOT --> L3_OPERATORS_SHARDING
    L5_OBSERVATIONS_SSOT --> L4_STACKS
    L5_OBSERVATIONS_SSOT --> L5A_COMPOSE_REWRITE
    L5_OBSERVATIONS_SSOT --> L5B_OPT_SOLVE_EXPORT_CLI

    W0_RET -. "git rm in W0B & Step 5 W3b" .-> L3_OPERATORS_SHARDING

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
    L4_HUB_SPINE --> L3_TEMPLATES
    L4_HUB_SPINE --> L4_STACKS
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

## Explicit deployment modes, 4-stage waterfall & co-design

- **Explicit 4-Mode `--deployment-mode` Contract (`schema/scenario.py`)**: Every
  sizing or report invocation binds one of four explicit modes—`colocated`,
  `pd_disaggregated`, `pd_prefill`, or `pd_decode`—with zero `"auto"`/`"pd"`
  guessing and zero `5000.0 ms` TTFT coercion. `pd_decode` requires an explicit
  `ReadyStateAssumption` and rejects `ttft_slo_ms`; `pd_prefill` requires
  `ttft_slo_ms` and rejects `tpot_slo_ms`/`itl_ms`; `colocated` and
  `pd_disaggregated` require `tpot_slo_ms` while keeping omitted `ttft_slo_ms`
  explicitly unconstrained.
- **4-Stage / 3-Owner Causal Waterfall**: Before-vs-After comparison executes on
  one causal graph chain on the same `Engine` and `PrimitiveTable`:
  `Before -> Graph_cfg ([1] ops_config) -> Graph_fwk ([2] framework_python) -> Graph_After ([3] kernel_dev_tune)`.
  `OptimizationMode="simulation"` restricts execution to shipping/proposed
  kernels and `config` track tuning only; `OptimizationMode="modeling"` unlocks
  verified framework rewrites and tiled kernel targets while keeping the
  independent physical lower bound `L*` (`optimization/dual_bound.py`) strictly
  separate from primal latencies.
- **Single Hardware Primitive Rate SSOT (`AG019`) & Honest Dual Certification**:
  100% of simulation (`resolve_sim_rate_overlay`), ladder `L*`
  (`optimization/ladder.py:_certify_stage_l_star`), and primal-dual certificates
  (`rewrite/dual_cert.py`) exclusively consume `mindie_agent/sim/primitives/schema.py:PrimitiveTable`.
  Parallel primitive capacity table structs/protocols/aliases outside
  `mindie_agent/sim/primitives/schema.py` are forbidden by AST gate **`AG019`** in
  `scripts/check_arch_governance.py`. Missing required certification event
  evidence raises `ModelingError` explicitly (zero silent collapse of the event
  DAG into a `(0,)` single-zero node). Every dual certificate and receipt
  declares explicit `BoundScope` in `{"current_op", "global_pre_lowering"}`
  (strictly rejecting ambiguous `"global"`), while `DualTrackBoundSummary`
  separates `T_sim - L_global`, `T_sim - L_cur(ship)`, `T_sim - U_fused`, and
  `T_obs - T_sim` alongside read-only `EngineeringAttributionRecord` entries.
  Permanent zero-allowlist AST & import firewall **`AG020`** (`AG020-A/B/C`)
  bans deleted `rewrite.algebra`/`rewrite._oracle_prefetch`/reverse
  `catalog_replay` guessing symbols and parallel `_SEMANTIC_*FLOPS` constants,
  forbids `.recipe` semantic substring matching across `rewrite/**` and
  `optimization/**` (excluding `abi_attribution.py`), and locks `abi_registry`
  imports out of `fusion_witness.py` and `rewrite/**`.
- **Per-Stage `ResidentMemoryReceipt` Digest Recomputation & Exact `OpOccurrence`
  Region Attribution**: `ResidentMemoryReceipt` carries a deterministic
  `allocation_digest` covering per-die placement, allocations, scratch,
  lifetimes, and grants. Across 4-stage optimization (`optimization/ladder.py`),
  unconditional baseline receipt pass-through is forbidden: whenever a candidate
  stage changes its allocation, scratch, lifetime, or placement digest,
  `ResidentMemoryReceipt` is recomputed through `Memory.resident_memory_receipt`
  (reuse is permitted strictly when the allocation & placement digest is
  identical). Region wall-time attribution (`_by_region` /
  `RegionWallAttribution.occurrences`) performs exact many-to-many association on
  full `(replica, stage, rank, op_id)` `OpOccurrence` coordinates without
  forging member coordinates from owner rank.
- **Canonical Single-Owner Tech-Closure Contracts (`L0 -> L3 -> L5a/L5b`)**:
  - *Single Semantic-Origin Specialization (`rewrite/dual_cert.py`)*: `build_global_pre_lowering_inputs` certifies the shared `ResolvedScenario` semantic origin once (`ResourceChoiceProgram.site_modes`), and `build_dual_inputs_from_scenario(..., semantic_origin=...)` specializes the identical site skeleton with matched integer rounding boundaries, separator-keyed PP causal event DAG, unified interval coverage subtraction before sector union, lossless identity cast propagation, and physical `(allocation_id, byte_intervals)` contraction disjointness / `gcd` K-injectivity.
  - *Axis-Bound Reshard Payloads, Owner-Indexed Ring/Hierarchical Schedules & Rank-Local `ReshardAction` Publication (`L0 -> L2 -> L3`)*: `schema/parallel.py` (`AxisPartition` / `TensorShardingSpec`) binds each sharded tensor dimension to its logical coordinate; `derive_reshard(..., peer_slices=None)` computes per-axis quotient/remainder intervals along that sharded dimension and exact source-by-destination rectangle intersections for same-axis dimension transposes—packing each peer packet once (`pack(n, b) = (n * b + 7) // 8`), retaining diagonal local-copy volume separately, and retiring the flat-element divisibility shortcut and lossy inversion of floored per-rank averages—carrying original element count, packed bit/byte width, partition geometry, explicit asymmetric peer splits (`peer_slices` / `directed_peer_bytes`), and separate non-compulsory rational `ep_remote_fraction` expectation inside `ReshardAction`. `prediction/collectives/{protocol,band_plan,topology}.py` constructs exact integral per-rank shards from quotient and remainder (`divmod`), packs each physical packet once, preserves explicit peer splits for asymmetric traffic, indexes clockwise and reverse (`double_ring`) ring chunks by `(owner, round)` (clockwise AllGather forwarding owner `(i - round) mod n`, ReduceScatter sending owner `(i - 1 - round) mod n` so completed shards land on their declared ranks, mirrored reverse lane, and succeeding AllGather starting from actual resulting owners), aggregates explicit rank shards by package and slot in `hierarchical_2d` (never sending from empty ranks), and resolves/forwards selected `rail_id` for band lookup and transfer construction across every collective algorithm (`ring`, `halving_doubling`, `tree`, `hierarchical_2d`, and `direct`/mesh). `prediction/operators/moe_transport/moe_transport_exchange.py:project_ep_exchange_action` projects finalized rank-local EP occurrences for publication by `prediction/frontend/ports.py`.
  - *Single Evaluated Physical Invocation Transport Receipt, Ordered Communicators & Physical/Service Separation (`L1 / L2 -> L3 -> L5a/L5b`)*: The collective owner (`prediction/collectives/protocol.py:publish_evaluated_transport_receipt` and `prediction/collectives/band_plan.py:BandCollectivePlan`) publishes ONE canonical JSON-safe evaluated physical invocation transport receipt carrying: (1) **ordered communicator ranks** inside serialized `groups` and `invocation_id` so rank permutations `(0,1,2,3)` vs `(2,0,3,1)` remain distinct while keeping sorted `participants` strictly for set operations; (2) separate TX port, RX port, and switch per-resource service demands plus deduplicated per-source per-physical-resource transfer totals preserved across `BandCollectivePlan` and source-filtered views (`frontend/ports.py`) so mixed TX-port/pair views deduplicate one transfer, count distinct executions twice, and never drop pair-only traffic; (3) **dual directional physical ceiling vs matched service rate publication**—keeping `backends/ascend_channels.py` and `collectives/topology.py` physical peak link capacities (`A5 UB 56.0 GB/s`, `A3 SIO 270.0 GB/s`, `A3 HCCS_SW 196.0 GB/s` from `ascend.json`) strictly separate from effective-rate overrides and empirical `P18` service rates (`A5 UB 47.5 GB/s`, retiring `P18` `AllReduce p50` overwrite of `link.capacity_bytes_per_ms`, cross-scope package-to-node `P18` flow-cap fallback, and the unproven A5 `280 GB/s` compulsory die-injection cut); (4) **single boundary-matched startup publication** (`P18 -> P19 -> device_steps -> exclusive table-absent profile`, retiring `max(base, matched)` startup leakage and moving eager host synchronization out of device-step helpers); and (5) transfer-ledger `total_wire_bytes` (never summing TX + RX + switch service bytes back into wire bytes). `prediction/execution/runner.py`, `prediction/execution/operator_replay.py`, `prediction/spine.py`, `prediction/network/peaks.py`, `rewrite/dual_cert.py`, `rewrite/verify.py`, and `export/{models,bundle}.py` (strictly `AG018`-pure via evaluated receipts and L3 `network/peaks.py`) consume this receipt one-way with zero duplicate serializers in `execution/runner.py` or `prediction/spine.py`. In `prediction/network/peaks.py:step_transport_bound_ms`, consumers union repeated contributions keyed by `(invocation, source, resource)` and then sum distinct contributions per physical resource strictly at the receipt's directional physical ceilings—retiring aggregate per-invocation `max` over partial views, `service_ms` fallbacks, and caller `resource_rates` physical-ceiling overrides—key dependencies on full `(replica, stage, rank, op_id)` `OpOccurrence` coordinates, and enforce occurrence/step transport bounds in `rewrite/verify.py` at the producer's documented clock precision rather than an arbitrary fixed epsilon. In `rewrite/dual_cert.py`, route-specific transport cuts enter `L_global_pre_lowering` strictly after proving they are unavoidable across feasible alternatives.
  - *Directional Interval-Union Compulsory HBM, `HostStaging` H2D/Root-Complex Cuts & Export Projection (`L1 / L2 -> L5a -> L5b`)*: Bound memory accesses preserve direction (`read`/`write`) and `(die, allocation, version, sector interval)` identity from bound access through `prediction/runtime/{memory_physics,l2_residency,engine_submit}.py` (`AdmissionMemoryView`, retiring scalar-only `ByteLedger` compulsory HBM ambiguity) into `rewrite/reload_bounds.py:compute_compulsory_hbm_cut` (distinguishing repeated accesses to the same sector interval from disjoint intervals) for both `rewrite/dual_cert.py` and `export/bundle.py` at the SKU's certified directional/coupled HBM ceiling—retiring `export/bundle.py` `MTE2`/`MTE3` scalar proration (`scale = hbm_total / copy_total`). For host-origin transfers (`HostStaging`, `collectives/ports.py:RootComplexKey` & `host_transfer_demand`), `prediction/offload/policy.py:resolve_sku_host_dma_rates` publishes calibrated service rate and provenance (`l0_p20_calibrated` vs channel fallback) separately from the `64.0 GB/s` physical die cut; `rewrite/dual_cert.py` (charging pre-lowering H2D strictly when semantic host-origin placement requires it across feasible alternatives), `export/models.py` (`OperatorExportRow`), and `export/bundle.py` carry `HostStaging` H2D plus per-die and per-shared-`RootComplexKey` compulsory obligations end-to-end (summing bytes per shared root complex across the step before taking the max over die and shared-root cuts), retiring the 5-slot fabric-last export assumption that zeroed out `HostStaging` H2D obligations. `primitives/loader.py:resolve_gather_cold_bw` provides the shared sealed-surface accessor interpolating `P01_datacopy.parameters.gather_v2_cold_surface`.
  - *Single STARS `P15` Launch Owner, Sort Lowering & Admission-Time Exposed Read-Miss RTT (`L2 / L3`)*: `prediction/execution/submission.py` (`StarsDescriptorQueue` / `compute_uncovered_stars_ns`) is the single owner of `P15` STARS first-issue and replay launch eligibility honoring `includes_min_kernel` (retiring duplicate raw `P15` reads in operator leaves such as `mx_quant_matrix/mxfp8_grouped.py`); `prediction/program/primitive_lowering.py` owns native padded/tail `Sort32`/`MrgSort4` lowering across operator callers. Cold first-line HBM RTT is evaluated strictly at runtime admission inside `prediction/runtime/engine_submit.py` when predecessor completion and resident coverage prove an **exposed, blocking cold read miss** (never on warm hits or writebacks, and without double-billing latency already embedded in service primitives).
  - *Candidate-Independent Measurement Boundaries, Evaluated Fabric Runner & Witnessed `ACTIVE=268/268` Gate (`L0 / L3 / L5b -> scripts/verify_law5_silicon_bands.py`)*: `schema/bench_matrix.py:CampaignCaseRecord.cold_coverage_verified` defaults fail-closed to `False` (unknown entry state earns `0` cold coverage without positive per-acquisition eviction proof). `observations/campaign_reconcile.py` resolves cache aliases to sealed source acquisitions (retiring `replay_step_dag_us` and L1-median `measured_step_us` reconstruction) and binds live `CasePredictionReference` records with canonical clock (`clock_operator` and observed clock band), rank, and timed-node checks. `export/operator_matrix.py` exports canonical `BUILDER_TO_CANONICAL_FAMILY_MAP`, binds exact dense/grouped ABI symbol/version, scale shapes, and effective `K`, retires hardcoded `coll_algo = "ring"` and synthetic `range(gsize)`/guessed-tier collective participants, and enforces structured plan-compiler geometry and ABI builder contracts—routing decode/inference attention (`is_prefill=0` or `aclnnFusedInferAttentionScore`/`aclnnBlockSparseAttention`) to `fused_infer_attention`/`block_sparse_attention_c8` (never training `fusion_attention`) and MLA decode (`head_dim==512, kv_heads==1` or MLA geometry) to `absorbed_mla`, emitting explicit structured `lightning_indexer` geometry (`batch, q_len, kv_len, heads, kv_heads, head_dim, index_topk, kv_kernel_block_size`) and parsing `paged_mla_geometry`/`indexed_attention_geometry`/`attention_tensor_view` explicitly (retiring positional `dims[1]/dims[2]` swaps), separating/clamping CANN `kv_kernel_block_size` (`<= 512` FIA, `<= 1024` `QuantLightningIndexerV2`) from allocator `kv_allocator_block_size`, and preserving 2D `(tokens, width)` + `vocab_size` for `vocab_embedding`. `scripts/verify_law5_silicon_bands.py` ingests L0 `CampaignCaseRecord`, `CanonicalKernelKey`, and `ReverseIndexEntry.occurrence_key()` directly (retiring shadow `QualifiedRecord`/`CellOpRef`, canonical shape fallback, `case_id` overwrite, surviving-only group construction, first-row-per-`op_id` lookup, greedy L2 assignment, and second synthetic `range(parts)` fabric topology); freezes `(family, regime, band, axes, point_limit)` and full acquisition identity `(acquisition_uid, case_id, boundary, split, timer, mode)` strictly from acquisition evidence BEFORE candidate execution (zero candidate-byte band flipping, preserving all absent qualified slices and reporting raw-store conservation separately from required-point coverage); evaluates L1 standalone via `operator_costs` on exact executed invocations with positive cold-entry proof and L2 via normal same-`Engine` graph `Execution` initialized cold once at entry alongside a separate whole-cell unique `OpOccurrence` transitive Spine DAG cross-check; constructs requested physical fabric communicators (`ordered_rank_placement`, `link_tiers`, splits, silicon-forced algorithm) through `prediction/execution/operator_replay.py` consuming that run's evaluated receipt without scaling observed time; classifies M2 censoring strictly from observed Event timing + matched full-fingerprint controls + uncertainty band and enforces M3b arrival-skew tagging, aligned-iteration reduction before quantiles, linked heldout device startup traces, and signed downward-cliff validation; and enforces a falsifiable `ACTIVE = 268/268` production coverage gate (`active_count == 268`, `static_only_count == 0`, `failed_probes == 0`, demoting selected-name hits to diagnostics and requiring entered production functions or witnessed runtime consumption of zero-`def` data leaves reported separately).
  - *Single Unconditional Capture-Rule Projection (`L0 -> L5a / L5b`)*: `schema/stack.py:CaptureBucketRule` owns one canonical projection of capture mode, full keys, and piecewise keys consumed unconditionally by both `compose/runtime.py` (`sync_case_lowerings_from_plan`) and `prediction/spine.py` (`_reconcile_injected_contracts` / `prepare_base`) whenever a rule is present—writing both key tuples even when empty, retiring both truthiness-gated projections, and normalizing the bound case's `graph_buckets` alias and capture fields in `compilation_config` so parsing or `GraphPolicy.select` cannot resurrect removed buckets.
  - *Manager Block vs Index Kernel Page Geometry (`L0 / L1 / L4 -> L5a -> L3`)*: `schema/stack.py:CacheStateABI` separates allocator/manager `kv_block_size` from backend-selected per-layer `kernel_block_size`. The runtime stack (`stacks/vllm_ascend/adapter.py` and `stacks/vllm_ascend/quant_policy.py`) publishes the backend-selected index kernel page in per-layer `CacheStateABI.kernel_block_size` and validates resolved geometry. `catalog/paired_sfa.py`, `compose/__init__.py`, and `compose/operator_defaults.py` resolve a manager block satisfying both the paired-SFA recurrent-state minimum and exact divisibility by `kernel_block_size`, and expand manager block IDs into physical kernel-page IDs using one shared mapping across the index key view, block table, capacity receipt (`ResidentMemoryReceipt`), and V1 lowering. `prediction/operators/mla/mla_epilogs.py` (`_select_index_rows`) binds V1 `PA_BSND` key-page geometry directly from the resolved per-layer index kernel page (never substituting allocator `runtime.kv_block_size`) into `prediction/operators/sparse_indexer/common.py`, preserving CANN's 16-row alignment and `<= 1024`-row page-size guard.
  - *L0 Canonical Commit Advancement (`schema/workload.py`)*: `commit_tokens_for_view(view: RequestView, runtime: Any = None) -> int` lives once in L0 `schema/workload.py` and is consumed directly by both `prediction/operators/recurrent/recover_ssm_work.py` (L3 re-export) and `templates/dsl_catalog.py` (L3), strictly obeying `AG010` without any `templates -> operators` edge.
  - *Single Paged-MLA Native ABI Owner (`prediction/operators/paged_mla/common.py`)*: `resolve_paged_mla_native_abi` owns precedence across explicit declarations, `force_flash`, and architecture defaults for both `paged_mla.py` and `optimization/fusion_witness.py`.
  - *Placed Per-Die `ResidentGrantEntry` Workspaces & Compact Row-Aligned Wave Lowering*: `templates/fuse_region.py` retains row-aligned `TileShape(1, width, 1)` tiling with equivalence-guarded compact full-wave repetition + explicit tail; `optimization/fusion_witness.py` & `optimization/ladder.py` validate all participating replicas and publish placed per-die `WitnessCandidate.placed_hbm_workspaces: tuple[ResidentGrantEntry, ...]`.
  - *Forward Native Port Projectors (`L3 -> L5b`)*: `prediction/operators/linear_attention/common.py:project_native_gdn_ports` and `prediction/operators/moe_transport/moe_transport_exchange.py:project_native_dispatch_ports` project complete ordered native `OperandPortSig` tuples consumed directly by `optimization/abi_attribution.py` and `optimization/framework_solver.py` alongside `ResolvedLayerGeometry` (zero parallel `_BoundaryContext`).
- **Typed Co-Design Opportunities (`CoDesignOpportunity`)**: `MegaFusionBound`,
  `SpaceTimeTradeoffSpec` (`recover_ssm_snapshot_ring`,
  `prepared_weight_materialization`, `absorbed_kv_projection`,
  `activation_recompute`), and `CrossHwOffloadSpec` feed `ComparisonPlan`,
  Sheet 4 cards, and `agent_brief.json` with open Ascend/NPU kernel
  recommendations targeting **`TileLang / AscendC / Catlass`**.

## Resource time

Rates are work per millisecond inside the engine. Each task declares its resource
work and dependencies. Independent resources may serve the same ready task at
once; all requested work and any minimum duration must finish before completion.
Consumers of a fair resource share its rate, redistributing unused capped supply.
FIFO resources serialize host submissions or other explicitly ordered service.

A dependency, stream order and contention are distinct constraints. Two independent
streams can contend for the same memory or link. Moving them to different streams
cannot delete bytes or FLOPs. Host launch tasks may run ahead of device work;
graph capture replaces groups of submissions with graph-replay submissions.

`Device.service_modes` binds distinct instruction work to a shared physical
pipe at an explicit rate. UB-to-UB copy bytes and register issue slots can
therefore contend with other vector instructions without becoming separate
unlimited resources. Work remains in its native units; only engine service is
converted to the pipe's units. Ownership follows that physical pipe.

A measured primitive duration is an optional completion constraint on an exact
implementation identity. It does not alter FLOPs or bytes. If resource service is
slower, the physical program still determines completion. Hardware-rate calibration
changes a declared resource rate instead. No end-to-end residual is applied.

Explicit `kernels.invocations` rules bind device startup and an inclusive
completion minimum to implementation axes. Both start at original device
readiness: completion is `max(minimum, startup + body)`. Logical joins and nested
resource phases do not gain another invocation. Host launch/replay and transport
propagation remain separate. Hardware execution-class declarations provide
low-priority defaults; runtime rules override them. A3 profiles carry separately
labeled user-reported completion minima. Undeclared classes remain zero; an
unexplained residual does not establish a startup parameter. See
`invocation-costs.md`.

`ResourceService` optionally interpolates a one-resource invocation's response
inside a declared work domain. It turns service time into a per-invocation supply
cap while preserving physical work, ownership and shared capacity. Native units
and phase boundaries are checked before binding; opaque mixed-resource timings
cannot be decomposed by this interface. `RecipeContext.for_phase` composes an
isolated phase without inheriting the enclosing kernel's startup or completion
constraint. See `resource-services.md` for schema, explicit analytical behavior
outside the domain and the retained GPU copy replay.

Observable whole-kernel service regimes additionally support small-payload,
per-call and per-group responses without pretending to identify every internal
resource from elapsed time. Their declared domains and optional resource-rate
scaling feed one inclusive completion constraint through the same engine.
Parameters from operator observations are supported; the comparison API itself
does not silently fit them. See `observable-service-regimes.md` (standalone sim reference).

## Finite programs

`KernelProgram` is a finite stage DAG. `PipelineProgram` lazily issues at most its
slot window, retaining stage tails and allocation lifetimes. Finished tasks and
waiter lists are released. Trace history is a bounded deque; request metrics use
constant-sized aggregates per request.

Execution retains graph dependencies for pending operators and expands their
per-core programs only when inputs, stream predecessors and submission are ready.
Collective participants share their rendezvous before that expansion. Inactive
model layers therefore do not each retain a full set of core pipelines.

`TiledMatmul` explicitly partitions M/N tiles across physical cores and K panels. It keeps accumulator
buffers across K panels and releases operand buffers after consumption. Declared
buffer capacities and residency are independent per physical unit. Tail panels retain their
real dimensions. Default tiles are 128 x 128 x 128 with two slots. Operand reuse
is idealized across relevant M/N tiles by default; disabling `reuse_inputs` or
`reuse_weights` charges reload traffic. This is not a reconstruction of a vendor's
GEMM implementation, cache replacement or instruction schedule.

The opt-in `hierarchical_matmul` and `mapped_matmul` recipes separate private
L1 refill tiles from inner matrix operand tiles. Independent finite producer
and consumer windows overlap refills with micro products while preserving
MTE1 service, per-owner L0A/B storage and accumulator lifetime. The finite
selector filters declared candidates by capacity and ranks their resource
lower bounds; it does not infer vendor dispatch. Equal independent head/group
matrices retain separate operand domains. Aggregate expert geometry keeps its
separate approximate family binding until actual unequal row counts are modeled.
See `operators/matrix-mapping.md`.

The explicit `phase_matmul` alternative retains the selected mapping's
per-owner work in a short load/operand/compute/output phase chain. It omits
within-owner K/micro overlap and dynamic tile residency. It is a declared
fidelity choice for full-model screening, not an equal-time optimization of
the detailed recipe. Source-bound plans keep precedence. See
`graph-runtime-diagnosis.md` for the complete V4 cohort and work comparisons.

`steady_matmul` preserves nominal refill/operand/cube overlap through a bounded
finite-state recurrence and exact translated-cycle jumps. It compresses regular
K panels and repeated per-owner output tiles into resource-coupled tasks, with
finite buffers and unchanged physical work. Nominal output tiles remain serial;
external contention is a declared fluid approximation. The individual-output
control remains selectable. See `operators/steady-matrix.md`.

An explicit quantized-grouped source call can supply lazy owner rectangles to
that same matrix core. A declared partitioned output program publishes local
accumulators, reserves per-vector buffers, loads scales and executes finite
output chunks. This preserves source AIC/AIV dependencies without inferring
the historical kernel's dispatch or scalar latency from an event residual.
See `operators/grouped-source-execution.md`.

Every operator without a specialized source planner binds one of the five
declared physical mechanism classes (tiled attention, sparse indexer, chunked
linear attention, AIV vector/gather or topology collective). There is no
implicit aggregate `ResourceEnvelope` default. A source-derived `OpSpec`
declares `source_boundary="kernel"` or `"call"`. Its exact recipe id must bind a
`PlannedRecipe` before isolated analysis or iteration execution; family/program
defaults cannot substitute for its work and dependencies.
Calls require a kernel expander; an unexpanded call cannot be priced as one
kernel. Already expanded kernels retain their boundary through repeated passes.
Generic conversion/fusion passes preserve these implementation boundaries.
A bound source planner may use a compact physical phase model when that is
sufficient for its declared work and constraints. The binding requirement
establishes selection, not a minimum instruction-level modeling depth.
A custom recipe can introduce serial stages, transaction limits, conversion work,
additional resource roles and real tensor lifetimes using the same engine.
`Stage.previous` expresses named dependencies on the prior pipeline tile in
addition to same-stage pipe order. A nested program must respect its parent's
ready event, including independent-looking prefetches. The public operator
verifier delays input readiness and rejects any earlier resource service.

Typed register inventories retain source calls, active lanes, UB payload and
barriers. Their issue/port/lane projections are independent capacity bounds,
not a compiler instruction schedule or a dependency-latency model. A masked
single-lane operation still consumes an instruction call.

`QueuedStore` models finite issue/response slots and address-granule dependencies
on that engine. Memory contention delays responses and therefore queue reuse.
`TiledPointwise` preserves independent unit streams, grouping only identical
ownership/address phases. Subprograms can be nested inside a stage; allocations
remain live until its nested program completes. Scalar transfer parameters and
their actual validation limits are documented in `scalar-transfers.md`.

Matrix waves limit both compute and declared distributed copy-engine service to
participating units. A tail wave cannot borrow inactive units' transfer supply.
Devices with unified memory service do not acquire an artificial copy-engine
bottleneck. `Device.resource_units` separates vector and matrix scheduling units.

`RecurrentVector` models GDN decode as load, decay, key dot, delta, rank-one
update, query dot and store. State remains resident across a sequence's dependent
tokens. Independent sequence/head tasks share a launch; each retains its own
length and state. Tail waves cap vector and distributed copy service. This
expresses elementary work and state dependencies, not a compiled instruction
schedule or calibrated reduction/synchronization latency.

## Semantic frontend

Explicit implementation domains (`implementation-selection.md`) resolve declared
phase and batch geometry alternatives before lowering in Serving and body/model
probes. Unmatched domains fail by default; analytical alternatives are explicit
and recorded. Source planner failures never trigger another branch.

Attention, FFN and residual builders are registries. Supported building blocks
include GQA/windowed attention; latent MLA; compressed/window caches, index/top-k
selection and shared owners; GDN/KDA state transitions; dense and MoE feed-forward;
hyper connections and attention residuals; optional MTP/DSpark and vision towers.

GEMMs keep logical arithmetic, packed payload, scales, activation traffic and
compute precision separate. `activation_quantization` inserts explicit producers
of low-precision activation payloads and scales. Activation group geometry is
independent of weight blocks. Optional `norm_quant` and `residual_norm` passes
remove intermediate traffic only when consumers allow it; live residual outputs
remain. Packed weight dequantization is still an analytical in-kernel assumption
for formats that require it. It is not a reconstruction of vendor instructions.

`TensorLayout` carries shape, stride, offset and backing shape. Splits and
permutations retain address maps. Reshapes that cross storage gaps and consumers
requiring contiguous inputs introduce real copy operators. The current GDN
builder uses this mechanism for projection slices, full-batch QKV packing,
phase slices, native inputs/exports and the output gate. `TensorValue.output`
distinguishes multiple outputs from one producer so equal Q/K shapes do not
alias in the copy cache. A contiguous consumer reuses a view when possible;
concatenation and caller-owned output assignment still perform transfers.

Declared native fusion groups reuse that semantic graph. The optional
`native_fusion` lowering folds a selected complete group into one resource
program after capture boundaries are assigned. Child work and dependencies
remain; redundant startup and only source-confirmed internal materializations
are removed. Structure export preserves semantic members and their executable
resource boundary. Profiler cohorts reconcile repeated candidates with equal
tensor contracts and physical work; `cohort_comparison` prices that same
declared program without assigning individual layer occurrences. Explicit
recipe bindings participate in structure identity. See
`native-fusion-resources.md` and
`profiler-structure.md` for comparison limits.

The explicit `gdn_prefill_arch35` implementation selects the retained
noninterleaved QKVZ/BA non-spec caller. Its native convolution and Prepare/H/O
use the same planners as isolated analysis. Mixed batches keep a decode prefix,
a native prefill suffix and the actual output concatenation. Projection,
zero-fill and output normalization retain padded rows, while the core processes
only actual rows. Decode recurrence remains a declared analytical mechanism.
Other projection, speculative mixed, PCP and state-precision branches require
their own implementations; selecting an unimplemented branch is an error.

`final_norm_scope=all` normalizes the whole forward output before selecting rows
for logits, including unfinished prefill chunks. `selected` declares the
alternative software ordering explicitly. Selection carries its payload and
index traffic. PCP normalizes local rows before the selected hidden-state gather.

A draft body precedes one target verification body. A declared acceptance trace,
distribution or mean determines integer commits, never a discount on target work.
Burst tokens share their real commit time, preserving long inter-token gaps.
Draft prefill populates draft cache after target processing. Noncausal block draft
behavior and persistent feature layout are analytical declarations, not a claim
that all serving implementations use that schedule. Standalone draft checkpoints
can be inspected, but cannot serve target requests without a target model.

## Serving and placement

Requests retain arrival, admission, first-token, last-token and completion times.
The scheduler supports open-loop arrivals and closed-loop chains, sequence and
token budgets, chunked prefill and priority/running-first ordering. Cache is
reserved before work. Preemption releases cache and explicitly recomputes it.
A prefix cache hit still recomputes the last hidden state needed for sampling.

DP replicas have distinct memory/compute resources. EP can span DP and includes
idle collective participants. TP, EP/ETP, PP, CP and PCP derive separate groups.
CP shards KV within TP; PCP adds a physical query-shard axis. Unsupported PCP/CP
or PCP/EP schedules are rejected rather than ignored.

Each PP stage simulates one representative local shard. Its TP/PCP group requires
matching physical owner topology, resource roles and service-mode bindings.
Rates and per-owner capacities may differ and use conservative member values.
Combining different core counts requires per-rank execution, which is not yet
implemented; the representative path rejects it instead of mixing one rank's
total rate with another rank's unit count. Separate DP/PP groups may have
different geometry. CP uses maximum
local work/capacity and exact block ownership where implemented; sparse selection
still uses a balanced selected-row assumption. It is not per-rank skew simulation.

P/D pools share a clock and engine. A destination reserves cache before transfer;
the source owns cache until completion. Transfer consumes the physical connector
and both memory services. Decode starts after handoff. Source/destination token
budgets and destination concurrency cause real backpressure. The connector volume
uses the destination shard layout; heterogeneous layout conversion is not modeled.

## Capacity and metrics

Weights are derived from matrix terms, quantized formats and parallel ownership.
Cache is derived from owner layers, block sizes, compression, windows, persistent
recurrent states and selected draft geometry. Measured total memory never replaces
these terms. Workspace estimates simultaneous layer tensors, residual history,
draft feature staging and the default vision score buffers. Compiler graph pools,
communication reserves and runtime allocations are explicit user parameters.

Default request latencies use `device_token_commit`. Host scheduling, launch and
queue work that causes commit delay is included. Explicit `runtime.serving_io`
adds causal input/output copies and host preparation/results. Named
`metric_boundaries` distinguish actual device commits, host result readiness and
explicit client delivery; top-level metrics retain the legacy scheduler window
for compatibility. Undeclared client transport, serialization and consumption
remain outside prediction. See `serving-io.md` for event and payload
contracts; a captured `client_stream` remains non-comparable unless its measured
boundary matches an explicit modeled delivery contract.

TTFT includes queueing. TPOT is `(last - first)/(output_tokens - 1)` and does not
replace maximum ITL. Throughput uses the modeled serving window. Unserved requests
remain in the SLO denominator. One-token responses have no TPOT/ITL interval.

Operator analysis precedes this service layer. `operators` runs each distinct
physical operator through the same recipes and engine and sums isolated device
times. This sum is neither a serving latency nor an overlap-aware graph span.
Operator errors are prioritized by cumulative effect and trend/ranking failures
before using TTFT/TPOT as service constraints. Structural bugs are corrected
independently of that timing tolerance.

`graph_costs` composes a subgraph or pure target model through `Execution`,
without request scheduling or sampling. It preserves source kernel expansion,
barriers, streams, physical contention and complete cross-DP expert cohorts.
The default excludes host submissions; an explicit alternative includes their
declared costs. It reports graph duration separately from isolated cost sums
and precedence/resource lower bounds. Target capture scope is inherited and
media geometry is explicit. See `graph-analysis.md`.

Expert cohorts synchronize inputs and join completions around each participant's
actual recipe. Collective setup, invocation supply caps and phase dependencies
remain part of those programs; a cohort does not replace them with an aggregate
resource-envelope task.

`call_costs` composes a complete declared callback and finite repetitions through
this same graph path. It excludes serving scheduler/completion work and retains
the chosen eager or replay submission schedule. Historical binding and conditional
event comparisons are separate consumers; see `call-analysis.md`.

An explicit `ring_collective` recipe adds receive-forward dependencies between
transport rounds on the same Engine. Each rank waits for its own prior source
service and its predecessor's prior arrival, with propagation overlapping other
traffic. It creates no global round barrier. Shared framing is applied once per
hop/message. The current domain is uniform-chunk transport within complete
local groups; cross-DP round coordination and reduction compute are not supplied
by this recipe. See `operators/collective-rounds.md`.

## Boundedness

Engine storage is O(active tasks + active pipeline windows + request records).
The active iteration DAG scales with layers and requests, not historical output
tokens. Per-request statistics and final rows scale with request count. Exact
primitive lookups use a bounded LRU and indexed SQLite reads. Large observations
are streamed; the CLI refuses metadata documents larger than 50 MiB.

## Issue #34 boundaries

Node-local dense projection TP, physical expert-slot residency, shared prefix
pooling/read reuse, pure hardware derivation, indexed recurrent templates,
proved homogeneous graph reuse and exposed-time attribution extend the same
schema, Frontend DAG, Engine and Memory ledger. See
`issue34-features.md` for canonical fields, units,
physical assumptions and compatibility rules. Placement roles are structural
annotations shared by graph and weight geometry; they never branch on vendor,
model or op-id text.
