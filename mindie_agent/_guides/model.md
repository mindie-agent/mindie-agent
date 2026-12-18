# Modeling, Checkpoints, Recipes & On-Demand Knowledge Guide

Eliminate blind parameter-tuning and suboptimal topology detours BEFORE touching NPUs: lock your **End-State Deployment Topology & Feature Stack** (`work/ENDSTATE.md`) from **(1) `mindie-agent check checkpoint`**, **(2) installed engine official recipes & ideal-kernel physical ceilings via `mindie-agent sim` (`ceiling`, `predict`, `explain`, `compare`, `sweep`, `reconcile`)**, and **(3) on-demand `kb_query` lookups ONLY when needed** (protect context — never preload KB essays!). **Select the end-state topology by its physical ceiling assuming hot collectives and sublayer kernels WILL be fused/rewritten** (e.g., `DP+EP + MegaMoE` or `PD-disagg` over lower-ceiling `EP1` when weight-HBM + KV capacity win); treat recipes and `sim` outputs as falsifiable ONLY by hard physical constraints (`exp journal invalidate`) **measured in the topology's target operating regime** (never abandoning a KV-capacity/weight-sharded topology like `DP+EP` solely from a low-concurrency `C_base` stock probe, and treating any measurable gap above the hardware physical floor in compute operators or collective communication as a model-specialized kernel/fusion optimization opportunity rather than a topology veto).

## 1. End-State Architecture & Feature Lock: Checkpoints + Recipes + `sim` (and 0-Day Fallback)
1. **Inspect checkpoint & read official recipes first (zero extra context cost)**:
   - Run `mindie-agent check checkpoint "$MODEL_DIR" --json` (or `"$host:$MODEL_DIR"` from coordinator) for zero-tensor-I/O shard integrity, quantization layout, `M_fit` (min dies for one replica) vs `M_target` (user's target dies), and automatic Ascend SoC compatibility (`npu-smi info` / `machines.json`: A2/A3 INT8 vs A5+ FP8/MXFP). Stop and report immediately if `checkpoint_arch_incompatible` fails.
   - Check installed `vllm-ascend` (`recipes/models/`, `recipes/overlays/`, `docs/source/tutorials/models/`, model implementation) for already-known hardware flags (e.g., MTP layers in checkpoint config, `fused_mc2` / `prefill_mc2`, offload, graph mode, dense prefix-cache retention, `MBT` vs uncached suffix size, `max_num_seqs` vs KV pool capacity).
2. **Compare ideal-kernel ceilings across Colocated (`DP+EP` / `TP+EP` / `pure DP`) vs PD-Disaggregated (`mindie-agent sim ceiling`)**:
   ```bash
   mindie-agent sim ceiling --model "$MODEL_DIR" --skus "$SKU" --num-devices "$CARDS" --deployment-mode compare_colocated_vs_pd --contexts "$PROMPT_TOK:$OUT_TOK" --tpot-slo-ms "$TPOT_SLO" --format text --stdout-only
   ```
   Account for HBM weight-read floor, KV capacity per die, interconnect collective floor (assuming device-side fused collectives, NOT broken AICPU stock HCCL), AND prefill-decode lockstep interference; lock the highest-ceiling end-state paradigm + feature stack in `work/ENDSTATE.md`.
3. **Brand-new / 0-day models (no official recipe or `sim` catalog entry)**:
   - Derive the locked end-state config directly on CPU from `check checkpoint` + `config.json` + the model's forward code (`M_fit` from weight shard sizes, `max_num_seqs` from KV/state bytes, `MBT` from uncached suffix length, model-declared features like MTP/offload/MC2/graph capture) paired with the nearest-architecture recipe on the same SKU/stack and `mindie-agent sim predict --model "$MODEL_DIR" --hardware "$SKU" --admission-tier structural_probe --format text --stdout-only`. If an unverified feature breaks startup or regresses on Gate 2, disable only that lever, log its premise in `exp journal`, and move on.

## 2. Causal Modeling & Counterfactual Analysis with `mindie-agent sim` (Pure CPU, Run on Task Host)
Run `mindie-agent sim` inside the Linux task server or container (e.g. via `remote_bash` / SSH — `sim` executes locally and has no `--target` flag) so sweeps stay fast:
1. **Inspect Model & SKU Catalog**:
   ```bash
   mindie-agent sim catalog --hardware --search "$SKU_HINT"
   mindie-agent sim catalog --models --search "$MODEL_HINT"
   ```
2. **Single-Step / Serving Prediction, Operator Physics & MegaKernel Blueprint (`sim predict` / `sim explain`)**:
   Use `--from-script "$LAUNCH_SH"` for zero-execution launch-script ingestion, or pass `--model`, `--hardware`, parallel/quant flags, and `--stack-pin <pin>` when needed:
   ```bash
   mindie-agent sim predict --step --model "$MODEL" --hardware "$SKU" --tp "$TP" --dp "$DP" --ep "$EP" --pp "$PP" --quant "$QUANT" --phase decode --bs "$BATCH" --ctx "$CTX" --admission-tier structural_probe --format text --stdout-only
   mindie-agent sim explain --model "$MODEL" --hardware "$SKU" --tp "$TP" --dp "$DP" --ep "$EP" --pp "$PP" --quant "$QUANT" --phase decode --bs "$BATCH" --ctx "$CTX" --admission-tier structural_probe --opportunities --jobs auto --format text --stdout-only
   ```
   Pass `--service` to `sim predict` for TTFT / TPOT / throughput estimates, or `--against-trace "$KERNEL_CSV"` to `sim explain` to attribute discrepancies against a real profiler trace.
   - **`sim explain --opportunities`** runs multi-core parallel counterfactual replays (`--jobs auto` by default, capped safely by host cores/RAM; pass `--layers 4` on large models for an even faster per-layer probe) and emits the full silicon blueprint:
     - **`Bounds` & `Pipes`**: `t_sim` vs `L_hw` / `L_arch` + 4-way gap (`capacity/dependency/contention/wait`) and exact Ascend pipe breakdown (`hbm_read/write`, `cube`, `vector_alu`, `mte1/2/3`, `fixpipe`, `service_latency`).
     - **`OpPhysics`**: per-op-family `dur` vs roofline floor `l*`, `MFU`/`MBU`/`Vec`, dominant pipes, and pruning diagnosis (`[near_floor]` vs `[underutilized_pipe]` vs `[overhead_bound]`; note that a `near_floor` op with heavy `hbm_write` still benefits from fusing its consumer to eliminate GM write-back!).
     - **`VerifiedOpportunities`, `FusionBoundaries` & Direct End-State Sublayer Targets**: replayed SRAM-verified optimizations plus cross-kernel GM-bounce MegaKernel candidates with exact intermediate bytes, HBM round-trip floor (`gm_floor`), hardware handoff route (`ub_tiled` / `l0c_to_ub_direct` / `ub_to_l1`), per-core tile size, and double-buffered SRAM fit (`db_fits`). **Never dismiss a MegaKernel opportunity solely because static `gm_floor` or ideal-vs-ideal Cube/HBM overlap is `< 15%`** — always combine `sim` physics with real measured launch counts, glue time, unfused collective overhead, and redundant multi-row KV traffic!
   - **Deterministic MegaKernel Work Orders & Framework Co-Design (`kernel scaffold` + `CoDesignOrder`)**: run `mindie-agent kernel scaffold --model-config "$MODEL_DIR" --sku "$SKU" --out "$ORDERS" --force --json` (accepts checkpoint directories, auto-loads sibling `quant_model_description.json`, accepts `--sku A5/A3` aliases, and accepts `--trace "$KERNEL_CSV"` for real-trace hotspot ranking in `trace_hotspots.md`) to emit exact per-region $L^*$, `sim Proj`, compulsory bytes, 4-Op×5-Schedule archetype, and packaged `target_kit`/`native` paths. Whenever `sim` proves a parallelism/feature/layout combo yields significant end-to-end gain yet the current serving framework rejects it (or `mindie_agent.kernel.target_kit.stride_diagnostic` detects `real_stride / contiguous >= 1.25x`), **NEVER prune** — emit a paired **`CoDesignOrder`** implementing both the framework patch and matching kernel epilogue/stride support.
3. **Controlled Counterfactuals (`sim compare`) & Coupled Sweeps (`sim sweep --override-grid`)**:
   ```bash
   mindie-agent sim compare --model "$MODEL" --hardware "$SKU" --tp "$TP" --dp "$DP" --ep "$EP" --pp "$PP" --quant "$QUANT" --phase decode --bs "$BATCH" --ctx "$CTX" --admission-tier counterfactual_hypothesis --arm "engram_npu:opt.engram_cpu_offload=false" --arm "mtp2:speculation.method=mtp,speculation.proposal_tokens=2,speculation.acceptance_length=2.4" --combine "combo:engram_npu+mtp2" --format text --stdout-only
   mindie-agent sim sweep --model "$MODEL" --hardware "$SKU" --mode service --tp-grid 1,2,4,8 --dp-grid 8,4,2,1 --ep-grid 8 --batch-grid 16,64 --override-grid "opt.engram_cpu_offload=false,true" --rank-by throughput_tokens_per_s --jobs auto --budget-s 300 --format text --stdout-only
   ```
   Use `--interventions <file.json>` (or `mindie_agent.sim.agent.intervene`) to test whether a proposed wider-scope fusion moves the critical path.
4. **Closing `SIM_CAPABILITY_GAP` / Unmodeled ABIs via the `sim.onboarding` SDK (No Blind ABI Probing)**:
   - When `sim` raises `SIM_CAPABILITY_GAP` (`executable_abi_unavailable` / `rejected_dtype` / unmodeled op or SKU), do **NOT** waste 10+ minutes probing dozens of random ABI combinations or silently pretend the checkpoint runs a different dtype without verifying hardware truth:
     1. First check whether the installed serving stack / CANN release (or `vllm-ascend main`) actually supports that op+dtype ABI on hardware.
     2. If supported on hardware (or after implementing a new kernel), onboard and certify the missing operator/ABI in `sim` via the Python SDK `mindie_agent.sim.onboarding` (`scaffold_operator`, `validate_operator_contract`, `generate_operator_cliff_plan`, `bench_and_score_operator`, `certify_operator`, `run_operator_onboarding`, or `run_sku_onboarding` for a new SKU).
     3. For interim structural modeling while the gap is open, check `mindie-agent sim catalog` and pass `--admission-tier structural_probe` with the closest verified surrogate dtype, recording the discrepancy as a falsifiable premise in `exp journal`.
5. **Trace Reconciliation & Observed-vs-Floor Diagnosis (`sim reconcile`)**:
   ```bash
   mindie-agent sim reconcile --model "$MODEL" --hardware "$SKU" --tp "$TP" --dp "$DP" --ep "$EP" --pp "$PP" --quant "$QUANT" --phase decode --bs "$BATCH" --ctx "$CTX" --trace "$KERNEL_CSV" --admission-tier structural_probe --format text --stdout-only
   ```
   Inspect `ObservedVsFloor` (`obs` vs modeled `l*` per matched op) to pinpoint which real traced kernels are `[underutilized_pipe]` vs `[near_floor]`. For an operator outside the catalog, declare tensors and stages with `FormulaKernelSpec.from_math` and call `evaluate_formula_kernel` and `score_measured_kernel` from `mindie_agent.sim.api`. The equivalent command is `mindie sim formula-score --formula-json kernel.json --hardware "$SKU" --measured-us 330 --tier deepseek_strict --format json`. Replace the sample duration with a measured median in microseconds or omit `--measured-us` for an unmeasured projection. Exit code 3 preserves the failing scorecard. Check the physical bound and compulsory traffic before treating headroom as an optimization opportunity.

## 3. Three-Layer Gap Attribution (Decode AND Prefill Separately)
Attribute every major gap (`>3%` of step time) separately for **decode** and **prefill** (never dismiss decode kernel hotspots because prefill is collective-heavy):
- **Framework, Topology & Runtime (`framework`)**: DP/TP/EP/PD disaggregation, offload/quant/MTP/chunking/prefix-cache, redundant per-layer collectives/syncs (`.item()`, `.cpu()`, `nonzero()`), Python metadata rebuilds, ACLGraph capture breaks, overlap streams.
- **Custom Kernels & Wider Cube+Vector Fusions (`kernel`)**: Triton-Ascend / TileLang / PTO-ISA for vector chains, and **`vllm-ascend/csrc` AscendC / CATLASS** (`torch.ops._C_ascend`) for wider Cube+Vector fusions or direct source-level op rewrites.
- **Open-Source CANN Ops / Collectives / Compiler IR (`lower_layer`)**: escalate directly to source inspection & isolated build/overlay via `mindie-agent guide show stack`.

## 4. On-Demand Ascend Knowledge Lookup (Dictionary Mode Only)
- If `check checkpoint` + official recipes + `sim` already resolve the config, **skip KB queries to save context**.
- Call `kb_query(query="<specific flag, error code, or ABI constraint>", navigation_only=true, token_budget=1500)` and `kb_explain(refs=["id@REV"])` **only on demand** to clarify unfamiliar knob interactions, CANN error codes, or Ascend ABI quirks — always verify against the installed stack version.
