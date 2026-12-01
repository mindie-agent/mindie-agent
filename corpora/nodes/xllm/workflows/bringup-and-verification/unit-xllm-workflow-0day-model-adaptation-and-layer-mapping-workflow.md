---
category: workflow
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/workflows/bringup-and-verification
evidence_strength: software_contract
id: unit-xllm-workflow-0day-model-adaptation-and-layer-mapping-workflow
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  repository: xLLM-AI/xllm-workflow
  revision: af230ee3182aec8e2214ee0e5501d9be6aea4238
  evidence_refs:
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:docs/npu-ai-coding-standard-workflow.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/catalog.json#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/model-pr-optimization-history/SKILL.md#L1-L82
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:reference/pr_history/deepseek-v3.md#L1-L85
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:reference/pr_history/glm-5.md#L1-L70
  source_digest: a4b01094030d2ce431acbbabe3d40080cd41fa3aa5f18b007f50a0db3a39c274
  source_locator: xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:docs/npu-ai-coding-standard-workflow.md
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L3
title: xLLM 0-day model adaptation, shared hybrid/GDN layer mapping, and PR optimization
  history workflow
triggers:
  error_signatures:
  - MTP verify shape mismatch for larger num_speculative_tokens
  - causal_conv1d tiling failure for padded/concurrent
  - CP+MTP KV-split double cache-slot remap
  - Repeated weight adjustment or race during multi-rank initialization
  keywords:
  - model-pr-optimization-history
  - xllm-experiment-lifecycle
  - qwen3_next_hybrid_base
  - qwen3_gated_delta_net_base
  - MTPWorkerImpl::run_validate
  - GraphPersistentParam::update
  - ssm_cache
  - cp_partitioned
  - can_prepare_npu_graph_decode_input
  - export_mtp.py
---
## Multi-Stage 0-Day Model Adaptation, Layer Mapping & PR Dossier Workflow

### Step 1: Query Model PR Dossiers & Initialize Auditable Experiment Run (`Learn before Code`)
1. Before writing C++ model definitions or modifying shared decoder layers, query `reference/pr_history/` using `model-pr-optimization-history` (`scripts/query.py`):
   ```bash
   python3 <xllm_workflow_root>/scripts/query.py --model Qwen3.5
   python3 <xllm_workflow_root>/scripts/query.py --framework xllm --path MTPWorkerImpl::run_validate --verbose
   ```
2. Review prior regressions, reverted patches, and required next checks across the model dossiers (`deepseek-v3.md`, `qwen35-mtp.md`, `glm-5.md`, `qwen3-1p7b.md`).
3. Create an auditable experiment run via `xllm-experiment-lifecycle` (`reference/io_specs/run-manifest-template.md`), recording the model checkpoint, tokenizer, dtype/quantization, Ascend SoC (A2/A3/A5), CANN and driver versions, `xLLM` commit SHA, and launch flags (`--tensor-parallel-size`, `--expert-parallel-size`, `--graph-mode npugraph_ex`, `--block-size 128`).

### Step 2: Map Model Architecture to Canonical xLLM C++ Base Classes
1. **Standard Dense GQA + SwiGLU + RoPE Models (e.g., GLM-5, Qwen3-1.7B)**:
   - Reuse standard Transformer decoder layers under `xllm/core/models/` with `PagedAttention`. Verify custom attention masks, chat stop tokens, and `npugraph_ex` compilation compatibility.
2. **Large Sparse MoE + MLA Models (e.g., DeepSeek-V3 671B total / 37B active, 256 experts with top-8 active)**:
   - Serve on Atlas A3 x8 with `--tensor-parallel-size 8 --expert-parallel-size 8 --graph-mode npugraph_ex --block-size 128 --gpu-memory-utilization 0.9`.
   - Verify MLA KV cache compression/decompression kernel precision, monitor EP `AllToAll` communication ratio in `msprof` (optimize topology or compute-communication overlap when `AllToAll > 10%`), and enable dynamic Expert-Parallel Load Balancing (`EPLB`).
3. **Hybrid Full-Attention + Linear-Attention Models (e.g., Qwen3 Next, Qwen3.5, Qwen3.5-MoE, Qwen3.6)**:
   - Never copy-paste standalone decoder hierarchies. Inherit from the shared hybrid base `xllm/models/llm/qwen3_next_hybrid_base.h` (`qwen3_next_hybrid_decoder_layer_base`, `qwen3_next_attention`, and `qwen3_gated_delta_net_base`) and specialize leaf model headers (`qwen3_5.h`, `qwen3_5_mtp.h`, `qwen3_next.h`).
   - Update ACLGraph model-type predicates to include text, MoE aliases, and derived model-type prefixes so graph capture whitelists do not miss the new model family.

### Step 3: Enforce Weight Transform Idempotency, Linear State Indexing & ACLGraph Guards
1. **Thread-Safe & Idempotent Weight Transforms**:
   - Serialize or guard in-place attention and `conv1d` weight layout adjustments during multi-worker/multi-rank initialization so weights are never mutated twice or read while partially transformed.
2. **SSM / Linear-Attention State Cache (`ssm_cache` & `conv_state`)**:
   - Initialize `ssm_cache` explicitly from model config and verify the tensor dimension order of gating parameters (`g` and `beta`); if generated text is fluent but benchmark scores drop, inspect `ssm_cache` dtype and `g`/`beta` dimension order first.
   - Size single-block and linear-state allocations using `max_concurrent_requests` across both VLM and text-only execution branches.
   - Under `npugraph_ex` and concurrent padded decode, refresh `conv_state` indices and all step-varying `conv1d` operator parameters before every graph replay. Guard `GraphPersistentParam::update` strictly for decode-only batches.
3. **Decode Replay-Input Overlap (`AclGraphExecutorImpl::prepare_graph_input`)**:
   - Eliminate `.cpu()`, `.item()`, host tensor creation, and dense attention mask construction inside graph replay loops (prefer metadata-driven NPU attention paths).
   - When profiling shows a `previous decode output -> next MODEL_EXECUTE` host bubble, use ping-pong persistent-param slots guarded by `WorkerImpl::can_prepare_npu_graph_decode_input` to prepare replay inputs inside the schedule-overlap window (`GraphPersistentParam::update_tokens`).

### Step 4: Validate Multi-Token Prediction (MTP) & Record Dossier Cards (`RLCR Loop`)
1. When enabling MTP speculative decoding (`qwen3_5_mtp.h` and `tools/export_mtp.py`):
   - Validate `MTPWorkerImpl::run_validate` (which executes a chunked-prefill-like verify width) with `num_speculative_tokens > 1` (not only `nst=1`), `schedule_overlap` enabled, and `CP + MTP` (`cp_partitioned` guard preventing double `new_cache_slots` remapping).
2. Follow the review-gated `Research -> Learn -> Code -> Review -> Validate -> Record` loop with **one meaningful patch per round**: verify with deterministic smoke prompts, dataset slices (reverting any kernel fusion that regresses dataset-slice accuracy), concurrent padded decode (`concurrent=64`), and non-profiling warmed-up benchmarks, then append a new case card (`intent`, `touched_paths`, `validation`, `risks`, `next_checks`) to `reference/pr_history/<model>.md`.
