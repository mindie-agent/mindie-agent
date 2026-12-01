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
id: unit-xllm-workflow-verify-fix-loop-and-precision-alignment-workflow
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
provenance:
  repository: xLLM-AI/xllm-workflow
  revision: af230ee3182aec8e2214ee0e5501d9be6aea4238
  evidence_refs:
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-accuracy-debug/SKILL.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-accuracy-runner/SKILL.md#L1-L80
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-build-gate/SKILL.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-sota-loop/SKILL.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:reference/io_specs/accuracy-artifact-schema.md#L1-L74
  source_digest: 212b2b6df9856aec00a34767662939aaff63c6bba311a22a31c6109441fb2f56
  source_locator: xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-accuracy-debug/SKILL.md
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L3
title: xLLM NPU build gate, L0-L5 accuracy regression debugging, and SOTA verify-fix
  loop workflow
triggers:
  error_signatures:
  - 'verdict: BLOCKED'
  - 'verdict: FAILED'
  - source_changed_during_build
  - Do not upgrade L1/L2 smoke results into a full precision conclusion
  - Do not reuse an accuracy PASS after the binary, prompt template, dataset order,
    answer extractor, or service attempt changes
  keywords:
  - xllm-npu-build-gate
  - build_gate.py
  - xllm-npu-accuracy-debug
  - xllm-npu-accuracy-runner
  - xllm-npu-sota-loop
  - xllm_flow.py
  - big-rock-optimization-gate
  - run-evidence.json
  - validate_run_evidence.py
  - evalscope
---
## Multi-Stage NPU Build Gate, L0–L5 Accuracy Debugging & SOTA Verify-Fix Loop Workflow

### Step 1: Enforce Deterministic Binary & Custom-OPP Provenance (`xllm-npu-build-gate`)
1. Before running any accuracy or performance evaluation, execute `scripts/build_gate.py --execute` to produce `$RUN_ROOT/build/verdict.json` (`0 = PASS`, `1 = FAILED`, `2 = BLOCKED`), `source-fingerprint.json`, and `binary-provenance.json`:
   ```bash
   python3 <xllm_workflow_root>/skills/xllm-npu-build-gate/scripts/build_gate.py \
     --framework xllm \
     --repo <xllm_root> \
     --run-root "$RUN_ROOT" \
     --build-dir <xllm_root>/build/<cmake_dir> \
     --binary <xllm_binary_path> \
     --base-ref origin/main \
     --opp-marker "$ASCEND_OPP_PATH/vendors/custom_xllm_math/.xllm_ops_git_head" \
     --opp-package-root <xllm_root>/third_party/xllm_ops/build/packages/vendors/custom_xllm_math \
     --require-npu --execute \
     --configure-command 'python3 setup.py build' \
     --incremental-command 'cmake --build <cmake_dir> --target xllm -j16' \
     --tilelang-command 'python3 -m xllm.compiler.tilelang_cli compile --target a3'
   ```
2. **Build Strategy & OPP Closure Checks**:
   - Selects `reconfigure` when the build tree is missing, `CMakeCache.txt` source/Python/arch identity differs, or recursive submodule commits change (preserving official `setup.py` order: `TileLang -> CMake/xllm_ops -> xLLM`); selects `incremental` or `tilelang-targeted` (with `--tilelang-start-method spawn`, `--tilelang-worker-cap 16`, `--no-output-timeout 900`) when configure identity matches.
   - Verifies that `third_party/xllm_ops` source fingerprint matches `.xllm_ops_git_head`, CPack staging file sets and SHA256 digests (`op_impl`, `op_proto`, `op_api`) match the installed OPP, dynamic AscendC kernel `.o` timestamps are newer than operator source files, `binary_info_config.json` closure is intact, and `libcust_opapi.so` exports all `--required-opp-symbol` entries. Never consume a `BLOCKED` or `FAILED` binary.

### Step 2: Progress Through the L0–L5 Accuracy Verification Ladder (`xllm-npu-accuracy-runner` & `xllm-npu-accuracy-debug`)
1. Escalate verification cost progressively rather than starting with a multi-hour full benchmark:
   - **L0 (Service Startup)**: Verify clean startup without OOM, HCCL, or ACLGraph initialization errors.
   - **L1 (Single-Prompt Sanity)**: Check whether a single deterministic prompt (`temperature=0.0`) produces coherent output.
   - **L2 (5–10 Deterministic Prompts Smoke)**: Cover arithmetic, multiple-choice, and format adherence; report strictly as L1/L2 smoke and never extrapolate to a full accuracy PASS.
   - **L3 (Dataset Subset First $N$ Cases)**: Run a sensitive task slice (e.g., CEval `operating_system` or `computer_architecture` first 10 items, or GSM8K first 10 items) via `xllm-npu-accuracy-runner` (`TEST_MODE=smoke` in `scripts/eval_acc.sh`) to capture a reproducible bad case (`failed_cases.jsonl`).
   - **L4 (Single Full Task)** & **L5 (Full Dataset, `TEST_MODE=full`)**: Execute for localized regression confirmation and final merge acceptance, archiving `request_config.json`, `raw_predictions.jsonl`, `failed_cases.jsonl`, `score.json`, and `run-evidence.json` validated by `scripts/validate_run_evidence.py`.

### Step 3: Isolate Root Causes via Single-Variable A/B Matrix & `git bisect`
1. Once an L3 stable bad case is captured, flip **one variable at a time**:
   - **Graph vs. Eager (`--enable_graph=false/true`)**: Check capture bucket coverage, stale tensor pointers, or unparameterized dynamic shapes during replay.
   - **Chunked Prefill (`--enable_chunked_prefill=false/true`)**: Check `position_ids`, `slot_mapping`, `block_table` page boundaries, and prefix-cache reuse.
   - **Speculative Decoding (`--num_speculative_tokens=0/N`)**: Check draft/target token rejection sampling and KV length bookkeeping.
   - **Custom Kernel vs. Torch Fallback**: Check FP16/BF16/FP32 accumulation, ND/NZ layout assumptions, `contiguous()` requirements, and causal masks.
   - **TP Sharding & Weight Loading (`TP=1/2/4/8`)**: Inspect `load_state_dict()` for non-thread-safe in-place mutations (`add_()`, `copy_()`, `transpose().contiguous()`) across concurrent safetensors shard threads (e.g., duplicate `q/k norm` `add_(1.0)` races).
2. When bisecting commits (`git bisect`), restart the server and flush KV caches on every step, keep sampling deterministic (`temperature=0.0`), and distinguish environment failures (OOM/HCCL) from accuracy failures.

### Step 4: Gate Performance Iterations with the Big-Rock Gate (`xllm-npu-sota-loop`)
1. Initialize the experiment ledger via `xllm_flow.py preflight` and `xllm_flow.py run create --spec experiment.yaml`, and record the warmed-up baseline (`xllm_flow.py attempt add --attempt-id baseline-r0`).
2. Before implementing a performance patch, run `python3 <xllm_workflow_root>/scripts/xllm_flow.py gate check --run-root "$RUN_ROOT"` to generate `bottleneck-budget.md`, `candidate-ranking.md`, and `big-rock-gate.json`:
   - Rank loss buckets top-down (`L0 Algorithm -> L1 Pipeline/Stage -> L2 Layer/Operator -> L3 Kernel`), prioritize candidates expected to close $\ge 20\%$ of the remaining gap, and stop micro-optimizing if two consecutive rounds yield gains below measurement noise.
   - Re-verify accuracy whenever binary, prompt template, dataset order, answer extractor, or service attempt changes.
