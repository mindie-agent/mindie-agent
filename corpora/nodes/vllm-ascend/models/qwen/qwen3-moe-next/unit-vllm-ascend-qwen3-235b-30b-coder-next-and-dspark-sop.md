---
category: sop
conditions:
  framework: vllm-ascend
  model_family:
  - qwen3
  - qwen3_moe
  - qwen3_next
  - qwen3_dspark
domain_path: vllm-ascend/models/qwen/qwen3-moe-next
evidence_strength: reproduced_empirical
id: unit-vllm-ascend-qwen3-235b-30b-coder-next-and-dspark-sop
inherits_from:
- unit-vllm-ascend-npu-runtime-and-graph-invariants
- unit-vllm-ascend-llm-base-dspark-and-dflash-proposer-sop
provenance:
  evidence_refs:
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/docs/source/tutorials/models/Qwen3-30B-A3B.md#L598-L614
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/docs/source/tutorials/models/Qwen3-Coder-30B-A3B.md#L1-L3
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/docs/source/tutorials/models/Qwen3-235B-A22B.md#L1-L3
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/docs/source/tutorials/models/Qwen3-Next.md#L1-L3
  - https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/model.py#L2639-L2666
  - https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/rotary_embedding/yarn_scaling_rope.py#L76-L80
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/models/qwen3_dspark.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:docs/source/tutorials/models/Qwen3-235B-A22B.md
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:docs/source/tutorials/models/Qwen3-30B-A3B.md
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:docs/source/tutorials/models/Qwen3-Coder-30B-A3B.md
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:docs/source/tutorials/models/Qwen3-Next.md
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:docs/source/tutorials/models/Qwen3-Dense.md
  source_digest: 7bf1ed2ebabc1597de4187888da473ea9ff4fa58fcb4f5f5b3b436d183fbc5e2
  source_locator: vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/models/qwen3_dspark.py
  source_type: model_deployment_tutorial
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: Qwen3 Dense, Qwen3-MoE (235B-A22B / 30B-A3B / Coder), Qwen3-Next (80B-A3B),
  and Qwen3-DSpark SOP
triggers:
  error_signatures:
  - Qwen3-Next-80B-A3B fails when Triton Ascend is missing or out of date
  - Qwen3-235B-A22B or Qwen3-30B-A3B with DSpark block7 checkpoint fails confidence_head
    weight loading
  - Qwen3 long-context YaRN position exceeds the initialized rotary table
  keywords:
  - Qwen3-235B-A22B
  - Qwen3-30B-A3B
  - Qwen3-Coder-30B-A3B
  - Qwen3-Next-80B-A3B
  - AscendQwen3DSparkForCausalLM
  - qwen3_dspark
  - yarn
---
# Qwen3 Dense, Qwen3-MoE (235B-A22B / 30B-A3B / Coder), Qwen3-Next (80B-A3B), and Qwen3-DSpark SOP

## Scope and preconditions

Check the exact checkpoint and installed vLLM-Ascend revision on A2/A3. The Coder-30B-A3B, 235B-A22B and Next tutorials mark support discontinued from v0.30.0. Treat their layouts below as historical sizing references only. Verify support in the pinned plugin before using any of these deployments.

## Procedure

1. **Check the context range for Qwen3-30B-A3B before sizing resources.**
   - The Ascend tutorial at `d201b447` uses `--max-model-len 131072` and `--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":32768}}'` in its Eagle3 example. Recheck the checkpoint's own parameters for other variants.
   - For ordinary YaRN in vLLM 0.32.0, 32,768 original positions at factor 4 give 131,072 rows. An original limit of 40,960 at the same factor gives 163,840 rows. Neither setting justifies a 262,144-token request. `VLLM_ALLOW_LONG_MAX_MODEL_LEN` can change the admission check to a warning. It cannot allocate extra rows or establish accuracy at new positions.
   - Verify the highest absolute position against the actual table and run a quality check near the intended context limit. Include generation in the total sequence budget.
   - **`Qwen3-235B-A22B`:** Deploy BF16 on 1 x Atlas 800 A3 (`TP16` or `DP2+TP8+EP`) or 2 x Atlas 800 A2 nodes; deploy `W8A8` on a single 8-card A2 node (`TP8 + --enable-expert-parallel --quantization ascend`).
2. **Historical deployment of `Qwen3-Next-80B-A3B-Instruct` (`Qwen3-Next.md`):**
   - `Qwen3-Next` combines high-sparsity MoE (`80B` total, `3B` active), hybrid GatedDeltaNet linear + full attention, and native MTP using `triton-ascend` kernels (`vllm_ascend/ops/triton/fla/`).
   - Launch on 4 or 8 A2/A3 cards: `vllm serve Qwen3-Next-80B-A3B-Instruct --tensor-parallel-size 4 --max-model-len 32768 --max-num-batched-tokens 4096 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
3. **Enable `Qwen3-DSpark` block speculative decoding (`vllm_ascend/models/qwen3_dspark.py`):**
   - `AscendQwen3DSparkForCausalLM` supports `dspark_qwen3_*_block7` checkpoints with `DSparkConfidenceHead` (`proj.bias=True`, `params_dtype=torch.float32`, `markov_rank=256`).
   - When the target Qwen3 model uses rotary quantization (`rotation_path`), `load_weights` automatically right-multiplies `fc.` weights by the FP32 `rotation_weight` matrix.

## Verification

- On a release that supports them, verify `Qwen3-Next` and `Qwen3-235B-A22B` pass `FULL_DECODE_ONLY` warmup and achieve expected GSM8K/C-Eval accuracy in `ais_bench`.
