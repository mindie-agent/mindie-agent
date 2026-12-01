---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
domain_path: xllm/models/llm-vlm-dit-onerec
evidence_strength: software_contract
id: unit-xllm-deepseek-v3-v4-and-glm5-mla-moe-adaptation-sop
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/deepseek_v4_indexer.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/deepseek_sparse_attention.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/deepseek_v4.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/glm5.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/npu/deepseek_v32.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/npu/glm5_moe.h#L1-L120
  source_digest: 11c6c09094dcacf1919e44cfaabfdf12f2fc8563636f300800e05fb398243cd9
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/deepseek_v4_indexer.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM DeepSeek-V3.2/V4 & GLM-5 MLA, Hadamard DSA Indexer, and MoE Adaptation
  SOP
triggers:
  error_signatures:
  - head_dim must be a power of two for hadamard rotation
  - rope_head_dim must not exceed head_dim
  - k_cache and k_scale_cache must be defined
  keywords:
  - DeepseekV4IndexerImpl
  - Glm5ModelImpl
  - glm_moe_dsa
  - rotate_activation_with_hadamard
  - dynamic_quant_int8
  - index_topk_freq
---
## Trigger & Symptoms

Use this SOP when adapting, running, or debugging **DeepSeek-V3.2** (`deepseek_v32`), **DeepSeek-V4** (`deepseek_v4`), or **GLM-5 / GLM-5.2** (`glm_moe_dsa`) models on Ascend NPU, especially when encountering:

- `DeepseekV4Indexer` shape assertions (`head_dim must be a power of two for hadamard rotation`, `rope_head_dim must not exceed head_dim`, or `k_cache and k_scale_cache must be defined`).
- Out-of-bounds or negative slot write errors in `scatter_nd_update` during ACLGraph padding steps (`slot_mapping < 0`).
- GLM-5.2 cross-layer sparse index sharing mismatches (`index_topk_freq`, `index_topk_pattern`, or `index_share_for_mtp_iteration`).
- RoPE layout discrepancies between DeepSeek Yarn RoPE (`rope_scaling_rope_type = "deepseek_yarn"`) and GLM-5 default interleaved RoPE (`indexer_rope_interleave = true`).

## Step 1: Configure DeepSeek-V3.2/V4 vs GLM-5 Model & MoE Args

1. **DeepSeek-V3.2 / DeepSeek-V4 (`xllm/models/llm/deepseek_v4.h`, `xllm/models/llm/npu/deepseek_v32.h`)**:
   - Registers `deepseek_v4` (`n_layers = 61`, `hidden_size = 7168`, `n_heads = 128`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`, `q_lora_rank = 1536`, `kv_lora_rank = 512`, `n_routed_experts = 256`, `num_experts_per_tok = 8`, `n_group = 8`, `topk_group = 4`, `routed_scaling_factor = 2.5f`, `scoring_func = "sigmoid"`, `topk_method = "noaux_tc"`, `first_k_dense_replace = 3`).
   - Uses `rope_scaling_rope_type = "deepseek_yarn"` (`mscale = 1.0`, `mscale_all_dim = 1.0`, `beta_fast = 32`, `beta_slow = 1`, `factor = 40`) and DSA indexer defaults (`index_head_dim = 128`, `index_n_heads = 64`, `index_topk = 2048`, `indexer_rope_interleave = false`).
2. **GLM-5 / GLM-5.2 (`xllm/models/llm/glm5.h`, `xllm/models/llm/npu/glm5_moe.h`)**:
   - Registers `glm_moe_dsa` (`n_layers = 78`, `hidden_size = 6144`, `n_heads = 64`, `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64`, `v_head_dim = 256`, `q_lora_rank = 2048`, `kv_lora_rank = 512`, `n_routed_experts = 256`, `num_experts_per_tok = 8`, `n_group = 1`, `topk_group = 1`, `first_k_dense_replace = 3`).
   - Uses `rope_scaling_rope_type = "default"` with `indexer_rope_interleave = true`, `index_head_dim = 128`, `index_n_heads = 32`, and `index_topk = 2048`.
   - Supports GLM-5.2 cross-layer DSA index reuse via `index_topk_freq` (`LOAD_OPTIONAL_ARG(index_topk_freq, -1)`), `index_topk_pattern`, and `index_share_for_mtp_iteration` (`false` by default).

## Step 2: Enforce `DeepseekV4IndexerImpl` Hadamard, Int8 Quant, and Slot Scatter Rules

In `xllm/core/layers/npu_torch/deepseek_v4_indexer.cpp` and `deepseek_sparse_attention.cpp`:

1. **Partial RoPE & Power-of-Two Hadamard Rotation**:
   - `apply_partial_rope` slices the rotary prefix `[..., :rope_head_dim]` and non-rotary suffix `[..., rope_head_dim:]`, applies `at_npu::native::npu_inplace_partial_rotary_mul` (`rotary_mode = "interleave"` when `is_rope_interleave == true`, else `"half"`), and concatenates them back.
   - `rotate_activation_with_hadamard` requires `head_dim_ > 0 && (head_dim_ & (head_dim_ - 1)) == 0` (`hadamard_matrix_` shape `[head_dim_, head_dim_]`) and scales by `softmax_scale_ = head_dim_^-0.5`.
2. **Dynamic Int8 Indexer Cache Quantization (`dynamic_quant_int8`)**:
   - Computes per-token absmax scale `scale = x_float.abs().amax(-1) / 127.0f` (`clamp_min(1e-6f)`), quantizes keys to `torch::kInt8` (`[-127, 127]`), and scatters both `k_quant` and `k_scale` into `k_cache` (`[num_blocks, block_size, 1, head_dim]`) and `k_scale_cache` (`[num_blocks, block_size, 1, 1]`).
3. **Safe Padding Slot Clamping (`prepare_slot_scatter_plan`)**:
   - During piecewise ACLGraph execution, padded tokens carry negative `slot_mapping` values (`-1`). `prepare_slot_scatter_plan` clamps negative slots via `flat_slots.clamp_min(0)` (`block_idx = floor_divide(safe_slots, block_size)`, `block_offset = remainder(safe_slots, block_size)`) before `at_npu::native::npu_scatter_nd_update_`, provided block `(0, 0)` is reserved as the dummy padding block.
4. **Compressor Weight Loading (`verify_loaded_weights`)**:
   - When `enable_compressor_ == true` (`compress_ratio > 1`), ensure `wk_compress.weight` and `wk_compress_ln.weight` / `bias` are present in the checkpoint along with `wq_b.weight`, `wk.weight`, `k_norm.weight`, `k_norm.bias`, and `weights_proj.weight`.
