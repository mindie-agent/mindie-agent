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
id: unit-xllm-qwen35-mtp-and-qwen-vl-multimodal-adaptation-sop
inherits_from:
- unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/qwen3_5_gated_delta_net.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/qwen3_5.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/llm/qwen3_5_mtp.h#L1-L59
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/vlm/qwen3_vl.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/vlm/npu/qwen3_vl.h#L1-L120
  source_digest: 02db3ab7dc76174bc7eeff46235405668c239d04c8102dec200cd46d714a97e6
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/qwen3_5_gated_delta_net.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM Qwen3.5 Hybrid Gated DeltaNet + MTP & Qwen3-VL Multimodal Adaptation SOP
triggers:
  error_signatures:
  - 'MegaGdnDecode: batch size exceeds maximum supported value (32)'
  - 'MegaGdnDecode: duplicate linear_state_ids found in batch'
  - local num_k_heads must be a power of 2 in [1, 16]
  keywords:
  - Qwen3_5ForCausalLMImpl
  - MegaGdnDecode
  - MegaGdnMtpDecode
  - configure_mtp_args
  - Qwen3_VisionPatchMergerImpl
  - mrope_section
---
## Trigger & Symptoms

Use this SOP when deploying or debugging **Qwen3.5** (`qwen3_5`), **Qwen3.5-MTP** (`qwen3_5_mtp`, `qwen3_5_moe_mtp`), or **Qwen3-VL** (`qwen3_vl`, `qwen3_vl_moe`) on Ascend NPU, especially when encountering:

- `MegaGdnDecode` / `MegaGdnMtpDecode` runtime errors (`batch size exceeds maximum supported value (32)`, `duplicate linear_state_ids`, `local num_k_heads must be a power of 2 in [1, 16]`, or `local num_v_heads / num_k_heads must be in [1, 4]`).
- Qwen3.5 MTP draft model layer-type mismatches if `layer_types` are not overridden to `"full_attention"`.
- Qwen3-VL 3D vision patch or spatial merge dimension mismatches (`mm_temporal_patch_size`, `mm_patch_size`, `spatial_merge_size`) or SmoothQuant vs standard MLP weight loading errors.

## Step 1: Satisfy Qwen3.5 Hybrid Gated DeltaNet (`MegaGdnDecode`) Hardware Invariants

`REGISTER_DEFAULT_MODEL_ARGS(qwen3_5, ...)` (`xllm/models/llm/qwen3_5.h`) configures hybrid linear-attention + full-attention blocks (`full_attention_interval = 4`, `linear_conv_kernel_dim = 4`, `linear_key_head_dim = 128`, `linear_num_key_heads = 16`, `linear_num_value_heads = 32`, `linear_value_head_dim = 128`, `partial_rotary_factor = 0.25f`, `mamba_ssm_dtype = "float32"`).

In `xllm/core/layers/npu_torch/qwen3_5_gated_delta_net.cpp`:

1. **Tensor Parallel Head Partitioning (`validate_gdn_head_config`)**:
   - After TP sharding, local key heads `NK` and local value heads `NV` must satisfy:
     - `1 <= NK <= 16` and `(NK & (NK - 1)) == 0` (power of two).
     - `NV >= NK`, `NV % NK == 0`, and `1 <= (NV / NK) <= 4`.
2. **Decode Batch & Slot Uniqueness (`kMegaGdnMaxDecodeBatchSize = 32`)**:
   - `MegaGdnDecode` and `MegaGdnMtpDecode` enforce `B <= 32` (`kMegaGdnMaxDecodeBatchSize`) and verify via `check_live_slots` that every active request (`slot >= 0` in `linear_state_ids`) maps to a strictly unique SSM state slot in `[0, num_slots)`.
   - Padded ACLGraph entries must use negative `linear_state_ids` (`slot < 0`) so they are skipped without corrupting live SSM recurrent states.
3. **Prefill Checkpoint Stride Bounds**:
   - In `get_or_build_prefill_indices`, `checkpoint_stride > 0` and `(num_tokens / checkpoint_stride) + num_seqs` must fit in 32-bit signed integers (`std::numeric_limits<int32_t>::max()`) to match the custom NPU kernel ABI.

## Step 2: Configure Qwen3.5 MTP Draft Head (`configure_mtp_args`)

In `xllm/models/llm/qwen3_5_mtp.h` (`qwen3_5_args::configure_mtp_args`):

1. When loading MTP speculative weights (`num_nextn_predict_layers = 1`), `configure_mtp_args` rewrites `model_type` from `"qwen3_5"` / `"qwen3_5_moe"` to `"qwen3_5_mtp"` / `"qwen3_5_moe_mtp"`.
2. It forces `n_layers = args.num_nextn_predict_layers()`, clears and fills `layer_types` with `"full_attention"`, and sets `full_attention_interval = 1` so MTP draft layers execute full attention without allocating Gated DeltaNet recurrent slots.

## Step 3: Verify Qwen3-VL 3D Patch Merger, SmoothQuant, and MRoPE

In `xllm/models/vlm/qwen3_vl.h` and `xllm/models/vlm/npu/qwen3_vl.h`:

1. **3D Patch Embed & Spatial Merger**:
   - `Qwen3_VisionPatchEmbedImpl` flattens each visual patch to `in_features = mm_num_channels * mm_temporal_patch_size * mm_patch_size * mm_patch_size` (`3 * 2 * 16 * 16 = 1536`) before projecting to `mm_hidden_size`.
   - `Qwen3_VisionPatchMergerImpl` reshapes tokens by `hidden_size = context_dim * spatial_merge_size^2`; when `use_postshuffle_norm == true`, `RMSNorm` is applied *after* the spatial shuffle (`x.view({-1, hidden_size_})`), otherwise *before*.
2. **SmoothQuant vs Standard Vision MLP**:
   - When `quant_args.quant_method() == "smoothquant"`, `Qwen3_VisionMLPImpl` instantiates `atb_layers::ColumnParallelLinear` + `RowParallelLinear` (`use_smoothquant_ = true`); otherwise it uses `xllm::layer::MLP`.
3. **Multimodal RoPE (`mrope_section`)**:
   - Ensure `rope_scaling_mrope_section` (`[24, 20, 20]` for temporal/height/width) and `rope_scaling_mrope_interleaved` match the checkpoint `rope_scaling` metadata.
