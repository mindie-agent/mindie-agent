---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/operators/xllm-ops-and-tilelang
evidence_strength: software_contract
id: unit-xllm-ops-mla-sfa-lightning-indexer-and-kda-gdn-kernels-sop
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
provenance:
  repository: xLLM-AI/xllm-ops
  revision: 32717633770e523782460c52db79af7f195ce575
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/xllm_ops/xllm_ops_api.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/npu_ops_library.cpp#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:build_ops_transformer.sh#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:build_flash_linear_attention.sh#L1-L120
  source_digest: 575c2bbdd638532bcd7df7ef0878a337bfdca69ac853f0746ab74db81c9817f3
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/xllm_ops/xllm_ops_api.h
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L2
title: xLLM-Ops MLA/SFA sparse attention, Lightning Indexer, Gated DeltaNet (GDN),
  and KDA linear-attention kernels SOP
triggers:
  error_signatures:
  - MegaMoe weight scales must be provided for both projections or neither
  - 'submodule directory not found: third_party/flash-linear-attention-npu'
  - aclnnSparseFlashAttentionLse
  keywords:
  - smla_va
  - sparse_flash_attention_lse
  - quant_lightning_indexer_v2_va
  - xllm_chunk_kda_fwd_prepare
  - mega_gdn_decode
  - mega_chunk_gdn
  - catlass
  - flash-linear-attention-npu
  - mla_preprocess_v2
  - sparse_attn_sharedkv
---
## Standard Operating Procedure

1. **Dispatch Multi-Latent Attention (MLA), Sparse Flash Attention (SFA) & Lightning Indexer Kernels**:
   - **Fused MLA Preprocessing (`mla_preprocess` / `mla_preprocess_v2`)**: Fuses RMSNorm (`gamma0`/`gamma1`/`gamma2`), dynamic/static quantization (`quant_scale0`/`descale0`), down-projection (`wdqkv`), up-projection (`wuq`/`wuk`), decoupled RoPE (`q_rope_dim`, `k_rope_dim`), and paged KV cache slot scatter (`kv_cache`, `kv_cache_rope`, `slot_mapping`). Probe `has_mla_preprocess_v2()` before selecting `mla_preprocess_v2` (which adds explicit `q_down_out_flag` output control).
   - **Lightning Indexer & Sparse Block Selection (`quant_lightning_indexer` / `quant_lightning_indexer_v2_va`)**:
     - Pair each indexer execution with its AICPU/host metadata builder (`quant_lightning_indexer_metadata`, `lightning_indexer_quant_metadata`, or `quant_lightning_indexer_v2_metadata_va`, sizing metadata buffers with `kDsaMetadataBufferElements = 1024`) to compute `sparse_indices` (`sparse_count`, `cmp_ratio`, `pre_tokens`, `next_tokens`).
     - On Atlas A3 (`ascend910_93`), prefer virtual-address (`_va`) variants (`quant_lightning_indexer_v2_va`, `smla_va` + `smla_va_metadata`, `kv_quant_sparse_flash_attention_va`) alongside the `custom_transformer` vendor package built by `build_ops_transformer.sh` (`quant_lightning_indexer_v2`, `sparse_flash_mla`, `key_pool`, `pool_key_indexer`, `sparse_flash_attention`).
   - **LSE-Returning Sparse Attention (`sparse_flash_attention_lse` & `sparse_attn_sharedkv`)**:
     - When Context Parallelism (CP) or DCP splits KV across ranks, invoke `sparse_flash_attention_lse` (or `sparse_attn_sharedkv` with `ori_kv` + compressed `cmp_kv` and `compressor`) with `return_softmax_lse=true` so partial attention outputs can be online-reduced via log-sum-exp.

2. **Execute Gated DeltaNet (GDN) & Causal Conv1D Kernels (`npu_ops_library.cpp`)**:
   - **Causal Conv1D Layout & Host Metadata Contract**:
     - Python model layers store `causal_conv1d` and `causal_conv1d_qkv` weights as `[dim, kernel_width]`, whereas CANN ACLNN kernels require `[kernel_width, dim]`. In `causal_conv1d_prefill_npu` and `causal_conv1d_qkv_prefill_npu`, transpose and materialize contiguous weights whenever `weight.size(0) > weight.size(1)`, and convert `query_start_loc`, `state_indices`, and `has_initial_state` to host `std::vector<int64_t>` (`torch::IntArrayRef`).
   - **Chunked & Fused Mega-GDN Prefill/Decode (`mega_chunk_gdn` / `mega_gdn_*`)**:
     - Use `npu_mega_chunk_gdn` (`chunk_gated_delta_rule_npu`, with `use_qk_l2norm_in_kernel=true` and `output_final_state=true`) or fully fused `npu_mega_gdn_prefill` (accepting separate `conv_state_read_indices`/`write_indices` and `ssm_state_read_indices`/`write_indices`) for prefill.
     - For single-token and MTP speculative decode, dispatch `npu_mega_gdn_decode`, `npu_mega_gdn_mtp_decode` (with `num_accepted_tokens`), or `npu_mega_gdn_mtp_decode_varlen` on A3, passing `fla_ssm_state_layout` to match the caller's SSM state layout.

3. **Build & Dispatch KDA Linear-Attention Kernels (`flash-linear-attention-npu` & `xllm_chunk_kda_fwd_prepare`)**:
   - `build_flash_linear_attention.sh` compiles the `third_party/flash-linear-attention-npu` wheel with `FLA_NPU_SOC=${SOC}` for the 10 KDA operators (`chunk_kda_fwd`, `chunk_kda_fwd_prepare`, `chunk_kda_fwd_finalize`, `chunk_kda_bwd*`, `kda_gate_cumsum`, `recurrent_kda`).
   - For Context-Parallel KDA forward/backward execution in `xllm_ops`, pair `xllm_chunk_kda_fwd_prepare` with `pre_process_fwd_kernel_merged` and `merge_fwd_bwd_kernel` (built with `arch22` for A2/A3 and `arch35` for A5, requiring CANN $\ge 9.0$ on A3).

4. **Dispatch Catlass-Backed MoE & Hyper-Connections (`hc_*`) Kernels**:
   - **MoE Fused Routing & GMM**: Combine `moe_gating_top_k_hash` / `moe_init_routing_v3` with Catlass-backed `moe_grouped_matmul_swiglu_quant` (or `mega_moe_npu` via `apply_npu_mega_moe`, where `weight_scales1` and `weight_scales2` must both be present for `kMegaMoeDispatchQuantModeDynamic` W8A8 or both empty for BF16).
   - **Hyper-Connections (`hc_pre_inv_rms`, `hc_pre_sinkhorn`, `hc_post`, `hc_post_va`)**: Fuse multi-stream residual mixing and Sinkhorn normalization (`hc_mult`, `hc_sinkhorn_iters`) into single ACLNN launches.
