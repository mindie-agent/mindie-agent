---
category: axiom
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/concepts/architecture
evidence_strength: software_contract
id: unit-xllm-dual-track-atb-npu-torch-layers-and-onerec-model-axioms
inherits_from: []
provenance:
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu/npu_base_layer.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu_torch/fused_infer_attention_graph.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:cmake/xlite.cmake#L1-L92
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/models/rec/onerec.h#L1-L120
  source_digest: 8a2368bdc6cb4a64f6963df6a508a04873bd937faa0cc24ea2bce3f04f2026fe
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/layers/npu/npu_base_layer.h
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L1
title: xLLM dual-track NPU layer execution (ATB vs LibTorch/ACLNN), xlite backend,
  and LLM/VLM/DiT/OneRec model axioms
triggers:
  error_signatures:
  - REGISTER_MODEL_ARGS duplicate registration
  - ModelRegistry factory not found for model_type
  - ATB workspace buffer allocation failed
  keywords:
  - ModelRegistry
  - atb_layers
  - npu_torch
  - OneRecModelImpl
  - DeepseekV4Indexer
  - DiTScheduler
---
## Core Invariants

1. **Dual-Track NPU Layer Architecture (`layers/npu` ATB vs `layers/npu_torch` LibTorch/ACLNN)**:
   - **ATB Track (`xllm/core/layers/npu/`)**: Inherits from `xllm::layer::BaseLayer` (`npu_base_layer.h`), wrapping `atb::Context*`, `AtbWorkspace`, and `atb_speed::Model::Node`. Weights are loaded via `BaseLoader`, merged in `merge_loaded_weights()`, converted to `atb::Tensor` via `atb_speed::Utils::AtTensor2Tensor`, and executed via `execute_node` / `execute_plan`. Supports manual weight residency (`LoadMode::kManual`) with pinned host buffers and rolling weight refresh (`refresh_rolling_weights()`).
   - **LibTorch / ACLNN Track (`xllm/core/layers/npu_torch/`)**: Implements native `torch::nn::Module` layers (`attention.cpp`, `deepseek_sparse_attention.cpp`, `deepseek_v4_indexer.cpp`, `fused_moe.cpp`, `qwen3_5_gated_delta_net.cpp`) that invoke `aclnn` / `xllm_ops` / `tilelang` kernels directly without ATB graph nodes, enabling fine-grained `AclGraphTaskUpdateContext` task updates (`fused_infer_attention_graph.cpp`) and EPLB expert load balancing (`deepseek_v4_eplb_utils.h`).

2. **Third-Track `xlite` Adapter Registration & Submodule Pinning (`cmake/xlite.cmake` & `xlite/register_all.h`)**:
   - When `USE_XLITE=ON`, `cmake/xlite.cmake` compares the `third_party/GVirt` git HEAD against both `XLITE_GIT_HEAD_CACHED` and the site-packages marker `${_XLITE_PLATLIB}/xlite/.xlite_git_head`, automatically running `pip install --no-deps --no-build-isolation --force-reinstall` and linking `xlite::xlite` when the revision changes.
   - `xllm/models/llm/xlite/register_all.h` registers 5 `xlite`-backed model types (`is_xlite_model_type`: `qwen3`, `qwen3_moe`, `deepseek_v3`, `glm4_moe`, `glm_moe_dsa`) via `XLITE_REGISTER_MODEL(<type>, <Adapter>, ...)` as `<ModelType>_xlite`.

3. **Unified Multi-Modal & Generative Model Taxonomy (`models/llm`, `models/vlm`, `models/dit`, `models/rec`)**:
   - **Autoregressive LLM & VLM**: `CausalLM` and `CausalVLM` unify dense/MoE/MLA/hybrid-GDN decoders (`deepseek_v2/v3/v32/v4`, `glm4/glm5/glm5_next`, `qwen2/qwen3/qwen3_5/qwen3_next`) and multimodal vision-language pipelines (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `glm4v`, `kimi_k25`) supporting both full generation and encoder-only `mm_embed` disaggregation (`context.set_encoder_embedding_mode(true)`).
   - **Diffusion Transformers (`models/dit`)**: `DiTModel` pipelines (`pipeline_flux.h`, `pipeline_flux2.h`, `pipeline_qwenimage_edit_plus.h`, `pipeline_wan_i2v.h`) combine text encoders (`T5`/`CLIP`/`UMT5`), `DiTBlockWeightManager`, `dit_cache` (`fbcache`, `taylorseer`, `residual_cache`), and sequence-parallel padding (`sequence_parallel_pad_manager.h`).
   - **OneRec Generative Recommendation (`models/rec/onerec.h` & `npu/onerec_npu_impl.h`)**: `OneRecForConditionalGeneration` (`REGISTER_GENERIC_REC_MODEL(onerec, ...)`) implements an encoder-decoder T5-style generative recommendation architecture (`n_encoder_layers=12`, `n_layers=4` decoder layers, `vocab_size=8200`, `tie_word_embeddings=true`) supporting token-ID or dense embedding inputs (`is_hybrid_mode`), cross-context bias enrichment (`add_cross_context_bias`), and NPU constrained beam search (`rec_constrained_topk_fused` / `beam_search_rec`).
