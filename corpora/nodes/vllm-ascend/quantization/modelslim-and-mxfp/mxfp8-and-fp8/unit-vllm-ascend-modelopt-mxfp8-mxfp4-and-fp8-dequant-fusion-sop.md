---
category: sop
conditions:
  component: quantization_mxfp_fp8
  framework: vllm-ascend
domain_path: vllm-ascend/quantization/modelslim-and-mxfp/mxfp8-and-fp8
evidence_strength: software_contract
id: unit-vllm-ascend-modelopt-mxfp8-mxfp4-and-fp8-dequant-fusion-sop
inherits_from:
- unit-vllm-ascend-npu-runtime-and-graph-invariants
- unit-vllm-ascend-soc-generation-feature-matrix-and-abi-axioms
provenance:
  evidence_refs:
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/modelopt_mxfp8_config.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/fp8_config.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/compressed_tensors_config.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/methods/w8a8_mxfp8.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/methods/w4a8_mxfp4.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/methods/fp8.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/methods/w8a8fp8_dynamic.py
  - vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/utils.py
  source_digest: 9c664e19b56191246eb1103b2288db66b7ff82156d68c3483456724cf71c0a4b
  source_locator: vllm-project/vllm-ascend@175ef4d49c2072f9233619636f0309f4f88b4e2c:vllm_ascend/quantization/modelopt_mxfp8_config.py
  source_type: architecture_and_runtime_guide
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: ModelOpt MXFP8, W4A8 MXFP4, CompressedTensors and FP8 on Ascend
triggers:
  error_signatures:
  - ModelOpt mxfp8 or fp8 checkpoint fails to map weight_scale or block_size on Ascend
  - MXFP8 or MXFP4 E8M0 block scale shape mismatches npu_dynamic_mx_quant group size
    32
  - compressed-tensors checkpoint raises unsupported scheme error in AscendCompressedTensorsConfig
  keywords:
  - AscendModelOptMxFp8Config
  - modelopt_mxfp8_config
  - fp8_config
  - compressed_tensors_config
  - w8a8_mxfp8
  - w4a8_mxfp4
  - W8A8FP8_DYNAMIC
  - npu_dynamic_mx_quant
  - float8_e4m3fn
---
# ModelOpt MXFP8, W4A8 MXFP4, CompressedTensors and FP8 on Ascend

## Scope and preconditions

Check the layer type, checkpoint format, device and installed vLLM-Ascend revision. At `175ef4d49`, `AscendModelOptMxFp8Config` registers `mxfp8` and `modelopt_mxfp8`. It selects separate linear and fused MoE methods. Check layer exclusions and vision-module exceptions before inspecting quantized weights.

## Procedure

1. **Check the weight scales before and after packing.** Microscaling formats (`MXFP8` `e4m3fn` and `MXFP4` `e2m1`) use block size `32` along the reduction dimension $K$ by default. Read the configured group size `G`. Each block shares one E8M0 exponent byte. Use shard-local dimensions.
   - In `w8a8_mxfp8.py`, linear weights with `N` outputs load `[N, B]` scale bytes with `B = ceil(K / G)`. The loader pads an odd column count, pairs the bytes and transposes to `[ceil(B / 2), N, 2]`. Check kernel alignment separately.
   - In both `w8a8_mxfp8.py` and `w4a8_mxfp4.py`, fused MoE weights load `[E, N, B]` scales for `E` experts and pack them as `[E, B // 2, N, 2]`. Check each projection separately. For hidden width `H` and intermediate shard width `I`, `(N, K)` is `(2I, H)` for `w13` and `(H, I)` for `w2`. These paths and W4A8 MXFP4 linear use `B = K // G` and require complete groups and even `B` for pairing.
2. **Trace activation scales independently.** Both linear methods reuse a supplied `(quantized_x, pertoken_scale)` pair. For an ordinary tensor they call `npu_dynamic_mx_quant`. W8A8 MXFP8 passes `scale_alg` from `get_dynamic_mx_quant_scale_alg`. For designated A5 model configurations the helper rounds the scale exponent up to cover the FP8 range. Elsewhere it selects the block maximum exponent. W4A8 MXFP4 leaves the operator default in place. For MoE, inspect `layer.ascend_pertoken_scale` at the communication boundary.
3. **Resolve the registered format.**
   - In `fp8_config.py`, generic `AscendFp8Config.get_quant_method` raises `NotImplementedError` at this revision. The separate `deepseek_v4_fp8` path selects `ds_linear` and supports `ds_w4a8_moe` for FP4 experts.
   - For `compressed-tensors`, check the layer format, weights and activation descriptors. `AscendCompressedTensorsConfig` looks up `W8A8`, `W8A8_DYNAMIC`, `W8A8FP8_DYNAMIC`, `W4A8_DYNAMIC` or `W4A16` by layer type. Missing registrations raise `NotImplementedError`.

## Verification

Check scale bytes against the original blocks after unpacking. Compare a fixed-input forward pass with a trusted reference using the expected output dtype and tolerance. Check for saturation even when outputs are finite.
