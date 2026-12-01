---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepinfer-tilelang-ascendc-persistent-pipeline-sop
tier: L2
category: sop
domain_path: model-recipes/deepseek-v4-guides
evidence_strength: software_contract
title: DeepInfer TileLang and AscendC persistent pipeline SOP
conditions:
  op_family:
  - deepseek_v4
  - attention
  - moe
  - kv_cache
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepinfer-ascend-a5-kernel-abi-and-layout-axioms
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py
  source_digest: sha256:6c862a60fdf432492f89e3cae49b686fd88289f518b7c295da0a45d03b7dca82
  source_version: 0.1.0
triggers:
  error_signatures:
  - Persistent cache stores or remap use the wrong page layout
  keywords:
  - DeepInfer
  - store kv cache
  - swa index
  - convert kv index
---

# DeepInfer TileLang and AscendC persistent pipeline SOP

| Template | Stage and buffer obligations |
| --- | --- |
| `store_kv_cache` | Specialize format and page geometry. Quantized default tiles four rows with three versions, allocating 18,912 B UB for MXFP8 or 15,840 B for FP4. MTE2 loads active input tiles. Convert and publish only valid slots, distinguishing contiguous spans from scatter. BF16 store takes a SIMT path. Release each staging version after store. |
| `swa_index` | Tile 32 rows by `c=min(256,64*ceil(W/64))` columns with four versions. For `N` rows, charge `16*N*ceil(W/c)` B logical reads and `4*N*W` B writes. Reserve `4*32*(4+c)*4` B UB (133,120 at `W=256`). Mask the last active rectangle while accounting for the full issued Vector tile. |
| `fused_transform` | Accumulate RMS in supported precision, apply optional weight and RoPE, then optional Hadamard `D*log2(D)` add/sub operations before scaling. Emit the exact enabled BF16, quant and scale ports. Keep slot IDs, coefficient rows and fixed weights in the UB liveness ledger. A removed BF16 write/reload is `4*D` logical B/row only when neither side materializes it. |
| `compress` | For ratio `R`, read `8*R` score/latent B and emit 2 B BF16 per output channel for a complete window. Count max, exp-difference, accumulation, normalize and cast, plus state/metadata writes. In decode, state writes precede all dependent window loads. Use the source's 96 KiB full-window condition and up to eight versions under its 128 KiB version budget. In prefill use `gcd(D,512)` hidden tiles and three versions. Split actual wrap spans. |

Trace `convert_kv_index` at the decode selector→FlashMLA boundary. For each selected INT32 slot it reads 4 B and writes 4 B, plus valid page-table traffic. Launch once at that caller scope, before attention head split. Keep negative or invalid indices masked through the consumer.

For the ordinary Ascend forward, issue dispatch and immediately `.wait()` before grouped gate/up, weighted SwiGLU/cast, and down. Run shared expert before combine issue, then wait and reduce. The application-compute window between dispatch issue and wait is zero. Model all epilogue and scale-reorder dependencies. Keep the fused MegaMoE branch as one leaf without counting a second DeepEP exchange.

## Source references

- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py) · SHA-256 `6c862a60fdf432492f89e3cae49b686fd88289f518b7c295da0a45d03b7dca82`
- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py) · SHA-256 `90381234e61899de0144833e73379167249915f341cde99aa4dea389b8dc1e34`
- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py) · SHA-256 `cf8517f24b91a700edd200760ae5addcfa3a934d87b7041fce17db5a87a13768`
- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/compress.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py) · SHA-256 `ffcefa03bbb0bceedeb0abfc17656264f1788c81594565414aedc3c35362f7c5`
- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py) · SHA-256 `2c6f6b2151790f68f60eb1937020e6aac495ed555c714feee4a0cb4668836e41`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/mlp.py) · SHA-256 `2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd`
