---
schema: mindie-graded-unit/1
id: unit-ascend-fused-infer-attention-and-flash-mla-c8-sop
revision: 4
tier: L2
category: sop
domain_path: attention/fia-mla
evidence_strength: reproduced_empirical
title: 'FIA and FlashMLA five-step SOP: TND/BNSD layout, paged KV, C8 dequant, MLA split-RoPE and graph-stable tiling'
conditions:
  op_family:
  - attention
  - fia
  - flash_mla
  soc:
  - Ascend910B
  - Ascend910_93
  - Ascend950
inherits_from:
- unit-ascend-910b-a3-memory-alignment-and-tiling-axioms
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
provenance:
  source_type: reproduced_operator_integration_and_public_contract_review
  source_locator: 'FIA aclnn V2/V5 and flash_mla operator contracts; A5/A3 attention integration transcripts (a5-fia, fia_gqa, flash_mla, C8 KV cache)'
  evidence_refs:
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/vllm_ascend/attention/attention_v1.py#L894-L935
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/vllm_ascend/attention/mla_v1.py#L2860-L2883
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/vllm_ascend/attention/flashmla.py#L101-L458
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/vllm_ascend/hisparse/c8.py#L7-L51
  - https://github.com/vllm-project/vllm/blob/24420b7a341af37a9bc3186e6fc6062512e0aa58/vllm/model_executor/models/deepseek_v2.py#L1033-L1136
  - https://github.com/vllm-project/vllm-ascend/blob/d201b447391d10277bcf8427acd88d3019cb5b4e/vllm_ascend/attention/utils.py#L50
  - https://gitcode.com/cann/ops-transformer/blob/master/attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV5.md
  - https://gitcode.com/cann/ops-transformer/blob/master/attention/flash_mla/docs/torchapi_flash_mla.md
  - https://gitcode.com/cann/cannbot-skills/blob/502e3ed33f1440aa01bdc5a5bd396e4bf539c9ea/ops/ascendc-precision-debug/SKILL.md
  - https://gitcode.com/cann/cann-recipes-infer
  - unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
  supersedes: []
triggers:
  error_signatures:
  - actual_seq_lengths_kv is passed as a Tensor on the torch.ops.npu/npugraph_ex path and fails schema validation
  - block_table first dimension does not equal num_reqs and Ascend950 FIA rejects the shape
  - an invalid active block_table entry selects another request's KV or fails the range check
  - C8 int8 KV cache returns NaN or a systematically scaled output because the antiquant scale axis follows the wrong layout
  - MLA decode passes a merged 576-dim query to an operator that expects split nope/rope inputs
  - split-KV partial outputs are combined in bf16 and the result drifts at long context
  - ACLGraph replay reuses a host list or a stale metadata buffer after the sequence lengths change
  keywords:
  - FIA
  - FusedInferAttentionScore
  - flash_mla
  - FlashMLA
  - TND
  - NTD
  - BNSD
  - BSND
  - BSH
  - GQA
  - paged attention
  - block_table
  - block_size
  - actual_seq_lengths
  - actual_seq_lengths_kv
  - C8
  - int8 KV cache
  - antiquant_scale
  - antiquant_offset
  - per-channel
  - per-tensor
  - MLA
  - kv_lora_rank
  - qk_rope_head_dim
  - query_rope
  - key_rope
  - softmax_lse
  - split-KV
  - ACLGraph
---

# FIA and FlashMLA on Ascend

Record SoC (910B/910_93/950), CANN and `torch_npu` builds, overload, backend, mask, Q/K/V and scale shapes, strides, dtypes, heads, pages and lengths. Check installed schema and tiling logs. Test prefill and decode separately.

## 1. Match the layout and length convention

Check FIA `input_layout` (`torch_npu.npu_fused_infer_attention_score`, aclnn V2/V5). B counts requests, T packed tokens and D components per head.

| Query | Physical view | Check |
| --- | --- | --- |
| TND | `[T,Nq,D]` | Ragged or chunked prefill |
| NTD | `[Nq,T,D]` | MLA. `TND_NTD` gives NTD output from TND input |
| BNSD / BSND | `[B,Nq,Sq,D]` / `[B,Sq,Nq,D]` | Head axis 1 / 2 |
| BSH | `[B,Sq,Nq*D]` | Packed heads |

Set local `num_heads=Nq`, `num_key_value_heads=Nk` from Q and KV. GQA needs `Nk>0` and integer `G=Nq/Nk`. Some A2/A3 torchair MLA graphs require G in `{32,64,128}`. For `561002` / `CheckFeatureMlaNoQuantShape` check the observed 512-wide `NO_QUANT` MLA + RoPE rule (powers of two from 1 to 128).

FIA packed `actual_seq_lengths` holds B nondecreasing end offsets. Drop only the initial CSR zero. `[3,1,2]` gives `[3,4,6]` ending at `T=sum(q_lens)`.

KV storage determines `actual_seq_lengths_kv`.

- Packed TND/NTD uses cumulative ends. The final offset equals the KV token count.
- Dense batch-major lengths must fit the sequence dimension.
- Paged KV requires per-request lengths even for TND queries in cache-hit or chunked prefill and decode. Lengths may decrease, e.g. `[64,9,35]`.

## 2. Validate each paged row

For `P=num_blocks`, `S=block_size` tokens, check S per overload (often 16/32/64/128, some C8/NZ paths 128 or 512). Require contiguous int32 `block_table[B,M]`, `B=num_reqs=len(actual_seq_lengths_kv)` including padding, `M>=ceil(max_kv_len/S)` and `0<=kv_len<=M*S`.

- With contiguous logical pages verify scheduler ownership of the first `ceil(kv_len/S)` entries. Repair active holes. Fill spare columns with an allocated placeholder and copy only the active prefix. Check all IDs in `[0,P)`. Sentinels like `-1` require ABI support.
- Preserve real lengths. If the overload forbids zero-length padding, use a masked dummy with an allocated block and discard its output.
- Check KV strides independently. Common views include `[P,Nk,S,D]` and NZ `[P,Nk,D/D0,S,D0]` with D0=16 for BF16 or 32 for int8.

Compare paged vs dense outputs on one request, uneven batches and a partial last page.

## 3. Trace C8 writes and reads

Write symmetric int8 KV with `1/s` and read with `s`. In FP32 use `s=max(abs(x))/127`, `q=clip(round(x/s),-127,127)` and `x_hat=q*s`. Handle zero rows first with `s=1,q=0`. Match kernel rounding and saturation. Compare blocks, then attention, against BF16. For uniform gain errors check reversed or duplicate scaling. Match prefill and decode cache scales even when Q absorbs a correction.

Check FIA V5 `antiquant_scale` or split `keyAntiquantScale` / `valueAntiquantScale`. Match any `antiquant_offset` shape to its scale. `keyAntiquantMode` and `valueAntiquantMode` use KV axes with `N=Nk`. L spans the required KV extent (up to `M*S` for row-based scales).

| Mode | Example scale shape |
| --- | --- |
| 0 tensor or channel | `[1]` or BSH `[N*D]`, BNSD `[N,1,D]`, BSND `[N,D]` |
| 1 token / 2 head / 3 token and head | `[B,L]` / `[N]` / `[B,N,L]` |
| 4 paged token / 5 paged token and head | `[P,S]` / `[P,N,S]` |
| 6 token group | Check group width and format, e.g. FP4 with E8M0 scales |

Check K/V mode pairs. V5 int8 modes 0/2 typically use query dtype. Token scales and the mixed channel/token pair use FP32. Test both axes.

- **FIA v2 MLA.** `query_quant_mode=3` uses `dequant_scale_query` and shared `ckv_scale` for `dequant_scale_key` and `dequant_scale_value`. Unquantized mode 0 omits them. Check v1 separately. Keep RoPE in model dtype where required. BF16 NZ `key_rope` uses D0=16.
- **HiSparse packed C8.** A 656-byte row contains 512 FP8 E4M3 latent bytes, 64 BF16 RoPE values and four FP32 scales. Check whole-row page strides. Guard `rope_cache=None` before views.

## 4. Check MLA scores and split-KV reduction

Apply RoPE first. Preserve model softmax scale through absorption. DeepSeek MLA uses `(qk_nope_head_dim+qk_rope_head_dim)**-0.5` times YaRN `mscale**2` where enabled.

- **FIA split.** Use `query` and shared NoPE `key=value` at `kv_lora_rank=512`, `query_rope` and `key_rope` at `qk_rope_head_dim=64`. Enabled FP32 `softmax_lse` is `[T,Nq,1]` for packed layouts or `[B,Nq,Sq,1]` for dense layouts.
- **FlashMLA merged.** The pinned A5 `flash_mla` adapter uses 8/12/64/96 local Q heads, TND `q` of width 576, one KV head and `PA_BBND` cache `[P,128,1,576]` in matching BF16/FP16. K spans the row, V its first 512 components. Omit separate V and RoPE inputs. Check wrapper support for `PA_NZ`. Set output NTD. `return_softmax_lse` gives FP32 `[Nq,T]` if enabled, `(0,)` otherwise.

Mask tails before softmax. Skip empty shards per row. If all are empty, use `(0,-inf)` internally and honor the ABI sentinel. Otherwise merge shard outputs `o_i` and log normalizers `l_i` in fixed order in FP32.

```
m = max(l_i)
w_i = exp(l_i - m)
out = sum(w_i * o_i) / sum(w_i)
lse = m + log(sum(w_i))
```

Check 1/2/3 shards including uneven tails against full attention and FP32 `logsumexp`. Repeat at fixed order.

## 5. Verify tiling and ACLGraph replay

Bind Q/KV length types to the overload. For A2/A3 FIA, `SymInt[]` on `torch.ops.npu` / `npugraph_ex` or `torch.compile` takes a host list. Changed constants need recapture or a supported graph update. For tensor-based torchair or device tiling, `copy_` lengths into persistent buffers of the declared integer dtype.

A5 FlashMLA takes device int32 `cache_seqlens[B]` and `cu_seqlens_q[B+1]` **including** the initial zero. End offsets at T and bound optional `seqused_q` by each physical span. Rebuild `flash_mla_metadata` from current lengths and copy into reserved capacity before replay. Match heads, dimensions, layout and mask across calls. This adapter uses no mask for mode 0 and upper-triangular int8 `[2048,2048]` for mode 3.

Keep FIA metadata separate. Check arch35 workspace alignment (32 B), system reserve (16 MB) and the framework user-workspace accessor.

Warm up on a side stream and capture per batch, length and table bucket. Check stable `data_ptr()` for inputs, cache, table, metadata and outputs. Replay twice with lengths and pages giving distinct eager outputs. Synchronize and compare shape, dtype and values with each eager result. Switch bucket or recapture outside capacity. Discard timings when correctness fails. Validate each SoC separately.
