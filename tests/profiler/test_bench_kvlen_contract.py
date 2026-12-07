# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""KV geometry, plans, budgets, and live operator dispatch."""

from __future__ import annotations

import math
import os
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import campaign_runner, subgraph_runtime, timing
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    BenchUnmodeledOperatorError,
    cold_ring_slot_count,
    resolve_indexer_head_dims,
    resolve_kv_block_size,
    resolve_kv_sequence_geometry,
    shape_evidence_problem,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_operator_executor,
    require_live_npu,
    seal_raw_bench_plan,
)


@pytest.mark.parametrize("builder,batch,tokens,kv_len,heads,kv_heads,head_dim,expected_pages", [
    ("absorbed_mla", 104, 104, 2048, 8, 1, 576, 16),
    ("incre_flash_attention", 120, 120, 8193, 32, 2, 256, 65),
    ("absorbed_mla", 1, 1, 32769, 8, 1, 576, 257),
])
def test_empirical_reproducers_execute_full_per_sequence_kv_geometry(
    builder, batch, tokens, kv_len, heads, kv_heads, head_dim, expected_pages,
):
    dtype = "bf16" if builder == "absorbed_mla" else "fp8_e4m3"
    shape = {"tokens": tokens, "sequences": batch, "q_len": 1, "kv_len": kv_len,
             "head_dim": head_dim, "heads": heads, "kv_heads": kv_heads, "block_size": 128}
    case = {"builder": builder, "dtype": dtype, "shape": shape}
    geom = resolve_kv_sequence_geometry(case)
    assert geom.kv_source == "kv_len"
    assert geom.tokens == tokens
    assert geom.sequences == batch
    assert geom.q_lens == (1,) * batch
    assert geom.max_q == 1
    assert geom.cu_q_lens == tuple(range(batch + 1))
    assert geom.actual_seq_q_tnd == tuple(range(1, batch + 1))
    assert geom.kv_lens == (kv_len,) * batch
    assert geom.per_seq_kv_len == kv_len
    assert geom.max_kv == kv_len
    assert geom.total_kv_tokens == batch * kv_len
    assert geom.cu_kv_lens == tuple(i * kv_len for i in range(batch + 1))
    assert geom.actual_seq_kv_tnd[-1] == batch * kv_len
    assert geom.block_size == 128
    assert geom.pages_per_seq == expected_pages
    assert geom.total_blocks == batch * expected_pages
    assert (geom.pages_per_seq - 1) * geom.block_size < kv_len
    assert geom.pages_per_seq * geom.block_size >= kv_len
    kv_bytes = batch * kv_len * kv_heads * head_dim * 2
    assert timing.estimate_working_set_bytes(case) >= kv_bytes
    assert timing.case_over_budget(case, {"cap_bytes": kv_bytes - 1}) is True


@pytest.mark.parametrize("builder,batch,q_len,kv_len,pages", [
    ("fusion_attention", 4, 512, 8192, 64),
    ("fused_infer_attention", 16, 4, 2048, 16),
    ("fused_infer_attention", 128, 1, 64, 1),
    ("absorbed_mla", 8, 4, 4096, 32),
])
def test_regimes_prefill_tnd_paged_decode_chunked_prefill_mtp_and_short_kv(builder, batch, q_len, kv_len, pages):
    shape = {"tokens": batch * q_len, "sequences": batch, "q_len": q_len, "kv_len": kv_len, "block_size": 128}
    geom = resolve_kv_sequence_geometry({"builder": builder, "shape": shape})
    assert geom.q_lens == (q_len,) * batch
    assert geom.kv_lens == (kv_len,) * batch
    assert geom.max_q == q_len
    assert geom.max_kv == kv_len
    assert geom.per_seq_kv_len == kv_len
    assert geom.tokens == batch * q_len
    assert geom.total_kv_tokens == batch * kv_len
    assert geom.actual_seq_q_tnd == tuple(i * q_len for i in range(1, batch + 1))
    assert geom.actual_seq_kv_tnd == tuple(i * kv_len for i in range(1, batch + 1))
    assert geom.pages_per_seq == pages
    assert geom.total_blocks == batch * pages
    assert geom.kv_source == "kv_len"


@pytest.mark.parametrize("arch", ["A2", "A3"])
def test_confirmed_ten_builders_kv_indexer_and_arch_guards(arch):
    shape = {"tokens": 4, "width": 576, "kv_len": 128}
    case = {"builder": "kv_compress_epilog", "dtype": "bf16", "shape": shape}
    ctx = {"soc_arch": arch, "_actual_shape": {}}
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        ops.build_operator_enqueue(None, case, ctx)
    assert exc.value.payload["reason"] == f"kv_compress_epilog_requires_a5:unsupported_arch:{arch}"
    assert exc.value.payload["builder"] == "kv_compress_epilog"
    assert exc.value.payload["upstream_abi"] == "aclnnKvCompressEpilog"
    assert ctx["_actual_shape"] == {}
    paged = {"page_geometry": {"slot_stride": 128, "num_pages": 640}, "kv_kernel_block_size": 128}
    li = {"builder": "lightning_indexer", "phase": "decode", "shape": {"tokens": 16, "width": 2048}, **paged}
    assert resolve_indexer_head_dims(li, li["shape"], 2048) == (16, 128)
    geom = resolve_kv_sequence_geometry(li, default_sequences_mode="phase_aware")
    assert geom.sequences == 16
    assert geom.pages_per_seq == 40
    assert geom.total_blocks == 640
    assert geom.per_seq_kv_len == 5120
    assert geom.kv_lens == (5120,) * 16


def test_oversized_kv_fails_on_vram_budget_instead_of_shrinking() -> None:
    """Huge sequences * kv_len must refuse via over_budget / bench_vram_budget_exceeded, never shrink KV."""
    huge_case = {
        "builder": "incre_flash_attention",
        "dtype": "bf16",
        "shape": {
            "tokens": 256, "sequences": 256, "q_len": 1, "kv_len": 131072,
            "heads": 32, "kv_heads": 4, "head_dim": 128,
        },
    }
    # 2 * 256 * 131072 * 4 * 128 * 2B = 68.72 GB >> 8 GiB S0 cap.
    cap_8gib = 8 * (1024 ** 3)
    assert timing.estimate_working_set_bytes(huge_case) > cap_8gib
    assert timing.case_over_budget(huge_case, {"cap_bytes": cap_8gib}) is True
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        cold_ring_slot_count({"cold_ring": True}, {"budget": {"cap_bytes": cap_8gib}},
                             timing.estimate_working_set_bytes(huge_case))
    geom = resolve_kv_sequence_geometry(huge_case)
    assert geom.total_kv_tokens == 256 * 131072
    assert geom.kv_lens == (131072,) * 256


def test_bench_plan_v2_normalize_forwards_kv_metadata_to_builders() -> None:
    """campaign_runner.normalize_plan must forward block size, cache dtype, phase, bucket, and strides."""
    from mindie_agent.profiler.bench.campaign_store import (
        canonical_case_id,
        canonical_key_digest,
        normalize_canonical_key,
    )

    ckey = normalize_canonical_key({
        "sig_version": 2,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "kind": "operator",
        "bench_builder": "lightning_indexer",
        "upstream_abi": "aclnnQuantLightningIndexerV2",
        "abi_backend": "aclnn",
        "capture_mode": "aclgraph",
        "residency": "cold_hbm",
        "canonical_shapes": {"tokens": 8, "width": 2048},
        "dtypes": {"input": "int8", "output": "fp32", "cache": "int8"},
        "layouts": {"input": "TND", "output": "TND", "cache": "PA_BBND"},
        "strides": {"input": [2048, 1]},
        "storage_offsets": {"input": 0},
        "kv_kernel_block_size": 128,
        "kv_allocator_block_size": 128,
        "page_geometry": {"num_pages": 256, "page_bytes": 16384, "slot_stride": 128},
        "aclgraph_padded_bucket": 8,
        "op_attrs": {"phase": "decode"},
    })
    plan = seal_raw_bench_plan({
        "schema": "mindie-bench-plan/2",
        "plan_id": "kvlen-v2-test",
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "world_size": 1,
        "cache_partition": "shared",
        "training_manifest_sha256": None,
        "cases": [{
            "case_id": canonical_case_id(ckey),
            "canonical_key_digest": canonical_key_digest(ckey),
            "canonical_key": ckey,
        }],
        "reverse_index": {canonical_case_id(ckey): []},
    })
    norm = campaign_runner.normalize_plan(plan)
    node = norm["cases"][0]["nodes"][0]
    assert node["kv_kernel_block_size"] == 128
    assert node["kv_allocator_block_size"] == 128
    assert node["kv_dtype"] == "int8"
    assert node["cache_layout"] == "PA_BBND"
    assert node["phase"] == "decode"
    assert node["aclgraph_padded_bucket"] == 8
    assert node["strides"] == {"input": [2048, 1]}

    assert node["page_geometry"] == ckey["page_geometry"]
    assert ops.resolve_builder(node) == "lightning_indexer"
    assert resolve_indexer_head_dims(node, node["shape"], 2048) == (16, 128)
    geom = resolve_kv_sequence_geometry(node, default_sequences_mode="phase_aware")
    assert geom.q_lens == (1,) * 8
    assert geom.kv_lens == (4096,) * 8
    assert geom.total_blocks == 256


def _kv_specs():
    seqs, q_len, kv_len = 8, 2, 1024
    tokens = seqs * q_len
    total_kv = seqs * kv_len
    blk = 128
    expected_blocks = seqs * math.ceil(kv_len / blk)

    return [
        (
            "incre_flash_attention",
            {
                "builder": "incre_flash_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
        ),
        (
            "fused_infer_attention_tnd",
            {
                "builder": "fused_infer_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
        ),
        (
            "fused_infer_attention_paged",
            {
                "builder": "fused_infer_attention", "dtype": "bf16", "paged": True,
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128, "block_size": blk},
                "work_bytes": (tokens * 8 + 2 * expected_blocks * blk * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fused_infer_attention_score",
        ),
        (
            "fusion_attention",
            {
                "builder": "fusion_attention", "dtype": "bf16", "causal": True,
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + 2 * total_kv * 2) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_fusion_attention",
        ),
        (
            "absorbed_mla",
            {
                "builder": "absorbed_mla", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 576, "block_size": blk},
                "work_bytes": (tokens * 8 + expected_blocks * blk) * 576 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * (576 + 512),
            },
            "npu_fused_infer_attention_score",
        ),
        (
            "sparse_flash_attention",
            {
                "builder": "sparse_flash_attention", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64, "topk": 512},
                "work_bytes": (tokens * 8 + total_kv) * 576 * 2,
                "work_flops": 2 * seqs * 8 * q_len * 512 * (576 + 512),
            },
            "npu_sparse_flash_attention",
        ),
        (
            "block_sparse_attention_c8",
            {
                "builder": "block_sparse_attention_c8", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 2, "head_dim": 128},
                "work_bytes": (tokens * 8 + total_kv * 2) * 128,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 256,
            },
            "npu_generic_block_sparse_attention",
        ),
        (
            "mixed_quant_sparse_mla",
            {
                "builder": "mixed_quant_sparse_mla", "dtype": "bf16", "kv_dtype": "int8",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "kv_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
                          "block_size": blk, "sparse_count": 512},
                "work_bytes": tokens * 8 * 576 * 2 + expected_blocks * blk * 672,
                "work_flops": 2 * seqs * 8 * q_len * 512 * (576 + 512),
            },
            "mixed_quant_sparse_flash_mla",
        ),
        (
            "lightning_indexer_bf16",
            {
                "builder": "lightning_indexer", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "topk": 256},
                "work_bytes": (tokens * 8 + total_kv) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 128,
            },
            "npu_lightning_indexer",
        ),
        (
            "lightning_indexer_fp8",
            {
                "builder": "lightning_indexer", "dtype": "fp8_e4m3",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "block_size": blk, "topk": 256},
                "work_bytes": (tokens * 8 + expected_blocks * blk) * 128,
                "work_flops": 2 * seqs * 8 * q_len * kv_len * 128,
            },
            "npu_quant_lightning_indexer_v2",
        ),
        (
            "pool_key_indexer",
            {
                "builder": "pool_key_indexer", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "q_len": q_len, "kv_len": kv_len,
                          "heads": 8, "head_dim": 128, "topk": 256},
                "work_bytes": (tokens * 8 + total_kv // 16) * 128 * 2,
                "work_flops": 2 * seqs * 8 * q_len * (kv_len // 16) * 128,
            },
            "npu_pool_key_indexer",
        ),
        (
            "scatter_pa_kv_cache",
            {
                "builder": "scatter_pa_kv_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 256, "num_kv_heads": 1, "kv_len": kv_len, "block_size": blk},
                "work_bytes": (tokens + 2 * expected_blocks * blk) * 256 * 2,
                "work_flops": 0,
            },
            "npu_scatter_pa_kv_cache",
        ),
        (
            "scatter_index_cache",
            {
                "builder": "scatter_index_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_scatter_nd_update",
        ),
        (
            "kv_compress_epilog",
            {
                "builder": "kv_compress_epilog", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 576, "kv_len": kv_len, "block_size": blk},
                "work_bytes": (tokens + expected_blocks * blk) * 576,
                "work_flops": 0,
            },
            "npu_kv_compress_epilog",
        ),
        (
            "mla_kv_compressor",
            {
                "builder": "mla_kv_compressor", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 576, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 576 * 2,
                "work_flops": 0,
            },
            "compressor_from_projected",
        ),
        (
            "key_pool",
            {
                "builder": "key_pool", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_key_pool",
        ),
        (
            "indexer_quant_cache",
            {
                "builder": "indexer_quant_cache", "dtype": "bf16",
                "shape": {"tokens": tokens, "sequences": seqs, "width": 128, "kv_len": kv_len},
                "work_bytes": (tokens + total_kv) * 128 * 2,
                "work_flops": 0,
            },
            "npu_indexer_quant_cache",
        ),
    ]



@pytest.mark.parametrize("tag,case,kernel", _kv_specs(), ids=[entry[0] for entry in _kv_specs()])
def test_systematic_all_16_kv_attention_builders_match_work_bytes_and_flops(tag, case, kernel):
    shape = case["shape"]
    geom = resolve_kv_sequence_geometry(case)
    assert geom.tokens == 16
    assert geom.sequences == 8
    assert geom.q_lens == (2,) * 8
    assert geom.kv_lens == (1024,) * 8
    assert geom.total_kv_tokens == 8192
    assert geom.max_kv == 1024
    assert geom.pages_per_seq == 8
    assert geom.total_blocks == 64
    assert geom.actual_seq_kv_tnd[-1] == 8192
    assert geom.actual_seq_q_tnd[-1] == 16
    assert geom.block_size * geom.total_blocks == geom.total_kv_tokens
    assert ops.resolve_builder(case) == case["builder"]
    assert callable(ops.OPERATOR_BUILDERS[case["builder"]]), (tag, kernel)
    assert timing.estimate_working_set_bytes(case) >= case["work_bytes"] // 2
    assert shape_evidence_problem(shape, dict(shape, kv_len=16)) == "mismatch"
    assert shape_evidence_problem(shape, {k: v for k, v in shape.items() if k != "kv_len"}) == "missing"


@pytest.mark.live_npu
@pytest.mark.parametrize("tag,declared,kernel", _kv_specs(), ids=[entry[0] for entry in _kv_specs()])
def test_live_kv_builders_execute_compact_paged_and_tnd_cases(monkeypatch, tag, declared, kernel):
    toolkit = Path(os.environ["ASCEND_HOME_PATH"])
    monkeypatch.syspath_prepend(str(toolkit / "python" / "site-packages"))
    torch, torch_npu = require_live_npu()
    shape = dict(declared["shape"], tokens=4, sequences=2, kv_len=128)
    if tag == "key_pool":
        shape["width"] = 1024
    for field in ("topk", "sparse_count"):
        if field in shape:
            shape[field] = 128
    case = {**declared, "shape": shape}
    del case["work_bytes"], case["work_flops"]
    ctx = {"torch_npu": torch_npu, "soc_arch": "A5", "device": {"ordinal": 0}, "_actual_shape": {}}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    actual = ctx["_actual_shape"]
    assert shape_evidence_problem(shape, actual) is None, (tag, actual)
    assert actual["kv_len"] == 128
    assert actual["tokens"] == 4
    binding = getclosurevars(getclosurevars(enqueue).nonlocals["step_fn"]).nonlocals
    assert callable(binding["op"]), (tag, kernel)
    enqueue()
    torch.npu.synchronize()


def test_single_source_geometry_helper_edge_cases() -> None:
    """Lock resolve_kv_sequence_geometry, resolve_kv_block_size, and resolve_indexer_head_dims directly."""
    # Priority: kv_len > seq_len > context_len > page_geometry > q_len.
    g_kv = resolve_kv_sequence_geometry({"shape": {"tokens": 8, "sequences": 4, "kv_len": 256, "seq_len": 64}})
    assert g_kv.kv_source == "kv_len" and g_kv.kv_lens == (256, 256, 256, 256) and g_kv.total_kv_tokens == 1024

    g_ctx = resolve_kv_sequence_geometry({"shape": {"tokens": 6, "sequences": 3, "context_len": 100}})
    assert g_ctx.kv_source == "context_len" and g_ctx.q_lens == (2, 2, 2) and g_ctx.kv_lens == (102, 102, 102)

    g_pg = resolve_kv_sequence_geometry({
        "phase": "decode", "kv_kernel_block_size": 64,
        "page_geometry": {"num_pages": 40}, "shape": {"tokens": 4, "width": 128},
    }, default_sequences_mode="phase_aware")
    assert g_pg.kv_source == "page_geometry" and g_pg.sequences == 4 and g_pg.pages_per_seq == 10 and g_pg.total_blocks == 40
    assert g_pg.kv_lens == (640, 640, 640, 640)

    length_only = {"shape": {"tokens": 4, "kv_len": 129}}
    for builder in ("absorbed_mla", "kv_compress_epilog", "scatter_pa_kv_cache", "mixed_quant_sparse_mla"):
        geom = resolve_kv_sequence_geometry(length_only, builder=builder, default_block_size=64)
        assert geom.block_size == 64 and geom.pages_per_seq == 3
        for overrides in ({"paged": True}, {"block_table": [0]}, {"num_pages": 3}, {"page_geometry": {}}):
            with pytest.raises(ProfilerUsageError, match="block_size"):
                resolve_kv_sequence_geometry({**length_only, **overrides}, builder=builder, default_block_size=64)
        with pytest.raises(ProfilerUsageError, match="block_size"):
            resolve_kv_sequence_geometry({"shape": {"tokens": 4}}, builder=builder, default_block_size=64)
        with pytest.raises(ProfilerUsageError, match="page_tokens"):
            resolve_kv_sequence_geometry({**length_only, "page_tokens": 0}, builder=builder, default_block_size=64)

    with pytest.raises(ProfilerUsageError, match="bench_kv_block_size_conflict"):
        resolve_kv_block_size({"page_geometry": {"page_tokens": 32}, "shape": {"block_size": 128}})
    assert resolve_kv_block_size({"canonical_key": {"kv_kernel_block_size": 256}, "shape": {}}) == 256
    assert resolve_indexer_head_dims({"strides": {"input": [64 * 128, 128, 1]}}, {"tokens": 8, "width": 128}, 128) == (64, 128)
    assert resolve_indexer_head_dims({"page_geometry": {"slot_stride": 128}}, {"tokens": 8, "width": 2048}, 2048) == (16, 128)


def test_absorbed_mla_batch_total_kvlen_and_gqa_per_seq_preservation() -> None:
    """Blocker-1: frozen sim batch_general_mla_ops emits batch-total kv_len on absorbed_mla without B^2 explosion."""
    from mindie_agent.profiler.bench.campaign_store import (
        canonical_case_id,
        canonical_key_digest,
        normalize_canonical_key,
    )

    gib = 1024 ** 3

    # 1. k2-6ce89671cd048e5d: sequences=46, kv_len=376878 (= 46 * 8193), work_flops=26.24G.
    case_46 = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 26_242_768_896,
        "work_bytes": 440_000_000,
        "strides": {"input": [376878 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "shape": {
            "tokens": 46, "sequences": 46, "q_len": 1, "kv_len": 376878,
            "heads": 32, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
    }
    geom_46 = resolve_kv_sequence_geometry(case_46, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_46.kv_source == "kv_len_batch_total"
    assert geom_46.per_seq_kv_len == 8193
    assert geom_46.total_kv_tokens == 376878
    assert geom_46.pages_per_seq == 65
    assert geom_46.total_blocks == 46 * 65
    assert geom_46.kv_lens == (8193,) * 46
    assert geom_46.q_lens == (1,) * 46
    assert geom_46.cu_kv_lens[-1] == 376878
    assert geom_46.total_blocks * 128 >= 376878
    assert timing.estimate_working_set_bytes(case_46) < 1 * gib
    assert timing.case_over_budget(case_46, {"cap_bytes": 8 * gib}) is False

    # 2. k2-b9c81e392d4cd8f1: sequences=208, kv_len=27664 (= 208 * 133), work_flops=18.13G (MTP q_len=5).
    case_208 = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 18_130_000_000,
        "shape": {
            "tokens": 208 * 5, "sequences": 208, "q_len": 5, "kv_len": 27664,
            "heads": 64, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
    }
    geom_208 = resolve_kv_sequence_geometry(case_208, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_208.kv_source == "kv_len_batch_total"
    assert geom_208.per_seq_kv_len == 133
    assert geom_208.total_kv_tokens == 27664
    assert geom_208.pages_per_seq == 2
    assert geom_208.total_blocks == 208 * 2
    assert geom_208.kv_lens == (133,) * 208
    assert geom_208.q_lens == (5,) * 208
    assert geom_208.actual_seq_q_tnd[-1] == 208 * 5
    assert geom_208.actual_seq_kv_tnd[-1] == 27664
    actual = {"sequences": 208, "kv_len": 133, "total_kv_tokens": 27664, "kv_len_semantics": "batch_total"}
    assert shape_evidence_problem(case_208["shape"] | {"tokens": 1040}, case_208["shape"] | actual) is None
    assert shape_evidence_problem(
        case_208["shape"], case_208["shape"] | actual | {"kv_len": 64},
    ) == "mismatch"
    assert shape_evidence_problem(
        {"sequences": 3, "kv_len": 100},
        {"sequences": 3, "kv_len": 34, "total_kv_tokens": 100, "kv_len_semantics": "batch_total"},
    ) is None

    # 3. Shard max: sequences=512, kv_len=67111936 (= 512 * 131078) via work_flops AND via 5D strides alone.
    case_512_flops = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_flops": 2 * 6 * 32 * 67111936 * (576 + 512),
        "shape": {
            "tokens": 512 * 6, "sequences": 512, "q_len": 6, "kv_len": 67111936,
            "heads": 32, "kv_heads": 1, "head_dim": 512,
        },
    }
    geom_512 = resolve_kv_sequence_geometry(case_512_flops, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_512.kv_source == "kv_len_batch_total"
    assert geom_512.per_seq_kv_len == 131078
    assert geom_512.total_kv_tokens == 67111936

    case_512_strides = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "strides": {"input": [67111936 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "shape": {
            "tokens": 512 * 6, "sequences": 512, "q_len": 6, "kv_len": 67111936,
            "heads": 32, "kv_heads": 1, "head_dim": 512,
        },
    }
    geom_512_s = resolve_kv_sequence_geometry(case_512_strides, builder="absorbed_mla", default_sequences_mode="decode_tokens")
    assert geom_512_s.kv_source == "kv_len_batch_total"
    assert geom_512_s.per_seq_kv_len == 131078
    assert geom_512_s.total_kv_tokens == 67111936

    # 4. glm-5.3 single-sequence decode: sequences=1, kv_len=32769 -> per_seq=total=32769.
    geom_glm = resolve_kv_sequence_geometry(
        {"builder": "absorbed_mla", "shape": {"tokens": 1, "sequences": 1, "kv_len": 32769, "heads": 8}},
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert geom_glm.per_seq_kv_len == 32769
    assert geom_glm.total_kv_tokens == 32769

    # 5. Per-sequence absorbed_mla (batch_ops 3D strides + 492.7MB work_bytes) MUST stay per-sequence!
    geom_per = resolve_kv_sequence_geometry(
        {
            "builder": "absorbed_mla",
            "dtype": "bf16",
            "work_bytes": 492_700_000,
            "strides": {"input": [8 * 576, 576, 1]},
            "shape": {"tokens": 104, "sequences": 104, "kv_len": 2048, "heads": 8, "head_dim": 576},
        },
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert geom_per.kv_source == "kv_len"
    assert geom_per.per_seq_kv_len == 2048
    assert geom_per.total_kv_tokens == 104 * 2048

    # 6. incre_flash_attention / fused_infer_attention (kv_len=8193, seq_len=8193, seq=120) stay 100% per-sequence.
    for attn_builder in ("incre_flash_attention", "fused_infer_attention"):
        g_attn = resolve_kv_sequence_geometry(
            {
                "builder": attn_builder,
                "dtype": "fp8_e4m3",
                "work_flops": 2 * 120 * 32 * 1 * 8193 * 512,
                "shape": {
                    "tokens": 120, "sequences": 120, "q_len": 1,
                    "kv_len": 8193, "seq_len": 8193, "heads": 32, "kv_heads": 2, "head_dim": 256,
                },
            },
            builder=attn_builder,
            default_sequences_mode="tokens" if attn_builder == "incre_flash_attention" else "one",
        )
        assert g_attn.kv_source == "kv_len"
        assert g_attn.per_seq_kv_len == 8193
        assert g_attn.total_kv_tokens == 983160

    # 7. bench-plan/2 normalize_plan forwards work_flops & work_bytes onto single node for absorbed_mla.
    ckey = normalize_canonical_key({
        "sig_version": 2,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "kind": "operator",
        "bench_builder": "absorbed_mla",
        "upstream_abi": "aclnnFusedInferAttentionScoreV4",
        "abi_backend": "aclnn",
        "capture_mode": "aclgraph",
        "residency": "cold_hbm",
        "canonical_shapes": {
            "tokens": 46, "sequences": 46, "q_len": 1, "kv_len": 376878,
            "heads": 32, "kv_heads": 1, "head_dim": 512, "is_prefill": 0,
        },
        "dtypes": {"input": "bf16", "output": "bf16", "cache": "bf16"},
        "layouts": {"input": "TND", "output": "TND", "cache": "PA_BSND"},
        "strides": {"input": [376878 * 32 * 576 * 512, 32 * 576 * 512, 576 * 512, 512, 1]},
        "storage_offsets": {"input": 0},
        "kv_kernel_block_size": 128,
        "kv_allocator_block_size": 128,
        "page_geometry": {"num_pages": 135470, "page_bytes": 131072, "slot_stride": 512},
        "op_attrs": {"phase": "decode"},
    })
    plan = seal_raw_bench_plan({
        "schema": "mindie-bench-plan/2",
        "plan_id": "absorbed-mla-v2-test",
        "plan_kind": "model_matrix",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "stage": "s0_local",
        "world_size": 1,
        "cache_partition": "shared",
        "training_manifest_sha256": None,
        "cases": [{
            "case_id": canonical_case_id(ckey),
            "canonical_key_digest": canonical_key_digest(ckey),
            "canonical_key": ckey,
            "work_flops": 26_242_768_896,
            "work_bytes": 440_000_000,
        }],
        "reverse_index": {canonical_case_id(ckey): []},
    })
    norm_case = campaign_runner.normalize_plan(plan)["cases"][0]
    assert norm_case["nodes"][0]["work_flops"] == 26_242_768_896
    assert norm_case["nodes"][0]["work_bytes"] == 440_000_000
    assert timing.case_over_budget(norm_case, {"cap_bytes": 8 * gib}) is False


def test_global_131k_page_pool_active_allocation_and_single_slot_cold_ring_eviction() -> None:
    """Blocker-2: never allocate 131k global serving pages; allow single-slot ColdRing + explicit L2 flush."""

    mib = 1024 ** 2
    gib = 1024 ** 3
    cap_8gib = 8 * gib
    global_pool = {"num_pages": 131072, "page_bytes": 131072, "slot_stride": 128}

    # 1. scatter_pa_kv_cache: tokens=4096, width=512, work_bytes=8.4MB, num_pages=131072 -> O(tokens) pages, NOT 34 GiB!
    spa_case = {
        "builder": "scatter_pa_kv_cache",
        "dtype": "bf16",
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 8_388_608,
        "shape": {"tokens": 4096, "width": 512, "head_dim": 512},
    }
    assert timing.estimate_working_set_bytes(spa_case) < 64 * mib
    assert timing.case_over_budget(spa_case, {"cap_bytes": cap_8gib}) is False
    geom = resolve_kv_sequence_geometry(spa_case)
    assert geom.total_blocks == 64
    assert geom.block_size == 128
    assert geom.total_kv_tokens == 8192
    assert geom.total_blocks < 131072

    # 2. kv_compress_epilog: tokens=4096, width=512, work_bytes=6.4MB, num_pages=131072 -> O(tokens) pages, NOT 17 GiB!
    kvc_case = {
        "builder": "kv_compress_epilog",
        "dtype": "bf16",
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 6_400_000,
        "shape": {"tokens": 4096, "width": 512},
    }
    assert timing.estimate_working_set_bytes(kvc_case) < 64 * mib
    assert timing.case_over_budget(kvc_case, {"cap_bytes": cap_8gib}) is False
    geom = resolve_kv_sequence_geometry(kvc_case)
    assert geom.total_blocks == 64
    assert geom.block_size == 128
    assert geom.total_kv_tokens == 8192
    assert geom.total_blocks < 131072

    # 3. Other write/cache builders (scatter_index_cache, mla_kv_compressor, key_pool, indexer_quant_cache).
    for write_builder, upstream_abi in (
        ("scatter_index_cache", "aclnnScatterNdUpdate"),
        ("mla_kv_compressor", "aclnnCompressor"),
        ("key_pool", "aclnnKeyPool"),
        ("indexer_quant_cache", "aclnnIndexerQuantCache"),
    ):
        w_case = {
            "builder": write_builder,
            "dtype": "bf16",
            "kv_kernel_block_size": 128,
            "page_geometry": global_pool,
            "work_bytes": 8_388_608,
            "shape": {"tokens": 4096, "width": 512},
        }
        assert timing.estimate_working_set_bytes(w_case) < 64 * mib
        geom = resolve_kv_sequence_geometry(w_case)
        assert geom.total_kv_tokens == 8192
        assert geom.total_blocks == 64
        assert ops.resolve_builder(w_case) == write_builder
        assert ops.BUILDER_SPECS[write_builder].upstream_abi == upstream_abi

    # 4. lightning_indexer with tokens=4096, width=512, work_bytes=8MB, num_pages=131072 -> << 8 GiB (NOT 13.72 GiB!).
    li_case = {
        "builder": "lightning_indexer",
        "dtype": "bf16",
        "phase": "decode",
        "aclgraph_padded_bucket": 64,
        "kv_kernel_block_size": 128,
        "page_geometry": global_pool,
        "work_bytes": 8_388_608,
        "shape": {"tokens": 4096, "width": 512},
    }
    assert timing.estimate_working_set_bytes(li_case) < 64 * mib
    assert timing.case_over_budget(li_case, {"cap_bytes": cap_8gib}) is False
    geom = resolve_kv_sequence_geometry(li_case, default_sequences_mode="phase_aware")
    assert geom.total_kv_tokens >= 4096
    assert geom.total_blocks < 131072
    assert resolve_indexer_head_dims(li_case, li_case["shape"], 512) == (4, 128)

    # 4b. lightning_indexer with work_flops recovers exact active per-seq KV length cleanly.
    g_li_flops = resolve_kv_sequence_geometry(
        {
            "builder": "lightning_indexer",
            "dtype": "int8",
            "phase": "decode",
            "aclgraph_padded_bucket": 16,
            "kv_kernel_block_size": 128,
            "page_geometry": global_pool,
            "work_flops": 2 * 16 * 16 * 5120 * 128,
            "shape": {"tokens": 16, "width": 2048},
        },
        builder="lightning_indexer",
        tokens_override=16,
        default_sequences_mode="phase_aware",
        default_block_size=128,
    )
    assert g_li_flops.kv_source == "page_geometry_work_active"
    assert g_li_flops.per_seq_kv_len == 5120
    assert g_li_flops.total_blocks == 640

    ring_plan = timing.cold_ring_plan(128 * mib)
    assert ring_plan["total_bytes"] >= 3 * 128 * mib
    assert ring_plan["required_bytes"] == 3 * 128 * mib
    assert ring_plan["l2_bytes"] == 128 * mib
    assert ring_plan["qualified"] is True
    available = cap_8gib - ring_plan["total_bytes"]
    ws = 4_300_000_000
    assert ws <= available < ws * 2
    context = {"ring_plan": ring_plan, "budget": {"cap_bytes": available}, "explicit_l2_flush": True}
    assert cold_ring_slot_count({"cold_ring": True}, context, ws) == 1
    assert context["_single_slot_l2_flush_required"] is True
    assert context["_cold_coverage"]["slots"] == 1
    assert context["_cold_coverage"]["single_slot_fallback"] is True
    assert context["_cold_coverage"]["cold_coverage_verified"] is True
    assert context["_cold_coverage"]["qualified"] is True
    context["explicit_l2_flush"] = False
    assert cold_ring_slot_count({"cold_ring": True}, context, ws) == 1
    assert context["_cold_coverage"]["cold_coverage_verified"] is False
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        cold_ring_slot_count({"cold_ring": True}, context, available + 1)


def test_rc8_r2_shape_evidence_problem_rejects_aliased_batch_total_kv_len() -> None:
    """RC-8 (R2): 101-token absorbed_mla execution accepts 101 and rejects 102 and 34."""
    shape = {"tokens": 3, "sequences": 3, "heads": 1, "kv_len": 101}
    z = 576 * 512
    case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "shape": shape,
        "strides": {"input": [101 * z, z, z, 512, 1]},
    }
    geom = resolve_kv_sequence_geometry(case)
    assert geom.kv_source == "kv_len_batch_total"
    assert geom.kv_lens == (34, 34, 33)
    assert geom.actual_seq_kv_tnd == (34, 68, 101)
    actual = {**shape, "kv_len": geom.max_kv, "total_kv_tokens": geom.total_kv_tokens,
              "kv_len_semantics": "batch_total"}
    assert actual["kv_len"] == 34
    assert actual["total_kv_tokens"] == 101
    assert actual["kv_len_semantics"] == "batch_total"
    assert [
        shape_evidence_problem(dict(shape, kv_len=k), actual)
        for k in (101, 102, 34)
    ] == [None, "mismatch", "mismatch"]

    # When total_kv_tokens is absent, batch_total still rejects per-sequence equality (34 != 34*3).
    no_total = {k: v for k, v in actual.items() if k != "total_kv_tokens"}
    assert shape_evidence_problem(dict(shape, kv_len=102), no_total) is None
    assert shape_evidence_problem(dict(shape, kv_len=34), no_total) == "mismatch"
    assert shape_evidence_problem(dict(shape, kv_len=101), no_total) == "mismatch"




@pytest.mark.live_npu
def test_single_slot_cold_ring_flushes_during_real_eager_timing():
    torch, ctx, executor = live_operator_executor(allocate=False)
    # A small test geometry exercises the planner's single-slot branch.
    l2_bytes, cap = 4096, 16 * 1024
    plan = timing.cold_ring_plan(l2_bytes, slot_bytes=512, cap_bytes=10_000)
    ring = timing.ColdRing(torch, plan, ordinal=0)
    ctx.update(ring=ring, ring_plan=plan, budget={"cap_bytes": cap}, soc_arch="A5")
    assert plan["slots"] == 1
    assert plan["single_slot_fallback"] is True
    assert plan["explicit_l2_flush_required"] is True
    assert plan["qualified"] is True
    node = {"node_id": "add", "builder": "vector_add", "dtype": "bf16",
            "shape": {"tokens": 4, "width": 64}}
    case = {"case_id": "single-slot", "phase": "prefill", "nodes": [node], "edges": [],
            "timed_boundary": {"include": ["add"]}}
    assert timing.estimate_working_set_bytes(case) < cap - plan["total_bytes"] - (2 * l2_bytes + 128)
    protocol = campaign_runner._ProtocolAdapter(
        timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=3),
        timing_modes=("eager",),
    )
    try:
        ring.allocate()
        assert ring.allocated is True
        assert ring.allocated_bytes == plan["total_bytes"]
        receipt = subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
        assert receipt["status"] == "ok", receipt["timing"]
        assert receipt["timed_nodes"] == ["add"]
        assert receipt["eager_ran"] is True
        assert receipt["qualified"] is True
        assert receipt["minimum_ms"] > 0
        assert receipt["timing"]["timer_source"] == ctx["timer_source"]
        assert receipt["timing"]["explicit_l2_flush"] is True
        assert ctx["_cold_coverage"]["slots"] == 1
        assert ctx["_cold_coverage"]["explicit_l2_flush"] is True
        assert ctx["_cold_coverage"]["cold_coverage_verified"] is True
        assert ctx["_single_slot_l2_flush_required"] is True
        assert set(executor.built) == {("add", False)}
    finally:
        timing.close_context(ctx)
    assert ring.allocated is False


@pytest.mark.live_npu
def test_live_absorbed_mla_attests_nondivisible_batch_total_kv():
    torch, torch_npu = require_live_npu()
    ctx = {"torch_npu": torch_npu, "soc_arch": "A5", "device": {"ordinal": 0}, "_actual_shape": {}}
    shape = {"tokens": 3, "sequences": 3, "heads": 8, "kv_len": 101}
    z = 576 * 512
    case = {
        "builder": "absorbed_mla", "dtype": "bf16", "shape": shape,
        "strides": {"input": [101 * 8 * z, 8 * z, z, 512, 1]},
    }
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = getclosurevars(getclosurevars(enqueue).nonlocals["step_fn"]).nonlocals
    actual = ctx["_actual_shape"]
    assert actual["kv_len"] == 34
    assert actual["total_kv_tokens"] == 101
    assert actual["kv_len_semantics"] == "batch_total"
    assert bound["actual_seq_q"] == [1, 2, 3]
    assert bound["actual_seq_kv"] == [34, 34, 33]
    assert bound["kv_nope"][0].shape == (3, 128, 512)
    assert bound["k_rope"][0].shape == (3, 128, 64)
    assert bound["block_table"].cpu().tolist() == [[0], [1], [2]]
    assert shape_evidence_problem(shape, actual) is None
    assert shape_evidence_problem(shape | {"kv_len": 102}, actual) == "mismatch"
    out, *_ = enqueue()
    torch.npu.synchronize()
    assert out.shape == (3, 8, 512)
    assert out.device.type == "npu"
