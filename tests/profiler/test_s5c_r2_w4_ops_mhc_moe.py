# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C R2 sharded-indexer, causal-convolution and MoE contracts."""

from inspect import getclosurevars

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    element_bytes,
    shape_evidence_problem,
)
from mindie_agent.profiler.bench.operators_moe_comm import (
    _default_splits,
    _mc2_dims,
    _mc2_factor_rows,
)
from mindie_agent.profiler.bench.operators_recurrent_mhc import (
    _vector_pack_candidates,
    _vector_pack_core_count,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import require_live_npu

SHARDED_INDEXER = "vllm_ascend.ops.triton.sharded_indexer"
TRITON_UTILS = "vllm_ascend.ops.triton.triton_utils"


@pytest.fixture(scope="module")
def triton_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("triton-cache")


@pytest.fixture
def npu(tmp_path, monkeypatch, triton_cache):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_cache))
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "device": {"ordinal": 0}, "soc_arch": "A5"}


def _build(npu, case, **context):
    torch, base = npu
    ctx = {**base, "_actual_shape": {}, **context}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    return enqueue, getclosurevars(step).nonlocals, ctx["_actual_shape"]


def _run(npu, enqueue):
    out = enqueue()
    npu[0].npu.synchronize()
    return out


@pytest.mark.live_npu
def test_a8_pack_sorted_candidates_binds_bare_kernel_never_composite_wrapper(npu):
    from vllm_ascend.ops.triton import sharded_indexer

    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "_pack_sorted_candidates",
        "boundary": "device_kernel",
        "dtype": "bf16",
        "shape": {"rows": 16, "topk": 2048, "world_size": 2},
    }
    enqueue, args, actual = _build(npu, case)
    assert args["op"] is sharded_indexer._pack_sorted_candidates
    assert args["programs"] == 16
    assert args["scores_ring"][0].shape == (16, 1, 2048)
    assert args["indices_ring"][0].shape == (16, 1, 2048)
    assert args["packed_ring"][0].shape == (16, 2048, 2)
    assert args["rows"] == 16
    assert args["world_size"] == 2
    assert args["interleave"] == 1
    assert args["log_block"] == 11
    assert args["score_bits"] == 16
    assert actual["pack_kernel"] == "_pack_sorted_candidates"
    assert "composite_wrapper" not in actual
    assert shape_evidence_problem(case["shape"], actual) is None
    out = _run(npu, enqueue)
    assert out.dtype == npu[0].int32
    assert out.shape == (16, 2048, 2)


@pytest.mark.live_npu
def test_a8_missing_bare_kernel_or_unsupported_topk_fails_closed_without_composite_fallback(npu):
    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "_pack_sorted_candidates",
        "dtype": "bf16",
        "shape": {"tokens": 16, "width": 2048, "world_size": 2},
    }
    with pytest.raises(BenchUnmodeledOperatorError, match="missing_kernel:_pack_sorted_candidates"):
        _build(npu, case, extra_modules={SHARDED_INDEXER: None})
    composite = {**case, "upstream_abi": "pack_local_candidates"}
    with pytest.raises(BenchUnmodeledOperatorError) as comp_exc:
        _build(npu, {**composite, "boundary": "device_kernel"})
    assert comp_exc.value.payload["reason"] == "composite_wrapper_disallowed_for_device_kernel"
    enqueue, args, actual = _build(npu, {**composite, "boundary": "composite"})
    assert args["op"].__name__ == "pack_local_candidates"
    assert actual["pack_kernel"] == "pack_local_candidates"
    assert actual["composite_wrapper"] is True
    assert _run(npu, enqueue) is not None
    with pytest.raises(BenchUnmodeledOperatorError) as topk_exc:
        _build(npu, {**case, "shape": {**case["shape"], "width": 300}})
    assert topk_exc.value.payload["reason"] == "pack_sorted_candidates_topk_unsupported"


def test_a8_elementwise_candidate_pack_empty_impl_aligns_with_sim_aclnn_index_select():
    assert ops.resolve_builder_strict("elementwise", "candidate_pack", "") == (
        "strided_gather",
        "aclnnIndexSelect",
    )
    assert ops.resolve_builder_strict("elementwise", "gdn_packed_prepare", "") == (
        "strided_gather",
        "aclnnIndexSelect",
    )
    assert ops.resolve_builder_strict("elementwise", "candidate_blocks", "") == (
        "strided_gather",
        "aclnnIndexSelect",
    )
    assert ops.resolve_builder_strict(
        "elementwise", "candidate_pack", "_pack_sorted_candidates"
    ) == ("vector_pack_indices", "_pack_sorted_candidates")
    assert ops.resolve_builder_strict(
        "elementwise", "candidate_pack", "", meta={"kernel": "_pack_sorted_candidates"}
    ) == ("vector_pack_indices", "_pack_sorted_candidates")
    assert _vector_pack_candidates("_pack_sorted_candidates") == ("_pack_sorted_candidates",)


@pytest.mark.live_npu
def test_a8_legacy_candidate_pack_index_select_executes(npu):
    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "aclnnIndexSelect",
        "dtype": "bf16",
        "shape": {"tokens": 16, "width": 2048},
    }
    enqueue, args, actual = _build(npu, case)
    source, dim, idx = args["operands"](0)
    assert source.shape == (32, 2048)
    assert dim == 0
    assert idx.shape == (16,)
    assert idx.dtype == npu[0].int64
    assert args["op"] is npu[0].index_select
    assert shape_evidence_problem(case["shape"], actual) is None
    out = _run(npu, enqueue)
    assert out.shape == (16, 2048)
    assert out.dtype == npu[0].bfloat16


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "source,scale_dtype,out_dtype",
    [
        ("node", "bf16", "bf16"),
        ("canonical", "bf16", "bf16"),
        ("case", "bf16", "bf16"),
        ("partial", "bf16", "bf16"),
        ("case", "fp32", "fp16"),
    ],
)
def test_a10_quant_matmul_consumes_dtypes_from_case_meta_canonical_key_and_output(
    npu, source, scale_dtype, out_dtype
):
    shape = {"m": 12, "k": 1536, "n": 256}
    full = {
        "input": "int8",
        "weight": "int8",
        "act_scale": "fp32",
        "weight_scale": scale_dtype,
        "output": out_dtype,
    }
    case = {"builder": "quant_matmul", "dtype": "int8", "shape": shape}
    patches = {
        "node": ({"dtypes": full}, {}),
        "canonical": ({"dtypes": {}, "canonical_key": {"dtypes": full}}, {}),
        "case": ({}, {"_case_meta": {"dtypes": full}}),
        "partial": ({"dtypes": {"input": "int8"}}, {"_case_meta": {"dtypes": full}}),
    }
    case_patch, ctx_patch = patches[source]
    enqueue, args, actual = _build(npu, {**case, **case_patch}, **ctx_patch)
    torch, _ = npu
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    assert args["left_ring"][0].shape == (12, 1536)
    assert args["left_ring"][0].dtype == torch.int8
    assert args["scale"].shape == (256,)
    assert args["scale"].dtype == dtypes[scale_dtype]
    assert args["per_token"].shape == (12,)
    assert args["per_token"].dtype == torch.float32
    assert args["out_dt"] == dtypes[out_dtype]
    assert actual["output_dtype"] == out_dtype
    assert actual["weight_scale_dtype"] == scale_dtype
    assert actual["act_scale_dtype"] == "fp32"
    assert actual["output_bytes"] == 12 * 256 * 2
    assert shape_evidence_problem(shape, actual) is None
    out = _run(npu, enqueue)
    assert out.dtype == dtypes[out_dtype]
    assert out.shape == (12, 256)


def test_a13_all_to_all_and_mc2_reject_indivisible_or_unrepresentable_bytes():
    peers = 8
    eb = element_bytes("bf16")
    assert _default_splits(2056 // eb, peers) == [129] * 4 + [128] * 4
    assert _default_splits(2064 // eb, peers) == [129] * peers
    assert sum(_default_splits(2064 // eb, peers)) * eb == 2064
    too_small = {"bytes": 448, "group_size": 8}
    with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
        _mc2_dims({"dtype": "int8", "shape": too_small}, too_small, 1)
    prime = {"bytes": 521 * 1024, "group_size": 8}
    tokens, width = _mc2_dims({"strides": {"input": [1024, 1]}}, prime, 1)
    assert (tokens, width) == (521, 1024)
    bs, topk, _ = _mc2_factor_rows(tokens, 1, 8, peers, max_bs=512)
    assert bs * topk == 522
    assert bs * topk * width > prime["bytes"]
    explicit = {"tokens": 128, "width": 128, "bytes": 65536, "group_size": 8}
    case = {"dtype": "bf16", "shape": explicit}
    assert _mc2_dims(case, explicit, eb) == (128, 128)
    assert 128 * 128 * eb == 32768


@pytest.mark.live_npu
def test_a13_mc2_dispatch_builder_reports_real_explicit_payload(npu):
    for builder in ("mc2_dispatch", "mc2_combine"):
        with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
            _build(
                npu, {"builder": builder, "dtype": "int8", "shape": {"bytes": 448, "group_size": 8}}
            )
    with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
        _build(
            npu,
            {
                "builder": "mc2_dispatch",
                "dtype": "int8",
                "strides": {"input": [1024, 1]},
                "shape": {"bytes": 521 * 1024, "group_size": 8},
            },
        )
    shape = {"tokens": 128, "width": 128, "bytes": 65536, "group_size": 8}
    _, args, actual = _build(npu, {"builder": "mc2_dispatch", "dtype": "bf16", "shape": shape})
    assert args["dispatch_kw"]["x"].shape == (128, 128)
    assert args["dispatch_kw"]["expert_ids"].shape == (128, 1)
    assert actual["bytes"] == 32768
    assert actual["nbytes"] == 32768
    assert actual["actual_bytes"] == 32768


@pytest.mark.live_npu
@pytest.mark.parametrize("provider", ["vllm_ascend", "fla_npu"])
def test_a15_prefill_causal_conv1d_provider_abi_and_device_kernel_boundary(npu, provider):
    torch, _ = npu
    case = {
        "builder": "causal_conv1d_fn",
        "upstream_abi": "aclnnCausalConv1d",
        "boundary": "device_kernel",
        "phase": "prefill",
        "dtype": "bf16",
        "shape": {"tokens": 64, "width": 1024},
    }
    if provider == "vllm_ascend":
        from vllm_ascend.ops.causal_conv1d import causal_conv1d_fn

        # Select the installed composite explicitly because the same process
        # also has valid native CANN and FLA entry points registered.
        providers = {"causal_conv1d_fn": causal_conv1d_fn}
        with pytest.raises(BenchUnmodeledOperatorError) as exc:
            _build(npu, case, extra_ops=providers)
        assert (
            exc.value.payload["reason"] == "causal_conv1d_fn_composite_disallowed_for_device_kernel"
        )
        enqueue, args, actual = _build(npu, {**case, "boundary": "composite"}, extra_ops=providers)
        assert args["op"] is causal_conv1d_fn
        assert args["x_ring"][0].shape == (1024, 64)
        assert args["weight"].shape == (1024, 4)
        assert args["st_ring"][0].shape == (1, 1024, 4)
        assert args["has_init"].shape == (1,)
        assert args["has_init"].dtype == torch.bool
        assert args["has_init"].tolist() == [False]
    else:
        enqueue, args, actual = _build(npu, case)
        assert args["x_ring"][0].shape == (64, 1024)
        assert args["weight"].shape == (4, 1024)
        assert args["st_ring"][0].shape == (1, 4, 1024)
    assert args["x_ring"][0].dtype == torch.bfloat16
    assert args["weight"].dtype == torch.bfloat16
    assert args["c_idx"].tolist() == [0]
    assert args["q_start"].tolist() == [0, 64]
    assert actual["conv_provider"] == provider
    assert shape_evidence_problem(case["shape"], actual) is None
    out = _run(npu, enqueue)
    assert out.shape == args["x_ring"][0].shape


@pytest.mark.live_npu
@pytest.mark.parametrize("query_available", [False, True])
def test_bucket_b_direct_ops_propagate_failures_and_default_cores_only_when_absent(
    npu, query_available
):
    torch, base = npu
    from vllm_ascend.ops.triton import triton_utils

    modules = {} if query_available else {TRITON_UTILS: None, SHARDED_INDEXER: None}
    triton_utils.init_device_properties_triton()
    expected_cores = triton_utils.get_vectorcore_num() if query_available else 64
    extras = (SHARDED_INDEXER,)
    assert (
        _vector_pack_core_count(torch, {**base, "extra_modules": modules}, extras) == expected_cores
    )
    # A real allocator budget error is propagated intact before any device work.
    for case in (
        {"builder": "vocab_embedding", "dtype": "bf16", "shape": {"tokens": 8, "width": 128}},
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "_pack_sorted_candidates",
            "dtype": "bf16",
            "shape": {"tokens": 16, "width": 2048},
        },
    ):
        with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
            _build(npu, case, budget={"cap_bytes": 1})
    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "_pack_sorted_candidates",
        "dtype": "bf16",
        "shape": {"tokens": 128, "width": 128},
    }
    enqueue, args, actual = _build(npu, case)
    assert args["programs"] == min(128, triton_utils.get_vectorcore_num())
    assert actual["pack_kernel"] == "_pack_sorted_candidates"
    out = _run(npu, enqueue)
    assert out.shape == (128, 128, 2)
    assert out.device.type == "npu"
