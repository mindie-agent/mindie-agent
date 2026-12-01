# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R2 W4 unit tests: A8, A10-builder, A13-moe, A15, and Bucket B trims.

[Role]
  Lock every Astra Stage 5C R2 counterexample owned by W4 across
  ``operators_recurrent_mhc.py``, ``operators_moe_comm.py`` and ``operators.py``:
  A8 (exact sharded_indexer bare-kernel binding & Sim aclnnIndexSelect alignment),
  A10-builder (quant_matmul full dtypes consumption from node/canonical_key/_case_meta),
  A13-moe (fail-closed indivisible all_to_all / unrepresentable MC2 bytes & honest exec_bytes),
  A15 (provider-specific causal_conv1d_fn ABI & device_kernel boundary guard),
  and Bucket B (direct tensor ops with genuine failure propagation and absent-only core default).

[Invariants]
  * Pure CPU in-memory execution with deterministic doubles; zero live NPU access.
  * Zero host filesystem side effects.

[Timeouts & Locks]
  Runs in < 2 s with no sleeps, locks, threads, or network calls.

[Side-Effect Policy]
  Pure in-memory assertions only.
"""

from __future__ import annotations

import types
from typing import Any

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import shape_evidence_problem, shape_of
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_BOOL,
    _DT_INT32,
    _StubTensor,
    _StubTorch,
)
from tests.profiler.test_prof_ops_moe_norm_s5c import _ctx as _moe_ctx
from tests.profiler.test_prof_ops_moe_norm_s5c import _FakeTorch


class _GridKernel:
    def __init__(self, name: str, log: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]]) -> None:
        self.__name__ = name
        self._log = log

    def __getitem__(self, grid: Any):
        def _launch(*args: Any, **kwargs: Any) -> None:
            self._log.append((self.__name__, grid, args, kwargs))

        return _launch

    def __call__(self, *_a: Any, **_k: Any) -> None:
        raise RuntimeError(f"{self.__name__} must launch via [grid]")


def _bare_torch(*, with_arange: bool = True, failing_arange: bool = False) -> Any:
    t = _StubTorch()
    t.npu = types.SimpleNamespace(synchronize=lambda: None)
    t.ops = types.SimpleNamespace(
        npu=t.npu,
        _C_ascend=types.SimpleNamespace(),
        cann_ops_transformer=types.SimpleNamespace(),
    )
    if failing_arange:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("arange_device_error")
        t.arange = _boom  # type: ignore[method-assign]
    elif not with_arange:
        t.arange = None  # type: ignore[assignment]
    return t


# ---------------------------------------------------------------------------
# A8: Candidate packing bare-kernel binding & Sim alignment
# ---------------------------------------------------------------------------


def test_a8_pack_sorted_candidates_binds_bare_kernel_never_composite_wrapper() -> None:
    log: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []
    composite_called: list[bool] = []

    def _pack_local_candidates(*_a: Any, **_k: Any) -> Any:
        composite_called.append(True)
        raise AssertionError("pack_local_candidates composite must NEVER run for _pack_sorted_candidates")

    si_mod = types.SimpleNamespace(
        _pack_sorted_candidates=_GridKernel("_pack_sorted_candidates", log),
        pack_local_candidates=_pack_local_candidates,
    )
    triton_utils = types.SimpleNamespace(
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: 48,
    )
    torch = _bare_torch()
    ctx = {
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "vllm_ascend.ops.triton.sharded_indexer": si_mod,
            "vllm_ascend.ops.triton.triton_utils": triton_utils,
        },
        "_actual_shape": {},
    }
    # Exact Astra A8 counterexample: BF16, rows=16, topk=2048, world_size=2, ABI=_pack_sorted_candidates
    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "_pack_sorted_candidates",
        "boundary": "device_kernel",
        "dtype": "bf16",
        "shape": {"rows": 16, "topk": 2048, "world_size": 2},
    }
    ops.build_operator_enqueue(torch, case, ctx)()
    assert composite_called == []
    assert len(log) == 1
    kname, grid, args, kw = log[0]
    assert kname == "_pack_sorted_candidates"
    assert grid == (16,)
    assert args[0].shape == (16, 1, 2048)
    assert args[1].shape == (16, 1, 2048)
    assert args[2].shape == (16, 2048, 2)
    assert args[3] == 16
    assert args[8] == 2 and args[9] == 0 and args[10] == 1 and args[11] == 11
    assert kw == {"SCORE_BITS": 16, "multibuffer": False}
    assert ctx["_actual_shape"]["pack_kernel"] == "_pack_sorted_candidates"
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


def test_a8_missing_bare_kernel_or_unsupported_topk_fails_closed_without_composite_fallback() -> None:
    si_composite_only = types.SimpleNamespace(
        pack_local_candidates=lambda *a, **k: _StubTensor((16, 2048, 2), dtype=_DT_INT32),
    )
    torch = _bare_torch()
    ctx = {
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"vllm_ascend.ops.triton.sharded_indexer": si_composite_only},
        "_actual_shape": {},
    }
    # Missing _pack_sorted_candidates must NOT steal pack_local_candidates
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        ops.build_operator_enqueue(
            torch,
            {
                "builder": "vector_pack_indices",
                "upstream_abi": "_pack_sorted_candidates",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 2048, "world_size": 2},
            },
            ctx,
        )
    assert "missing_kernel:_pack_sorted_candidates" in exc.value.payload["reason"]

    # Explicit pack_local_candidates under device_kernel boundary is rejected
    with pytest.raises(BenchUnmodeledOperatorError) as comp_exc:
        ops.build_operator_enqueue(
            torch,
            {
                "builder": "vector_pack_indices",
                "upstream_abi": "pack_local_candidates",
                "boundary": "device_kernel",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 2048, "world_size": 2},
            },
            ctx,
        )
    assert comp_exc.value.payload["reason"] == "composite_wrapper_disallowed_for_device_kernel"

    # Explicit pack_local_candidates under composite boundary runs and stamps composite_wrapper=True
    comp_ctx = {**ctx, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "pack_local_candidates",
            "boundary": "composite",
            "dtype": "bf16",
            "shape": {"tokens": 16, "width": 2048, "world_size": 2},
        },
        comp_ctx,
    )()
    assert comp_ctx["_actual_shape"]["pack_kernel"] == "pack_local_candidates"
    assert comp_ctx["_actual_shape"]["composite_wrapper"] is True

    # Non-power-of-two topk on _pack_sorted_candidates fails closed instead of falling back to composite
    log: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []
    si_both = types.SimpleNamespace(
        _pack_sorted_candidates=_GridKernel("_pack_sorted_candidates", log),
        pack_local_candidates=lambda *a, **k: (_ for _ in ()).throw(AssertionError("fallback")),
    )
    with pytest.raises(BenchUnmodeledOperatorError) as topk_exc:
        ops.build_operator_enqueue(
            torch,
            {
                "builder": "vector_pack_indices",
                "upstream_abi": "_pack_sorted_candidates",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 300, "world_size": 2},
            },
            {**ctx, "extra_modules": {"vllm_ascend.ops.triton.sharded_indexer": si_both}},
        )
    assert topk_exc.value.payload["reason"] == "pack_sorted_candidates_topk_unsupported"


def test_a8_elementwise_candidate_pack_empty_impl_aligns_with_sim_aclnn_index_select() -> None:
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

    # Sim-exported plan with builder="vector_pack_indices", upstream_abi="aclnnIndexSelect" executes index_select
    select_calls: list[tuple[Any, ...]] = []
    torch = _bare_torch()
    torch.index_select = lambda src, dim, idx, out=None: (
        select_calls.append((src.shape, dim, idx.shape)),
        out or src,
    )[1]
    ctx = {"torch_npu": torch.npu, "device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}
    case = {
        "builder": "vector_pack_indices",
        "upstream_abi": "aclnnIndexSelect",
        "dtype": "bf16",
        "shape": {"tokens": 16, "width": 2048},
    }
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    assert len(select_calls) == 1
    select_calls.clear()
    enqueue()
    assert len(select_calls) == 1
    assert select_calls[0][1] == 0 and select_calls[0][2] == (16,)
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


# ---------------------------------------------------------------------------
# A10-builder: quant_matmul full dtypes map consumption
# ---------------------------------------------------------------------------


def test_a10_quant_matmul_consumes_dtypes_from_case_meta_canonical_key_and_output() -> None:
    # Exact Astra A10 counterexample: m=12, k=1536, n=65536, int8/int8 + fp32 act_scale + bf16 weight_scale/output
    # arriving via context["_case_meta"]["dtypes"] even when node["dtypes"] is empty or omitted.
    full_dtypes = {
        "input": "int8",
        "weight": "int8",
        "act_scale": "fp32",
        "weight_scale": "bf16",
        "output": "bf16",
    }
    for case_patch, ctx_patch in (
        ({"dtypes": full_dtypes}, {}),
        ({"dtypes": {}, "canonical_key": {"dtypes": full_dtypes}}, {}),
        ({}, {"_case_meta": {"dtypes": full_dtypes}}),
        ({"dtypes": {"input": "int8"}}, {"_case_meta": {"dtypes": full_dtypes}}),
    ):
        t = _FakeTorch()
        ctx = {**_moe_ctx(t, arch="A3"), **ctx_patch}
        case = {
            "builder": "quant_matmul",
            "dtype": "int8",
            "shape": {"m": 12, "k": 1536, "n": 65536},
            **case_patch,
        }
        ops.build_operator_enqueue(t, case, ctx)()
        _n, args, kw = [c for c in t.calls if c[0] == "npu_quant_matmul"][-1]
        assert args[0].shape == (12, 1536)
        assert args[2].shape == (65536,) and args[2].dtype.name == "bfloat16"
        assert kw["pertoken_scale"].shape == (12,) and kw["pertoken_scale"].dtype.name == "float32"
        assert kw["output_dtype"].name == "bfloat16"
        assert ctx["_actual_shape"]["output_dtype"] == "bf16"
        assert ctx["_actual_shape"]["weight_scale_dtype"] == "bf16"
        assert ctx["_actual_shape"]["act_scale_dtype"] == "fp32"
        assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None

    # dtypes["output"] = "fp16" is honored when case["output_dtype"] is not explicitly passed
    t_fp16 = _FakeTorch()
    ctx_fp16 = {
        **_moe_ctx(t_fp16, arch="A3"),
        "_case_meta": {
            "dtypes": {
                "input": "int8",
                "weight": "int8",
                "act_scale": "fp32",
                "weight_scale": "fp32",
                "output": "fp16",
            }
        },
    }
    case_fp16 = {"builder": "quant_matmul", "dtype": "int8", "shape": {"m": 12, "k": 1536, "n": 4096}}
    ops.build_operator_enqueue(t_fp16, case_fp16, ctx_fp16)()
    _n, args16, kw16 = [c for c in t_fp16.calls if c[0] == "npu_quant_matmul"][-1]
    assert args16[2].dtype.name == "float32"
    assert kw16["output_dtype"].name == "float16"
    assert kw16["pertoken_scale"].shape == (12,)
    assert ctx_fp16["_actual_shape"]["output_dtype"] == "fp16"
    assert ctx_fp16["_actual_shape"]["output_bytes"] == 12 * 4096 * 2
    assert shape_evidence_problem(shape_of(case_fp16), ctx_fp16["_actual_shape"]) is None


# ---------------------------------------------------------------------------
# A13-moe: all_to_all / mc2_dispatch payload-size honesty
# ---------------------------------------------------------------------------


def test_a13_all_to_all_and_mc2_reject_indivisible_or_unrepresentable_bytes() -> None:
    # Counterexample 1: 8-rank BF16 all_to_all, bytes=2056 (1028 elems % 8 != 0)
    t1 = _FakeTorch()
    ctx1 = _moe_ctx(t1, arch="A3", group_size=8)
    with pytest.raises(ProfilerUsageError, match="bench_all_to_all_bytes_indivisible"):
        ops.build_operator_enqueue(
            t1,
            {
                "builder": "all_to_all",
                "dtype": "bf16",
                "group": "ep",
                "group_ranks": list(range(8)),
                "shape": {"bytes": 2056, "group_size": 8},
            },
            ctx1,
        )

    # Valid divisible 8-rank BF16 all_to_all (bytes=2064) executes and records bytes == nbytes == actual_bytes == 2064
    ops.build_operator_enqueue(
        t1,
        {
            "builder": "all_to_all",
            "dtype": "bf16",
            "group": "ep",
            "group_ranks": list(range(8)),
            "shape": {"bytes": 2064, "group_size": 8},
        },
        ctx1,
    )()
    assert ctx1["_actual_shape"]["bytes"] == 2064
    assert ctx1["_actual_shape"]["nbytes"] == 2064
    assert ctx1["_actual_shape"]["actual_bytes"] == 2064

    # Counterexample 2: 8-rank INT8 mc2_dispatch, bytes=448 (< min_w=1024)
    for builder in ("mc2_dispatch", "mc2_combine"):
        t2 = _FakeTorch()
        ctx2 = _moe_ctx(t2, arch="A3", group_size=8)
        with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
            ops.build_operator_enqueue(
                t2,
                {"builder": builder, "dtype": "int8", "shape": {"bytes": 448, "group_size": 8}},
                ctx2,
            )

    # Large prime-row MC2 byte payload (521 * 1024 = 533504 B) cannot factor without padding -> fail closed
    t3 = _FakeTorch()
    ctx3 = _moe_ctx(t3, arch="A3", group_size=8)
    with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
        ops.build_operator_enqueue(
            t3,
            {
                "builder": "mc2_dispatch",
                "dtype": "int8",
                "strides": {"input": [1024, 1]},
                "shape": {"bytes": 521 * 1024, "group_size": 8},
            },
            ctx3,
        )

    # Explicit (tokens, width) mode sizes from tensor dims and still records honest exec_bytes (never req_bytes)
    t4 = _FakeTorch()
    ctx4 = _moe_ctx(t4, arch="A3", group_size=8)
    ops.build_operator_enqueue(
        t4,
        {
            "builder": "mc2_dispatch",
            "dtype": "bf16",
            "shape": {"tokens": 128, "width": 128, "bytes": 65536, "group_size": 8},
        },
        ctx4,
    )()
    assert ctx4["_actual_shape"]["bytes"] == 32768
    assert ctx4["_actual_shape"]["nbytes"] == 32768
    assert ctx4["_actual_shape"]["actual_bytes"] == 32768


# ---------------------------------------------------------------------------
# A15: Prefill causal_conv1d provider ABI & device_kernel boundary
# ---------------------------------------------------------------------------


def test_a15_prefill_causal_conv1d_provider_abi_and_device_kernel_boundary() -> None:
    vllm_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _vllm_causal_conv1d_fn(
        x: Any,
        weight: Any,
        bias: Any = None,
        activation: str | None = "silu",
        conv_states: Any = None,
        has_initial_state: Any = None,
        cache_indices: Any = None,
        query_start_loc: Any = None,
    ) -> Any:
        if activation not in (None, "silu", "swish"):
            raise NotImplementedError(f"bad activation={activation!r}")
        if query_start_loc is None or cache_indices is None or has_initial_state is None or conv_states is None:
            raise RuntimeError("missing required varlen args")
        vllm_calls.append(((x, weight), {
            "bias": bias,
            "activation": activation,
            "conv_states": conv_states,
            "has_initial_state": has_initial_state,
            "cache_indices": cache_indices,
            "query_start_loc": query_start_loc,
        }))
        return x

    _vllm_causal_conv1d_fn.__module__ = "vllm_ascend.ops.causal_conv1d"
    vllm_mod = types.SimpleNamespace(causal_conv1d_fn=_vllm_causal_conv1d_fn)

    # Exact Astra A15 counterexample: BF16 prefill, 64 tokens, width 1024, vllm_ascend installed without fla_npu.
    # Under device_kernel boundary, pure-PyTorch multi-op vllm_ascend composite MUST fail closed.
    torch = _bare_torch()
    base_ctx = {
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "fla_npu.ops.ascendc": None,
            "vllm_ascend.ops.causal_conv1d": vllm_mod,
        },
        "_actual_shape": {},
    }
    case_bare = {
        "builder": "causal_conv1d_fn",
        "upstream_abi": "aclnnCausalConv1d",
        "boundary": "device_kernel",
        "phase": "prefill",
        "dtype": "bf16",
        "shape": {"tokens": 64, "width": 1024},
    }
    with pytest.raises(BenchUnmodeledOperatorError):
        ops.build_operator_enqueue(torch, case_bare, base_ctx)
    assert vllm_calls == []

    # Under explicit composite boundary, vllm_ascend provider is called with its exact kwargs ABI (never FLA positional!)
    comp_ctx = {**base_ctx, "_actual_shape": {}}
    case_comp = {**case_bare, "boundary": "composite"}
    ops.build_operator_enqueue(torch, case_comp, comp_ctx)()
    assert len(vllm_calls) == 1
    (x_arg, w_arg), kw = vllm_calls[0]
    assert x_arg.shape == (1024, 64) and x_arg.dtype == _DT_BF16
    assert w_arg.shape == (1024, 4) and w_arg.dtype == _DT_BF16
    assert kw["bias"] is None
    assert kw["activation"] == "silu"
    assert kw["conv_states"].shape == (1, 1024, 4)
    assert kw["has_initial_state"].shape == (1,) and kw["has_initial_state"].dtype == _DT_BOOL
    assert kw["cache_indices"].values == [0]
    assert kw["query_start_loc"].values == [0, 64]
    assert comp_ctx["_actual_shape"]["conv_provider"] == "vllm_ascend"
    assert shape_evidence_problem(shape_of(case_comp), comp_ctx["_actual_shape"]) is None

    # When fla_npu IS installed, device_kernel selects fla_npu and passes exact FLA-NPU ABI
    fla_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fla_fn(x: Any, weight: Any, bias: Any, st: Any, q_start: Any, *, cache_indices: Any = None) -> Any:
        fla_calls.append(((x, weight, bias, st, q_start), {"cache_indices": cache_indices}))
        return x

    _fla_fn.__module__ = "fla_npu.ops.ascendc"
    fla_ctx = {
        **base_ctx,
        "extra_modules": {
            "fla_npu.ops.ascendc": types.SimpleNamespace(causal_conv1d_fn=_fla_fn),
            "vllm_ascend.ops.causal_conv1d": vllm_mod,
        },
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(torch, case_bare, fla_ctx)()
    assert len(fla_calls) == 1
    f_args, f_kw = fla_calls[0]
    assert f_args[0].shape == (64, 1024)
    assert f_args[1].shape == (4, 1024)
    assert f_args[2] is None
    assert f_args[3].shape == (1, 4, 1024)
    assert f_args[4].values == [0, 64]
    assert f_kw["cache_indices"].values == [0]
    assert fla_ctx["_actual_shape"]["conv_provider"] == "fla_npu"


# ---------------------------------------------------------------------------
# Bucket B: direct tensor ops propagate real errors; default cores only when query absent
# ---------------------------------------------------------------------------


def test_bucket_b_direct_ops_propagate_failures_and_default_cores_only_when_absent() -> None:
    # 1. vocab_embedding propagates real arange failure instead of swallowing Exception
    t_bad_emb = _bare_torch(failing_arange=True)
    t_bad_emb.npu.npu_embedding = lambda idx, table: table
    with pytest.raises(RuntimeError, match="arange_device_error"):
        ops.build_operator_enqueue(
            t_bad_emb,
            {"builder": "vocab_embedding", "dtype": "bf16", "shape": {"tokens": 8, "width": 128}},
            {"torch_npu": t_bad_emb.npu, "device": {"ordinal": 0}, "soc_arch": "A5"},
        )

    # 2. vector_pack_indices propagates real arange failure
    log: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []
    si_mod = types.SimpleNamespace(_pack_sorted_candidates=_GridKernel("_pack_sorted_candidates", log))
    t_bad_vp = _bare_torch(failing_arange=True)
    with pytest.raises(RuntimeError, match="arange_device_error"):
        ops.build_operator_enqueue(
            t_bad_vp,
            {
                "builder": "vector_pack_indices",
                "upstream_abi": "_pack_sorted_candidates",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 2048},
            },
            {
                "torch_npu": t_bad_vp.npu,
                "device": {"ordinal": 0},
                "soc_arch": "A5",
                "extra_modules": {"vllm_ascend.ops.triton.sharded_indexer": si_mod},
            },
        )

    # 3. vector_pack_indices propagates real get_vectorcore_num failure when query is present
    t_ok = _bare_torch()
    bad_triton_utils = types.SimpleNamespace(
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: (_ for _ in ()).throw(RuntimeError("core_query_failed")),
    )
    with pytest.raises(RuntimeError, match="core_query_failed"):
        ops.build_operator_enqueue(
            t_ok,
            {
                "builder": "vector_pack_indices",
                "upstream_abi": "_pack_sorted_candidates",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 2048},
            },
            {
                "torch_npu": t_ok.npu,
                "device": {"ordinal": 0},
                "soc_arch": "A5",
                "extra_modules": {
                    "vllm_ascend.ops.triton.sharded_indexer": si_mod,
                    "vllm_ascend.ops.triton.triton_utils": bad_triton_utils,
                },
            },
        )

    # 4. Absent get_vectorcore_num falls back cleanly to default core count (64),
    #    while present get_vectorcore_num (e.g. 40 cores) clamps grid = (min(rows, cores),).
    log.clear()
    absent_triton_utils = types.SimpleNamespace(init_device_properties_triton=lambda: None)
    ops.build_operator_enqueue(
        t_ok,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "_pack_sorted_candidates",
            "dtype": "bf16",
            "shape": {"tokens": 128, "width": 2048},
        },
        {
            "torch_npu": t_ok.npu,
            "device": {"ordinal": 0},
            "soc_arch": "A5",
            "extra_modules": {
                "vllm_ascend.ops.triton.sharded_indexer": si_mod,
                "vllm_ascend.ops.triton.triton_utils": absent_triton_utils,
            },
        },
    )()
    assert len(log) == 1 and log[0][1] == (64,)

    log.clear()
    cores40_utils = types.SimpleNamespace(
        init_device_properties_triton=lambda: None,
        get_vectorcore_num=lambda: 40,
    )
    ops.build_operator_enqueue(
        t_ok,
        {
            "builder": "vector_pack_indices",
            "upstream_abi": "_pack_sorted_candidates",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 2048},
        },
        {
            "torch_npu": t_ok.npu,
            "device": {"ordinal": 0},
            "soc_arch": "A5",
            "extra_modules": {
                "vllm_ascend.ops.triton.sharded_indexer": si_mod,
                "vllm_ascend.ops.triton.triton_utils": cores40_utils,
            },
        },
    )()
    assert len(log) == 1 and log[0][1] == (40,)
