# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic unit tests for Wave P2b live-silicon bench adapter fixes.

Covers all 3 concrete failure signatures isolated on live Ascend A3 + A5 silicon
plus sibling adapters and runtime bootstrap paths:
  1. ``attn_res_prefix`` (``_C_ascend.attn_res_fwd`` requiring ``block_residual``
     and full BF16 prefix/bank/weight/epsilon ABI).
  2. ``hc_pre`` / ``hc_post`` / ``hc_combine_norm`` / ``engram_ngram_hash``
     (strict ``npu_hc_pre_v2`` / ``v3`` / ``npu_hc_post`` ABIs without subscripting
     plain callables or falling back to 2-arg ``op(x, mix)``, DeepSeek-V4.1
     ``28672 x 1`` factoring, and ``_C_ascend`` lazy bootstrap).
  3. ``rotary_pos_emb`` / ``rotary_embedding`` and all Triton-backed builders
     (idempotent ``init_device_properties_triton()`` before kernel dispatch,
     ``npu_rotary_mul`` / ``npu_apply_rotary_pos_emb`` / ``npu_rotary_embedding``
     / ``rope_forward_triton`` / ``split_qkv_rmsnorm_rope`` / ``fused_gdn_gating``
     / ``muls_add``, plus ``DEV-ZERO-CTX`` guard in ``build_admitted_context``).
"""

from __future__ import annotations

import math
import types
from typing import Any

import pytest
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench import operators_common as oc
from mindie_agent.profiler.bench.operators_common import (
    BenchUnmodeledOperatorError,
    shape_evidence_problem,
)
from mindie_agent.profiler.bench.timing_ring import build_admitted_context
from mindie_agent.profiler.sources.events import ProfilerUsageError


class _FakeTensor:
    """Minimal pure-CPU tensor stub with shape, dtype, device, strides & contiguity."""

    def __init__(
        self,
        dims: tuple[int, ...],
        *,
        dtype: str = "bfloat16",
        device: str = "npu:0",
        values: Any = None,
    ) -> None:
        self.shape = tuple(int(d) for d in dims)
        self.dtype = dtype
        self.device = device
        self.values = values

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def is_contiguous(self) -> bool:
        return True

    def stride(self, dim: int | None = None) -> int | tuple[int, ...]:
        strides: list[int] = []
        acc = 1
        for size in reversed(self.shape):
            strides.append(acc)
            acc *= max(1, size)
        strides.reverse()
        if dim is None:
            return tuple(strides)
        return strides[dim]

    def view(self, *dims: int) -> _FakeTensor:
        return type(self)(tuple(dims), dtype=self.dtype, device=self.device, values=self.values)

    def narrow(self, dim: int, start: int, length: int) -> _FakeTensor:
        out = list(self.shape)
        out[dim] = length
        return _FakeTensor(tuple(out), dtype=self.dtype, device=self.device)

    def contiguous(self) -> _FakeTensor:
        return self

    def fill_(self, _value: Any) -> _FakeTensor:
        return self


class _FakeTorch:
    """Pure-CPU torch stub exercising real builder dispatch without NPU init."""

    bfloat16 = "bfloat16"
    float16 = "float16"
    float32 = "float32"
    int8 = "int8"
    int32 = "int32"
    int64 = "int64"
    uint8 = "uint8"
    bool = "bool"

    def __init__(self, *, npu_ns: Any = None, c_ascend_ns: Any = None, vllm_ns: Any = None) -> None:
        self.npu = npu_ns or types.SimpleNamespace(synchronize=lambda: None)
        self.ops = types.SimpleNamespace(
            npu=self.npu,
            _C_ascend=c_ascend_ns or types.SimpleNamespace(),
            vllm=vllm_ns or types.SimpleNamespace(),
            cann_ops_transformer=types.SimpleNamespace(),
        )

    def _dims(self, args: tuple[Any, ...]) -> tuple[int, ...]:
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return tuple(int(v) for v in args[0])
        return tuple(int(v) for v in args)

    def zeros(self, *shape: Any, dtype: Any = None, device: str = "npu:0") -> _FakeTensor:
        return _FakeTensor(self._dims(shape), dtype=str(dtype or self.bfloat16), device=device)

    def ones(self, *shape: Any, dtype: Any = None, device: str = "npu:0") -> _FakeTensor:
        return _FakeTensor(self._dims(shape), dtype=str(dtype or self.bfloat16), device=device)

    def empty(self, *shape: Any, dtype: Any = None, device: str = "npu:0") -> _FakeTensor:
        return _FakeTensor(self._dims(shape), dtype=str(dtype or self.bfloat16), device=device)

    def tensor(self, data: Any, dtype: Any = None, device: str = "npu:0") -> _FakeTensor:
        if isinstance(data, list) and data and isinstance(data[0], list):
            dims = (len(data), len(data[0]))
        elif isinstance(data, list):
            dims = (len(data),)
        else:
            dims = (1,)
        return _FakeTensor(dims, dtype=str(dtype or self.int64), device=device, values=data)


def _base_ctx(torch_obj: _FakeTorch, extra_modules: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "torch_npu": torch_obj.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "_actual_shape": {},
        **({"extra_modules": extra_modules} if extra_modules is not None else {}),
    }


# ---------------------------------------------------------------------------
# Bug 1: attn_res_prefix (_C_ascend.attn_res_fwd requiring block_residual)
# ---------------------------------------------------------------------------


def _strict_attn_res_fwd_stub(calls: list[dict[str, Any]]):
    """Exact schema & TORCH_CHECK mirror of ``vllm_ascend::attn_res_fwd``."""

    def attn_res_fwd(
        prefix_sum: _FakeTensor,
        addend: _FakeTensor | None,
        block_residual: _FakeTensor,
        proj_weight: _FakeTensor,
        norm_weight: _FakeTensor,
        norm_eps: float,
        num_valid_blocks: int,
        output_norm_weight: _FakeTensor | None = None,
        output_norm_eps: float = 1e-5,
        block_write_idx: int = -1,
        return_materialized: bool = False,
        mix: bool = True,
        optimize_prefill: bool = False,
    ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor]:
        assert isinstance(norm_eps, float) and math.isfinite(norm_eps) and norm_eps > 0.0
        assert prefix_sum.dim() == 2 and block_residual.dim() == 3
        t, h = prefix_sum.shape
        bt, cap, bh = block_residual.shape
        assert bt == t and bh == h
        assert proj_weight.shape == (1, h) and norm_weight.shape == (h,)
        assert 0 <= num_valid_blocks <= cap
        assert block_write_idx == -1 or (num_valid_blocks <= block_write_idx < cap)
        for tensor in (prefix_sum, block_residual, proj_weight, norm_weight):
            assert tensor.dtype == "bfloat16", f"expected bfloat16, got {tensor.dtype}"
            assert tensor.is_contiguous()
        if addend is not None:
            assert addend.shape == prefix_sum.shape and addend.dtype == "bfloat16"
        if output_norm_weight is not None:
            assert output_norm_weight.shape == (h,) and output_norm_weight.dtype == "bfloat16"
            assert output_norm_eps > 0.0
        calls.append(
            {
                "prefix_shape": prefix_sum.shape,
                "addend": addend,
                "block_shape": block_residual.shape,
                "proj_shape": proj_weight.shape,
                "norm_shape": norm_weight.shape,
                "norm_eps": norm_eps,
                "num_valid_blocks": num_valid_blocks,
                "output_norm_weight": output_norm_weight,
                "output_norm_eps": output_norm_eps,
                "block_write_idx": block_write_idx,
                "return_materialized": return_materialized,
                "mix": mix,
                "optimize_prefill": optimize_prefill,
            }
        )
        return (prefix_sum, prefix_sum, prefix_sum)

    return attn_res_fwd


@pytest.mark.parametrize(
    ("case", "exp_prefix", "exp_blocks", "exp_valid"),
    [
        (
            {"builder": "attn_res_prefix", "dtype": "bf16", "shape": {"tokens": 64, "width": 4096}},
            (64, 4096),
            (64, 8, 4096),
            8,
        ),
        (
            {
                "builder": "attn_res_prefix",
                "dtype": "fp16",
                "shape": {"tokens": 32, "width": 7168, "blocks": 6, "num_valid_blocks": 4},
            },
            (32, 7168),
            (32, 6, 7168),
            4,
        ),
        (
            {
                "builder": "attn_res_prefix",
                "dtype": "bf16",
                "shape": {"tokens": 262144, "width": 1, "streams": 4},
            },
            (64, 4096),
            (64, 4, 4096),
            4,
        ),
        (
            {
                "builder": "attn_res_prefix",
                "dtype": "bf16",
                "shape": {"tokens": 7168, "width": 1},
            },
            (1, 7168),
            (1, 8, 7168),
            8,
        ),
        (
            {
                "builder": "attn_res_prefix",
                "dtype": "bf16",
                "shape": {"tokens": 16, "width": 2048, "blocks": 8, "num_valid_blocks": 0},
                "fuse_add": True,
                "with_output_norm": True,
                "return_materialized": True,
                "optimize_prefill": True,
            },
            (16, 2048),
            (16, 8, 2048),
            0,
        ),
    ],
)
def test_attn_res_prefix_passes_exact_c_ascend_block_residual_abi(
    case: dict[str, Any],
    exp_prefix: tuple[int, int],
    exp_blocks: tuple[int, int, int],
    exp_valid: int,
) -> None:
    calls: list[dict[str, Any]] = []
    torch_obj = _FakeTorch(
        c_ascend_ns=types.SimpleNamespace(attn_res_fwd=_strict_attn_res_fwd_stub(calls))
    )
    ctx = _base_ctx(torch_obj)
    step = ops.build_operator_enqueue(torch_obj, case, ctx)
    out = step()
    assert isinstance(out, tuple) and len(out) == 3
    assert len(calls) == 1
    rec = calls[0]
    assert rec["prefix_shape"] == exp_prefix
    assert rec["block_shape"] == exp_blocks
    assert rec["proj_shape"] == (1, exp_prefix[1])
    assert rec["norm_shape"] == (exp_prefix[1],)
    assert rec["num_valid_blocks"] == exp_valid
    assert rec["block_write_idx"] == -1
    assert (rec["addend"] is not None) is bool(case.get("fuse_add"))
    assert (rec["output_norm_weight"] is not None) is bool(case.get("with_output_norm"))
    assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None


def test_attn_res_prefix_explicit_block_write_idx_clamps_valid_and_avoids_aliasing() -> None:
    calls: list[dict[str, Any]] = []
    torch_obj = _FakeTorch(
        c_ascend_ns=types.SimpleNamespace(attn_res_fwd=_strict_attn_res_fwd_stub(calls))
    )
    ctx = _base_ctx(torch_obj)
    case = {
        "builder": "attn_res_prefix",
        "dtype": "bf16",
        "shape": {"tokens": 8, "width": 512, "blocks": 4, "num_valid_blocks": 4},
        "block_write_idx": 2,
    }
    ops.build_operator_enqueue(torch_obj, case, ctx)()
    assert calls[0]["block_write_idx"] == 2
    assert calls[0]["num_valid_blocks"] == 2


def test_attn_res_prefix_writable_block_ring_charges_budget_and_enforces_s0_cap() -> None:
    calls: list[dict[str, Any]] = []
    alloc_shapes: list[tuple[int, ...]] = []

    class _TrackingFakeTorch(_FakeTorch):
        def zeros(self, *shape: Any, dtype: Any = None, device: str = "npu:0") -> _FakeTensor:
            dims = self._dims(shape)
            alloc_shapes.append(dims)
            return super().zeros(*shape, dtype=dtype, device=device)

    torch_obj = _TrackingFakeTorch(
        c_ascend_ns=types.SimpleNamespace(attn_res_fwd=_strict_attn_res_fwd_stub(calls))
    )
    tokens, width, blocks, eb = 16, 512, 8, 2
    prefix_bytes = tokens * width * eb
    block_bytes = tokens * blocks * width * eb
    case = {
        "builder": "attn_res_prefix",
        "dtype": "bf16",
        "shape": {"tokens": tokens, "width": width, "blocks": blocks, "num_valid_blocks": blocks},
        "block_write_idx": 2,
    }

    # Single-slot writable bank charges both prefix_ring and standalone block_ring.
    ctx = _base_ctx(torch_obj)
    ops.build_operator_enqueue(torch_obj, case, ctx)()
    assert ctx["_byte_ledger"]["persistent_bytes"] == prefix_bytes + block_bytes
    assert ctx["_byte_ledger"]["peak_bytes"] == prefix_bytes + block_bytes

    # Multi-slot cold_ring charges all slots of the standalone block_ring.
    cold_case = {**case, "cold_ring": True, "cold_ring_bytes": 3 * (prefix_bytes + block_bytes)}
    cold_ctx = _base_ctx(torch_obj)
    ops.build_operator_enqueue(torch_obj, cold_case, cold_ctx)()
    assert cold_ctx["_byte_ledger"]["persistent_bytes"] == 3 * (prefix_bytes + block_bytes)

    # S0 cap allowing prefix_ring but not writable block_ring must refuse BEFORE allocating block_ring.
    alloc_shapes.clear()
    tight_ctx = _base_ctx(torch_obj)
    tight_ctx["budget"] = {"cap_bytes": prefix_bytes + block_bytes - 1}
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        ops.build_operator_enqueue(torch_obj, case, tight_ctx)
    assert (tokens, blocks, width) not in alloc_shapes


# ---------------------------------------------------------------------------
# Bug 2: hc_pre / hc_post / hc_combine_norm / engram_ngram_hash
# ---------------------------------------------------------------------------


def _strict_npu_hc_pre_v2_stub(calls: list[dict[str, Any]]):
    def npu_hc_pre_v2(
        x: _FakeTensor,
        hc_fn: _FakeTensor,
        hc_scale: _FakeTensor,
        hc_base: _FakeTensor,
        hc_mult: int,
        hc_sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
    ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor]:
        assert x.dim() == 3 and x.dtype == "bfloat16"
        t, mult, d = x.shape
        assert mult == hc_mult == 4
        assert hc_fn.shape == (24, 4 * d) and hc_fn.dtype == "float32"
        assert hc_scale.shape == (3,) and hc_scale.dtype == "float32"
        assert hc_base.shape == (24,) and hc_base.dtype == "float32"
        assert hc_sinkhorn_iters >= 1 and norm_eps > 0.0 and hc_eps > 0.0
        calls.append({"fn": "npu_hc_pre_v2", "x_shape": x.shape, "hc_fn_shape": hc_fn.shape})
        return (
            _FakeTensor((t, d), dtype="bfloat16"),
            _FakeTensor((t, mult), dtype="float32"),
            _FakeTensor((t, mult, mult), dtype="float32"),
        )

    return npu_hc_pre_v2


def _strict_npu_hc_pre_v3_stub(calls: list[dict[str, Any]]):
    def npu_hc_pre_v3(
        x: _FakeTensor,
        hc_fn: _FakeTensor,
        hc_scale: _FakeTensor,
        hc_base: _FakeTensor,
        pre_mix: Any = None,
        *,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
    ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
        assert x.dim() == 3 and x.dtype == "bfloat16"
        t, mult, d = x.shape
        assert mult == hc_mult == 4 and pre_mix is None
        assert hc_fn.shape == (24, 4 * d) and hc_fn.dtype == "float32"
        assert hc_scale.shape == (3,) and hc_base.shape == (24,)
        assert hc_sinkhorn_iters >= 1 and norm_eps > 0.0 and hc_eps > 0.0
        calls.append({"fn": "npu_hc_pre_v3", "x_shape": x.shape})
        return (
            _FakeTensor((t, d), dtype="bfloat16"),
            _FakeTensor((t, mult), dtype="float32"),
            _FakeTensor((t, mult, mult), dtype="float32"),
            _FakeTensor((t, mult), dtype="float32"),
        )

    return npu_hc_pre_v3


def _strict_npu_hc_post_stub(calls: list[dict[str, Any]]):
    def npu_hc_post(
        x: _FakeTensor,
        residual: _FakeTensor,
        post: _FakeTensor,
        comb: _FakeTensor,
    ) -> _FakeTensor:
        assert x.dim() == 3 and residual.dim() == 4
        assert x.dtype in {"bfloat16", "float16", "float32"}
        assert residual.dtype == x.dtype
        b, t, d = x.shape
        rb, rt, s, rd = residual.shape
        assert (rb, rt, rd) == (b, t, d)
        assert post.shape == (b, t, s) and post.dtype == "float32"
        assert comb.shape == (b, t, s, s) and comb.dtype == "float32"
        calls.append({"fn": "npu_hc_post", "x_shape": x.shape, "res_shape": residual.shape, "dtype": x.dtype})
        return residual

    return npu_hc_post


def test_hc_pre_v2_v3_and_override_never_subscript_or_fallback_to_2arg() -> None:
    calls: list[dict[str, Any]] = []
    # Plain Python functions are NOT subscriptable; any op[...] triggers TypeError.
    torch_obj = _FakeTorch(
        c_ascend_ns=types.SimpleNamespace(
            npu_hc_pre_v2=_strict_npu_hc_pre_v2_stub(calls),
            npu_hc_pre_v3=_strict_npu_hc_pre_v3_stub(calls),
        )
    )
    # DeepSeek-V4.1 flattened shape (28672, 1) MUST factor to (1, 4, 7168) not (7, 4, 1024)!
    case_v2 = {"builder": "hc_pre", "dtype": "bf16", "shape": {"tokens": 28672, "width": 1}}
    ctx_v2 = _base_ctx(torch_obj)
    out_v2 = ops.build_operator_enqueue(torch_obj, case_v2, ctx_v2)()
    assert isinstance(out_v2, tuple) and len(out_v2) == 3
    assert calls[-1] == {"fn": "npu_hc_pre_v2", "x_shape": (1, 4, 7168), "hc_fn_shape": (24, 28672)}
    assert shape_evidence_problem(case_v2["shape"], ctx_v2["_actual_shape"]) is None

    # Explicit v3 dispatch when both v2 and v3 exist.
    case_v3 = {"builder": "hc_pre", "op": "npu_hc_pre_v3", "dtype": "bf16", "shape": {"tokens": 8, "width": 6144}}
    out_v3 = ops.build_operator_enqueue(torch_obj, case_v3, _base_ctx(torch_obj))()
    assert isinstance(out_v3, tuple) and len(out_v3) == 4
    assert calls[-1] == {"fn": "npu_hc_pre_v3", "x_shape": (8, 4, 6144)}

    # Custom op_overrides["hc_pre"] plain function still receives the full 8-arg v2 ABI (not 2-arg).
    override_calls: list[dict[str, Any]] = []
    ov_ctx = _base_ctx(torch_obj)
    ov_ctx["op_overrides"] = {"hc_pre": _strict_npu_hc_pre_v2_stub(override_calls)}
    ops.build_operator_enqueue(torch_obj, {"builder": "hc_pre", "dtype": None, "shape": {"tokens": 4, "width": 128}}, ov_ctx)()
    assert len(override_calls) == 1 and override_calls[0]["x_shape"] == (4, 4, 128)


def test_hc_post_strict_4arg_abi_and_non_float_dtype_coercion() -> None:
    calls: list[dict[str, Any]] = []
    torch_obj = _FakeTorch(
        c_ascend_ns=types.SimpleNamespace(npu_hc_post=_strict_npu_hc_post_stub(calls))
    )
    for case, exp_x, exp_res, exp_dt in (
        (
            {"builder": "hc_post", "dtype": "bf16", "shape": {"tokens": 28672, "width": 1, "streams": 4}},
            (1, 1, 7168),
            (1, 1, 4, 7168),
            "bfloat16",
        ),
        (
            {"builder": "hc_post", "dtype": "int8", "shape": {"tokens": 16, "width": 256, "streams": 4}},
            (1, 16, 256),
            (1, 16, 4, 256),
            "bfloat16",
        ),
        (
            {"builder": "hc_post", "dtype": "fp32", "shape": {"tokens": 8, "width": 128, "streams": 2}},
            (1, 8, 128),
            (1, 8, 2, 128),
            "float32",
        ),
    ):
        ctx = _base_ctx(torch_obj)
        out = ops.build_operator_enqueue(torch_obj, case, ctx)()
        assert isinstance(out, _FakeTensor)
        assert calls[-1] == {"fn": "npu_hc_post", "x_shape": exp_x, "res_shape": exp_res, "dtype": exp_dt}
        assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None


def test_hc_combine_norm_6arg_abi_and_raw_triton_kernel_refusal() -> None:
    triton_state = {"inited": False}

    def init_props() -> None:
        triton_state["inited"] = True

    calls: list[tuple[Any, ...]] = []

    def hc_combine_norm(
        residual: _FakeTensor,
        block_output: _FakeTensor,
        injection_logits: Any,
        norm_weight: _FakeTensor,
        eps: float,
        hc_count: int,
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert triton_state["inited"], "Device properties not initialized. Please call init_device_properties_triton() first."
        assert injection_logits is None
        assert residual.shape[0] == block_output.shape[0]
        assert residual.shape[1] == block_output.shape[1] * hc_count
        assert norm_weight.shape == (block_output.shape[1],)
        assert eps > 0.0
        calls.append((residual.shape, block_output.shape, hc_count))
        return residual, block_output

    torch_obj = _FakeTorch()
    ctx = _base_ctx(
        torch_obj,
        extra_modules={
            "vllm_ascend.ops.triton.triton_utils": types.SimpleNamespace(
                init_device_properties_triton=init_props
            ),
            "vllm_ascend.ops.triton.qwen4_exp.hc": types.SimpleNamespace(
                hc_combine_norm=hc_combine_norm
            ),
        },
    )
    case = {"builder": "hc_combine_norm", "dtype": "bf16", "shape": {"tokens": 16, "width": 2048, "streams": 4}}
    ops.build_operator_enqueue(torch_obj, case, ctx)()
    assert calls == [((16, 2048), (16, 512), 4)]
    assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None

    # Raw _hc_combine_norm_kernel must raise BenchUnmodeledOperatorError instead of crashing.
    bad_ctx = _base_ctx(
        torch_obj,
        extra_modules={
            "vllm_ascend.ops.triton.triton_utils": types.SimpleNamespace(
                init_device_properties_triton=init_props
            ),
            "vllm_ascend.ops.triton.qwen4_exp.hc": types.SimpleNamespace(
                _hc_combine_norm_kernel=lambda *a, **k: None
            ),
        },
    )
    with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
        ops.build_operator_enqueue(torch_obj, case, bad_ctx)
    assert exc_info.value.payload["reason"] == "triton_jit_kernel_wrapper_required"


def test_engram_ngram_hash_rejects_non_subscriptable_function_cleanly() -> None:
    torch_obj = _FakeTorch()

    def _plain_hash_ids_kernel(*_a: Any, **_k: Any) -> None:
        return None

    _plain_hash_ids_kernel.__name__ = "_hash_ids_kernel"
    ctx = _base_ctx(
        torch_obj,
        extra_modules={
            "vllm_ascend.ops.triton.engram_hash": types.SimpleNamespace(
                _hash_ids_kernel=_plain_hash_ids_kernel
            ),
        },
    )
    case = {"builder": "engram_ngram_hash", "dtype": "fp32", "shape": {"tokens": 32, "width": 24}}
    with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
        ops.build_operator_enqueue(torch_obj, case, ctx)
    assert exc_info.value.payload["reason"] == "triton_jit_kernel_not_subscriptable"


def test_require_kernel_lazy_bootstraps_vllm_ascend_custom_ops() -> None:
    calls: list[dict[str, Any]] = []
    c_ascend_ns = types.SimpleNamespace()
    torch_obj = _FakeTorch(c_ascend_ns=c_ascend_ns)
    booted = {"count": 0}

    def bootstrap_custom_op_env() -> None:
        booted["count"] += 1
        c_ascend_ns.attn_res_fwd = _strict_attn_res_fwd_stub(calls)

    ctx = _base_ctx(
        torch_obj,
        extra_modules={
            "vllm_ascend.utils": types.SimpleNamespace(bootstrap_custom_op_env=bootstrap_custom_op_env),
        },
    )
    case = {"builder": "attn_res_prefix", "dtype": "bf16", "shape": {"tokens": 4, "width": 256}}
    ops.build_operator_enqueue(torch_obj, case, ctx)()
    assert booted["count"] >= 1
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Bug 3: rotary_pos_emb / rotary_embedding & global Triton device-props init
# ---------------------------------------------------------------------------


def _make_stateful_triton_utils():
    state = {"initialized": False, "init_calls": 0}

    def init_device_properties_triton() -> None:
        state["initialized"] = True
        state["init_calls"] += 1

    def get_vectorcore_num() -> int:
        assert state["initialized"], (
            "Device properties not initialized. Please call init_device_properties_triton() first."
        )
        return 48

    mod = types.SimpleNamespace(
        init_device_properties_triton=init_device_properties_triton,
        get_vectorcore_num=get_vectorcore_num,
    )
    return state, mod


def test_rotary_pos_emb_alias_and_all_four_rope_abis_init_triton_properties() -> None:
    assert ops.resolve_builder({"op": "rotary_pos_emb"}) == "rotary_embedding"
    assert ops.resolve_builder({"op": "npu_rotary_mul"}) == "rotary_embedding"

    # 1) CANN npu_rotary_mul (3-arg)
    state, triton_mod = _make_stateful_triton_utils()
    seen: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def npu_rotary_mul(q: _FakeTensor, cos: _FakeTensor, sin: _FakeTensor) -> _FakeTensor:
        seen.append(("npu_rotary_mul", (q.shape, cos.shape, sin.shape), {}))
        return q

    def npu_apply_rotary_pos_emb(
        q: _FakeTensor, k: _FakeTensor, cos: _FakeTensor, sin: _FakeTensor
    ) -> tuple[_FakeTensor, _FakeTensor]:
        seen.append(("npu_apply_rotary_pos_emb", (q.shape, k.shape, cos.shape, sin.shape), {}))
        return q, k

    def npu_rotary_embedding(
        positions: _FakeTensor,
        q: _FakeTensor,
        k: _FakeTensor,
        cos_sin_cache: _FakeTensor,
        head_size: int,
        rotary_dim: int,
        is_neox_style: bool,
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert triton_mod.get_vectorcore_num() == 48
        seen.append(
            (
                "npu_rotary_embedding",
                (positions.shape, q.shape, k.shape, cos_sin_cache.shape, head_size, rotary_dim, is_neox_style),
                {},
            )
        )
        return q, k

    def rope_forward_triton(
        q: _FakeTensor,
        k: _FakeTensor,
        *,
        cos_sin_cache: _FakeTensor,
        positions: _FakeTensor,
        rope_dim: int,
        is_neox_style: bool,
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert triton_mod.get_vectorcore_num() == 48
        seen.append(
            (
                "rope_forward_triton",
                (q.shape, k.shape, cos_sin_cache.shape, positions.shape),
                {"rope_dim": rope_dim, "is_neox_style": is_neox_style},
            )
        )
        return q, k

    torch_obj = _FakeTorch(
        npu_ns=types.SimpleNamespace(
            synchronize=lambda: None,
            npu_rotary_mul=npu_rotary_mul,
            npu_apply_rotary_pos_emb=npu_apply_rotary_pos_emb,
        ),
        vllm_ns=types.SimpleNamespace(npu_rotary_embedding=npu_rotary_embedding),
    )
    extra_mods = {
        "vllm_ascend.ops.triton.triton_utils": triton_mod,
        "vllm_ascend.ops.triton.rope": types.SimpleNamespace(rope_forward_triton=rope_forward_triton),
    }

    shape = {"tokens": 16, "heads": 8, "kv_heads": 2, "head_dim": 128}
    # Default rotary_pos_emb dispatches to CANN npu_rotary_mul (3-arg)
    ctx1 = _base_ctx(torch_obj, extra_modules=extra_mods)
    ops.build_operator_enqueue(torch_obj, {"op": "rotary_pos_emb", "dtype": "bf16", "shape": shape}, ctx1)()
    assert seen[-1][0] == "npu_rotary_mul"
    assert seen[-1][1] == ((1, 16, 8, 128), (1, 16, 1, 128), (1, 16, 1, 128))
    assert shape_evidence_problem(shape, ctx1["_actual_shape"]) is None

    # Explicit npu_apply_rotary_pos_emb dispatches 4-arg (q, k, cos, sin)
    ops.build_operator_enqueue(
        torch_obj, {"op": "npu_apply_rotary_pos_emb", "builder": "rotary_embedding", "dtype": "bf16", "shape": shape},
        _base_ctx(torch_obj, extra_modules=extra_mods),
    )()
    assert seen[-1][0] == "npu_apply_rotary_pos_emb"
    assert seen[-1][1] == ((1, 16, 8, 128), (1, 16, 2, 128), (1, 16, 1, 128), (1, 16, 1, 128))

    # Triton-backed torch.ops.vllm.npu_rotary_embedding initializes Triton props BEFORE dispatch
    state["initialized"] = False
    ops.build_operator_enqueue(
        torch_obj, {"op": "npu_rotary_embedding", "builder": "rotary_embedding", "dtype": "bf16", "shape": shape},
        _base_ctx(torch_obj, extra_modules=extra_mods),
    )()
    assert state["initialized"] is True
    assert seen[-1] == (
        "npu_rotary_embedding",
        ((16,), (16, 1024), (16, 256), (16, 128), 128, 128, True),
        {},
    )

    # Triton-backed rope_forward_triton initializes Triton props BEFORE dispatch
    state["initialized"] = False
    ops.build_operator_enqueue(
        torch_obj, {"op": "rope_forward_triton", "builder": "rotary_embedding", "dtype": "bf16", "shape": shape},
        _base_ctx(torch_obj, extra_modules=extra_mods),
    )()
    assert state["initialized"] is True
    assert seen[-1] == (
        "rope_forward_triton",
        ((16, 8, 128), (16, 2, 128), (16, 128), (16,)),
        {"rope_dim": 128, "is_neox_style": True},
    )


@pytest.mark.parametrize(
    ("req_op", "expected_q_shape"),
    [
        ("npu_rotary_embedding", (16, 1024)),
        ("rope_forward_triton", (16, 8, 128)),
    ],
)
def test_rotary_embedding_triton_and_vllm_branches_bind_and_validate_upstream_query(
    req_op: str,
    expected_q_shape: tuple[int, ...],
) -> None:
    class _ReshapeFakeTensor(_FakeTensor):
        def reshape(self, *dims: int) -> _ReshapeFakeTensor:
            return _ReshapeFakeTensor(tuple(dims), dtype=self.dtype, device=self.device, values=self.values)

    _, triton_mod = _make_stateful_triton_utils()
    received: list[_FakeTensor] = []

    def npu_rotary_embedding(
        positions: _FakeTensor,
        q: _FakeTensor,
        k: _FakeTensor,
        cos_sin_cache: _FakeTensor,
        head_size: int,
        rotary_dim: int,
        is_neox_style: bool,
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert positions.shape == (16,) and cos_sin_cache.shape == (16, 128)
        assert head_size == 128 and rotary_dim == 128 and is_neox_style is True
        received.append(q)
        return q, k

    def rope_forward_triton(
        q: _FakeTensor,
        k: _FakeTensor,
        *,
        cos_sin_cache: _FakeTensor,
        positions: _FakeTensor,
        rope_dim: int,
        is_neox_style: bool,
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert positions.shape == (16,) and cos_sin_cache.shape == (16, 128)
        assert rope_dim == 128 and is_neox_style is True
        received.append(q)
        return q, k

    torch_obj = _FakeTorch(
        vllm_ns=types.SimpleNamespace(npu_rotary_embedding=npu_rotary_embedding),
    )
    extra_mods = {
        "vllm_ascend.ops.triton.triton_utils": triton_mod,
        "vllm_ascend.ops.triton.rope": types.SimpleNamespace(rope_forward_triton=rope_forward_triton),
    }
    case = {
        "op": req_op,
        "builder": "rotary_embedding",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 8, "kv_heads": 2, "head_dim": 128},
    }
    # 1) Static _node_inputs passed in context binds compatible upstream tensors via .view & .reshape.
    for tensor_cls, tag_prefix in ((_FakeTensor, "view"), (_ReshapeFakeTensor, "reshape")):
        for src_shape in ((16, 1024), (16, 8, 128), (1, 16, 8, 128)):
            tag = f"{tag_prefix}:{src_shape}"
            ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
            ctx["_node_inputs"] = [tensor_cls(src_shape, dtype="bfloat16", values=tag)]
            ops.build_operator_enqueue(torch_obj, case, ctx)()
            assert received[-1].shape == expected_q_shape
            assert received[-1].values == tag

    # 2) Dynamic _live_inputs rebinds cleanly across cached-builder invocations (subgraph_runtime path).
    live_inputs: dict[str, Any] = {"tensors": ()}
    live_ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
    live_ctx["_live_inputs"] = live_inputs
    cached_step = ops.build_operator_enqueue(torch_obj, case, live_ctx)
    live_inputs["tensors"] = (_FakeTensor((16, 1024), dtype="bfloat16", values="live:1"),)
    cached_step()
    assert received[-1].shape == expected_q_shape and received[-1].values == "live:1"
    live_inputs["tensors"] = (_ReshapeFakeTensor((1, 16, 8, 128), dtype="bfloat16", values="live:2"),)
    cached_step()
    assert received[-1].shape == expected_q_shape and received[-1].values == "live:2"

    before_reject = len(received)
    # 3) Incompatible upstream shape fails closed with bench_rotary_query_shape_mismatch.
    bad_shape_ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
    bad_shape_ctx["_node_inputs"] = [_FakeTensor((16, 512), dtype="bfloat16", values="bad-shape")]
    with pytest.raises(ProfilerUsageError, match="^bench_rotary_query_shape_mismatch$"):
        ops.build_operator_enqueue(torch_obj, case, bad_shape_ctx)()
    # 4) Incompatible upstream dtype also fails closed.
    bad_dtype_ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
    bad_dtype_ctx["_node_inputs"] = [_FakeTensor((16, 1024), dtype="float32", values="bad-dtype")]
    with pytest.raises(ProfilerUsageError, match="^bench_rotary_query_shape_mismatch$"):
        ops.build_operator_enqueue(torch_obj, case, bad_dtype_ctx)()
    # 5) Multiple upstream inputs fail closed with count mismatch.
    bad_count_ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
    bad_count_ctx["_node_inputs"] = [
        _FakeTensor((16, 1024), dtype="bfloat16"),
        _FakeTensor((16, 1024), dtype="bfloat16"),
    ]
    with pytest.raises(ProfilerUsageError, match="^bench_rotary_query_count_mismatch$"):
        ops.build_operator_enqueue(torch_obj, case, bad_count_ctx)()
    assert len(received) == before_reject


def test_triton_backed_builders_init_device_properties_before_kernel_dispatch() -> None:
    state, triton_mod = _make_stateful_triton_utils()
    seen: list[str] = []

    def split_qkv_rmsnorm_rope_impl(*args: Any) -> Any:
        assert triton_mod.get_vectorcore_num() == 48
        seen.append("split_qkv_rmsnorm_rope_impl")
        return args[0]

    def fused_gdn_gating_patch(*args: Any) -> Any:
        assert triton_mod.get_vectorcore_num() == 48
        seen.append("fused_gdn_gating_patch")
        return args[1]

    def muls_add(x: _FakeTensor, y: _FakeTensor, scale: float) -> _FakeTensor:
        assert triton_mod.get_vectorcore_num() == 48
        assert isinstance(scale, float)
        assert x.shape == y.shape
        seen.append("muls_add")
        return x

    def npu_muls_add(a: _FakeTensor, b: _FakeTensor, c: _FakeTensor) -> _FakeTensor:
        assert a.shape == b.shape == c.shape
        seen.append("npu_muls_add")
        return a

    torch_obj = _FakeTorch(vllm_ns=types.SimpleNamespace(muls_add=muls_add))
    extra_mods = {
        "vllm_ascend.ops.triton.triton_utils": triton_mod,
        "vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope": types.SimpleNamespace(
            split_qkv_rmsnorm_rope_impl=split_qkv_rmsnorm_rope_impl
        ),
        "vllm_ascend.ops.triton.fused_gdn_gating": types.SimpleNamespace(
            fused_gdn_gating_patch=fused_gdn_gating_patch
        ),
        "vllm_ascend.ops.triton.muls_add": types.SimpleNamespace(muls_add_triton=muls_add),
    }

    for case in (
        {"builder": "split_qkv_rmsnorm_rope", "dtype": "bf16", "shape": {"tokens": 16, "width": 768}},
        {"builder": "fused_gdn_gating", "dtype": "bf16", "shape": {"tokens": 32, "width": 32}},
        {"builder": "muls_add", "dtype": "bf16", "shape": {"tokens": 16, "width": 256}},
    ):
        state["initialized"] = False
        ctx = _base_ctx(torch_obj, extra_modules=extra_mods)
        ops.build_operator_enqueue(torch_obj, case, ctx)()
        assert state["initialized"] is True, case
        assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None
    assert seen == ["split_qkv_rmsnorm_rope_impl", "fused_gdn_gating_patch", "muls_add"]

    # Sibling npu_muls_add keeps 3-tensor call signature.
    torch_npu_only = _FakeTorch(
        npu_ns=types.SimpleNamespace(synchronize=lambda: None, npu_muls_add=npu_muls_add)
    )
    ops.build_operator_enqueue(
        torch_npu_only,
        {"builder": "muls_add", "dtype": "bf16", "shape": {"tokens": 8, "width": 64}},
        _base_ctx(torch_npu_only),
    )()
    assert seen[-1] == "npu_muls_add"


def test_build_admitted_context_inits_triton_on_live_npu_and_skips_cpu_smoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _FakeRuntime:
        source = "fake_npu"

        def __init__(self, _torch: Any, *, allow_cpu_smoke: bool = False) -> None:
            self.allow_cpu_smoke = allow_cpu_smoke

        def require_device_timing(self) -> None:
            return None

    class _FakeProtocol:
        def __init__(self, runtime: Any) -> None:
            self.runtime = runtime

    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.bind_device',
        lambda **_kw: {"device": "npu:0", "ordinal": 0},
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.ensure_vllm_ascend_custom_ops',
        lambda _torch, _ctx: calls.append("custom_ops") or True,
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.ensure_triton_device_properties',
        lambda _torch, _ctx: calls.append("triton_props") or True,
    )
    torch_obj = _FakeTorch()
    # DEV-ZERO-CTX: allow_cpu_smoke=True must NOT trigger NPU custom-op or Triton init.
    build_admitted_context(
        _FakeRuntime,
        _FakeProtocol,
        torch=torch_obj,
        free_bytes=8 * 1024 * 1024 * 1024,
        lock=False,
        allow_cpu_smoke=True,
    )
    assert calls == []

    # Live NPU context admission initializes both custom ops and Triton device properties.
    build_admitted_context(
        _FakeRuntime,
        _FakeProtocol,
        torch=torch_obj,
        free_bytes=8 * 1024 * 1024 * 1024,
        lock=False,
        allow_cpu_smoke=False,
    )
    assert calls == ["custom_ops", "triton_props"]
    assert oc.ensure_triton_device_properties(torch_obj, {"allow_cpu_smoke": True}) is False


def test_bootstrap_custom_op_env_runs_before_torch_npu_import_and_bind_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Blocker-3: ASCEND_CUSTOM_OPP_PATH bootstrap MUST run BEFORE import torch_npu & bind_device (aclInit)."""
    import argparse
    import builtins
    import importlib.util
    import os

    from mindie_agent.profiler.bench import abi as bench_abi
    from mindie_agent.profiler.bench import campaign_runner

    # 1. bootstrap_vllm_ascend_custom_op_env passes include_vendor_lib=True and honors allow_cpu_smoke=True.
    vendor_flags: list[bool] = []

    def _boot(*, include_vendor_lib: bool = False) -> None:
        vendor_flags.append(bool(include_vendor_lib))

    fake_utils = types.SimpleNamespace(bootstrap_custom_op_env=_boot)
    assert oc.bootstrap_vllm_ascend_custom_op_env(
        allow_cpu_smoke=True, extra_modules={"vllm_ascend.utils": fake_utils}
    ) is False
    assert vendor_flags == []
    assert oc.bootstrap_vllm_ascend_custom_op_env(
        allow_cpu_smoke=False, extra_modules={"vllm_ascend.utils": fake_utils}
    ) is True
    assert vendor_flags == [True]

    # 1b. Pure-stdlib find_spec path sets ASCEND_CUSTOM_OPP_PATH & LD_LIBRARY_PATH WITHOUT importing torch_npu!
    fake_pkg = tmp_path / "vllm_ascend"
    vendor_dir = fake_pkg / "_cann_ops_custom" / "vendors" / "custom_transformer"
    vendor_lib = vendor_dir / "op_api" / "lib"
    vendor_lib.mkdir(parents=True)
    monkeypatch.setattr(oc, "_VLLM_ASCEND_ENV_BOOTSTRAPPED", False)
    monkeypatch.delenv("ASCEND_CUSTOM_OPP_PATH", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    fake_spec = types.SimpleNamespace(
        origin=str(fake_pkg / "__init__.py"),
        submodule_search_locations=[str(fake_pkg)],
    )
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: fake_spec if name == "vllm_ascend" else None,
    )
    monkeypatch.delitem(oc.sys.modules, "vllm_ascend.utils", raising=False)
    assert oc.bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False) is True
    assert str(vendor_dir) in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    assert str(vendor_lib) in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    assert "vllm_ascend.utils" not in oc.sys.modules

    # 2. build_admitted_context runs bootstrap_vllm_ascend_custom_op_env & custom_ops strictly BEFORE bind_device!
    events: list[str] = []

    class _FakeRuntime:
        source = "fake_npu"

        def __init__(self, _torch: Any, *, allow_cpu_smoke: bool = False) -> None:
            self.allow_cpu_smoke = allow_cpu_smoke

        def require_device_timing(self) -> None:
            return None

    class _FakeProtocol:
        def __init__(self, runtime: Any) -> None:
            self.runtime = runtime

    fake_torch_mod = types.ModuleType("torch")
    fake_npu_mod = types.ModuleType("torch_npu")
    fake_torch_mod.npu = fake_npu_mod  # type: ignore[attr-defined]
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.bootstrap_vllm_ascend_custom_op_env',
        lambda *, allow_cpu_smoke=False: events.append(f"env_boot:{allow_cpu_smoke}") or True,
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.ensure_vllm_ascend_custom_ops',
        lambda _torch, _ctx: events.append("custom_ops") or True,
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.bind_device',
        lambda **_kw: events.append("bind_device") or {"device": "npu:0", "ordinal": 0},
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.timing_ring.ensure_triton_device_properties',
        lambda _torch, _ctx: events.append("triton_props") or True,
    )
    # DEV-ZERO-CTX: allow_cpu_smoke=True skips all custom-op / Triton init.
    build_admitted_context(
        _FakeRuntime,
        _FakeProtocol,
        torch=fake_torch_mod,
        torch_npu=fake_npu_mod,
        free_bytes=8 * 1024 * 1024 * 1024,
        lock=False,
        allow_cpu_smoke=True,
    )
    assert events == ["bind_device"]

    # Live NPU: env_boot -> custom_ops -> bind_device (aclInit) -> triton_props!
    events.clear()
    build_admitted_context(
        _FakeRuntime,
        _FakeProtocol,
        torch=fake_torch_mod,
        torch_npu=fake_npu_mod,
        free_bytes=8 * 1024 * 1024 * 1024,
        lock=False,
        allow_cpu_smoke=False,
    )
    assert events == ["env_boot:False", "custom_ops", "bind_device", "triton_props"]

    # 3. campaign_runner._execute_cli_plan runs bootstrap_vllm_ascend_custom_op_env BEFORE import torch_npu.
    cli_order: list[str] = []
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "torch_npu"}:
            cli_order.append(f"import:{name}")
            raise ImportError(f"blocked {name} in test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(
        'mindie_agent.profiler.bench.campaign_runner.bootstrap_vllm_ascend_custom_op_env',
        lambda *, allow_cpu_smoke=False: cli_order.append(f"env_boot:{allow_cpu_smoke}") or True,
    )
    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    plan_for_bootstrap = campaign_runner.normalize_plan({
        "schema": campaign_runner.PLAN_V1_SCHEMA, "plan_id": "p", "sku": "Ascend950DT_9582",
        "cases": [{"nodes": [{"node_id": "n0", "builder": "vector_add", "shape": {"tokens": 1, "width": 8}}]}],
    })
    rc_live = campaign_runner._execute_cli_plan(
        plan_for_bootstrap,
        argparse.Namespace(stage="auto", dry_run=False, campaign_dir=None, allow_cpu_smoke=False, output=None),
    )
    assert rc_live == campaign_runner._EXIT_UNAVAIL
    assert cli_order[0] == "env_boot:False"
    assert cli_order[1] == "import:torch"

    # DEV-ZERO-CTX: allow_cpu_smoke=True skips env_boot before import torch.
    cli_order.clear()
    rc_smoke = campaign_runner._execute_cli_plan(
        plan_for_bootstrap,
        argparse.Namespace(stage="auto", dry_run=False, campaign_dir=None, allow_cpu_smoke=True, output=None),
    )
    assert rc_smoke == campaign_runner._EXIT_UNAVAIL
    assert cli_order == ["import:torch"]
    monkeypatch.setattr(builtins, "__import__", real_import)

    # 4. abi._load_torch runs bootstrap_vllm_ascend_custom_op_env BEFORE importing torch / torch_npu.
    abi_order: list[str] = []
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.operators_common.bootstrap_vllm_ascend_custom_op_env',
        lambda *, allow_cpu_smoke=False: abi_order.append(f"env_boot:{allow_cpu_smoke}") or True,
    )
    monkeypatch.setattr(
        'mindie_agent.profiler.bench.abi.importlib.import_module',
        lambda name: abi_order.append(f"import:{name}") or types.ModuleType(name),
    )
    bench_abi._load_torch()
    assert abi_order == ["env_boot:False", "import:torch", "import:torch_npu", "import:torch.distributed"]
