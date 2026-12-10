# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Profiler benchmark adapter contracts exercised against real runtimes."""

from __future__ import annotations

import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench import operators_common as oc
from mindie_agent.profiler.bench.operators_common import (
    BenchUnmodeledOperatorError,
    shape_evidence_problem,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError


@pytest.fixture(scope="module")
def compile_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("a5-compiler-cache")


@pytest.fixture
def npu(monkeypatch, compile_cache):
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    visible_live_phy_ids(min_count=1)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(compile_cache / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(compile_cache / "inductor"))
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(compile_cache / "vllm"))
    oc.bootstrap_vllm_ascend_custom_op_env()
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")
    torch.npu.set_device(0)
    yield torch, torch_npu
    torch.npu.synchronize()


def _context(npu, **overrides):
    torch, torch_npu = npu
    return {
        "torch": torch,
        "torch_npu": torch_npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "_actual_shape": {},
        **overrides,
    }


@contextmanager
def _observe(*names):
    """Read arguments from live Python and Torch dispatcher frames."""
    calls = []

    def record(frame, event, _arg):
        if event != "call":
            return
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
        if module == "torch._ops" and name == "__call__":
            packet = frame.f_locals["self"]
            name = packet.__name__
        elif not module.startswith(("torch_npu", "vllm_ascend", "mindie_agent.profiler")):
            return
        if name in names:
            calls.append((name, frame.f_locals.copy()))

    previous = sys.getprofile()
    sys.setprofile(record)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


def _run(npu, case, **overrides):
    torch, _ = npu
    ctx = _context(npu, **overrides)
    result = ops.build_operator_enqueue(torch, case, ctx)()
    torch.npu.synchronize()
    return result, ctx


def _assert_npu_tensor(tensor, shape, dtype):
    assert tuple(tensor.shape) == shape
    assert tensor.dtype == dtype
    assert str(tensor.device) == "npu:0"
    assert tensor.is_contiguous()


@pytest.mark.live_npu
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
    npu, case: dict[str, Any], exp_prefix, exp_blocks, exp_valid,
):
    torch, _ = npu
    with _observe("attn_res_fwd") as calls:
        out, ctx = _run(npu, case)
    assert isinstance(out, tuple) and len(out) == 3
    assert [name for name, _ in calls] == ["attn_res_fwd"]
    record = calls[0][1]
    prefix, addend, bank, proj, norm, eps, valid = record["args"]
    kwargs = record["kwargs"]
    _assert_npu_tensor(prefix, exp_prefix, torch.bfloat16)
    _assert_npu_tensor(bank, exp_blocks, torch.bfloat16)
    _assert_npu_tensor(proj, (1, exp_prefix[1]), torch.bfloat16)
    _assert_npu_tensor(norm, (exp_prefix[1],), torch.bfloat16)
    assert isinstance(eps, float) and math.isfinite(eps) and eps > 0
    assert valid == exp_valid
    assert kwargs["block_write_idx"] == -1
    assert kwargs["return_materialized"] is bool(case.get("return_materialized"))
    assert kwargs["optimize_prefill"] is bool(case.get("optimize_prefill"))
    assert kwargs["mix"] is True
    assert (addend is not None) is bool(case.get("fuse_add"))
    if case.get("fuse_add"):
        _assert_npu_tensor(addend, exp_prefix, torch.bfloat16)
    assert (kwargs["output_norm_weight"] is not None) is bool(case.get("with_output_norm"))
    if case.get("with_output_norm"):
        _assert_npu_tensor(kwargs["output_norm_weight"], (exp_prefix[1],), torch.bfloat16)
        assert kwargs["output_norm_eps"] > 0
    assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None


@pytest.mark.live_npu
def test_attn_res_prefix_explicit_block_write_idx_clamps_valid_and_avoids_aliasing(npu):
    case = {
        "builder": "attn_res_prefix", "dtype": "bf16",
        "shape": {"tokens": 8, "width": 512, "blocks": 4, "num_valid_blocks": 4},
        "block_write_idx": 2,
    }
    with _observe("attn_res_fwd") as calls:
        _, ctx = _run(npu, case)
    record = calls[0][1]
    assert record["kwargs"]["block_write_idx"] == 2
    assert record["args"][6] == 2
    assert ctx["_actual_shape"]["num_valid_blocks"] == 2
    prefix, _, bank, *_ = record["args"]
    assert bank.untyped_storage().data_ptr() != prefix.untyped_storage().data_ptr()


@pytest.mark.live_npu
def test_attn_res_prefix_writable_block_ring_charges_budget_and_enforces_s0_cap(npu):
    torch, _ = npu
    tokens, width, blocks, eb = 16, 512, 8, 2
    prefix_bytes = tokens * width * eb
    block_bytes = tokens * blocks * width * eb
    case = {
        "builder": "attn_res_prefix", "dtype": "bf16",
        "shape": {"tokens": tokens, "width": width, "blocks": blocks, "num_valid_blocks": blocks},
        "block_write_idx": 2,
    }
    _, ctx = _run(npu, case)
    assert ctx["_byte_ledger"]["persistent_bytes"] == prefix_bytes + block_bytes
    assert ctx["_byte_ledger"]["peak_bytes"] == prefix_bytes + block_bytes

    cold_case = {**case, "cold_ring": True, "cold_ring_bytes": 3 * (prefix_bytes + block_bytes)}
    cold_ctx = _context(npu)
    step = ops.build_operator_enqueue(torch, cold_case, cold_ctx)
    with _observe("attn_res_fwd") as calls:
        for _ in range(4):
            step()
        torch.npu.synchronize()
    assert cold_ctx["_byte_ledger"]["persistent_bytes"] == 3 * (prefix_bytes + block_bytes)
    bank_addresses = [record["args"][2].data_ptr() for _, record in calls]
    assert len(set(bank_addresses[:3])) == 3
    assert bank_addresses[0] == bank_addresses[3]

    ledger = {"persistent_bytes": 0, "peak_bytes": 0}
    tight_ctx = _context(npu, budget={"cap_bytes": prefix_bytes + block_bytes - 1},
                         _byte_ledger=ledger)
    with _observe("zeros") as allocations, pytest.raises(
        ProfilerUsageError, match="bench_vram_budget_exceeded"
    ):
        ops.build_operator_enqueue(torch, case, tight_ctx)
    assert [record["dims"] for _, record in allocations] == [(tokens, width)]
    assert tight_ctx["_byte_ledger"]["persistent_bytes"] == prefix_bytes


def _assert_hc_pre_operands(torch, args, rows, width):
    x, weights, scale, base, *_ = args
    _assert_npu_tensor(x, (rows, 4, width), torch.bfloat16)
    _assert_npu_tensor(weights, (24, 4 * width), torch.float32)
    _assert_npu_tensor(scale, (3,), torch.float32)
    _assert_npu_tensor(base, (24,), torch.float32)
    assert torch.count_nonzero(x).item() == 0
    assert torch.count_nonzero(weights).item() == 0
    assert torch.count_nonzero(base).item() == 0
    assert torch.all(scale == 1).item()


@pytest.mark.live_npu
def test_hc_pre_v2_v3_and_override_never_subscript_or_fallback_to_2arg(npu):
    torch, _ = npu
    case_v2 = {"builder": "hc_pre", "dtype": "bf16", "shape": {"tokens": 28672, "width": 1}}
    with _observe("npu_hc_pre_v2", "npu_hc_pre_v3") as calls:
        out_v2, ctx = _run(npu, case_v2)
    assert isinstance(out_v2, tuple) and len(out_v2) == 3
    assert [name for name, _ in calls] == ["npu_hc_pre_v2"]
    args = calls[0][1]["args"]
    _assert_hc_pre_operands(torch, args, 1, 7168)
    mult, iters, norm_eps, hc_eps = args[4:]
    assert mult == 4
    assert iters >= 1
    assert norm_eps > 0 and hc_eps > 0
    assert shape_evidence_problem(case_v2["shape"], ctx["_actual_shape"]) is None

    case_v3 = {"builder": "hc_pre", "op": "npu_hc_pre_v3", "dtype": "bf16",
               "shape": {"tokens": 8, "width": 6144}}
    with _observe("npu_hc_pre_v2", "npu_hc_pre_v3") as calls:
        out_v3, _ = _run(npu, case_v3)
    assert isinstance(out_v3, tuple) and len(out_v3) == 4
    assert [name for name, _ in calls] == ["npu_hc_pre_v3"]
    record = calls[0][1]
    _assert_hc_pre_operands(torch, record["args"], 8, 6144)
    assert record["args"][4:] == (None,)
    assert record["kwargs"]["hc_mult"] == 4
    assert record["kwargs"]["hc_sinkhorn_iters"] >= 1
    assert record["kwargs"]["norm_eps"] > 0 and record["kwargs"]["hc_eps"] > 0

    override = torch.ops._C_ascend.npu_hc_pre_v2.default
    ov_ctx = _context(npu, op_overrides={"hc_pre": override})
    override_case = {"builder": "hc_pre", "dtype": None, "shape": {"tokens": 4, "width": 128}}
    with pytest.raises(ValueError, match="benchmark_case_missing_declared_dtype"):
        ops.build_operator_enqueue(torch, override_case, ov_ctx)
    step = ops.build_operator_enqueue(torch, {**override_case, "dtype": "bf16"}, ov_ctx)
    assert {operand.name: operand.shape for operand in step.describe_operands()} == {
        "x": (4, 4, 128), "hc_fn": (24, 512), "hc_scale": (3,), "hc_base": (24,),
    }
    out = step()
    assert len(out) == 3
    assert tuple(out[0].shape) == (4, 128)


@pytest.mark.live_npu
def test_hc_post_strict_4arg_abi_and_non_float_dtype_coercion(npu):
    torch, _ = npu
    for dtype, tokens, width, streams, x_shape, expected_dtype in (
        ("bf16", 28672, 1, 4, (1, 1, 7168), torch.bfloat16),
        ("int8", 16, 256, 4, (1, 16, 256), torch.bfloat16),
        ("fp32", 8, 128, 2, (1, 8, 128), torch.float32),
    ):
        shape = {"tokens": tokens, "width": width, "streams": streams}
        case = {"builder": "hc_post", "dtype": dtype, "shape": shape}
        with _observe("npu_hc_post") as calls:
            out, ctx = _run(npu, case)
        assert [name for name, _ in calls] == ["npu_hc_post"]
        x, residual, post, comb = calls[0][1]["args"]
        batch, rows, hidden = x_shape
        res_shape = (batch, rows, streams, hidden)
        _assert_npu_tensor(x, x_shape, expected_dtype)
        _assert_npu_tensor(residual, res_shape, expected_dtype)
        _assert_npu_tensor(post, (batch, rows, streams), torch.float32)
        _assert_npu_tensor(comb, (batch, rows, streams, streams), torch.float32)
        _assert_npu_tensor(out, res_shape, expected_dtype)
        assert torch.count_nonzero(out).item() == 0
        assert shape_evidence_problem(shape, ctx["_actual_shape"]) is None


@pytest.mark.live_npu
def test_hc_combine_norm_6arg_abi_and_raw_triton_kernel_refusal(npu):
    torch, _ = npu
    hc = pytest.importorskip("vllm_ascend.ops.triton.qwen4_exp.hc")
    triton_utils = pytest.importorskip("vllm_ascend.ops.triton.triton_utils")
    shape = {"tokens": 16, "width": 2048, "streams": 4}
    case = {"builder": "hc_combine_norm", "dtype": "bf16", "shape": shape}
    with _observe("hc_combine_norm") as calls:
        out, ctx = _run(npu, case)
    assert len(calls) == 1
    args = calls[0][1]
    assert args["residual"].shape == (16, 2048)
    assert args["block_output"].shape == (16, 512)
    assert args["injection_logits"] is None
    assert args["norm_weight"].shape == (512,)
    assert args["hc_count"] == 4
    assert args["eps"] > 0
    assert triton_utils.get_vectorcore_num() > 0
    assert len(out) == 2
    assert shape_evidence_problem(shape, ctx["_actual_shape"]) is None

    bad_ctx = _context(npu, op_overrides={"hc_combine_norm": hc._hc_combine_norm_kernel})
    with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
        ops.build_operator_enqueue(torch, case, bad_ctx)
    assert exc_info.value.payload["reason"] == "triton_jit_kernel_wrapper_required"


@pytest.mark.live_npu
def test_engram_ngram_hash_rejects_non_subscriptable_function_cleanly(npu):
    torch, _ = npu
    engram = pytest.importorskip("vllm_ascend.ops.triton.engram_hash")
    kernel = engram._hash_ids_kernel
    case = {"builder": "engram_ngram_hash", "dtype": "fp32", "shape": {"tokens": 32, "width": 24}}
    out, ctx = _run(npu, case, op_overrides={"engram_ngram_hash": kernel})
    assert out.shape[0] == 32
    assert out.shape[-1] == 24
    assert out.dtype == torch.int32
    assert torch.count_nonzero(out).item() == 0
    assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None

    # A Triton JIT function exposes its actual Python implementation as .fn.
    assert not hasattr(kernel.fn, "__getitem__")
    bad_ctx = _context(npu, op_overrides={"engram_ngram_hash": kernel.fn})
    with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
        ops.build_operator_enqueue(torch, case, bad_ctx)
    assert exc_info.value.payload["reason"] == "triton_jit_kernel_not_subscriptable"


def _child(tmp_path, source, *, without_site=False, pythonpath=()):
    repo = Path(__file__).resolve().parents[2]
    flags = ("-S",) if without_site else ()
    result = run_owned(ProcessSpec(
        (sys.executable, *flags, "-c", dedent(source), str(tmp_path)),
        Deadline.from_timeout(75),
        cwd=tmp_path,
        env_overrides=(("PYTHONPATH", os.pathsep.join(map(str, (*pythonpath, repo)))),
                       ("LOCAL_RANK", "0"), ("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),
                       ("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor")),
                       ("TRITON_CACHE_DIR", str(tmp_path / "triton"))),
    ))
    assert result.exit_code == 0, (result.stdout.decode(), result.stderr.decode())
    return json.loads(result.stdout.decode().splitlines()[-1])


@pytest.mark.live_npu
def test_require_kernel_lazy_bootstraps_vllm_ascend_custom_ops(tmp_path):
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    visible_live_phy_ids(min_count=1)
    pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    result = _child(tmp_path, """
        import json
        import sys
        from mindie_agent.profiler.bench import operators_common as oc

        oc.bootstrap_vllm_ascend_custom_op_env()
        import torch
        import torch_npu
        from mindie_agent.profiler.bench import operators as ops
        torch.npu.set_device(0)
        module = "vllm_ascend.vllm_ascend_C"
        before = module in sys.modules
        vendor_flags = []

        def observe_vendor(frame, event, _arg):
            if (event == "call" and frame.f_code.co_name == "bootstrap_custom_op_env"
                    and frame.f_globals.get("__name__") == "vllm_ascend.utils"):
                vendor_flags.append(frame.f_locals["include_vendor_lib"])

        case = {"builder": "attn_res_prefix", "dtype": "bf16",
                "shape": {"tokens": 4, "width": 256}}
        sys.setprofile(observe_vendor)
        try:
            op = oc.require_kernel(torch, case, {"torch_npu": torch_npu},
                                   ("attn_res_fwd",), builder="attn_res_prefix",
                                   upstream_abi="aclnnAttnResFwd")
        finally:
            sys.setprofile(None)
        ctx = {"torch_npu": torch_npu, "_actual_shape": {}}
        out = ops.build_operator_enqueue(torch, case, ctx)()
        torch.npu.synchronize()
        print(json.dumps({"before": before, "after": module in sys.modules,
                          "registered": op is torch.ops._C_ascend.attn_res_fwd,
                          "vendor_flags": vendor_flags, "output_count": len(out), "shape": ctx["_actual_shape"]}))
    """)
    assert result["before"] is False
    assert result["after"] is True
    assert result["registered"] is True
    assert result["vendor_flags"] == [True]
    assert result["output_count"] == 3
    assert result["shape"]["tokens"] == 4
    assert result["shape"]["width"] == 256


_ROPE_SHAPE = {"tokens": 16, "heads": 8, "kv_heads": 2, "head_dim": 128}


@pytest.mark.live_npu
def test_rotary_pos_emb_alias_and_all_four_rope_abis_init_triton_properties(npu):
    torch, _ = npu
    pytest.importorskip("vllm_ascend.ops.register_custom_ops")
    triton_utils = pytest.importorskip("vllm_ascend.ops.triton.triton_utils")
    assert ops.resolve_builder({"op": "rotary_pos_emb"}) == "rotary_embedding"
    assert ops.resolve_builder({"op": "npu_rotary_mul"}) == "rotary_embedding"

    for name, resolved, q_shape, k_shape in (
        ("rotary_pos_emb", "npu_rotary_mul", (1, 16, 8, 128), None),
        ("npu_apply_rotary_pos_emb", "npu_apply_rotary_pos_emb", (1, 16, 8, 128), (1, 16, 2, 128)),
        ("npu_rotary_embedding", "npu_rotary_embedding", (16, 1024), (16, 256)),
        ("rope_forward_triton", "rope_forward_triton", (16, 8, 128), (16, 2, 128)),
    ):
        case = {"op": name, "builder": "rotary_embedding", "dtype": "bf16", "shape": _ROPE_SHAPE}
        with _observe(resolved) as calls:
            result, ctx = _run(npu, case)
        assert calls
        assert ctx["_actual_shape"]["actual_executed_shape"] == list(q_shape)
        assert shape_evidence_problem(_ROPE_SHAPE, ctx["_actual_shape"]) is None
        if resolved == "npu_rotary_mul":
            _assert_npu_tensor(result, q_shape, torch.bfloat16)
            assert torch.count_nonzero(result).item() == 0
        else:
            q, k = result
            _assert_npu_tensor(q, q_shape, torch.bfloat16)
            _assert_npu_tensor(k, k_shape, torch.bfloat16)
            assert torch.count_nonzero(q).item() == 0
            assert torch.count_nonzero(k).item() == 0
    assert triton_utils.get_vectorcore_num() > 0


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("req_op", "expected_q_shape"),
    [("npu_rotary_embedding", (16, 1024)), ("rope_forward_triton", (16, 8, 128))],
)
def test_rotary_embedding_triton_and_vllm_branches_bind_and_validate_upstream_query(
    npu, req_op, expected_q_shape,
):
    torch, _ = npu
    pytest.importorskip("vllm_ascend.ops.register_custom_ops")
    case = {"op": req_op, "builder": "rotary_embedding", "dtype": "bf16", "shape": _ROPE_SHAPE}

    def run_query(step, query, value):
        query.fill_(value)
        with _observe(req_op, "rope_forward_oot") as calls:
            result, _ = step()
        if req_op == "npu_rotary_embedding":
            _, recorded = next(call for call in calls if call[0] == "rope_forward_oot")
            bound_query = recorded["query"]
            rope_dim = recorded["rotary_dim"]
            assert recorded["head_size"] == 128
        else:
            _, recorded = next(call for call in calls if call[0] == "rope_forward_triton")
            bound_query = recorded["q"]
            rope_dim = recorded["rope_dim"]
        assert bound_query.shape == expected_q_shape
        assert bound_query.data_ptr() == query.data_ptr()
        assert recorded["positions"].cpu().tolist() == list(range(16))
        assert recorded["cos_sin_cache"].shape == (16, 128)
        assert rope_dim == 128
        assert recorded["is_neox_style"] is True
        assert result.shape == expected_q_shape
        assert result.dtype == torch.bfloat16
        assert result.device == query.device
        # Builder's all-ones cosine/sine cache gives [a - a, a + a] in NeoX order.
        torch.npu.synchronize()
        heads = result.cpu().reshape(16, 8, 128)
        assert torch.count_nonzero(heads[..., :64]).item() == 0
        assert torch.all(heads[..., 64:] == 2 * value).item()

    for src_shape in ((16, 1024), (16, 8, 128), (1, 16, 8, 128)):
        query = torch.empty(src_shape, dtype=torch.bfloat16, device="npu:0")
        ctx = _context(npu, _node_inputs=[query])
        run_query(ops.build_operator_enqueue(torch, case, ctx), query, 1)

    live = {"tensors": ()}
    cached_step = ops.build_operator_enqueue(torch, case, _context(npu, _live_inputs=live))
    for src_shape, value in (((16, 1024), 2), ((1, 16, 8, 128), 3)):
        query = torch.empty(src_shape, dtype=torch.bfloat16, device="npu:0")
        live["tensors"] = (query,)
        run_query(cached_step, query, value)

    for shape, dtype in (((16, 512), torch.bfloat16), ((16, 1024), torch.float32)):
        query = torch.empty(shape, dtype=dtype, device="npu:0")
        with _observe(req_op) as calls, pytest.raises(
            ProfilerUsageError, match="^bench_rotary_query_shape_mismatch$"
        ):
            _run(npu, case, _node_inputs=[query])
        assert calls == []
    with _observe(req_op) as calls, pytest.raises(
        ProfilerUsageError, match="^bench_rotary_query_count_mismatch$"
    ):
        _run(npu, case, _node_inputs=[query, query])
    assert calls == []


@pytest.mark.live_npu
def test_triton_backed_builders_init_device_properties_before_kernel_dispatch(npu):
    torch, _ = npu
    pytest.importorskip("vllm_ascend.ops.register_custom_ops")
    triton_utils = pytest.importorskip("vllm_ascend.ops.triton.triton_utils")
    for builder, shape, kernel_name, result_shapes in (
        ("split_qkv_rmsnorm_rope", {"tokens": 16, "width": 768},
         "split_qkv_rmsnorm_rope_impl", ((16, 512), (16, 128), (16, 128))),
        ("fused_gdn_gating", {"tokens": 32, "width": 32},
         "fused_gdn_gating_patch", ((1, 32, 32), (1, 32, 32))),
        ("muls_add", {"tokens": 16, "width": 256}, "muls_add", ((16, 256),)),
    ):
        case = {"builder": builder, "dtype": "bf16", "shape": shape}
        with _observe("ensure_triton_device_properties", kernel_name) as calls:
            result, ctx = _run(npu, case)
        names = [name for name, _ in calls]
        assert names.index("ensure_triton_device_properties") < names.index(kernel_name)
        assert triton_utils.get_vectorcore_num() > 0
        assert shape_evidence_problem(shape, ctx["_actual_shape"]) is None
        tensors = result if isinstance(result, tuple) else (result,)
        assert tuple(tuple(t.shape) for t in tensors) == result_shapes
        assert all(t.device.type == "npu" for t in tensors)
        assert all(torch.isfinite(t).all().item() for t in tensors)

    case = {"builder": "muls_add", "dtype": "bf16", "shape": {"tokens": 8, "width": 64}}
    # The registry's three-tensor addcmul alternative runs on this Torch NPU build.
    with _observe("addcmul") as calls:
        out, _ = _run(npu, case, op_overrides={"muls_add": torch.ops.aten.addcmul})
    assert [name for name, _ in calls] == ["addcmul"]
    args = calls[0][1]["args"]
    assert len(args) == 3
    for operand in args:
        _assert_npu_tensor(operand, (8, 64), torch.bfloat16)
    _assert_npu_tensor(out, (8, 64), torch.bfloat16)
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.live_npu
def test_build_admitted_context_inits_triton_on_live_npu_and_skips_cpu_smoke(npu, tmp_path):
    result = _child(tmp_path, """
        import json
        import sys

        from mindie_agent.profiler.bench.operators_common import bootstrap_vllm_ascend_custom_op_env
        bootstrap_vllm_ascend_custom_op_env()
        import torch
        import torch_npu
        from mindie_agent.profiler.bench.timing import MeasurementProtocol, TorchTimingRuntime
        from mindie_agent.profiler.bench.timing_ring import build_admitted_context, close_context

        names = {"bootstrap_vllm_ascend_custom_op_env", "ensure_vllm_ascend_custom_ops",
                 "bind_device", "ensure_triton_device_properties", "init_device_properties_triton"}
        events = []

        def observe(frame, event, _arg):
            if event == "call" and frame.f_code.co_name in names:
                events.append(frame.f_code.co_name)

        receipts = []
        for allow_smoke in (True, False):
            events.clear()
            sys.setprofile(observe)
            try:
                context = build_admitted_context(TorchTimingRuntime, MeasurementProtocol,
                                                 torch=torch, torch_npu=torch_npu, lock=False,
                                                 allow_cpu_smoke=allow_smoke)
            finally:
                sys.setprofile(None)
            try:
                receipts.append({
                    "calls": list(events), "cpu_smoke": context["allow_cpu_smoke"],
                    "ordinal": context["device"]["ordinal"], "memory": context["memory"],
                    "cap": context["budget"]["cap_bytes"], "clock": context["clock"],
                    "timer": context["timer_source"], "protocol": type(context["protocol"]).__name__,
                })
            finally:
                close_context(context)

        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
        print(json.dumps({"receipts": receipts, "cores": get_vectorcore_num(),
                          "device": torch.npu.current_device()}))
    """)
    smoke, live = result["receipts"]
    assert smoke["calls"] == ["bind_device"]
    assert live["calls"] == [
        "bootstrap_vllm_ascend_custom_op_env", "ensure_vllm_ascend_custom_ops",
        "bind_device", "ensure_triton_device_properties", "init_device_properties_triton",
    ]
    assert smoke["cpu_smoke"] is True
    assert live["cpu_smoke"] is False
    for rec in (smoke, live):
        assert rec["ordinal"] == 0
        assert rec["memory"]["measured"] is True
        assert rec["cap"] > 0
        assert rec["clock"]["skipped"] is True
        assert rec["timer"] == "torch.npu.Event(enable_timing=True)"
        assert rec["protocol"] == "MeasurementProtocol"
    assert result["cores"] > 0
    assert result["device"] == 0


def test_bootstrap_custom_op_env_runs_before_torch_npu_import_and_bind_device(tmp_path):
    package = tmp_path / "vllm_ascend"
    vendor = package / "_cann_ops_custom" / "vendors" / "custom_transformer"
    lib = vendor / "op_api" / "lib"
    lib.mkdir(parents=True)
    (package / "__init__.py").touch()
    result = _child(tmp_path, """
        import json
        import os
        import sys

        from mindie_agent.profiler.bench import campaign_runner, operators_common as oc
        from mindie_agent.profiler.bench.campaign_store import seal_payload
        from mindie_agent.profiler.bench.timing import MeasurementProtocol, TorchTimingRuntime
        from mindie_agent.profiler.bench.timing_ring import build_admitted_context
        from mindie_agent.profiler.sources.events import ProfilerUsageError

        for key in ("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH"):
            os.environ.pop(key, None)
        smoke_boot = oc.bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=True)
        smoke_paths = [os.getenv(key) for key in ("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH")]
        events = []

        def observe_import(event, args):
            if event == "import" and args[0] == "torch":
                events.append([args[0], os.getenv("ASCEND_CUSTOM_OPP_PATH")])

        sys.addaudithook(observe_import)
        root = sys.argv[1]
        plan = campaign_runner.normalize_plan(seal_payload({
            "schema": campaign_runner.PLAN_V1_SCHEMA, "plan_id": "p",
            "sku": "Ascend950DT_9582",
            "cases": [{"nodes": [{"node_id": "n0", "builder": "vector_add",
                                "dtype": "bf16", "shape": {"tokens": 1, "width": 8}}]}],
        }, "plan_sha256"))
        args = campaign_runner._run_plan_parser(require_path=False).parse_args([
            "--stage", "auto", "--campaign-dir", root + "/campaign",
            "--node-rank", "0", "--nnodes", "1", "--master-port", "29500",
            "--out", root + "/out.json",
        ])
        args.allow_cpu_smoke = True
        rc_smoke = campaign_runner._execute_cli_plan(plan, args)
        with open(args.output, encoding="utf-8") as f:
            smoke_receipt = json.load(f)
        args.allow_cpu_smoke = False
        rc_live = campaign_runner._execute_cli_plan(plan, args)
        with open(args.output, encoding="utf-8") as f:
            unavailable = json.load(f)
        try:
            build_admitted_context(TorchTimingRuntime, MeasurementProtocol, torch=None,
                                   lock=False, allow_cpu_smoke=True)
        except ProfilerUsageError as exc:
            context_error = str(exc)

        print(json.dumps({"smoke_boot": smoke_boot, "smoke_paths": smoke_paths,
                          "rc_smoke": rc_smoke, "smoke": smoke_receipt,
                          "rc_live": rc_live, "unavail_code": campaign_runner._EXIT_UNAVAIL,
                          "unavailable": unavailable, "events": events,
                          "opp": os.environ["ASCEND_CUSTOM_OPP_PATH"],
                          "lib": os.environ["LD_LIBRARY_PATH"],
                          "loaded_vendor": "vllm_ascend.utils" in sys.modules,
                          "loaded_npu": "torch_npu" in sys.modules,
                          "context_error": context_error}))
    """, without_site=True, pythonpath=(tmp_path,))
    assert result["smoke_boot"] is False
    assert result["smoke_paths"] == [None, None]
    assert result["rc_smoke"] == 0
    assert result["smoke"]["status"] == "cpu_smoke"
    assert result["smoke"]["measured_operation"] == "host_memory_copy"
    assert result["smoke"]["input_bytes"] == 4096
    assert result["smoke"]["qualified"] is False
    assert result["rc_live"] == result["unavail_code"]
    assert result["unavailable"]["status"] == "torch_npu_unavailable"
    assert result["events"] == [["torch", None], ["torch", str(vendor)]]
    assert result["opp"] == str(vendor)
    assert result["lib"] == str(lib)
    assert result["loaded_vendor"] is False
    assert result["loaded_npu"] is False
    assert result["context_error"] == "bench_device_binding_requires_torch_npu"



def test_abi_bootstraps_vendor_paths_before_loading_torch(tmp_path):
    package = tmp_path / "vllm_ascend"
    vendor = package / "_cann_ops_custom" / "vendors" / "custom_transformer"
    vendor.mkdir(parents=True)
    (package / "__init__.py").touch()
    result = _child(tmp_path, """
        import json
        import os
        import sys

        from mindie_agent.profiler.bench import abi
        os.environ.pop("ASCEND_CUSTOM_OPP_PATH", None)
        imports = []

        def observe(frame, event, _arg):
            if (event == "call" and frame.f_code.co_name == "import_module"
                    and frame.f_back.f_code.co_name == "_load_torch"):
                imports.append([frame.f_locals["name"], os.getenv("ASCEND_CUSTOM_OPP_PATH")])

        sys.setprofile(observe)
        try:
            abi._load_torch()
        except ModuleNotFoundError as exc:
            missing = exc.name
        finally:
            sys.setprofile(None)
        print(json.dumps({"imports": imports, "missing": missing,
                          "vendor_imported": "vllm_ascend" in sys.modules}))
    """, without_site=True, pythonpath=(tmp_path,))
    assert result["imports"] == [["torch", str(vendor)]]
    assert result["missing"] == "torch"
    assert result["vendor_imported"] is False
