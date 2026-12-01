# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C Phase 2A unit tests for Attention/MLA/KV/Recurrent/mHC/Diffusion builders.

[Role]
  Verify pure-CPU unit contracts for P2, P6, P9, P12, P13, P16, all 10 newly
  bound missing kernels (dcp_query_pack, categorical_sampler, rejection_sampler,
  chunk_gdn_fwd_{prepare,h,o}, kda_{chunk_products,chunk_output,triangular_solve,wy_transform}),
  A3 honest abi_unsupported for kv_compress_epilog, and operators.py registry completeness.

[Invariants]
  * Pure CPU in-memory execution using lightweight doubles; zero live NPU contexts.
  * Temp directories strictly isolated under pytest ``tmp_path``.

[Timeouts & Locks]
  Runs in < 2 s; file-lock tests use local ``tmp_path`` lockfiles.

[Side-Effect Policy]
  Writes only inside ``tmp_path``; restores monkeypatched env vars automatically.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest
from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_FP32,
    _DT_INT32,
    _DT_UINT8,
    _make_context,
    _StubTensor,
    _StubTorch,
)

from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_kv_cache import ensure_cann_ext_loaded


class _SliceableTensor(_StubTensor):
    """Stub tensor supporting 1D/2D row slicing for chunked Triton kernels."""

    def __getitem__(self, item: Any) -> _SliceableTensor:
        if isinstance(item, slice):
            start, stop, _step = item.indices(self.shape[0])
            new_shape = (max(0, stop - start), *self.shape[1:])
            new_vals = self.values[start:stop] if isinstance(self.values, list) else self.values
            return _SliceableTensor(new_shape, dtype=self.dtype, device=self.device, values=new_vals)
        return self


class _SliceTorch(_StubTorch):
    """Stub torch returning ``_SliceableTensor`` instances."""

    def empty(self, *dims: Any, dtype: Any = _DT_BF16, device: str = "npu:0") -> _SliceableTensor:
        shape = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        return _SliceableTensor(tuple(int(d) for d in shape), dtype=dtype, device=device)

    def zeros(self, *dims: Any, dtype: Any = _DT_BF16, device: str = "npu:0") -> _SliceableTensor:
        return self.empty(*dims, dtype=dtype, device=device)

    def ones(self, *dims: Any, dtype: Any = _DT_BF16, device: str = "npu:0") -> _SliceableTensor:
        return self.empty(*dims, dtype=dtype, device=device)

    def tensor(self, data: Any, dtype: Any = _DT_INT32, device: str = "npu:0") -> _SliceableTensor:
        vals = list(data) if isinstance(data, (list, tuple)) else [data]
        shape = (len(vals), len(vals[0])) if vals and isinstance(vals[0], (list, tuple)) else (len(vals),)
        return _SliceableTensor(shape, dtype=dtype, device=device, values=vals)


def _live_like_torch(
    *,
    npu_attrs: dict[str, Any] | None = None,
    c_ascend_attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    """Build a ``types.ModuleType`` pure-CPU torch double exercising live-runtime branches."""
    stub = _SliceTorch()
    mod = types.ModuleType("fake_live_torch")
    for name in (
        "bfloat16", "float16", "float32", "int8", "uint8", "int32", "int64", "bool",
        "float8_e4m3fn", "empty", "zeros", "ones", "full", "arange", "tensor", "randn",
        "rand", "cat", "stack",
    ):
        if hasattr(stub, name):
            setattr(mod, name, getattr(stub, name))
    npu_ns = types.ModuleType("fake_live_torch_npu")
    npu_ns.synchronize = lambda: None  # type: ignore[attr-defined]
    for k, v in (npu_attrs or {}).items():
        setattr(npu_ns, k, v)
    c_ascend_ns = types.SimpleNamespace(**(c_ascend_attrs or {}))
    mod.npu = npu_ns  # type: ignore[attr-defined]
    mod.ops = types.SimpleNamespace(npu=npu_ns, _C_ascend=c_ascend_ns)  # type: ignore[attr-defined]
    mod.calls = stub.calls  # type: ignore[attr-defined]
    return mod


def test_p2_mhc_stream_mix_a5_fp32_large_rows_uses_1d_kernel() -> None:
    """P2: A5 fp32 mhc_stream_mix with rows >= 1024 dispatches 1D _hc_gate_mix_kernel."""
    gate_mix_calls: list[tuple[Any, ...]] = []
    kernel_1d_calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def _hc_gate_mix(x: Any, h: Any, hc_count: int) -> Any:
        gate_mix_calls.append((x.shape, h.shape, x.dtype, hc_count))
        return x

    class _FakeGridKernel:
        def __call__(self, *args: Any, **kwargs: Any) -> None:
            kernel_1d_calls.append((None, args, kwargs))

        def __getitem__(self, grid: Any) -> Any:
            def _launch(*args: Any, **kwargs: Any) -> None:
                kernel_1d_calls.append((grid, args, kwargs))
            return _launch

    hc_mod = types.SimpleNamespace(
        hc_gate_mix=_hc_gate_mix,
        _hc_gate_mix_kernel=_FakeGridKernel(),
    )
    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"vllm_ascend.ops.triton.qwen4_exp.hc": hc_mod},
        "_actual_shape": {},
    }

    # Large fp32 (10240, 4) -> takes 1D _hc_gate_mix_kernel directly (avoids A5 regbase crash)
    # with input dim = width * streams = 16 and group_dim = width = 4.
    out = ops.build_operator_enqueue(
        torch,
        {"builder": "mhc_stream_mix", "dtype": "fp32", "shape": {"tokens": 10240, "width": 4}},
        ctx,
    )()
    assert out.shape == (10240, 4)  # group_dim = width = 4 (input dim = 4 * streams = 16)
    assert len(kernel_1d_calls) == 1
    assert gate_mix_calls == []
    grid, _k_args, k_kw = kernel_1d_calls[0]
    assert grid == (10240, 1)
    assert k_kw["HC_COUNT"] == 4
    assert k_kw["GROUP_DIM"] == 4
    assert k_kw["BLOCK_SIZE"] == 512

    # BF16 (10240, 4) and small fp32 (256, 4) continue using hc_gate_mix normally.
    ops.build_operator_enqueue(
        torch,
        {"builder": "mhc_stream_mix", "dtype": "bf16", "shape": {"tokens": 10240, "width": 4}},
        ctx,
    )()
    ops.build_operator_enqueue(
        torch,
        {"builder": "mhc_stream_mix", "dtype": "fp32", "shape": {"tokens": 256, "width": 4}},
        ctx,
    )()
    assert len(gate_mix_calls) == 2
    assert len(kernel_1d_calls) == 1


def test_p6_key_pool_10_arg_schema_and_stride_dim() -> None:
    """P6: key_pool wires full 10-arg cann_ops_transformer.key_pool ABI + 3D stride inference."""
    kp_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _cann_key_pool(*args: Any, **kwargs: Any) -> Any:
        kp_calls.append((args, kwargs))
        return args[0]

    cann_mod = types.SimpleNamespace(key_pool=_cann_key_pool)
    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"cann_ops_transformer": cann_mod},
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "key_pool",
            "dtype": "bf16",
            "shape": {"tokens": 128, "width": 4096},
            "strides": {"input": [8192, 4096, 1]},
        },
        ctx,
    )()
    assert len(kp_calls) == 1
    args, kwargs = kp_calls[0]
    assert len(args) == 7
    assert args[0].shape == (128, 4096)  # hidden_states
    assert args[1].shape == (128, 4096)  # wk [pool_dim, width]
    assert args[2].shape == (128, 4096)  # gate_weight [pool_dim, width]
    assert args[3].shape == (4, 128)     # ape [cmp_ratio, pool_dim]
    assert args[4].dim() == 3 and args[4].shape[-1] == 256  # state_cache [blocks, block_len, 2*pool_dim]
    assert args[5].dim() == 2            # block_table
    assert args[6].shape == (1,)         # start_pos
    assert kwargs["norm_weight"].shape == (128,)
    assert kwargs["norm_bias"].shape == (128,)
    assert kwargs["cmp_ratio"] == 4
    assert kwargs["rotary_mode"] == 1


def test_p6_indexer_quant_cache_a5_fp8_and_a3_int8_chunking() -> None:
    """A5 requires supported widths and A3 requires a single Triton INT8 launch."""
    a5_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _cann_iqc(cache: Any, scale: Any, x: Any, slot_mapping: Any, **kw: Any) -> None:
        a5_calls.append(((cache, scale, x, slot_mapping), kw))

    torch_a5 = _live_like_torch()
    ctx_a5 = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"cann_ops_transformer": types.SimpleNamespace(indexer_quant_cache=_cann_iqc)},
        "_actual_shape": {},
    }
    with pytest.raises(BenchUnmodeledOperatorError, match="indexer_quant_cache_width_unsupported:132"):
        ops.build_operator_enqueue(
            torch_a5,
            {"builder": "indexer_quant_cache", "dtype": "fp8_e4m3", "shape": {"tokens": 256, "width": 132}},
            ctx_a5,
        )
    assert a5_calls == []
    res_a5 = ops.build_operator_enqueue(
        torch_a5,
        {"builder": "indexer_quant_cache", "dtype": "fp8_e4m3", "shape": {"tokens": 256, "width": 128}},
        ctx_a5,
    )()
    assert res_a5 is not None  # returns mutated cache tensor so aclgraph outputs_agree succeeds
    assert len(a5_calls) == 1
    (cache_t, scale_t, x_t, slots_t), kw = a5_calls[0]
    assert x_t.shape == (256, 128)
    assert cache_t.shape[-2:] == (1, 128) and cache_t.dtype == _DT_UINT8
    assert scale_t.shape[-2:] == (1, 1) and scale_t.dtype == _DT_FP32
    assert slots_t.shape == (256,)
    assert kw["quant_mode"] == "fp8"
    assert ctx_a5["_actual_shape"]["width"] == 128

    # A3 admits one launch up to 128 tokens.
    a3_calls: list[tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]]] = []

    def _triton_iqc_int8(k_cache: Any, s_cache: Any, x: Any, slots: Any, **kw: Any) -> None:
        assert 0 < x.shape[0] <= 128
        a3_calls.append((x.shape, slots.shape, kw))

    torch_a3 = _live_like_torch()
    ctx_a3 = {
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "extra_modules": {
            "vllm_ascend.ops.triton.indexer_quant_cache_int8": types.SimpleNamespace(
                indexer_quant_cache_int8=_triton_iqc_int8
            ),
        },
        "_actual_shape": {},
    }
    res_64 = ops.build_operator_enqueue(
        torch_a3,
        {"builder": "indexer_quant_cache", "dtype": "bf16", "shape": {"tokens": 64, "width": 128}},
        ctx_a3,
    )()
    assert res_64 is not None and len(a3_calls) == 1 and a3_calls[0][0] == (64, 128)

    a3_calls.clear()
    with pytest.raises(BenchUnmodeledOperatorError, match="indexer_quant_cache_int8_tokens_exceed_single_kernel_limit"):
        ops.build_operator_enqueue(
            torch_a3,
            {"builder": "indexer_quant_cache", "dtype": "bf16", "shape": {"tokens": 129, "width": 128}},
            ctx_a3,
        )
    assert a3_calls == []
    res_128 = ops.build_operator_enqueue(
        torch_a3,
        {"builder": "indexer_quant_cache", "dtype": "bf16", "shape": {"tokens": 128, "width": 128}},
        ctx_a3,
    )()
    assert res_128 is not None
    assert [c[0] for c in a3_calls] == [(128, 128)]
    assert [c[1] for c in a3_calls] == [(128,)]
    assert all(c[2]["quant_mode"] == "int8" and c[2]["round_scale"] is False for c in a3_calls)


def test_p9_recurrent_gdn_fla_npu_leading_zero_and_stub_isolation() -> None:
    """P9: fla_npu.ops.ascendc receives [0, *seq_lens] + 4D stride heads; stub torch stays isolated."""
    fla_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fla_rgdr(*args: Any, **kwargs: Any) -> Any:
        fla_calls.append((args, kwargs))
        return args[0]

    _fla_rgdr.__module__ = "fla_npu.ops.ascendc"
    fla_mod = types.SimpleNamespace(npu_recurrent_gated_delta_rule=_fla_rgdr)

    torch = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"fla_npu.ops.ascendc": fla_mod},
        "_actual_shape": {},
    }
    # 1. Non-indexed 4D stride case (tokens=1, heads inferred as 24 from strides)
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "recurrent_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 1, "width": 128},
            "strides": {"input": [393216, 16384, 128, 1]},
        },
        ctx,
    )()
    assert len(fla_calls) == 1
    args, kw = fla_calls[0]
    assert args[0].shape == (1, 24, 128)
    assert args[3].shape == (1, 24, 128, 128)
    assert kw["actual_seq_lengths"].values == [0, 1]
    assert ctx["_actual_shape"]["eff_heads"] == 24

    # 2. Indexed state-pool case (sequences=4, q_len=4, state_len=32) -> [0, 4, 4, 4, 4]
    fla_calls.clear()
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "recurrent_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 16, "sequences": 4, "q_len": 4, "state_len": 32, "heads": 8, "head_dim": 128},
        },
        ctx,
    )()
    assert len(fla_calls) == 1
    assert fla_calls[0][1]["actual_seq_lengths"].values == [0, 4, 4, 4, 4]

    # 3. recurrent_gdn_recover_ssm uses fp32 state + [0, *seq_lens]
    fla_calls.clear()
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "recurrent_gdn_recover_ssm",
            "dtype": "bf16",
            "shape": {"tokens": 8, "sequences": 2, "q_len": 4, "heads": 8, "head_dim": 128},
        },
        ctx,
    )()
    assert len(fla_calls) == 1
    assert fla_calls[0][0][3].dtype == _DT_FP32
    assert fla_calls[0][1]["actual_seq_lengths"].values == [0, 4, 4]

    # 4. Pure-CPU _StubTorch without injected fla_npu stays on torch.npu without leading 0.
    stub_torch = _StubTorch()
    ops.build_operator_enqueue(
        stub_torch,
        {
            "builder": "recurrent_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 4, "sequences": 1, "heads": 8, "head_dim": 128},
        },
        _make_context(stub_torch, arch="A5"),
    )()
    rec_call = [c for c in stub_torch.calls if c[0] == "npu_recurrent_gated_delta_rule"][-1]
    assert rec_call[2]["actual_seq_lengths"].values == [4]


def test_p12_mla_prolog_v3_dtype_he_hcq_nd_uk_and_a3_internal_format() -> None:
    """P12: BF16 weights, legal He/Hcq alignment, ND weight_uk, and write-only A3 _npuConfig toggle."""
    prolog_calls: list[dict[str, Any]] = []
    nz_casts: list[tuple[tuple[int, ...], Any, bool]] = []
    internal_format_state = {"enabled": False, "history": []}

    class _WriteOnlyNpuConfig:
        """Mimics real torch_npu._npuConfig where allow_internal_format is write-only."""

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "allow_internal_format":
                internal_format_state["enabled"] = bool(value)
                internal_format_state["history"].append(bool(value))

    def _fmt_cast(tensor: Any, code: int) -> Any:
        nz_casts.append((tensor.shape, tensor.dtype, internal_format_state["enabled"]))
        return tensor

    def _prolog_v3(**kwargs: Any) -> Any:
        prolog_calls.append(kwargs)
        return kwargs["token_x"]

    fake_torch_npu = types.SimpleNamespace(
        _C=types.SimpleNamespace(
            _npu_getOption=lambda k: "enable" if internal_format_state["enabled"] else "disable"
        )
    )
    torch_a3 = _live_like_torch(
        npu_attrs={
            "config": _WriteOnlyNpuConfig(),
            "npu_format_cast": _fmt_cast,
            "npu_mla_prolog_v3": _prolog_v3,
        }
    )
    ctx_a3 = {
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "torch_npu": fake_torch_npu,
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch_a3,
        {"builder": "mla_prolog_v3", "dtype": "bf16", "shape": {"tokens": 6, "width": 2112, "heads": 1}},
        ctx_a3,
    )()

    assert len(prolog_calls) == 1
    kw = prolog_calls[0]
    assert kw["token_x"].shape == (6, 2048) and kw["token_x"].dtype == _DT_BF16
    assert kw["weight_dq"].shape == (2048, 1536) and kw["weight_dq"].dtype == _DT_BF16
    assert kw["weight_uq_qr"].shape == (1536, 192) and kw["weight_uq_qr"].dtype == _DT_BF16
    assert kw["weight_uk"].shape == (1, 128, 512) and kw["weight_uk"].dtype == _DT_BF16
    assert kw["weight_dkv_kr"].shape == (2048, 576) and kw["weight_dkv_kr"].dtype == _DT_BF16
    assert kw["weight_quant_mode"] == 0 and kw["query_norm_flag"] is True and kw["tile_size"] == 128
    # Only the 3 projection weights (dq, uq_qr, dkv_kr) cast to NZ; weight_uk stays ND!
    assert len(nz_casts) == 3
    assert all(enabled is True for _sh, _dt, enabled in nz_casts)
    # Restored back to False after casting on A3.
    assert internal_format_state["enabled"] is False
    assert ctx_a3["_actual_shape"]["width"] == 2048
    assert ctx_a3["_actual_shape"]["q_lora_rank"] == 1536


def test_p13_lightning_indexer_head_dim_folding_custom_ops_and_block_clamp() -> None:
    """P13: FP8 QLI v2 bootstraps custom ops, folds head_dim=256->128, and clamps block_size<=1024."""
    boot_calls: list[bool] = []
    meta_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    qli_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _meta(*args: Any, **kwargs: Any) -> Any:
        meta_calls.append((args, kwargs))
        return "META_HANDLE"

    def _qli(*args: Any, **kwargs: Any) -> Any:
        qli_calls.append((args, kwargs))
        return args[0]

    utils_mod = types.SimpleNamespace(
        bootstrap_custom_op_env=lambda include_vendor_lib=True: boot_calls.append(include_vendor_lib)
    )
    torch = _live_like_torch(
        c_ascend_attrs={
            "npu_quant_lightning_indexer_v2": _qli,
            "npu_quant_lightning_indexer_v2_metadata": _meta,
        }
    )
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"vllm_ascend.utils": utils_mod},
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "lightning_indexer",
            "dtype": "fp8_e4m3",
            "shape": {"tokens": 256, "width": 256, "kv_len": 4096},
            "strides": {"input": [4096, 256, 1]},
            "kv_kernel_block_size": 2048,
        },
        ctx,
    )()
    assert boot_calls == [True]
    assert len(meta_calls) == 1
    m_args, m_kw = meta_calls[0]
    assert m_args[0] == 32 and m_args[2] == 128  # (16 * 256) folded to (32, 128)
    assert m_kw["layout_q"] == "TND" and m_kw["layout_k"] == "PA_BBND"
    assert len(qli_calls) == 1
    q_args, q_kw = qli_calls[0]
    assert q_args[0].shape == (256, 32, 128)
    assert q_args[1].shape[1] == 1024  # block_size clamped from 2048 to <= 1024
    assert q_args[1].shape[3] == 128
    assert q_kw["metadata"] == "META_HANDLE"
    assert ctx["_actual_shape"]["heads"] == 16 and ctx["_actual_shape"]["head_dim"] == 256
    assert ctx["_actual_shape"]["eff_heads"] == 32 and ctx["_actual_shape"]["eff_head_dim"] == 128


def test_p16_cann_ext_lock_stale_cleanup_kv_compress_and_chunk_kda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider owns extension builds, and KV and KDA keep their dispatch contracts."""
    assert ensure_cann_ext_loaded(_StubTorch(), "kv_compress_epilog", "nonexistent.mod", "b", {}) is False

    ext_root = tmp_path / "torch_ext"
    build_dir = ext_root / "kv_compress_epilog"
    build_dir.mkdir(parents=True)
    partial_build = build_dir / "partial.o"
    partial_build.write_bytes(b"provider-owned build")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(ext_root))
    live_torch = _live_like_torch()
    module_path = "fake.kv_mod"
    load_events: list[bytes] = []

    def load_success() -> None:
        load_events.append(partial_build.read_bytes())

    def load_failure() -> None:
        raise OSError("provider build failed")

    def load_timeout() -> None:
        raise TimeoutError("jit timeout")

    def load_extension(loader) -> bool:
        provider = types.SimpleNamespace(builder=types.SimpleNamespace(load=loader))
        return ensure_cann_ext_loaded(
            live_torch, "kv_compress_epilog", module_path, "builder",
            {"extra_modules": {module_path: provider}},
        )

    assert load_extension(load_success) is True
    assert load_events == [b"provider-owned build"]
    assert load_extension(load_failure) is False
    with pytest.raises(TimeoutError, match="jit timeout"):
        load_extension(load_timeout)
    assert partial_build.read_bytes() == b"provider-owned build"

    # 5. A3 kv_compress_epilog remains honest abi_unsupported; A5 returns cache tensor.
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        ops.build_operator_enqueue(
            live_torch,
            {"builder": "kv_compress_epilog", "dtype": "bf16", "shape": {"tokens": 64, "width": 576}},
            {"device": {"ordinal": 0}, "soc_arch": "A3"},
        )
    assert "kv_compress_epilog_requires_a5:unsupported_arch:A3" in exc.value.payload["reason"]

    kce_calls: list[tuple[Any, ...]] = []
    torch_a5 = _live_like_torch(npu_attrs={"npu_kv_compress_epilog": lambda c, x, s: kce_calls.append((c, x, s))})
    res_kce = ops.build_operator_enqueue(
        torch_a5,
        {"builder": "kv_compress_epilog", "dtype": "bf16", "shape": {"tokens": 64, "width": 576, "block_size": 128}},
        {"device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}},
    )()
    assert res_kce is not None and len(kce_calls) == 1

    # 6. chunk_kda_fwd dispatches zero-JIT fla_npu.ops.ascendc.npu_chunk_kda_fwd with fp32 beta & BSND.
    kda_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _npu_chunk_kda_fwd(*args: Any, **kwargs: Any) -> Any:
        kda_calls.append((args, kwargs))
        return args[0]

    _npu_chunk_kda_fwd.__module__ = "fla_npu.ops.ascendc"
    ops.build_operator_enqueue(
        live_torch,
        {
            "builder": "chunk_kda_fwd",
            "dtype": "bf16",
            "shape": {"tokens": 1, "width": 128},
            "strides": {"input": [65536, 16384, 128, 1]},
        },
        {
            "device": {"ordinal": 0},
            "soc_arch": "A5",
            "extra_modules": {"fla_npu.ops.ascendc": types.SimpleNamespace(npu_chunk_kda_fwd=_npu_chunk_kda_fwd)},
            "_actual_shape": {},
        },
    )()
    assert len(kda_calls) == 1
    k_args, k_kw = kda_calls[0]
    assert k_args[0].shape == (1, 128, 4, 128)
    assert k_args[4].dtype == _DT_FP32  # beta is fp32 for fla_npu
    assert k_kw["layout"] == "BSND" and k_kw["chunk_size"] == 64


def test_missing_bindings_dcp_samplers_gdn_and_kda_subops() -> None:
    """All 10 newly bound missing builders dispatch real upstream ABIs with valid shapes."""
    calls: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}

    def _rec(name: str) -> Any:
        def _fn(*args: Any, **kwargs: Any) -> Any:
            calls.setdefault(name, []).append((args, kwargs))
            return args[0] if args else None
        _fn.__name__ = name
        return _fn

    fla_mod = types.SimpleNamespace(
        npu_chunk_gated_delta_rule_fwd_prepare=_rec("npu_chunk_gated_delta_rule_fwd_prepare"),
        npu_chunk_fwd_h=_rec("npu_chunk_fwd_h"),
        npu_chunk_fwd_o=_rec("npu_chunk_fwd_o"),
        npu_chunk_kda_fwd_prepare=_rec("npu_chunk_kda_fwd_prepare"),
        npu_chunk_kda_fwd_finalize=_rec("npu_chunk_kda_fwd_finalize"),
        npu_solve_tri=_rec("npu_solve_tri"),
        npu_recompute_w_u_fwd=_rec("npu_recompute_w_u_fwd"),
    )
    torch = _live_like_torch()
    base_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "fla_npu.ops.ascendc": fla_mod,
            "vllm_ascend.ops.triton.query_gather_prep": types.SimpleNamespace(
                prep_query_head_major=_rec("prep_query_head_major")
            ),
            "vllm_ascend.ops.triton.sample.categorical_sample": types.SimpleNamespace(
                categorical_sample=_rec("categorical_sample")
            ),
            "vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils": types.SimpleNamespace(
                rejection_sample=_rec("rejection_sample")
            ),
            "vllm_ascend.ops.triton.kda.solve_tril": types.SimpleNamespace(
                solve_tril_kda=_rec("solve_tril_kda")
            ),
        },
        "_actual_shape": {},
    }

    # 1. dcp_query_pack
    ops.build_operator_enqueue(
        torch,
        {"builder": "dcp_query_pack", "dtype": "bf16", "shape": {"tokens": 64, "width": 576}, "strides": {"input": [9216, 576, 1]}},
        base_ctx,
    )()
    dcp_a, _ = calls["prep_query_head_major"][0]
    assert dcp_a[0].shape == (64, 16, 512) and dcp_a[1].shape == (64, 16, 64)

    # 2. categorical_sampler (width=1 flattened with aclgraph_padded_bucket=480 -> 480x6400)
    ops.build_operator_enqueue(
        torch,
        {"builder": "categorical_sampler", "dtype": "fp32", "shape": {"tokens": 3072000, "width": 1}, "aclgraph_padded_bucket": 480},
        base_ctx,
    )()
    cat_a, _ = calls["categorical_sample"][0]
    assert cat_a[0].shape == (480, 6400) and cat_a[1].shape == (480,)

    # 3. rejection_sampler (width=1 flattened with aclgraph_padded_bucket=256 -> R=256, K=6, N=1792)
    ops.build_operator_enqueue(
        torch,
        {"builder": "rejection_sampler", "dtype": "fp32", "shape": {"tokens": 1792, "width": 1}, "aclgraph_padded_bucket": 256},
        base_ctx,
    )()
    rej_a, rej_kw = calls["rejection_sample"][0]
    assert rej_a[0].shape == (1792, 128)       # target_probs
    assert rej_a[1] is None                    # draft_probs optional
    assert rej_a[2].shape == (1792,)           # draft_sampled 1D
    assert rej_a[3].shape == (257,)            # cu_num_logits R+1 starting at 0
    assert rej_a[3].values[0] == 0 and rej_a[3].values[-1] == 1792
    assert rej_a[4].shape == (1792,)           # pos 1D
    assert rej_a[10] == 6                      # max_spec_len
    assert rej_kw["use_entropy_verify"] is False

    # 4-10. GDN & KDA chunk sub-ops
    s4d = {"input": [65536, 16384, 128, 1]}
    for builder, expected_fn in (
        ("chunk_gdn_fwd_prepare", "npu_chunk_gated_delta_rule_fwd_prepare"),
        ("chunk_gdn_fwd_h", "npu_chunk_fwd_h"),
        ("chunk_gdn_fwd_o", "npu_chunk_fwd_o"),
        ("kda_chunk_products", "npu_chunk_kda_fwd_prepare"),
        ("kda_chunk_output", "npu_chunk_kda_fwd_finalize"),
        ("kda_wy_transform", "npu_recompute_w_u_fwd"),
    ):
        ops.build_operator_enqueue(
            torch,
            {"builder": builder, "dtype": "bf16", "shape": {"tokens": 1, "width": 128}, "strides": s4d},
            base_ctx,
        )()
        assert expected_fn in calls and len(calls[expected_fn]) == 1

    # kda_triangular_solve: bf16 -> npu_solve_tri(layout="bsnd")
    ops.build_operator_enqueue(
        torch,
        {"builder": "kda_triangular_solve", "dtype": "bf16", "shape": {"tokens": 1, "width": 64}, "strides": {"input": [32768, 8192, 64, 1]}},
        base_ctx,
    )()
    tri_a, tri_kw = calls["npu_solve_tri"][0]
    assert tri_a[0].shape == (1, 128, 4, 64) and tri_kw["layout"] == "bsnd"


def test_registry_completeness_all_s5c_builders_registered() -> None:
    """All Stage 5C non-exempt missing builders and core family builders exist in OPERATOR_BUILDERS."""
    required = {
        "mhc_stream_mix", "hc_pre", "hc_post", "hc_combine_norm",
        "key_pool", "indexer_quant_cache", "mla_prolog_v2", "mla_prolog_v3",
        "lightning_indexer", "kv_compress_epilog", "dcp_query_pack",
        "recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm", "chunk_kda_fwd",
        "categorical_sampler", "rejection_sampler",
        "chunk_gdn_fwd_prepare", "chunk_gdn_fwd_h", "chunk_gdn_fwd_o",
        "kda_chunk_products", "kda_chunk_output", "kda_triangular_solve", "kda_wy_transform",
        "l2_norm", "situ_activation", "mc2_dispatch_v3", "mc2_combine_v3",
    }
    missing = sorted(required - set(ops.OPERATOR_BUILDERS))
    assert missing == []
