# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R2 micro-slice W3 regression tests (Attention, MLA & KV Cache).

[Role]
  Lock every Bucket A counterexample (A9, A11, A12-common, A14, A16, A20-common)
  and every Bucket B simplification in ``operators_attention_mla.py``,
  ``operators_kv_cache.py``, and ``operators_common.py``.

[Invariants]
  * Pure CPU execution (DEV-ZERO-CTX); zero live NPU contexts.
  * Filesystem tests write strictly under pytest ``tmp_path``.

[Timeouts & Locks]
  Deterministic in-memory tests (< 2 s); zero external locks.

[Side-Effect Policy]
  Writes only inside ``tmp_path``; monkeypatch restores env vars automatically.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

from mindie_agent.profiler.bench import BenchUnmodeledOperatorError, operators as ops
from mindie_agent.profiler.bench import operators_attention_mla as ops_mla
from mindie_agent.profiler.bench import operators_kv_cache as ops_kv
from mindie_agent.profiler.bench.operators_common import (
    cold_ring_slot_count,
    resolve_kv_sequence_geometry,
    shape_evidence_problem,
    slice_ring_tensors,
)
from mindie_agent.profiler.bench.timing_ring import ColdRing, cold_ring_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_builder_silicon_fixes import _DT_BF16, _DT_FP16
from tests.profiler.test_bench_operators import FakeBackend
from tests.profiler.test_prof_ops_attn_rec_s5c import _live_like_torch

MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# A9: Indexer-cache sample must not span multiple kernel launches
# ---------------------------------------------------------------------------


def test_a9_indexer_quant_cache_int8_rejects_tokens_over_128_single_kernel_limit() -> None:
    """A9: A3 Triton indexer_quant_cache_int8 rejects tokens > 128 instead of looping 2x128."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]]] = []

    def _triton_iqc_int8(k_cache: Any, s_cache: Any, x: Any, slots: Any, **kw: Any) -> None:
        calls.append((x.shape, slots.shape, kw))

    torch_a3 = _live_like_torch()
    base_extra = {
        "cann_ops_transformer": types.SimpleNamespace(),
        "vllm_ascend.ops.triton.indexer_quant_cache_int8": types.SimpleNamespace(
            indexer_quant_cache_int8=_triton_iqc_int8
        ),
    }

    # Exact A9 counterexample: BF16, tokens=256, width=128, boundary=device_kernel.
    ctx_256 = {
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "extra_modules": base_extra,
        "_actual_shape": {},
    }
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        ops.build_operator_enqueue(
            torch_a3,
            {
                "builder": "indexer_quant_cache",
                "dtype": "bf16",
                "boundary": "device_kernel",
                "shape": {"tokens": 256, "width": 128},
            },
            ctx_256,
        )
    assert exc.value.payload["reason"] == "indexer_quant_cache_int8_tokens_exceed_single_kernel_limit"
    assert calls == []
    assert ctx_256["_actual_shape"] == {}

    # 129 tokens also exceeds the 128-token single-launch ceiling.
    with pytest.raises(BenchUnmodeledOperatorError) as exc_129:
        ops.build_operator_enqueue(
            torch_a3,
            {"builder": "indexer_quant_cache", "dtype": "bf16", "shape": {"tokens": 129, "width": 128}},
            {"device": {"ordinal": 0}, "soc_arch": "A3", "extra_modules": base_extra, "_actual_shape": {}},
        )
    assert exc_129.value.payload["reason"] == "indexer_quant_cache_int8_tokens_exceed_single_kernel_limit"
    assert calls == []

    # Boundary tokens=128 succeeds in exactly one single kernel launch.
    ctx_128 = {
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "extra_modules": base_extra,
        "_actual_shape": {},
    }
    out = ops.build_operator_enqueue(
        torch_a3,
        {"builder": "indexer_quant_cache", "dtype": "bf16", "shape": {"tokens": 128, "width": 128}},
        ctx_128,
    )()
    assert out is not None
    assert len(calls) == 1
    assert calls[0][0] == (128, 128)
    assert calls[0][1] == (128,)
    assert calls[0][2] == {"quant_mode": "int8", "round_scale": False}


# ---------------------------------------------------------------------------
# A11: MLA prolog v3 & LightningIndexer receipts must match physical operands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_dtype", ["fp16", "float16"])
def test_a11_mla_prolog_v3_rejects_fp16_instead_of_substituting_bf16(bad_dtype: str) -> None:
    """A11.1: Unquantized FP16 mla_prolog_v3 fails closed instead of allocating BF16 under dtype=fp16."""
    prolog_calls: list[dict[str, Any]] = []
    torch_live = _live_like_torch(
        npu_attrs={
            "npu_format_cast": lambda t, _code: t,
            "npu_mla_prolog_v3": lambda **kw: prolog_calls.append(kw) or kw["token_x"],
        }
    )
    ctx = {"device": {"ordinal": 0}, "soc_arch": "A5", "torch_npu": torch_live.npu, "_actual_shape": {}}
    case = {
        "builder": "mla_prolog_v3",
        "dtype": bad_dtype,
        "shape": {"tokens": 8, "width": 7168, "q_lora_rank": 1536, "heads": 16},
    }
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        ops.build_operator_enqueue(torch_live, case, ctx)
    assert exc.value.payload["reason"] == f"mla_prolog_v3_dtype_unsupported:{bad_dtype}"
    assert prolog_calls == []
    assert ctx["_actual_shape"] == {}


def test_a11_mla_prolog_v3_bf16_allocates_exact_bf16_operands() -> None:
    """A11.1 positive control: BF16 mla_prolog_v3 allocates real BF16 activations and weights."""
    prolog_calls: list[dict[str, Any]] = []
    torch_live = _live_like_torch(
        npu_attrs={
            "npu_format_cast": lambda t, _code: t,
            "npu_mla_prolog_v3": lambda **kw: prolog_calls.append(kw) or kw["token_x"],
        }
    )
    ctx = {"device": {"ordinal": 0}, "soc_arch": "A5", "torch_npu": torch_live.npu, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch_live,
        {
            "builder": "mla_prolog_v3",
            "dtype": "bf16",
            "shape": {"tokens": 8, "width": 7168, "q_lora_rank": 1536, "heads": 16},
        },
        ctx,
    )()
    assert len(prolog_calls) == 1
    kw = prolog_calls[0]
    assert kw["token_x"].dtype == _DT_BF16
    assert kw["weight_dq"].dtype == _DT_BF16
    assert kw["weight_uq_qr"].dtype == _DT_BF16
    assert kw["weight_uk"].dtype == _DT_BF16
    assert kw["weight_dkv_kr"].dtype == _DT_BF16
    assert ctx["_actual_shape"]["dtype"] == "bf16"


@pytest.mark.parametrize("soc_arch", ["A5", "A3"])
def test_a11_lightning_indexer_allocates_exact_8_heads_and_rejects_unsupported(soc_arch: str) -> None:
    """A11.2: Live BF16 lightning_indexer with heads=8 allocates 8 heads (never 32) and rejects unsupported."""
    li_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _npu_li(*args: Any, **kwargs: Any) -> Any:
        li_calls.append((args, kwargs))
        return args[0]

    torch_live = _live_like_torch(npu_attrs={"npu_lightning_indexer": _npu_li})
    ctx = {"device": {"ordinal": 0}, "soc_arch": soc_arch, "torch_npu": torch_live.npu, "_actual_shape": {}}
    case = {
        "builder": "lightning_indexer",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 8, "head_dim": 128, "kv_len": 1024},
    }
    ops.build_operator_enqueue(torch_live, case, ctx)()
    assert len(li_calls) == 1
    args, _kw = li_calls[0]
    assert args[0].shape == (16, 8, 128)  # query has exact 8 heads, NOT 32
    assert args[2].shape == (16, 8)       # weights match exact 8 heads
    assert ctx["_actual_shape"]["heads"] == 8
    assert ctx["_actual_shape"]["head_dim"] == 128
    assert "eff_heads" not in ctx["_actual_shape"]
    assert "eff_head_dim" not in ctx["_actual_shape"]

    # Explicit head_dim != 128 fails closed on live runtime rather than silently mutating operands.
    with pytest.raises(BenchUnmodeledOperatorError) as exc_hd:
        ops.build_operator_enqueue(
            torch_live,
            {
                "builder": "lightning_indexer",
                "dtype": "bf16",
                "shape": {"tokens": 16, "heads": 16, "head_dim": 64, "kv_len": 1024},
            },
            {"device": {"ordinal": 0}, "soc_arch": soc_arch, "torch_npu": torch_live.npu, "_actual_shape": {}},
        )
    assert exc_hd.value.payload["reason"] == "lightning_indexer_head_dim_unsupported:64"

    # heads > 64 fails closed on every arch.
    with pytest.raises(BenchUnmodeledOperatorError) as exc_max:
        ops.build_operator_enqueue(
            torch_live,
            {
                "builder": "lightning_indexer",
                "dtype": "bf16",
                "shape": {"tokens": 16, "heads": 128, "head_dim": 128, "kv_len": 1024},
            },
            {"device": {"ordinal": 0}, "soc_arch": soc_arch, "torch_npu": torch_live.npu, "_actual_shape": {}},
        )
    assert exc_max.value.payload["reason"] == "lightning_indexer_heads_unsupported:128"


def test_a11_lightning_indexer_a5_rejects_unsupported_head_count_instead_of_inflating_to_32() -> None:
    """A11.2: On A5, unsupported BF16 head counts (e.g. 4 or 1) raise unmodeled instead of expanding to 32."""
    li_calls: list[Any] = []
    torch_live = _live_like_torch(
        npu_attrs={"npu_lightning_indexer": lambda *a, **k: li_calls.append((a, k)) or a[0]}
    )
    for bad_heads in (1, 4, 12):
        with pytest.raises(BenchUnmodeledOperatorError) as exc:
            ops.build_operator_enqueue(
                torch_live,
                {
                    "builder": "lightning_indexer",
                    "dtype": "bf16",
                    "shape": {"tokens": 8, "heads": bad_heads, "head_dim": 128, "kv_len": 512},
                },
                {"device": {"ordinal": 0}, "soc_arch": "A5", "torch_npu": torch_live.npu, "_actual_shape": {}},
            )
        assert exc.value.payload["reason"] == f"lightning_indexer_heads_unsupported:{bad_heads}"
    assert li_calls == []


# ---------------------------------------------------------------------------
# A12-common: Honest physical q_len allocation in resolve_kv_sequence_geometry
# ---------------------------------------------------------------------------


def test_a12_resolve_kv_sequence_geometry_allocates_feasible_ragged_q_len_and_refuses_forging() -> None:
    """A12-common: Feasible explicit q_len allocates real max_q; infeasible q_len is never forged."""
    # Exact A12 counterexample: BNSD decode, tokens=4, sequences=2, requested q_len=3 -> q_lens=(3, 1).
    geom = resolve_kv_sequence_geometry(
        {
            "builder": "absorbed_mla",
            "dtype": "bf16",
            "layout": "BNSD",
            "shape": {"tokens": 4, "sequences": 2, "q_len": 3, "heads": 16, "kv_len": 512},
        },
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert geom.q_lens == (3, 1)
    assert geom.max_q == 3
    assert sum(geom.q_lens) == 4
    assert geom.cu_q_lens == (0, 3, 4)

    # Absorbed-MLA BNSD physically allocates Q extent = 3 and reports q_len=3 honestly.
    backend = FakeBackend()
    ctx = backend.context(_actual_shape={})
    case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "layout": "BNSD",
        "shape": {"tokens": 4, "sequences": 2, "q_len": 3, "heads": 16, "kv_len": 512},
    }
    ops.build_operator_enqueue(backend.torch, case, ctx)()
    _name, args, kwargs = backend.calls[-1]
    assert args[0].shape == (2, 16, 3, 512)
    assert kwargs["query_rope"].shape == (2, 16, 3, 64)
    assert kwargs["actual_seq_lengths"] == [3, 1]
    assert ctx["_actual_shape"]["q_len"] == 3
    assert shape_evidence_problem(case["shape"], ctx["_actual_shape"]) is None

    # Larger ragged bucket (tokens=784, sequences=112, q_len=8) is also physically realized.
    geom_ragged = resolve_kv_sequence_geometry(
        {
            "builder": "absorbed_mla",
            "dtype": "bf16",
            "shape": {"tokens": 784, "sequences": 112, "q_len": 8, "kv_len": 135},
        },
        builder="absorbed_mla",
        default_sequences_mode="decode_tokens",
    )
    assert len(geom_ragged.q_lens) == 112
    assert sum(geom_ragged.q_lens) == 784
    assert min(geom_ragged.q_lens) >= 1
    assert geom_ragged.max_q == 8

    # Physically infeasible q_len=4 with tokens=4, sequences=2 (max feasible is 3) is NOT forged!
    infeasible_case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "layout": "BNSD",
        "shape": {"tokens": 4, "sequences": 2, "q_len": 4, "heads": 16, "kv_len": 512},
    }
    ctx_bad = backend.context(_actual_shape={})
    ops.build_operator_enqueue(backend.torch, infeasible_case, ctx_bad)()
    _name_b, args_b, kwargs_b = backend.calls[-1]
    assert args_b[0].shape == (2, 16, 2, 512)
    assert kwargs_b["actual_seq_lengths"] == [2, 2]
    assert ctx_bad["_actual_shape"]["q_len"] == 2
    assert shape_evidence_problem(infeasible_case["shape"], ctx_bad["_actual_shape"]) == "mismatch"

    # Single-sequence infeasible q_len=5 with tokens=4 also stays honest (max_q=4).
    geom_single = resolve_kv_sequence_geometry(
        {"shape": {"tokens": 4, "sequences": 1, "q_len": 5, "kv_len": 64}},
    )
    assert geom_single.q_lens == (4,)
    assert geom_single.max_q == 4


# ---------------------------------------------------------------------------
# A14: KeyPool decode derives start_pos from history and reserves physical block 0
# ---------------------------------------------------------------------------


def test_a14_key_pool_decode_start_pos_and_non_zero_physical_blocks() -> None:
    """A14: KeyPool decode sets start_pos=kv_len-q_len and maps block_table into [1, num_blocks-1]."""
    kp_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _cann_key_pool(*args: Any, **kwargs: Any) -> Any:
        kp_calls.append((args, kwargs))
        return args[0]

    cann_mod = types.SimpleNamespace(key_pool=_cann_key_pool)
    torch_live = _live_like_torch()
    ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {"cann_ops_transformer": cann_mod},
        "_actual_shape": {},
    }

    # Exact A14 counterexample: BF16, tokens=1, sequences=1, width=4096, kv_len=4096, cmp_ratio=4.
    ops.build_operator_enqueue(
        torch_live,
        {
            "builder": "key_pool",
            "dtype": "bf16",
            "shape": {"tokens": 1, "sequences": 1, "width": 4096, "kv_len": 4096},
        },
        ctx,
    )()
    assert len(kp_calls) == 1
    args, kwargs = kp_calls[0]
    state_cache, block_table, start_pos = args[4], args[5], args[6]
    cmp_ratio = kwargs["cmp_ratio"]
    assert cmp_ratio == 4
    # Position 4095 completes 1 valid pooled row: floor((4095+1)/4) - floor(4095/4) == 1.
    assert start_pos.values == [4095]
    valid_rows = (start_pos.values[0] + 1) // cmp_ratio - start_pos.values[0] // cmp_ratio
    assert valid_rows == 1
    # Physical block 0 is reserved; 32 usable pages map to [1..32] inside 33 total blocks.
    assert state_cache.shape == (33, 128, 256)
    assert block_table.values == [list(range(1, 33))]
    assert all(pid >= 1 and pid < state_cache.shape[0] for row in block_table.values for pid in row)

    # Multi-sequence decode: disjoint physical block ranges, zero block-0 entries, history-derived start_pos.
    kp_calls.clear()
    ops.build_operator_enqueue(
        torch_live,
        {
            "builder": "key_pool",
            "dtype": "bf16",
            "shape": {"tokens": 4, "sequences": 2, "q_len": 3, "width": 4096, "kv_len": 256},
        },
        {"device": {"ordinal": 0}, "soc_arch": "A5", "extra_modules": {"cann_ops_transformer": cann_mod}, "_actual_shape": {}},
    )()
    args2, _kw2 = kp_calls[0]
    sc2, bt2, sp2 = args2[4], args2[5], args2[6]
    assert sp2.values == [253, 255]  # 256 - 3 == 253, 256 - 1 == 255
    assert bt2.values == [[1, 2], [3, 4]]
    assert sc2.shape == (5, 128, 256)


# ---------------------------------------------------------------------------
# A16 & Bucket B.1: Delegate JIT locking/recovery/caching to provider builder.load()
# ---------------------------------------------------------------------------


def test_a16_and_bucket_b_cann_ext_loader_preserves_live_build_and_honest_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A16/B1: Profiler never creates custom lockfiles, never deletes TORCH_EXTENSIONS_DIR files, never fakes True."""
    # Deleted profiler-side locking/cleanup helpers and alternate cache globals must be gone.
    assert not hasattr(ops_kv, "_clean_incomplete_jit_dir")
    assert not hasattr(ops_kv, "_resolve_torch_ext_build_dir")
    assert not hasattr(ops_kv, "_LOADED_CANN_EXTS")

    # Exact A16 counterexample: another process holds CANN key_pool.compile.lock during first build.
    ext_root = tmp_path / "shared_torch_ext"
    kp_dir = ext_root / "key_pool"
    kp_dir.mkdir(parents=True)
    cann_lock = ext_root / "key_pool.compile.lock"
    build_ninja = kp_dir / "build.ninja"
    obj_file = kp_dir / "key_pool.o"
    torch_lock = kp_dir / "lock"
    for path in (cann_lock, build_ninja, obj_file, torch_lock):
        path.write_bytes(b"in-progress-serving-build")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(ext_root))

    load_count = 0

    def _provider_load() -> None:
        nonlocal load_count
        load_count += 1
        # Every file belonging to the concurrent serving build must still be intact.
        assert cann_lock.read_bytes() == b"in-progress-serving-build"
        assert build_ninja.read_bytes() == b"in-progress-serving-build"
        assert obj_file.read_bytes() == b"in-progress-serving-build"
        assert torch_lock.read_bytes() == b"in-progress-serving-build"

    fake_mod = types.SimpleNamespace(key_pool_op_builder=types.SimpleNamespace(load=_provider_load))
    live_torch = _live_like_torch()
    ctx = {"extra_modules": {"cann_ops_transformer.ops.attention.key_pool.key_pool": fake_mod}}

    # Repeated calls delegate caching to builder.load() rather than profiler-side _LOADED_CANN_EXTS.
    assert ops_kv.ensure_cann_ext_loaded(
        live_torch, "key_pool", "cann_ops_transformer.ops.attention.key_pool.key_pool", "key_pool_op_builder", ctx
    ) is True
    assert ops_kv.ensure_cann_ext_loaded(
        live_torch, "key_pool", "cann_ops_transformer.ops.attention.key_pool.key_pool", "key_pool_op_builder", ctx
    ) is True
    assert load_count == 2
    assert not (ext_root / ".mindie_jit_key_pool.lock").exists()

    # Absent loader or missing builder attribute returns False (never fake True).
    no_builder = types.SimpleNamespace()
    assert ops_kv.ensure_cann_ext_loaded(
        live_torch, "key_pool", "fake.empty", "key_pool_op_builder",
        {"extra_modules": {"fake.empty": no_builder}},
    ) is False

    # OSError returns False; TimeoutError propagates.
    def _os_err() -> None:
        raise OSError("disk busy")

    assert ops_kv.ensure_cann_ext_loaded(
        live_torch, "key_pool", "fake.oserr", "b",
        {"extra_modules": {"fake.oserr": types.SimpleNamespace(b=types.SimpleNamespace(load=_os_err))}},
    ) is False


# ---------------------------------------------------------------------------
# A20-common: Single-slot fallback honesty & no multi-slot hot degradation
# ---------------------------------------------------------------------------


def test_a20_common_single_slot_fallback_stays_single_slot_and_flags_ctx_honestly() -> None:
    """A20-common: L2=128MiB, slot=320MiB, cap=600MiB small op stays slots=1 and blocks hot control."""
    backend = FakeBackend()
    ring_plan = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    assert ring_plan["single_slot_fallback"] is True
    assert ring_plan["slots"] == 1
    ring = ColdRing(backend.torch, ring_plan, ordinal=0).allocate()

    # Exact A20 counterexample: eager BF16 vector add tokens=1, width=128 (~768 B working set).
    ctx = backend.context(
        ring=ring,
        ring_plan=ring_plan,
        budget={"cap_bytes": 600 * MIB},
        explicit_l2_flush=True,
        _ring_arena={},
    )
    slots = cold_ring_slot_count({"cold_ring": True}, ctx, 768)
    assert slots == 1
    assert ctx["_single_slot_l2_flush_required"] is True
    assert ctx["_cold_coverage"]["single_slot_fallback"] is True
    assert ctx["_cold_coverage"]["slots"] == 1
    assert ctx["_cold_coverage"]["qualified"] is True

    # slice_ring_tensors slices 1 view inside the single-slot ring (zero rotating standalone buffers).
    views = slice_ring_tensors(
        backend.torch,
        ctx,
        num_slots=slots,
        dims=(1, 128),
        dtype=backend.torch.bfloat16,
        dtype_name="bf16",
        device="npu:0",
    )
    assert len(views) == 1

    # hot=True never degrades to multi-slot rotation, and under cap=600 MiB refuses over-budget hot buffer.
    hot_ctx = backend.context(
        ring=ring,
        ring_plan=ring_plan,
        budget={"cap_bytes": 600 * MIB},
        hot=True,
        _ring_arena={},
    )
    assert cold_ring_slot_count({"cold_ring": True}, hot_ctx, 768) == 1
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        slice_ring_tensors(
            backend.torch,
            hot_ctx,
            num_slots=64,
            dims=(1, 128),
            dtype=backend.torch.bfloat16,
            dtype_name="bf16",
            device="npu:0",
        )


def test_a20_common_single_slot_flag_is_monotonic_across_nodes_in_same_case() -> None:
    """Once a node in a case triggers single-slot eviction, a smaller trailing node must not clear the flag."""
    ring_plan = cold_ring_plan(128 * MIB)
    fake_ring = types.SimpleNamespace(allocated=True, allocated_bytes=ring_plan["total_bytes"], plan=ring_plan)
    ctx: dict[str, Any] = {
        "ring": fake_ring,
        "ring_plan": ring_plan,
        "budget": {"cap_bytes": 8 * 1024 * MIB},
        "explicit_l2_flush": True,
    }
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 4_300_000_000) == 1
    assert ctx["_single_slot_l2_flush_required"] is True
    # Subsequent tiny node in the same case must keep _single_slot_l2_flush_required=True.
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 1024) >= 2
    assert ctx["_single_slot_l2_flush_required"] is True


# ---------------------------------------------------------------------------
# Bucket B.2 & B.3: _cast_prolog_weight_nz & dead with_indices removal
# ---------------------------------------------------------------------------


def test_bucket_b_cast_prolog_weight_nz_reads_once_restores_and_propagates_errors() -> None:
    """Bucket B.2: Toggle only when restorable, read setting once, restore on error, propagate write failures."""
    # 1. Readable allow_internal_format=False: reads attribute once (never calls _npu_getOption),
    #    toggles True during cast, and restores False even when cast raises.
    get_opt_calls = 0

    def _spy_get_opt(_key: str) -> str:
        nonlocal get_opt_calls
        get_opt_calls += 1
        return "disable"

    cfg_readable = types.SimpleNamespace(allow_internal_format=False)
    torch_r = _live_like_torch(
        npu_attrs={
            "config": cfg_readable,
            "npu_format_cast": lambda _t, _c: (_ for _ in ()).throw(RuntimeError("cast boom")),
        }
    )
    ctx_r = {
        "soc_arch": "A3",
        "torch_npu": types.SimpleNamespace(_C=types.SimpleNamespace(_npu_getOption=_spy_get_opt)),
    }
    with pytest.raises(RuntimeError, match="cast boom"):
        ops_mla._cast_prolog_weight_nz(torch_r, torch_r.zeros(4, 4, dtype=_DT_BF16), ctx_r)
    assert get_opt_calls == 0
    assert cfg_readable.allow_internal_format is False

    # 2. Unreadable write-only config without _npu_getOption: cannot be restored -> must NOT toggle!
    writes: list[bool] = []

    class _WriteOnlyCfg:
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "allow_internal_format":
                writes.append(bool(value))

    torch_unrestorable = _live_like_torch(
        npu_attrs={"config": _WriteOnlyCfg(), "npu_format_cast": lambda t, _c: t}
    )
    ops_mla._cast_prolog_weight_nz(
        torch_unrestorable,
        torch_unrestorable.zeros(4, 4, dtype=_DT_BF16),
        {"soc_arch": "A3", "torch_npu": types.SimpleNamespace()},
    )
    assert writes == []

    # 3. Write-only config where _npu_getOption reports "enable" -> already enabled -> must NOT toggle!
    torch_already_on = _live_like_torch(
        npu_attrs={"config": _WriteOnlyCfg(), "npu_format_cast": lambda t, _c: t}
    )
    ops_mla._cast_prolog_weight_nz(
        torch_already_on,
        torch_already_on.zeros(4, 4, dtype=_DT_BF16),
        {
            "soc_arch": "A3",
            "torch_npu": types.SimpleNamespace(_C=types.SimpleNamespace(_npu_getOption=lambda _k: b"enable")),
        },
    )
    assert writes == []

    # 4. Failed write on allow_internal_format propagates (never masked by broad except).
    class _FailingWriteCfg:
        allow_internal_format = False

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "allow_internal_format":
                raise RuntimeError("setter failed")
            super().__setattr__(name, value)

    torch_fail = _live_like_torch(
        npu_attrs={"config": _FailingWriteCfg(), "npu_format_cast": lambda t, _c: t}
    )
    with pytest.raises(RuntimeError, match="setter failed"):
        ops_mla._cast_prolog_weight_nz(
            torch_fail, torch_fail.zeros(4, 4, dtype=_DT_BF16), {"soc_arch": "A3"}
        )


def test_bucket_b_indexer_or_cache_builder_has_no_dead_with_indices_param() -> None:
    """Bucket B.3: Dead with_indices parameter removed; mla_kv_compressor uses 2-operand path."""
    with pytest.raises(TypeError):
        ops_mla._indexer_or_cache_builder(
            builder="mla_kv_compressor",
            upstream_abi="aclnnCompressor",
            candidates=("mla_kv_compressor",),
            with_indices=True,  # type: ignore[call-arg]
        )

    backend = FakeBackend()
    ctx = backend.context()
    ops.build_operator_enqueue(
        backend.torch,
        {"builder": "mla_kv_compressor", "dtype": "bf16", "shape": {"tokens": 4, "width": 64, "kv_len": 16}},
        ctx,
    )()
    name, args, kwargs = backend.calls[-1]
    assert name == "compressor_from_projected"
    assert len(args) == 2
    assert kwargs == {}
