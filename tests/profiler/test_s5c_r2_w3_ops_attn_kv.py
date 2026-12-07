# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C R2 attention and KV geometry, loader ownership, and live dispatch."""

import os
import shutil
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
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
from tests.profiler.live_npu_bench_support import require_live_npu

MIB = 1024 * 1024


@pytest.fixture(scope="module")
def triton_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("triton-cache")


@pytest.fixture(scope="module")
def cann_cache(tmp_path_factory):
    import pwd

    cache = tmp_path_factory.mktemp("cann-extensions")
    # The installed CANN package eagerly imports several extensions. Stage the
    # login account's previously built, fingerprinted extensions in pytest's
    # cache so the provider can validate and reuse them with its normal loader.
    default = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache/torch_extensions"
    source = Path(os.environ.get("MINDIE_LIVE_CANN_CACHE", str(default)))
    for fingerprint in source.glob("*.compile.fprint"):
        name = fingerprint.name.removesuffix(".compile.fprint")
        builds = sorted(source.glob(f"py*/{name}/{name}.so"))
        if len(builds) == 1:
            target = cache / name
            target.mkdir()
            shutil.copy2(builds[0], target / builds[0].name)
            shutil.copy2(fingerprint, cache / fingerprint.name)
    return cache


@pytest.fixture
def npu(tmp_path, monkeypatch, triton_cache, cann_cache):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(cann_cache))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_cache))
    toolkit = os.environ.get("ASCEND_TOOLKIT_LATEST_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if toolkit:
        monkeypatch.syspath_prepend(str(Path(toolkit) / "python/site-packages"))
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
def test_a9_indexer_quant_cache_int8_rejects_tokens_over_128_single_kernel_limit(npu):
    case = {"builder": "indexer_quant_cache", "dtype": "bf16", "boundary": "device_kernel"}
    shape = {"width": 128}
    for tokens in (256, 129):
        actual = {}
        with pytest.raises(BenchUnmodeledOperatorError) as exc:
            _build(
                npu,
                {**case, "shape": {**shape, "tokens": tokens}},
                soc_arch="A3",
                _actual_shape=actual,
            )
        assert (
            exc.value.payload["reason"]
            == "indexer_quant_cache_int8_tokens_exceed_single_kernel_limit"
        )
        assert actual == {}
    enqueue, args, actual = _build(npu, {**case, "shape": {**shape, "tokens": 128}}, soc_arch="A3")
    assert args["iqc_int8_source"](0).shape == (128, 128)
    assert args["slot_idx"].tolist() == list(range(128))
    assert args["op"].__name__ == "indexer_quant_cache_int8"
    assert actual["tokens"] == 128
    out = _run(npu, enqueue)
    assert out.dtype == npu[0].int8
    assert out.shape[-2:] == (1, 128)


@pytest.mark.live_npu
@pytest.mark.parametrize("bad_dtype", ["fp16", "float16"])
def test_a11_mla_prolog_v3_rejects_fp16_instead_of_substituting_bf16(npu, bad_dtype):
    torch, _ = npu
    actual = {}
    before = torch.npu.memory_allocated()
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        _build(
            npu,
            {
                "builder": "mla_prolog_v3",
                "dtype": bad_dtype,
                "shape": {"tokens": 8, "width": 7168, "q_lora_rank": 1536, "heads": 16},
            },
            _actual_shape=actual,
        )
    assert exc.value.payload["reason"] == f"mla_prolog_v3_dtype_unsupported:{bad_dtype}"
    assert actual == {}
    assert torch.npu.memory_allocated() == before


@pytest.mark.live_npu
def test_a11_mla_prolog_v3_bf16_allocates_exact_bf16_operands(npu):
    torch, _ = npu
    enqueue, args, actual = _build(
        npu,
        {
            "builder": "mla_prolog_v3",
            "dtype": "bf16",
            "shape": {"tokens": 8, "width": 1024, "q_lora_rank": 1536, "heads": 8},
        },
    )
    assert args["token_x"].dtype == torch.bfloat16
    assert args["weight_dq"].dtype == torch.bfloat16
    assert args["weight_uq_qr"].dtype == torch.bfloat16
    assert args["weight_uk"].dtype == torch.bfloat16
    assert args["weight_dkv_kr"].dtype == torch.bfloat16
    assert actual["dtype"] == "bf16"
    assert _run(npu, enqueue) is not None


@pytest.mark.live_npu
@pytest.mark.parametrize("soc_arch", ["A5", "A3"])
def test_a11_lightning_indexer_allocates_exact_8_heads_and_rejects_unsupported(npu, soc_arch):
    case = {"builder": "lightning_indexer", "dtype": "bf16"}
    shape = {"tokens": 16, "heads": 8, "head_dim": 128, "kv_len": 1024}
    enqueue, args, actual = _build(npu, {**case, "shape": shape}, soc_arch=soc_arch)
    assert args["src_ring"][0].shape == (16, 8, 128)
    assert args["weights"].shape == (16, 8)
    assert actual["heads"] == 8
    assert actual["head_dim"] == 128
    assert "eff_heads" not in actual
    assert "eff_head_dim" not in actual
    assert _run(npu, enqueue) is not None
    with pytest.raises(BenchUnmodeledOperatorError) as exc_hd:
        _build(npu, {**case, "shape": {**shape, "heads": 16, "head_dim": 64}}, soc_arch=soc_arch)
    assert exc_hd.value.payload["reason"] == "lightning_indexer_head_dim_unsupported:64"
    with pytest.raises(BenchUnmodeledOperatorError) as exc_max:
        _build(npu, {**case, "shape": {**shape, "heads": 128}}, soc_arch=soc_arch)
    assert exc_max.value.payload["reason"] == "lightning_indexer_heads_unsupported:128"


@pytest.mark.live_npu
@pytest.mark.parametrize("heads", [1, 4, 12])
def test_a11_lightning_indexer_a5_rejects_unsupported_head_count_instead_of_inflating_to_32(
    npu, heads
):
    actual = {}
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        _build(
            npu,
            {
                "builder": "lightning_indexer",
                "dtype": "bf16",
                "shape": {"tokens": 8, "heads": heads, "head_dim": 128, "kv_len": 512},
            },
            _actual_shape=actual,
        )
    assert exc.value.payload["reason"] == f"lightning_indexer_heads_unsupported:{heads}"
    assert actual == {}


def test_a12_resolve_kv_sequence_geometry_allocates_feasible_ragged_q_len_and_refuses_forging():
    case = {"builder": "absorbed_mla", "dtype": "bf16", "layout": "BNSD"}
    shape = {"tokens": 4, "sequences": 2, "q_len": 3, "heads": 16, "kv_len": 512}
    geom = resolve_kv_sequence_geometry({**case, "shape": shape}, builder="absorbed_mla")
    assert geom.q_lens == (3, 1)
    assert geom.max_q == 3
    assert sum(geom.q_lens) == 4
    assert geom.cu_q_lens == (0, 3, 4)
    assert geom.kv_lens == (512, 512)
    ragged = resolve_kv_sequence_geometry(
        {**case, "shape": {"tokens": 784, "sequences": 112, "q_len": 8, "kv_len": 135}},
        builder="absorbed_mla",
    )
    assert len(ragged.q_lens) == 112
    assert sum(ragged.q_lens) == 784
    assert min(ragged.q_lens) >= 1
    assert ragged.max_q == 8
    invalid = resolve_kv_sequence_geometry(
        {**case, "shape": {**shape, "q_len": 4}}, builder="absorbed_mla"
    )
    assert invalid.q_lens == (2, 2)
    assert invalid.max_q == 2
    single = resolve_kv_sequence_geometry(
        {"shape": {"tokens": 4, "sequences": 1, "q_len": 5, "kv_len": 64}}
    )
    assert single.q_lens == (4,)
    assert single.max_q == 4


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "requested,seq_lens,extent,problem", [(3, [3, 1], 3, None), (4, [2, 2], 2, "mismatch")]
)
def test_a12_absorbed_mla_real_ragged_operands(npu, requested, seq_lens, extent, problem):
    shape = {"tokens": 4, "sequences": 2, "q_len": requested, "heads": 16, "kv_len": 512}
    enqueue, args, actual = _build(
        npu,
        {
            "builder": "absorbed_mla",
            "dtype": "bf16",
            "layout": "BNSD",
            "shape": shape,
        },
    )
    assert args["q_nope_ring"][0].shape == (2, 16, extent, 512)
    assert args["q_rope_ring"][0].shape == (2, 16, extent, 64)
    assert args["actual_seq_q"] == seq_lens
    assert actual["q_len"] == extent
    assert shape_evidence_problem(shape, actual) == problem
    assert _run(npu, enqueue) is not None


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "shape,positions,pages,cache_shape",
    [
        (
            {"tokens": 1, "sequences": 1, "width": 4096, "kv_len": 4096},
            [4095],
            [list(range(1, 33))],
            (33, 128, 256),
        ),
        (
            {"tokens": 4, "sequences": 2, "q_len": 3, "width": 4096, "kv_len": 256},
            [253, 255],
            [[1, 2], [3, 4]],
            (5, 128, 256),
        ),
    ],
)
def test_a14_key_pool_decode_start_pos_and_non_zero_physical_blocks(
    npu, shape, positions, pages, cache_shape
):
    enqueue, args, actual = _build(npu, {"builder": "key_pool", "dtype": "bf16", "shape": shape})
    assert args["cmp_ratio"] == 4
    assert args["start_pos"].tolist() == positions
    assert args["state_cache"].shape == cache_shape
    assert args["block_table"].tolist() == pages
    assert args["block_table"].min().item() == 1
    assert args["block_table"].max().item() == cache_shape[0] - 1
    assert actual["start_positions"] == positions
    assert actual["pooled_rows"] == len(positions)
    _run(npu, enqueue)


def test_a16_and_bucket_b_cann_ext_loader_preserves_live_build_and_honest_return(
    tmp_path, monkeypatch
):
    from os import fstat

    assert not hasattr(ops_kv, "_clean_incomplete_jit_dir")
    assert not hasattr(ops_kv, "_resolve_torch_ext_build_dir")
    assert not hasattr(ops_kv, "_LOADED_CANN_EXTS")
    ext_root = tmp_path / "torch_extensions"
    build_dir = ext_root / "key_pool"
    build_dir.mkdir(parents=True)
    marker = build_dir / "build.log"
    marker.write_bytes(b"building key_pool\n")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(ext_root))
    with marker.open("rb") as handle:
        before = fstat(handle.fileno())
        assert (
            ops_kv.ensure_cann_ext_loaded(None, "key_pool", "no_such_provider", "builder", {})
            is False
        )
        assert fstat(handle.fileno()).st_ino == before.st_ino
        assert marker.stat().st_ino == before.st_ino
        assert handle.read() == b"building key_pool\n"
    assert marker.stat().st_size == len(b"building key_pool\n")
    assert list(ext_root.iterdir()) == [build_dir]
    assert list(build_dir.iterdir()) == [marker]


@pytest.mark.live_npu
def test_a16_cann_loader_uses_installed_key_pool_builder(npu, tmp_path, monkeypatch):
    torch, base = npu
    marker = tmp_path / "another-extension-build.log"
    marker.write_text("active extension build\n")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    path = "cann_ops_transformer.ops.attention.key_pool.key_pool"
    assert (
        ops_kv.ensure_cann_ext_loaded(torch, "key_pool", path, "key_pool_op_builder", base) is True
    )
    assert (
        ops_kv.ensure_cann_ext_loaded(torch, "key_pool", path, "key_pool_op_builder", base) is True
    )
    assert (
        ops_kv.ensure_cann_ext_loaded(torch, "key_pool", path, "unregistered_builder", base)
        is False
    )
    assert marker.read_text() == "active extension build\n"
    assert not (tmp_path / ".mindie_jit_key_pool.lock").exists()


def test_a20_common_single_slot_fallback_stays_single_slot_and_flags_ctx_honestly():
    plan = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    assert plan["single_slot_fallback"] is True
    assert plan["slots"] == 1
    assert plan["explicit_l2_flush_required"] is True
    assert plan["total_bytes"] == 320 * MIB
    ctx = {"ring_plan": plan, "budget": {"cap_bytes": 600 * MIB}, "explicit_l2_flush": True}
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 768) == 1
    assert ctx["_single_slot_l2_flush_required"] is True
    assert ctx["_cold_coverage"]["single_slot_fallback"] is True
    assert ctx["_cold_coverage"]["slots"] == 1
    assert ctx["_cold_coverage"]["qualified"] is True
    hot_ctx = {**ctx, "hot": True}
    assert cold_ring_slot_count({"cold_ring": True}, hot_ctx, 768) == 1


@pytest.mark.live_npu
def test_a20_single_slot_uses_real_ring_storage(npu):
    torch, _ = npu
    plan = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    ring = ColdRing(torch, plan, ordinal=0).allocate()
    ctx = {
        "ring": ring,
        "ring_plan": plan,
        "_ring_arena": {},
        "explicit_l2_flush": True,
        "budget": {"cap_bytes": 600 * MIB},
    }
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 768) == 1
    typed = {"dtype": torch.bfloat16, "dtype_name": "bf16", "device": "npu:0"}
    views = slice_ring_tensors(torch, ctx, num_slots=1, dims=(1, 128), **typed)
    assert len(views) == 1
    assert views[0].shape == (1, 128)
    assert views[0].untyped_storage().nbytes() == 320 * MIB
    assert ring.allocated_bytes == 320 * MIB
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        slice_ring_tensors(torch, {**ctx, "hot": True}, num_slots=64, dims=(1, 128), **typed)


def test_a20_common_single_slot_flag_is_monotonic_across_nodes_in_same_case():
    plan = cold_ring_plan(128 * MIB)
    ctx = {"ring_plan": plan, "budget": {"cap_bytes": 8 * 1024 * MIB}, "explicit_l2_flush": True}
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 4_300_000_000) == 1
    assert ctx["_single_slot_l2_flush_required"] is True
    assert cold_ring_slot_count({"cold_ring": True}, ctx, 1024) >= 2
    assert ctx["_single_slot_l2_flush_required"] is True


@pytest.mark.live_npu
@pytest.mark.parametrize("enabled", [False, True])
def test_bucket_b_cast_prolog_weight_nz_reads_once_restores_and_propagates_errors(npu, enabled):
    torch, base = npu
    ctx = {**base, "soc_arch": "A3"}
    config = torch.npu.config
    previous = ops_mla._read_internal_format_setting(config, ctx)
    assert isinstance(previous, bool)
    config.allow_internal_format = enabled
    try:
        assert ops_mla._read_internal_format_setting(config, ctx) is enabled
        nd = torch.zeros((128, 128), device="npu:0", dtype=torch.bfloat16)
        result = ops_mla._cast_prolog_weight_nz(torch, nd, ctx)
        assert result.shape == nd.shape
        assert result.dtype == nd.dtype
        assert ops_mla._read_internal_format_setting(config, ctx) is enabled
        cpu = nd.cpu()
        with pytest.raises(RuntimeError):
            ops_mla._cast_prolog_weight_nz(torch, cpu, ctx)
        assert ops_mla._read_internal_format_setting(config, ctx) is enabled
    finally:
        config.allow_internal_format = previous


def test_bucket_b_indexer_or_cache_builder_has_no_dead_with_indices_param():
    with pytest.raises(TypeError, match="unexpected keyword argument 'with_indices'"):
        ops_mla._indexer_or_cache_builder(
            builder="mla_kv_compressor",
            upstream_abi="aclnnCompressor",
            candidates=("mla_kv_compressor",),
            with_indices=True,
        )
    assert "mla_kv_compressor" in ops.OPERATOR_BUILDERS


@pytest.mark.live_npu
def test_bucket_b_mla_kv_compressor_real_operands(npu):
    enqueue, args, actual = _build(
        npu,
        {
            "builder": "mla_kv_compressor",
            "dtype": "bf16",
            "shape": {"tokens": 4, "width": 64, "kv_len": 16},
        },
    )
    assert args["op"].__name__ == "compressor_from_projected"
    assert args["source"](0).shape == (4, 64)
    assert args["cache_ring"][0].shape == (16, 64)
    assert actual["total_kv_tokens"] == 16
    assert _run(npu, enqueue) is not None
