# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C attention, recurrent, sampler and mHC bindings on Ascend."""

import os
import shutil
from importlib import import_module
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_attention_mla import _mla_prolog_legal_he
from mindie_agent.profiler.bench.operators_common import (
    bootstrap_vllm_ascend_custom_op_env,
    resolved_kernel_name,
)
from mindie_agent.profiler.bench.operators_kv_cache import ensure_cann_ext_loaded
from tests.profiler.live_npu_bench_support import require_live_npu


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
    bootstrap_vllm_ascend_custom_op_env()
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "device": {"ordinal": 0}, "soc_arch": "A5"}


def _build(npu, builder, shape, dtype="bf16", **case_attrs):
    torch, base = npu
    ctx = {**base, "_actual_shape": {}}
    enqueue = ops.build_operator_enqueue(
        torch, {"builder": builder, "shape": shape, "dtype": dtype, **case_attrs}, ctx
    )
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    return enqueue, step, getclosurevars(step).nonlocals, ctx["_actual_shape"]


def _run(torch, enqueue):
    result = enqueue()
    torch.npu.synchronize()
    return result


@pytest.fixture
def mhc_mix(npu, rows, dtype):
    # Resolve the installed provider and prepare input buffers before launching
    # the kernel whose output and dispatch are asserted in the test.
    return _build(npu, "mhc_stream_mix", {"tokens": rows, "width": 4}, dtype)


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "rows,dtype,direct", [(1024, "fp32", True), (1024, "bf16", False), (256, "fp32", False)]
)
def test_p2_mhc_stream_mix_a5_fp32_large_rows_uses_1d_kernel(npu, mhc_mix, rows, dtype, direct):
    torch, _ = npu
    enqueue, step, args, actual = mhc_mix
    assert (step.__name__ == "_run_hc_1d") is direct
    assert args["x_ring"][0].shape == (rows, 16)
    assert args["gate_ring"][0].shape == (rows, 16)
    if direct:
        assert args["rows"] == rows
        assert args["tiles"] == 1
        assert args["block_size"] == 512
    else:
        assert args["hc_count"] == 4
        assert args["op"].__name__ == "hc_gate_mix"
    assert actual["streams"] == 4
    assert actual["group_dim"] == 4
    assert actual["hc_input_dim"] == 16
    out = _run(torch, enqueue)
    assert out.shape == (rows, 4)
    assert out.dtype == {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.live_npu
def test_p6_key_pool_10_arg_schema_and_stride_dim(npu):
    torch, _ = npu
    enqueue, _, args, actual = _build(
        npu, "key_pool", {"tokens": 128, "width": 4096}, strides={"input": [8192, 4096, 1]}
    )
    source = getclosurevars(args["kp_source"]).nonlocals["hidden_ring"][0]
    assert source.shape == (128, 4096)
    assert source.dtype == torch.bfloat16
    assert args["wk"].shape == (128, 4096)
    assert args["gate_weight"].shape == (128, 4096)
    assert args["ape"].shape == (4, 128)
    assert args["state_cache"].ndim == 3
    assert args["state_cache"].shape[-1] == 256
    assert args["block_table"].ndim == 2
    assert args["start_pos"].tolist() == [0]
    assert args["norm_weight"].shape == (128,)
    assert args["norm_bias"].shape == (128,)
    assert args["cmp_ratio"] == 4
    assert args["cu_seqlens"].tolist() == [0, 128]
    assert actual["pooled_rows"] == 32
    _run(torch, enqueue)


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "arch,dtype,tokens,storage,mode",
    [
        ("A5", "fp8_e4m3", 32, "uint8", "fp8"),
        ("A3", "bf16", 64, "int8", "int8"),
        ("A3", "bf16", 128, "int8", "int8"),
    ],
)
def test_p6_indexer_quant_cache_a5_fp8_and_a3_int8_chunking(
    npu, arch, dtype, tokens, storage, mode
):
    torch, base = npu
    # The A3 context selects the INT8 provider. The kernel still executes on the assigned A5.
    configured = torch, {**base, "soc_arch": arch}
    n = 132 if arch == "A5" else 129
    reason = (
        "indexer_quant_cache_width_unsupported:132"
        if arch == "A5"
        else ("indexer_quant_cache_int8_tokens_exceed_single_kernel_limit")
    )
    invalid_shape = {"tokens": tokens, "width": n} if arch == "A5" else {"tokens": n, "width": 128}
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        _build(configured, "indexer_quant_cache", invalid_shape, dtype)
    assert exc.value.payload["reason"] == reason
    enqueue, step, args, actual = _build(
        configured, "indexer_quant_cache", {"tokens": tokens, "width": 128}, dtype
    )
    source = args["iqc_source"] if arch == "A5" else args["iqc_int8_source"]
    assert source(0).shape == (tokens, 128)
    assert source(0).dtype == torch.bfloat16
    assert args["slot_idx"].tolist() == list(range(tokens))
    scale = (args["scale_ring"] if arch == "A5" else args["scale_cache_ring"])[0]
    assert scale.shape[-2:] == (1, 1)
    assert scale.dtype == (torch.float32 if arch == "A5" else torch.float16)
    assert (args["q_mode"] if arch == "A5" else step.__name__) == (
        mode if arch == "A5" else "iqc_int8_step"
    )
    assert actual["width"] == 128
    out = _run(torch, enqueue)
    assert out.shape[-2:] == (1, 128)
    assert out.dtype == getattr(torch, storage)


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "builder,shape,strides,seq_lens,state_shape,state_dtype",
    [
        (
            "recurrent_gated_delta_rule",
            {"tokens": 1, "width": 128},
            {"input": [393216, 16384, 128, 1]},
            [0, 1],
            (1, 24, 128, 128),
            "float32",
        ),
        (
            "recurrent_gated_delta_rule",
            {
                "tokens": 16,
                "sequences": 4,
                "q_len": 4,
                "state_len": 32,
                "heads": 8,
                "head_dim": 128,
            },
            {},
            [0, 4, 4, 4, 4],
            (32, 8, 128, 128),
            "float32",
        ),
        (
            "recurrent_gdn_recover_ssm",
            {"tokens": 8, "sequences": 2, "q_len": 4, "heads": 8, "head_dim": 128},
            {},
            [0, 4, 4],
            (8, 8, 128, 128),
            "float32",
        ),
    ],
)
def test_p9_recurrent_gdn_fla_npu_leading_zero_and_stub_isolation(
    npu, builder, shape, strides, seq_lens, state_shape, state_dtype
):
    torch, _ = npu
    enqueue, _, args, actual = _build(npu, builder, shape, strides=strides)
    op = args["op"]
    assert op.__module__.startswith("fla_npu")
    seq = args["lengths"] if "state_len" in shape else args["rec_lens"]
    assert seq.tolist() == seq_lens
    assert seq.dtype == torch.int32
    assert args["state"].shape == state_shape
    assert args["state"].dtype == getattr(torch, state_dtype)
    q = args["q"] if "state_len" in shape else args["q_ring"]
    assert q[0].shape == (shape["tokens"], state_shape[1], 128)
    assert actual["heads"] == state_shape[1]
    assert _run(torch, enqueue) is not None


@pytest.mark.live_npu
def test_p9_native_torch_npu_recurrent_uses_lengths_without_leading_zero(npu):
    torch, base = npu
    native = torch, {**base, "extra_modules": {"fla_npu.ops.ascendc": None}}
    enqueue, _, args, actual = _build(
        native,
        "recurrent_gated_delta_rule",
        {"tokens": 4, "sequences": 1, "heads": 8, "head_dim": 128},
    )
    assert args["op"] is base["torch_npu"].npu_recurrent_gated_delta_rule
    assert args["rec_lens"].tolist() == [4]
    assert actual["actual_executed_shape"] == [4, 8, 128]
    assert _run(torch, enqueue) is not None


def test_mla_prolog_v3_he_alignment_contract():
    assert _mla_prolog_legal_he(2112, 512, live_runtime=True) == 2048
    assert _mla_prolog_legal_he(7680, 512, live_runtime=True) == 7680
    assert _mla_prolog_legal_he(512, 512, live_runtime=True) == 1024
    assert _mla_prolog_legal_he(8193, 512, live_runtime=True) == 8192


@pytest.mark.live_npu
def test_p12_mla_prolog_v3_dtype_he_hcq_nd_uk_and_a3_internal_format(npu):
    torch, base = npu
    npu_api = base["torch_npu"]
    previous = npu_api._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    enqueue, _, args, actual = _build(
        (torch, {**base, "soc_arch": "A3"}),
        "mla_prolog_v3",
        {"tokens": 6, "width": 2112, "heads": 1},
    )
    for name, shape in {
        "token_x": (6, 2048),
        "weight_dq": (2048, 1536),
        "weight_uq_qr": (1536, 192),
        "weight_uk": (1, 128, 512),
        "weight_dkv_kr": (2048, 576),
    }.items():
        assert args[name].shape == shape
        assert args[name].dtype == torch.bfloat16
        assert args[name].device.type == "npu"
    assert [
        npu_api.get_npu_format(args[name])
        for name in ("weight_dq", "weight_uq_qr", "weight_dkv_kr")
    ] == [29, 29, 29]
    assert npu_api.get_npu_format(args["weight_uk"]) == 2
    assert npu_api._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == previous
    assert args["v3_extra"]["weight_quant_mode"] == 0
    assert args["v3_extra"]["query_norm_flag"] is True
    assert args["v3_extra"]["tile_size"] == 128
    assert actual["width"] == 2048
    assert actual["q_lora_rank"] == 1536
    assert _run(torch, enqueue) is not None


@pytest.mark.live_npu
def test_p13_lightning_indexer_head_dim_folding_custom_ops_and_block_clamp(npu):
    torch, base = npu
    enqueue, _, args, actual = _build(
        npu,
        "lightning_indexer",
        {"tokens": 16, "width": 256, "kv_len": 1024},
        "fp8_e4m3",
        strides={"input": [4096, 256, 1]},
        kv_kernel_block_size=2048,
    )
    assert args["op"] is torch.ops._C_ascend.npu_quant_lightning_indexer_v2
    assert callable(torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata)
    assert args["qli_meta"].device.type == "npu"
    assert args["src_ring"][0].shape == (16, 32, 128)
    assert args["k_ring"][0].shape[1:] == (1024, 1, 128)
    assert args["cu_q"].tolist() == [0, 16]
    assert args["seq_k"].tolist() == [1024]
    assert actual["heads"] == 16
    assert actual["head_dim"] == 256
    assert actual["eff_heads"] == 32
    assert actual["eff_head_dim"] == 128
    assert actual["actual_executed_shape"] == [16, 32, 128]
    assert _run(torch, enqueue) is not None


@pytest.fixture
def kv_epilog_extension(npu, tmp_path, monkeypatch):
    torch, base = npu
    module = "cann_ops_transformer.ops.attention.kv_compress_epilog.kv_compress_epilog"
    builder = "kv_compress_epilog_op_builder"
    assert getattr(import_module(module), builder).name == "kv_compress_epilog"
    # A regular file in place of the build directory makes the installed
    # provider's mkdir fail before compilation. The successful load warms its
    # normal JIT cache outside the device execution test.
    occupied = tmp_path / "occupied"
    occupied.write_bytes(b"provider build state")
    with monkeypatch.context() as isolated:
        isolated.setenv("TORCH_EXTENSIONS_DIR", str(occupied))
        assert ensure_cann_ext_loaded(torch, "kv_compress_epilog", module, builder, base) is False
    assert occupied.read_bytes() == b"provider build state"
    assert ensure_cann_ext_loaded(torch, "kv_compress_epilog", module, builder, base) is True
    return npu


@pytest.mark.live_npu
def test_p16_cann_ext_lock_stale_cleanup_kv_compress_and_chunk_kda(kv_epilog_extension):
    npu = kv_epilog_extension
    torch, base = npu
    assert (
        ensure_cann_ext_loaded(torch, "kv_compress_epilog", "nonexistent.mod", "b", base) is False
    )
    shape = {"tokens": 16, "width": 576, "block_size": 128}
    with pytest.raises(BenchUnmodeledOperatorError) as exc:
        _build((torch, {**base, "soc_arch": "A3"}), "kv_compress_epilog", shape)
    assert "kv_compress_epilog_requires_a5:unsupported_arch:A3" in exc.value.payload["reason"]
    enqueue, _, _, _ = _build(npu, "kv_compress_epilog", shape)
    cache = _run(torch, enqueue)
    assert cache.device.type == "npu"
    assert cache.numel() >= 16 * 576


@pytest.mark.live_npu
def test_p16_chunk_kda_fwd_uses_fla_npu_bsnd(npu):
    torch, _ = npu
    kda, _, operands, actual = _build(
        npu, "chunk_kda_fwd", {"tokens": 1, "width": 128}, strides={"input": [65536, 16384, 128, 1]}
    )
    assert operands["op"].__module__.startswith("fla_npu")
    assert actual["q_shape"] == [1, 128, 4, 128]
    assert actual["beta_dtype"] == "fp32"
    assert operands["beta"].dtype == torch.float32
    assert operands["chunk_sz"] == 64
    assert _run(torch, kda) is not None


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "builder,shape,attrs,kernel",
    [
        (
            "dcp_query_pack",
            {"tokens": 64, "width": 576},
            {"strides": {"input": [9216, 576, 1]}},
            "prep_query_head_major",
        ),
        (
            "categorical_sampler",
            {"tokens": 3072000, "width": 1},
            {"aclgraph_padded_bucket": 480},
            "categorical_sample",
        ),
        (
            "rejection_sampler",
            {"tokens": 1792, "width": 1},
            {"aclgraph_padded_bucket": 256},
            "rejection_sample",
        ),
        *[
            (
                name,
                {"tokens": 1, "width": width},
                {"strides": {"input": [512 * width, 128 * width, width, 1]}},
                kernel,
            )
            for name, width, kernel in (
                ("chunk_gdn_fwd_prepare", 128, "npu_chunk_gated_delta_rule_fwd_prepare"),
                ("chunk_gdn_fwd_h", 128, "npu_chunk_fwd_h"),
                ("chunk_gdn_fwd_o", 128, "npu_chunk_fwd_o"),
                ("kda_chunk_products", 128, "npu_chunk_kda_fwd_prepare"),
                ("kda_chunk_output", 128, "npu_chunk_kda_fwd_finalize"),
                ("kda_wy_transform", 128, "npu_recompute_w_u_fwd"),
                ("kda_triangular_solve", 64, "npu_solve_tri"),
            )
        ],
    ],
)
def test_missing_bindings_dcp_samplers_gdn_and_kda_subops(npu, builder, shape, attrs, kernel):
    torch, base = npu
    dtype = "fp32" if builder.endswith("sampler") else "bf16"
    enqueue, _, args, actual = _build(npu, builder, shape, dtype, **attrs)
    if builder == "categorical_sampler":
        from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample

        assert args["op"] is categorical_sample
    else:
        assert resolved_kernel_name(torch, args["op"], (kernel,), base) == kernel
    if builder == "dcp_query_pack":
        assert actual["tokens"] == 64
        assert actual["heads"] == 16
        assert args["q_nope_ring"][0].shape == (64, 16, 512)
        assert args["q_rope_ring"][0].shape == (64, 16, 64)
    elif builder == "categorical_sampler":
        assert actual["vocab_size"] == 6400
        assert actual["eff_tokens"] == 480
        assert args["logits_ring"][0].shape == (480, 6400)
        assert args["idx_map"].shape == (480,)
    elif builder == "rejection_sampler":
        assert actual["num_reqs"] == 256
        assert actual["spec_steps"] == 6
        assert args["target_ring"][0].shape == (1792, 128)
        assert args["draft_sampled"].shape == (1792,)
        assert args["cu_num_logits"].tolist() == list(range(0, 1793, 7))
        assert args["pos"].shape == (1792,)
    elif builder == "kda_triangular_solve":
        assert args["mat"][0].shape == (1, 128, 4, 64)
        assert args["mat"][0].dtype == torch.bfloat16
    out = _run(torch, enqueue)
    assert out is not None


def test_registry_completeness_all_s5c_builders_registered():
    required = {
        "mhc_stream_mix",
        "hc_pre",
        "hc_post",
        "hc_combine_norm",
        "key_pool",
        "indexer_quant_cache",
        "mla_prolog_v2",
        "mla_prolog_v3",
        "lightning_indexer",
        "kv_compress_epilog",
        "dcp_query_pack",
        "recurrent_gated_delta_rule",
        "recurrent_gdn_recover_ssm",
        "chunk_kda_fwd",
        "categorical_sampler",
        "rejection_sampler",
        "chunk_gdn_fwd_prepare",
        "chunk_gdn_fwd_h",
        "chunk_gdn_fwd_o",
        "kda_chunk_products",
        "kda_chunk_output",
        "kda_triangular_solve",
        "kda_wy_transform",
        "l2_norm",
        "situ_activation",
        "mc2_dispatch_v3",
        "mc2_combine_v3",
    }
    assert sorted(required - set(ops.OPERATOR_BUILDERS)) == []
    assert all(callable(ops.OPERATOR_BUILDERS[name]) for name in required)
