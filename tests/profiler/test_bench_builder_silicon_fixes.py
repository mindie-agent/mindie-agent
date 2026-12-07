# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A5 operator ABI, graph capture and shape evidence regressions."""

from __future__ import annotations

import ast
import os
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import env_fingerprint, subgraph_runtime, timing
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench import operators_moe_comm as moe
from mindie_agent.profiler.bench.operators_common import (
    cast_weight_nz,
    element_bytes,
    materialize_contiguous_zero_offset,
    randn,
    resolve_kv_sequence_geometry,
    resolve_npu_dtype,
    shape_evidence_problem,
)
from mindie_agent.profiler.bench.operators_recurrent_mhc import _conv1d_aligned_dims
from mindie_agent.profiler.bench.operators_recurrent_state import _resolve_seq_lens
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import live_operator_executor, require_live_npu


@pytest.fixture
def silicon(monkeypatch, tmp_path_factory):
    cache_root = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_root / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "torchinductor"))
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "soc_arch": "A5", "device": {"ordinal": 0}, "_actual_shape": {}}


@pytest.fixture
def cann_toolkit(monkeypatch):
    # The live runner replaces PYTHONPATH with the staged checkout.
    toolkit = Path(os.environ["ASCEND_HOME_PATH"])
    monkeypatch.syspath_prepend(str(toolkit / "python" / "site-packages"))


def _bindings(enqueue):
    return getclosurevars(getclosurevars(enqueue).nonlocals["step_fn"]).nonlocals


def _outputs(value):
    return value if isinstance(value, (tuple, list)) else (value,)


@pytest.mark.live_npu
def test_bug_a_cast_weight_nz_materializes_nonzero_offset_and_noncontiguous(silicon):
    torch, ctx = silicon
    torch_npu = ctx["torch_npu"]
    original = torch.arange(256, dtype=torch.int32, device="npu").to(torch.int8).repeat(64).view(256, 64)
    ring_slice = original[128:]
    assert ring_slice.storage_offset() == 8192
    assert ring_slice.is_contiguous()
    prepared = materialize_contiguous_zero_offset(ring_slice)
    assert prepared is not ring_slice
    assert prepared.storage_offset() == 0
    assert prepared.is_contiguous()
    assert prepared.data_ptr() != ring_slice.data_ptr()
    assert torch.equal(prepared.cpu(), ring_slice.cpu())
    nz = cast_weight_nz(torch, ring_slice, ctx, required=True)
    assert torch_npu.get_npu_format(nz) == 29
    assert nz.shape == ring_slice.shape
    assert nz.dtype == torch.int8
    assert nz.storage_offset() == 0
    assert torch.equal(nz.cpu(), ring_slice.cpu())
    transposed = original[:64].t()
    assert transposed.storage_offset() == 0
    assert not transposed.is_contiguous()
    contiguous = materialize_contiguous_zero_offset(transposed)
    assert contiguous is not transposed
    assert contiguous.storage_offset() == 0
    assert contiguous.is_contiguous()
    assert torch.equal(contiguous.cpu(), transposed.cpu())
    assert materialize_contiguous_zero_offset(original) is original


@pytest.mark.live_npu
@pytest.mark.parametrize("dtype,output_name,output_torch,output_bytes", [
    ("int8", "int8", "int8", 1024), ("fp8_e4m3", "bf16", "bfloat16", 2048),
])
def test_quant_matmul_output_dtype_is_realized(silicon, dtype, output_name, output_torch, output_bytes):
    torch, ctx = silicon
    case = {"builder": "quant_matmul", "dtype": dtype, "output_dtype": output_name,
            "dtypes": {"weight_scale": "fp32"}, "shape": {"m": 16, "n": 64, "k": 128}}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    operands = {entry.name: entry for entry in enqueue.describe_operands()}
    assert operands["input"].shape == (16, 128)
    assert operands["input"].dtype == str(ops.torch_dtype(torch, dtype)).removeprefix("torch.")
    assert operands["weight"].shape == (128, 64)
    assert operands["weight"].storage_format == 29
    assert operands["weight_scale"].dtype == "float32"
    assert operands["weight_scale"].shape == (64,)
    actual = ctx["_actual_shape"]
    assert actual["output_dtype"] == output_name
    assert actual["output_bytes"] == output_bytes
    assert shape_evidence_problem(case["shape"], actual) is None
    output = enqueue()
    torch.npu.synchronize()
    assert output.dtype == getattr(torch, output_torch)
    assert output.shape == (16, 64)
    assert output.nbytes == output_bytes


@pytest.mark.parametrize("dtype,output,allowed", [
    ("fp8_e4m3", "fp8_e4m3", frozenset({"bf16", "fp16"})),
    ("int8", "fp32", frozenset({"bf16", "fp16", "int8", "int32"})),
])
def test_quant_matmul_rejects_unsupported_output_dtype(dtype, output, allowed):
    with pytest.raises(ProfilerUsageError, match="bench_quant_matmul_output_dtype_unsupported") as error:
        moe._resolve_quant_matmul_output_dtype(None, {"output_dtype": output}, in_name=dtype, allowed=allowed)
    assert repr(output) in str(error.value)
    assert dtype in str(error.value)


def test_bug_b_every_registered_builder_and_plan_edge_shapes_record_actual_shape():
    catalog = ops.export_builder_catalog()
    entries = catalog["builders_by_id"]
    assert catalog["schema"] == ops.BUILDERS_CATALOG_SCHEMA
    assert entries.keys() == ops.BUILDER_SPECS.keys()
    for name, spec in ops.BUILDER_SPECS.items():
        entry = entries[name]
        assert spec.builder_id == name
        assert spec.upstream_abi == entry["upstream_abi"]
        assert spec.backend_kind == entry["backend_kind"]
        assert spec.candidates == tuple(entry["candidates"])
        assert spec.extra_modules == tuple(entry["extra_modules"])
        assert spec.supported_archs == tuple(entry["supported_archs"])
        assert spec.supported_dtypes == tuple(entry["supported_dtypes"])
        assert spec.supports_cold_ring is entry["supports_cold_ring"]
        assert spec.supports_aclgraph is entry["supports_aclgraph"]
        assert spec.fn is ops.OPERATOR_BUILDERS.get(name)
    assert set(ops.OPERATOR_BUILDERS) == {name for name, spec in ops.BUILDER_SPECS.items() if spec.fn is not None}


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,shape", [
    ("ple_lookup", {"tokens": 8, "width": 256}),
    ("kda_triangular_solve", {"tokens": 8, "width": 64}),
    ("incre_flash_attention", {"tokens": 8, "sequences": 1, "q_len": 8, "heads": 16, "kv_heads": 2,
                               "head_dim": 256, "kv_len": 129, "is_prefill": 0}),
    ("incre_flash_attention", {"tokens": 16, "sequences": 16, "q_len": 1, "heads": 4, "kv_heads": 1,
                               "head_dim": 256, "kv_len": 131, "is_prefill": 0}),
    ("fusion_attention", {"tokens": 8, "sequences": 1, "q_len": 8, "heads": 8, "kv_heads": 1,
                          "head_dim": 192, "kv_len": 519, "is_prefill": 0}),
    ("fused_infer_attention", {"tokens": 2, "sequences": 2, "q_len": 1, "heads": 8, "kv_heads": 1,
                              "head_dim": 512, "kv_len": 129, "is_prefill": 0}),
    ("recurrent_gated_delta_rule", {"tokens": 8, "sequences": 1, "q_len": 8, "heads": 8, "head_dim": 128}),
])
def test_operator_executor_preserves_edge_shapes(silicon, builder, shape):
    torch, ctx = silicon
    executor = subgraph_runtime.OperatorExecutor(torch, ctx)
    node = {"node_id": "n0", "builder": builder, "dtype": "bf16", "shape": shape}
    if builder == "kda_triangular_solve":
        from fla_npu.ops.ascendc import npu_solve_tri

        ctx["op_overrides"] = {builder: npu_solve_tri}
    executor.begin_case({"case_id": builder, "nodes": [node]})
    output = executor.launch(node)
    torch.npu.synchronize()
    actual = ctx["_actual_shape"]["node_shapes"]["n0"]
    assert shape_evidence_problem(shape, actual) is None, actual
    assert actual["tokens"] == shape["tokens"]
    assert executor.outputs["n0"] is output


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,dtype", [
    ("quant_matmul", "w4a8"), ("grouped_matmul", "w4a8"),
    ("quant_matmul", "mxfp4"), ("grouped_matmul", "mxfp4"),
])
def test_bug_c_mxfp4_and_w4a8_pass_int32_zero_offset_to_int4pack(silicon, builder, dtype):
    torch, ctx = silicon
    shape = {"m": 16, "n": 64, "k": 128}
    if builder == "grouped_matmul":
        shape["e"] = 4
        if dtype == "w4a8":
            shape["k"] = 256
    case = {"builder": builder, "dtype": dtype, "shape": shape}
    if dtype == "w4a8":
        case["op"] = "npu_quant_matmul"
        torch_npu = ctx["torch_npu"]
        raw = torch.zeros(129, 64, dtype=torch.int32, device="npu")[1:]
        assert raw.storage_offset() == 64
        prepared = materialize_contiguous_zero_offset(raw)
        assert prepared.storage_offset() == 0
        assert prepared.dtype == torch.int32
        assert prepared.is_contiguous()
        packed = torch_npu.npu_convert_weight_to_int4pack(prepared)
        assert packed.shape == (128, 8)
        assert packed.dtype == torch.int32
        assert packed.nbytes == 128 * 64 // 2
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = _bindings(enqueue)
    if dtype == "mxfp4":
        if builder == "quant_matmul":
            lhs, rhs = bound["x1_ring"][0], bound["x2_ring"][0]
            assert lhs.shape == (16, 64)
            assert rhs.shape == (64, 64)
            fp4 = resolve_npu_dtype(torch, ctx, "float4_e2m1fn_x2")
            assert bound["extra_kw"] == {"x1_dtype": fp4, "x2_dtype": fp4}
            assert bound["e8m0_dt"] == resolve_npu_dtype(torch, ctx, "float8_e8m0fnu")
            assert bound["group_sz"] == 32
        else:
            lhs, rhs = bound["x_ring"][0], bound["w_ring"][0]
            assert lhs.shape == (16, 64)
            assert rhs.shape == (4, 64, 64)
        assert lhs.dtype == torch.uint8
        assert rhs.dtype == torch.uint8
        assert ctx["torch_npu"].get_npu_format(rhs) != 29
    output = _outputs(enqueue())[0]
    torch.npu.synchronize()
    assert output.shape == (16, 64)
    assert output.dtype == torch.bfloat16
    assert output.device.type == "npu"


def test_bug_d_zero_rng_in_closures_and_cann_93_op_signatures():
    # 1. Static AST invariant: zero RNG calls inside nested closures across operators*.py
    rng_names = {"randn", "rand", "randint", "randperm", "bernoulli", "normal_", "uniform_"}
    hits: list[tuple[str, str, int, str]] = []
    modules = sorted(Path(ops.__file__).parent.glob("operators*.py"))
    assert modules
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for fn_node in ast.walk(tree):
            if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for child in ast.walk(fn_node):
                if child is fn_node or not isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ):
                    continue
                for sub in ast.walk(child):
                    if isinstance(sub, ast.Call):
                        attr = sub.func.attr if isinstance(sub.func, ast.Attribute) else (
                            sub.func.id if isinstance(sub.func, ast.Name) else ""
                        )
                        if attr in rng_names:
                            hits.append((path.name, fn_node.name, sub.lineno, attr))
    assert hits == [], f"RNG inside timed closure: {hits}"

    assert _conv1d_aligned_dims(3072, 1) == (1, 3072)
    assert _conv1d_aligned_dims(8, 128) == (8, 128)
    assert ops.resolve_builder({"builder": "causal_conv1d_update"}) == "causal_conv1d_update"


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,dtype,shape", [
    ("moe_token_unpermute", "bf16", {"tokens": 4, "width": 16, "top_k": 2}),
    ("fusion_attention", "bf16", {"tokens": 8, "heads": 8, "kv_heads": 1, "head_dim": 192, "kv_len": 519}),
    ("pool_key_indexer", "bf16", {"tokens": 8, "heads": 8, "head_dim": 128, "seq_len": 256, "topk": 64}),
    ("pool_key_indexer", "fp8_e4m3", {"tokens": 8, "heads": 8, "head_dim": 128, "seq_len": 256, "topk": 64}),
    ("pool_key_indexer", "int8", {"tokens": 8, "heads": 8, "head_dim": 128, "seq_len": 256, "topk": 64}),
    ("scatter_index_cache", "bf16", {"tokens": 6, "width": 64, "seq_len": 32}),
    ("scatter_index_cache", "fp8_e4m3", {"tokens": 6, "width": 64, "seq_len": 32}),
    ("scatter_index_cache", "mxfp4", {"tokens": 6, "width": 64, "seq_len": 32}),
    ("causal_conv1d_update", "bf16", {"tokens": 3072, "width": 1}),
])
def test_real_cann_93_operator_signatures(silicon, cann_toolkit, builder, dtype, shape):
    torch, ctx = silicon
    enqueue = ops.build_operator_enqueue(torch, {"builder": builder, "dtype": dtype, "shape": shape}, ctx)
    bound = _bindings(enqueue)
    assert callable(bound["op"])
    assert shape_evidence_problem(shape, ctx["_actual_shape"]) is None
    if builder == "fusion_attention":
        assert bound["actual_seq_q"] == [8]
        assert bound["actual_seq_kv"] == [519]
        assert bound["q_ring"][0].shape == (8, 8, 192)
        assert bound["v_ring"][0].shape == (519, 1, 192)
        assert bound["k_ring"][0].shape == (519, 1, 192)
    if builder == "scatter_index_cache":
        assert bound["cache_ring"][0].shape == (32, 64)
        carrier = torch.bfloat16 if dtype == "bf16" else torch.int8
        assert bound["cache_ring"][0].dtype == carrier
        assert bound["indices"].shape == (6, 1)
        assert bound["indices"].dtype == torch.int32
        assert bound["indices"].cpu().flatten().tolist() == list(range(6))
        assert bound["updates"](0).shape == (6, 64)
        assert bound["updates"](0).dtype == carrier
    if builder == "pool_key_indexer":
        kwargs = bound["extra_kw"]
        assert kwargs["layout_q"] == kwargs["layout_k"] == "TND"
        assert kwargs["topk"] == 64
        assert bound["pool_tail_k"].shape == (1,)
        assert bound["weights"].shape == (8, 8)
        assert bound["q_ring"][0].shape == (8, 8, 128)
        if dtype == "bf16":
            assert "quant_mode" not in kwargs
        else:
            assert kwargs["quant_mode"] == {"fp8_e4m3": 0, "int8": 2}[dtype]
            assert kwargs["q_descale"].shape == (8, 8)
            assert kwargs["k_descale"].shape == (16, 1)
    output = enqueue()
    torch.npu.synchronize()
    if builder == "fusion_attention":
        assert isinstance(output, torch.Tensor)
        assert output.shape == (8, 8, 192)
        assert output.dtype == torch.bfloat16


@pytest.mark.live_npu
def test_live_aclgraph_uses_real_device_timing_and_releases_outputs():
    torch, ctx, executor = live_operator_executor(allocate=False)
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=3)
    node = {"node_id": "add", "builder": "vector_add", "dtype": "bf16", "shape": {"tokens": 4, "width": 64}}
    case = {"case_id": "vector-add-graph", "phase": "decode", "nodes": [node], "edges": [],
            "timed_boundary": {"include": ["add"]}}
    result = subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["aclgraph"])
    assert result["status"] == "ok", result
    assert result["capture"]["status"] == "captured"
    assert result["outputs_agree"] is True
    assert result["validated"] is True
    assert result["qualified"] is True
    assert result["minimum_ms"] > 0
    assert result["timing"]["timer_source"] == ctx["timer_source"]
    assert "add" not in executor.outputs
    assert torch.npu.current_device() == 0


def test_bug_e_mc2_six_fixes_and_randn_integer_guard(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    for dtype in (torch.int8, torch.int32, torch.int64, torch.bool, torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
        before = torch.random.get_rng_state()
        output = randn(torch, 2, 8, dtype=dtype, device="cpu")
        assert output.shape == (2, 8)
        assert output.dtype == dtype
        assert torch.equal(torch.random.get_rng_state(), before)
        assert torch.equal(output.view(torch.uint8), torch.zeros_like(output.view(torch.uint8)))
    shape = {"bytes": 40960, "group_size": 4}
    for dtype in ("int8", "fp8_e4m3"):
        case = {"builder": "mc2_dispatch", "dtype": dtype, "shape": shape}
        ctx = {"_case_meta": {"strides": {"input": [5120, 1]}}}
        assert moe._mc2_dims(case, shape, element_bytes(dtype), ctx) == (8, 5120)
        assert 8 * 5120 * element_bytes(dtype) == shape["bytes"]
        assert moe._declared_group_size(case, ctx) == 4
    assert moe.OP_CFG["mc2_dispatch_quant_int8_mode"] == 2
    assert moe.OP_CFG["mc2_combine_comm_quant_int8_mode"] == 2
    assert moe._mc2_factor_rows(1024, 1, 4, 4, max_bs=512) == (512, 2, 4)


def test_a5_cann_93_abi_fixes_and_mc2_round_robin_expert_ids(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    for tokens, ep_world, experts in ((1, 8, 8), (2, 8, 16), (3, 4, 8)):
        ranks = []
        for rank in range(ep_world):
            ids = moe._mc2_expert_ids(torch, tokens, 1, experts, "cpu", ep_rank=rank, ep_world=ep_world)
            assert ids.dtype == torch.int32
            assert ids.shape == (tokens, 1)
            assert ids.min().item() >= 0
            assert ids.max().item() < experts
            target_ranks = ids.flatten() // (experts // ep_world)
            assert target_ranks.tolist() == [(rank + i) % ep_world for i in range(tokens)]
            ranks.append(target_ranks)
        assert torch.bincount(torch.cat(ranks).long(), minlength=ep_world).tolist() == [tokens] * ep_world
    assert moe._mx_aligned_k(1) == 64
    assert moe._mx_aligned_k(128) == 128


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,dtype,shape,extra", [
    ("grouped_matmul", "fp8_e4m3", {"m": 16, "n": 64, "k": 128, "e": 4},
     {"layout": "ND", "dtypes": {"weight_scale": "fp32"}}),
    ("grouped_matmul", "mxfp8", {"m": 16, "n": 64, "k": 128, "e": 4}, {"layout": "FRACTAL_NZ"}),
    ("grouped_matmul", "mxfp4", {"m": 4, "n": 128, "k": 1, "e": 8}, {}),
    ("dynamic_quant", "fp8_e4m3", {"tokens": 8, "width": 128}, {}),
    ("dynamic_quant", "mxfp4", {"tokens": 8, "width": 128}, {}),
    ("dynamic_quant", "hif8", {"tokens": 8, "width": 128}, {}),
    ("indexer_topk", "bf16", {"tokens": 4, "width": 256}, {}),
    ("rms_norm_gated", "bf16", {"tokens": 4, "width": 128}, {}),
    ("split_qkv_rmsnorm_rope", "bf16", {"tokens": 4, "width": 768}, {}),
    ("fused_gdn_gating", "bf16", {"tokens": 8, "width": 32}, {}),
    ("dcp_output_pack", "bf16", {"tokens": 4, "width": 512, "heads": 1}, {}),
    ("dcp_output_pack", "bf16", {"tokens": 1, "width": 256, "heads": 1}, {}),
    ("ssm_state_gather", "fp32", {"tokens": 4, "width": 256}, {}),
    ("hc_pre", "bf16", {"tokens": 20480, "width": 1}, {}),
    ("mhc_stream_mix", "bf16", {"tokens": 8, "width": 2560}, {}),
    ("engram_ngram_hash", "fp32", {"tokens": 8, "width": 24}, {}),
    ("layer_norm", "bf16", {"tokens": 4, "width": 256}, {}),
    ("rms_norm_quant", "bf16", {"tokens": 4, "width": 128}, {}),
    ("kv_compress_epilog", "bf16", {"tokens": 512, "width": 1, "block_size": 128}, {}),
])
def test_a5_cann_and_triton_builder_dispatch(silicon, cann_toolkit, builder, dtype, shape, extra):
    torch, ctx = silicon
    case = {"builder": builder, "dtype": dtype, "shape": shape, **extra}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    actual = ctx["_actual_shape"]
    assert shape_evidence_problem(shape, actual) is None, actual
    output = enqueue()
    torch.npu.synchronize()
    if builder == "dynamic_quant":
        quantized, scale, *_ = output
        assert quantized.device.type == "npu"
        assert quantized.shape[0] == shape["tokens"]
        assert scale.device.type == "npu"
        assert scale.shape[0] == shape["tokens"]


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX executable")
def test_round3_astra_10_to_18_closure(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "npu-smi"
    smi.write_text(
        """#!/bin/sh
case "$*" in
  'info -m') cat <<'EOF'
NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name
7       0        14             14           Ascend910
7       1        15             15           Ascend910
EOF
    ;;
  'info -t common -i 7')
    cat <<'EOF'
NPU ID : 7
Chip ID : 0
Aicore Freq(MHZ) : 1500
Aicore curFreq(MHZ) : 1500
Chip ID : 1
Aicore Freq(MHZ) : 1650
EOF
    if [ "$S5C_CLOCK_SAMPLE" = throttle ]; then
        printf '%s\n' 'Aicore curFreq(MHZ) : 800'
    fi
    ;;
  *) exit 1 ;;
esac
""",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("S5C_CLOCK_SAMPLE", "throttle")
    obs, source = env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True)
    assert obs == 800.0
    assert source == "npu-smi_cur_freq_mhz"
    assert env_fingerprint.is_live_clock_source(source) is True
    assert env_fingerprint.validate_clock_band(obs, nominal_clock_mhz=1650.0) == (
        False, "clock_thermally_throttled:800.0<1485.0",
    )
    monkeypatch.delenv("S5C_CLOCK_SAMPLE")
    assert env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True) == (None, "unavailable")
    assert env_fingerprint.probe_observed_clock(physical_id=14, allow_npu_smi=True) == (
        1500.0, "npu-smi_cur_freq_mhz",
    )

    for builder in ("quantized_all_reduce", "p2p_send_recv"):
        shape = {"bytes": 65536, "group_size": 2}
        case = {"builder": builder, "dtype": "int8", "shape": shape}
        assert moe._byte_sized_collective_dims(case, shape, 1, {}, builder=builder) == (512, 128)
        with pytest.raises(ProfilerUsageError, match="bench_collective_bytes_unrepresentable"):
            moe._byte_sized_collective_dims({"nbytes": 65535}, shape, 2, {}, builder=builder)
    for nbytes in (2048, 2560):
        assert moe._mc2_dims({}, {"bytes": nbytes}, 2) == (1, nbytes // 2)
    with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
        moe._mc2_dims({}, {"bytes": 1}, 2)

    geom = resolve_kv_sequence_geometry({"shape": {"tokens": 3, "sequences": 2, "kv_len": 10}})
    assert geom.q_lens == (2, 1)
    assert geom.max_q == 2
    assert sum(geom.q_lens) == 3
    assert geom.kv_lens == (10, 10)
    assert geom.total_kv_tokens == 20
    assert geom.actual_seq_q_tnd == (2, 3)
    assert geom.actual_seq_kv_tnd == (10, 20)
    assert _resolve_seq_lens({"sequences": 2, "q_len": 4}, run_tokens=8, is_gdn_recurrent=True) == (
        2, [4, 4], True, True,
    )
    with pytest.raises(ProfilerUsageError, match="bench_recurrent_state_shape_invalid"):
        _resolve_seq_lens({"sequences": 3, "q_len": 4}, run_tokens=8, is_gdn_recurrent=True)


def test_add_rms_norm_quant_width_scales_and_executor_soc_arch():
    context = {}
    executor = subgraph_runtime.OperatorExecutor(None, context)
    executor.begin_case({"case_id": "sku", "sku": "Ascend950DT_9582", "nodes": []})
    assert context["soc_arch"] == "A5"
    executor.begin_case({"case_id": "canonical", "canonical_key": {"soc_arch": "A3"}, "nodes": []})
    assert context["soc_arch"] == "A3"
    executor.begin_case({"case_id": "fallback", "soc_arch": "unknown",
                         "canonical_key": {"sku": "Ascend950DT_9582"}, "nodes": []})
    assert context["soc_arch"] == "A5"
    executor.begin_case({"case_id": "inherit", "nodes": []})
    assert context["soc_arch"] == "A5"


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,width", [("add_rms_norm_quant", 6144), ("rms_norm_quant", 512)])
def test_live_a5_rms_norm_quant_scale_abi(silicon, builder, width):
    torch, ctx = silicon
    case = {"builder": builder, "dtype": "bf16", "shape": {"tokens": 8, "width": width}}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = _bindings(enqueue)
    assert bound["w_ring"][0].shape == (width,)
    assert bound["w_ring"][0].dtype == torch.bfloat16
    if builder == "add_rms_norm_quant":
        assert bound["op"] is ctx["torch_npu"].npu_add_rms_norm_dynamic_quant
    else:
        assert bound["scale"].dtype == torch.float32
        assert bound["offset"].dtype == torch.int32
        assert bound["scale"].shape == bound["offset"].shape == (1,)
    output = _outputs(enqueue())[0]
    torch.npu.synchronize()
    assert output.shape == (8, width)
    assert output.dtype == torch.int8
    assert output.device.type == "npu"
