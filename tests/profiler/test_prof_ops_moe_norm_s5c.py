# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C MoE, communication sizing and normalization regressions."""

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    element_bytes,
    shape_evidence_problem,
    validate_dtype_for_arch,
)
from mindie_agent.profiler.bench.operators_moe_comm import (
    _default_splits,
    _mc2_dims,
    _mc2_factor_rows,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import require_live_npu

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def triton_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("triton-cache")


@pytest.fixture
def npu(tmp_path, monkeypatch, triton_cache):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_cache))
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "device": {"ordinal": 0}, "soc_arch": "A5"}


def _build(npu, builder, dtype, shape, *, arch="A5", group=None, **attrs):
    torch, base = npu
    case = {"builder": builder, "dtype": dtype, "shape": shape, **attrs}
    ctx = {**base, "soc_arch": arch, "_actual_shape": {}}
    if group is not None:
        ctx.update(dist=torch.distributed, group=group)
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    return enqueue, getclosurevars(step).nonlocals, ctx["_actual_shape"]


def _run(torch, enqueue):
    out = enqueue()
    torch.npu.synchronize()
    return out


def _real_gloo_groups(dist, size):
    # Gloo supplies real rank metadata for multi-rank buffer admission. The
    # separate HCCL case exercises the transport on the single visible die.
    store = dist.HashStore()
    with ThreadPoolExecutor(max_workers=size) as pool:
        pending = [
            pool.submit(dist.ProcessGroupGloo, store, rank, size, timedelta(seconds=3))
            for rank in range(size)
        ]
        return [future.result() for future in pending]


@pytest.mark.live_npu
def test_p1_a3_rms_norm_quant_scale_dtype_and_dynamic_dispatch(npu):
    torch, _ = npu
    shape = {"tokens": 8, "width": 512}
    enqueue, args, actual = _build(npu, "rms_norm_quant", "bf16", shape)
    assert args["scale"].shape == (1,)
    assert args["scale"].dtype == torch.float32
    assert args["offset"].shape == (1,)
    assert args["offset"].dtype == torch.int32
    assert actual["width"] == 512
    assert _run(torch, enqueue).dtype == torch.int8

    enqueue, args, actual = _build(
        npu, "rms_norm_quant", "bf16", {"tokens": 8, "width": 3584}, arch="A3"
    )
    assert args["op"].__name__ == "npu_rms_norm_dynamic_quant"
    assert args["norm_input"](0).shape == (8, 3584)
    assert actual["width"] == 3584
    out, scale = _run(torch, enqueue)
    assert out.shape == (8, 3584)
    assert out.dtype == torch.int8
    assert scale.numel() == 8


@pytest.mark.live_npu
@pytest.mark.parametrize("arch", ["A3", "A5"])
def test_p3_w4a16_and_w4a8_grouped_matmul_on_a3_and_a5(npu, arch):
    torch, ctx = npu
    torch_npu = ctx["torch_npu"]
    shape = {"m": 16, "n": 256, "k": 512, "e": 4}
    common = {"weight_dtype": "int4", "arch": arch}
    enqueue, args, actual = _build(
        npu,
        "grouped_matmul",
        "bf16",
        shape,
        **common,
        dtypes={"input": "bf16", "weight": "int4", "weight_scale": "bf16", "output": "bf16"},
        layout="int4_group32_packed",
        quant_meta={"weight_block": [1, 32]},
    )
    assert args["x_ring"][0].shape == (16, 512)
    assert args["x_ring"][0].dtype == torch.bfloat16
    assert args["w_ring"][0].shape == (4, 512, 32)
    assert args["w_ring"][0].dtype == torch.int32
    assert torch_npu.get_npu_format(args["w_ring"][0]) == 2
    assert args["aq_scale"].shape == (4, 16, 256)
    assert args["aq_scale"].dtype == torch.bfloat16
    assert args["aq_offset"].shape == (4, 16, 256)
    assert args["aq_offset"].dtype == torch.bfloat16
    assert shape_evidence_problem(shape, actual) is None
    [out] = _run(torch, enqueue)
    assert out.shape == (16, 256)
    assert out.dtype == torch.bfloat16

    enqueue, args, actual = _build(
        npu,
        "grouped_matmul",
        "int8",
        shape,
        **common,
        dtypes={
            "input": "int8",
            "weight": "int4",
            "weight_scale": "fp32",
            "act_scale": "fp32",
            "output": "bf16",
        },
        layout="int4_packed_per_channel",
        quant_meta={"weight_block": [1, 1]},
    )
    assert args["x_ring"][0].dtype == torch.int8
    assert args["w_ring"][0].shape == (4, 512, 32)
    assert args["w_scale"].shape == (4, 2 if arch == "A5" else 1, 256)
    assert args["w_scale"].dtype == torch.int64
    assert args["pt_scale"].shape == (16,)
    if arch == "A5":
        [bias] = args["bias_arg"]
        assert bias.shape == (4, 256)
        assert bias.dtype == torch.float32
    else:
        assert args["bias_arg"] is None
    assert shape_evidence_problem(shape, actual) is None
    [out] = _run(torch, enqueue)
    assert out.shape == (16, 256)


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "builder,dtype",
    [
        ("grouped_matmul", "bf16"),
        ("grouped_matmul", "int8"),
        ("grouped_matmul_swiglu_quant", "int8"),
    ],
)
def test_p4_grouped_matmul_experts_gt_128_uses_3d_stacked_tensor(npu, builder, dtype):
    torch, _ = npu
    shape = {"m": 256, "n": 128, "k": 64, "e": 256}
    enqueue, args, actual = _build(npu, builder, dtype, shape, arch="A3")
    if builder == "grouped_matmul_swiglu_quant":
        [weight] = args["w_bank"][0]
        assert weight.shape == (256, 64, 128)
    else:
        [weight] = args["w_slots"][0]
        assert weight.shape == (256, 64, 128)
    assert weight.dtype == (torch.int8 if dtype == "int8" else torch.bfloat16)
    if builder == "grouped_matmul" and dtype == "int8":
        [scale] = args["quant_kw"]["scale"]
        assert scale.shape == (256, 128)
    assert actual["matrix_groups"] == 256
    assert shape_evidence_problem(shape, actual) is None
    assert _run(torch, enqueue) is not None


@pytest.mark.live_npu
def test_p5_all_to_all_single_requires_exact_peer_splits_and_records_actual_shape(npu):
    torch, _ = npu
    groups = _real_gloo_groups(torch.distributed, 8)
    group = groups[0]
    assert group.size() == 8
    before = torch.npu.memory_allocated()
    with pytest.raises(ProfilerUsageError, match="bench_all_to_all_bytes_indivisible"):
        _build(npu, "all_to_all", "bf16", {"bytes": 2056, "group_size": 8}, group=group)
    assert torch.npu.memory_allocated() == before
    shape = {"bytes": 2064, "group_size": 8}
    _, args, actual = _build(npu, "all_to_all", "bf16", shape, group=group)
    assert args["outs"][0].shape == (1032,)
    assert args["bufs"][0].shape == (1032,)
    assert args["bufs"][0].numel() % group.size() == 0
    assert shape_evidence_problem(shape, actual) is None
    assert actual["bytes"] == 2064
    assert actual["actual_bytes"] == 2064
    assert actual["actual_executed_shape"] == [1032]


@pytest.mark.live_npu
@pytest.mark.parametrize("width", [3, 6])
def test_p7_moe_gating_topk_hash_passes_upstream_c_ascend_abi(npu, width):
    torch, _ = npu
    shape = {"tokens": 32, "width": width}
    enqueue, args, actual = _build(npu, "moe_gating_topk_hash", "fp32", shape)
    assert args["op"] is torch.ops._C_ascend.moe_gating_top_k_hash
    assert args["logits"][0].shape == (32, width)
    assert args["logits"][0].dtype == torch.float32
    assert args["top_k"] == width
    assert args["bias"].shape == (width,)
    assert args["input_ids"].shape == (32,)
    assert args["input_ids"].dtype == torch.int32
    assert shape_evidence_problem(shape, actual) is None
    assert _run(torch, enqueue) is not None


@pytest.mark.parametrize(
    "dtype,size,width,rows", [("bf16", 5505024, 4096, 336), ("int8", 3684352, 7168, 257)]
)
def test_p8_mc2_factors_large_rows_within_512_per_rank_limit(dtype, size, width, rows):
    shape = {"bytes": size, "group_size": 8}
    case = {"dtype": dtype, "shape": shape}
    if dtype == "bf16":
        case["strides"] = {"input": [width, 1]}
    eb = element_bytes(dtype)
    tokens, resolved_width = _mc2_dims(case, shape, eb)
    bs, top_k, experts = _mc2_factor_rows(tokens, 1, 8, 8, max_bs=512)
    assert tokens == rows * 2
    assert resolved_width == width
    assert bs == rows
    assert bs <= 512
    assert top_k == 2
    assert experts == 8
    assert bs * top_k * width * eb == size


@pytest.mark.live_npu
@pytest.mark.parametrize("arch", ["A3", "A5"])
def test_p11_a3_layer_norm_prefers_aclnn_over_aclop_layer_norm_eval(npu, arch):
    torch, _ = npu
    enqueue, args, actual = _build(
        npu, "layer_norm", "bf16", {"tokens": 16, "width": 256}, arch=arch
    )
    assert args["op"] is torch.layer_norm
    assert actual["width"] == 256
    assert _run(torch, enqueue).shape == (16, 256)


@pytest.mark.live_npu
def test_p15_swiglu_dynamic_quant_passes_smooth_scales_and_quant_mode(npu):
    torch, _ = npu
    shape = {"tokens": 32, "width": 640}
    enqueue, args, actual = _build(npu, "swiglu_dynamic_quant", "bf16", shape)
    assert args["op"].__name__ == "npu_swiglu_quant"
    assert args["x_ring"][0].shape == (32, 1280)
    assert args["x_ring"][0].dtype == torch.bfloat16
    assert args["smooth_scales"].shape == (640,)
    assert args["smooth_scales"].dtype == torch.float32
    assert args["int8_dt"] == torch.int8
    assert shape_evidence_problem(shape, actual) is None
    output, scale = _run(torch, enqueue)
    assert output.shape == (32, 640)
    assert output.dtype == torch.int8
    assert scale.shape == (32,)


@pytest.mark.live_npu
def test_p17_quant_matmul_honors_dtypes_act_scale_and_bf16_weight_scale(npu):
    torch, _ = npu
    shape = {"m": 12, "k": 1536, "n": 256}
    enqueue, args, actual = _build(
        npu,
        "quant_matmul",
        "int8",
        shape,
        layout="int8_per_channel",
        dtypes={
            "input": "int8",
            "output": "bf16",
            "weight": "int8",
            "act_scale": "fp32",
            "weight_scale": "bf16",
        },
    )
    assert args["left_ring"][0].shape == (12, 1536)
    assert args["scale"].shape == (256,)
    assert args["scale"].dtype == torch.bfloat16
    assert args["per_token"].shape == (12,)
    assert args["per_token"].dtype == torch.float32
    assert args["out_dt"] == torch.bfloat16
    assert shape_evidence_problem(shape, actual) is None
    out = _run(torch, enqueue)
    assert out.dtype == torch.bfloat16
    assert out.shape == (12, 256)


@pytest.mark.live_npu
@pytest.mark.parametrize("operation", ["dispatch", "combine"])
def test_mc2_v3_aliases_v2_on_a5_only(npu, operation):
    shape = {"tokens": 8, "width": 1024, "group_size": 8}
    builder = f"mc2_{operation}_v3"
    _, args, actual = _build(npu, builder, "bf16", shape)
    assert args["op"].__name__ == f"npu_moe_distribute_{operation}_v2"
    assert actual["group_size"] == 8
    assert actual["actual_bytes"] == 8 * 1024 * 2
    with pytest.raises(
        BenchUnmodeledOperatorError, match=f"missing_kernel:npu_moe_distribute_{operation}_v3"
    ):
        _build(npu, builder, "bf16", shape, arch="A3")


@pytest.mark.parametrize(
    "dtype,shape,stride",
    [
        ("int8", {"bytes": 14438, "group_size": 16}, 6144),
        ("bf16", {"bytes": 2048, "group_size": 2}, 4096),
        ("int8", {"bytes": 230272, "group_size": 8}, None),
    ],
)
def test_mc2_exact_byte_only_cases_resolve_cleanly(dtype, shape, stride):
    case = {"dtype": dtype, "shape": shape, "strides": {"input": [stride, 1]} if stride else {}}
    eb = element_bytes(dtype)
    tokens, width = _mc2_dims(case, shape, eb)
    bs, top_k, experts = _mc2_factor_rows(tokens, 1, 16, shape["group_size"], max_bs=512)
    assert 1 <= bs <= 512
    assert 1024 <= width <= 8192
    assert bs * top_k * width * eb == shape["bytes"]
    assert experts % shape["group_size"] == 0


@pytest.mark.parametrize("dtype,nbytes", [("int8", 448), ("int8", 1008), ("bf16", 3)])
def test_mc2_byte_only_requests_that_need_padding_are_denied(dtype, nbytes):
    shape = {"bytes": nbytes}
    with pytest.raises(
        ProfilerUsageError, match=f"bench_mc2_bytes_unrepresentable: bytes={nbytes}"
    ):
        _mc2_dims({"dtype": dtype, "shape": shape}, shape, element_bytes(dtype))


def test_fp4_e2m1_collective_transport_on_a5_and_gating_on_a3():
    bytes_per_element = element_bytes("fp4_e2m1")
    assert bytes_per_element == 1
    nbytes, peers = 73531392, 4
    assert _default_splits(nbytes // bytes_per_element, peers) == [18382848] * peers
    validate_dtype_for_arch("fp4_e2m1", "A5")
    with pytest.raises(ProfilerUsageError, match="bench_native_fp8_unsupported_on_a3"):
        validate_dtype_for_arch("fp4_e2m1", "A3")


@pytest.mark.live_npu
@pytest.mark.parametrize("dtype,torch_dtype", [("bf16", "bfloat16"), ("fp4_e2m1", "uint8")])
def test_a5_single_die_hccl_transport(npu, tmp_path, dtype, torch_dtype):
    torch, _ = npu
    dist = torch.distributed
    dist.init_process_group(
        "hccl",
        store=dist.FileStore(str(tmp_path / "hccl"), 1),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=3),
    )
    try:
        shape = {"bytes": 2048, "group_size": 1}
        enqueue, args, actual = _build(npu, "all_to_all", dtype, shape, group=dist.group.WORLD)
        arg = args["bufs"][0]
        arg.fill_(7)
        out = _run(torch, enqueue)
        assert out.dtype == getattr(torch, torch_dtype)
        assert out.shape == (2048 // element_bytes(dtype),)
        assert out.cpu().equal(arg.cpu())
        assert actual["actual_bytes"] == 2048
        assert shape_evidence_problem(shape, actual) is None
    finally:
        dist.destroy_process_group()


@pytest.mark.live_npu
def test_l2_norm_and_situ_activation_a3_a5_kernel_bindings(npu):
    torch, _ = npu
    enqueue, args, _ = _build(npu, "l2_norm", "bf16", {"tokens": 64, "width": 128}, arch="A3")
    assert args["op"].__name__ == "l2norm_fwd"
    assert args["norm_input"](0).shape == (64, 128)
    assert args["eps"] == pytest.approx(1e-6)
    assert _run(torch, enqueue).shape == (64, 128)


@pytest.mark.live_npu
@pytest.mark.parametrize("arch,kernel", [("A3", "dequant_situ_quant"), ("A5", "situ_mx_quant")])
def test_situ_activation_provider_abi(npu, arch, kernel):
    torch, _ = npu
    shape = {"tokens": 16, "width": 1536}
    enqueue, args, actual = _build(npu, "situ_activation", "bf16", shape, arch=arch)
    assert args["op"].__name__ == kernel
    assert args["_input"](0).shape == (16, 3072)
    assert args["_input"](0).dtype == torch.bfloat16
    assert shape_evidence_problem(shape, actual) is None
    assert _run(torch, enqueue) is not None


def test_owned_modules_honor_zero_inspect_signature_and_nesting_depth_le_6():
    def max_depth(node, depth=0):
        nesting = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
        return max(
            (
                max_depth(child, depth + isinstance(child, nesting))
                for child in ast.iter_child_nodes(node)
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ),
            default=depth,
        )

    for name in ("operators_common", "operators_norm_quant", "operators_moe_comm"):
        path = REPO_ROOT / "mindie_agent/profiler/bench" / f"{name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert not any(
            isinstance(node, ast.Attribute) and node.attr == "signature" for node in ast.walk(tree)
        )
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assert max_depth(node) <= 6, f"{name}:{node.name}"
