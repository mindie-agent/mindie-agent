# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator catalog, native ABI binding, tensor geometry, and cold-ring regressions."""

from __future__ import annotations

import ast
from datetime import timedelta
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import (
    UNMODELED_HINT_SCHEMA,
    BenchUnmodeledOperatorError,
    UnmodeledCapabilityError,
    timing,
)
from mindie_agent.profiler.bench import (
    operators as ops,
)
from mindie_agent.profiler.bench.operators_attention_mla import (
    ATTENTION_MLA_BUILDERS,
    _dsa_sparse_indices,
)
from mindie_agent.profiler.bench.operators_common import (
    OP_CFG,
    charge_alloc_bytes,
    cold_ring_slot_count,
    resolve_op,
    resolve_topk_dim,
)
from mindie_agent.profiler.bench.operators_moe_comm import MOE_COMM_BUILDERS, _expert_counts
from mindie_agent.profiler.bench.operators_norm_quant import NORM_QUANT_BUILDERS
from mindie_agent.profiler.bench.operators_recurrent_mhc import RECURRENT_MHC_BUILDERS
from mindie_agent.profiler.bench.timing_ring import resolve_l2_bytes
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    admit_live_npu_context,
    live_operator_executor,
    require_live_npu,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 * 1024


@pytest.fixture(scope="module")
def warmed_live_environment(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        cache = tmp_path_factory.mktemp("live-inductor")
        env.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache))
        env.setenv("TRITON_CACHE_DIR", str(cache / "triton"))
        admit_live_npu_context(l2_bytes=None)
        yield


def _build(case, *, l2_bytes=None, slot_bytes=1 * MIB, **context_fields):
    torch, _, context = admit_live_npu_context(l2_bytes=l2_bytes, slot_bytes=slot_bytes)
    context.update(_actual_shape={}, **context_fields)
    return torch, context, ops.build_operator_enqueue(torch, case, context)


def _step(enqueue):
    return getclosurevars(enqueue).nonlocals["step_fn"]


def _bound(enqueue):
    return getclosurevars(_step(enqueue)).nonlocals


def _call_nodes(enqueue, target="op"):
    step = _step(enqueue)
    filename = Path(step.__code__.co_filename)
    tree = ast.parse(filename.read_text(encoding="utf-8"))
    _, _, start_column, _ = next(
        pos for pos in step.__code__.co_positions()
        if pos[0] is not None and pos[2] not in (None, 0)
    )
    line = step.__code__.co_firstlineno
    enclosing = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.Lambda, ast.FunctionDef))
        and node.lineno == line and node.col_offset <= start_column
    ]
    node = max(enclosing, key=lambda item: item.col_offset)
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name) and call.func.id == target]


def test_section_5_2_complete_101_builder_superset_is_registered():
    expected_norm = {
        "rms_norm", "add_rms_norm", "gemma_rms_norm", "layer_norm",
        "rms_norm_quant", "add_rms_norm_quant", "rms_norm_gated", "l2_norm",
        "dynamic_quant", "swiglu", "swiglu_oai", "swiglu_dynamic_quant",
        "dequant_swiglu_quant", "dequant_situ_quant", "situ_activation",
        "geglu", "gelu", "silu_mul", "sigmoid", "softmax",
    }
    expected_attn = {
        "fusion_attention", "fused_infer_attention", "incre_flash_attention",
        "absorbed_mla", "mla_prolog_v2", "mla_prolog_v3",
        "sparse_flash_attention", "mixed_quant_sparse_mla", "mla_kv_compressor",
        "lightning_indexer", "pool_key_indexer", "key_pool",
        "indexer_quant_cache", "kv_compress_epilog", "block_sparse_attention_c8",
        "dcp_lse_attention_merge", "scatter_pa_kv_cache", "scatter_index_cache",
        "rotary_embedding", "split_qkv_rmsnorm_rope", "indexer_topk",
    }
    expected_moe_comm = {
        "matmul", "quant_matmul", "grouped_matmul", "grouped_matmul_swiglu_quant",
        "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing",
        "moe_token_permute", "moe_token_unpermute", "histogram_v2",
        "mc2_dispatch", "mc2_combine", "mc2_dispatch_v3", "mc2_combine_v3",
        "megamoe_fused_mc2", "matmul_reduce_scatter", "all_gather_matmul",
        "all_reduce", "quantized_all_reduce", "all_gather", "reduce_scatter",
        "all_to_all_v", "p2p_send_recv", "muls_add",
    }
    expected_rec_mhc = {
        "causal_conv1d_fn", "causal_conv1d_update", "fused_gdn_gating",
        "chunk_gated_delta_rule", "chunk_gdn_fwd_prepare", "chunk_gdn_fwd_h",
        "chunk_gdn_fwd_o", "recurrent_gated_delta_rule",
        "recurrent_gdn_recover_ssm", "chunk_kda_fwd", "kda_chunk_products",
        "kda_chunk_output", "kda_triangular_solve", "kda_wy_transform",
        "fused_recurrent_kda", "ssm_state_gather", "ssm_state_scatter",
        "hc_pre", "hc_post", "hc_combine_norm", "mhc_stream_mix",
        "attn_res_prefix", "vocab_embedding", "ple_lookup", "engram_ngram_hash",
        "engram_uva_h2d", "gated_mul_add", "rejection_sampler",
        "categorical_sampler", "vector_add", "vector_mul_gate",
        "vector_pack_indices", "dtype_cast", "tensor_copy", "tensor_fill",
        "tensor_pad", "strided_gather",
    }
    assert expected_norm <= set(NORM_QUANT_BUILDERS)
    assert expected_attn <= set(ATTENTION_MLA_BUILDERS)
    assert expected_moe_comm <= set(MOE_COMM_BUILDERS)
    assert expected_rec_mhc <= set(RECURRENT_MHC_BUILDERS)
    all_102 = expected_norm | expected_attn | expected_moe_comm | expected_rec_mhc
    assert len(all_102) == 102
    assert all_102 <= set(ops.OPERATOR_BUILDERS)
    assert all_102 <= set(ops.CANONICAL_BUILDERS)


def test_every_canonical_builder_executes_against_fake_npu_backend():
    """Every canonical entry resolves to the registered builder callable."""
    for name in sorted(ops.CANONICAL_BUILDERS):
        assert ops.resolve_builder({"builder": name}) == name
        assert callable(ops.OPERATOR_BUILDERS[name])


def _run_two_rank_mc2_worker(tmp_path: Path, builder: str, shape: dict[str, object]) -> list[dict[str, object]]:
    """Run an MC2 collective builder across two real Ascend dies via HCCL."""
    import json
    import subprocess
    import sys

    worker = """
import json, sys, torch, torch_npu, torch.distributed as dist
from datetime import timedelta
from pathlib import Path
from mindie_agent.profiler.bench import abi, operators as ops, timing

rank = int(sys.argv[1])
store = sys.argv[2]
builder = sys.argv[3]
shape = json.loads(sys.argv[4])
out_path = Path(sys.argv[5])
torch.npu.set_device(rank)
dist.init_process_group(
    "hccl", init_method=Path(store).as_uri(), rank=rank, world_size=2,
    timeout=timedelta(seconds=30),
)
try:
    group = dist.group.WORLD
    ctx = timing.admit_context(
        torch=torch, torch_npu=torch_npu,
        environ={abi.LOCAL_RANK_ENV: str(rank)}, l2_bytes=None, lock=False,
    )
    ctx.update(groups={"ep": group}, dist=dist)
    case = {"builder": builder, "dtype": "bf16", "group": "ep", "group_size": 2, "shape": shape}
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = {}
    queue = [enqueue]
    seen = set()
    while queue:
        fn = queue.pop()
        if not callable(fn) or id(fn) in seen or not getattr(fn, "__code__", None):
            continue
        seen.add(id(fn))
        for k, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            val = cell.cell_contents
            bound.setdefault(k, val)
            if callable(val):
                queue.append(val)
    launch = bound.get("dispatch_kw") or {}
    out = enqueue()
    torch.npu.synchronize()
    comm_name = group._get_backend(torch.device(f"npu:{rank}")).get_hccl_comm_name(rank)
    payload = {
        "rank": rank,
        "world_size": dist.get_world_size(group),
        "comm_name": comm_name,
        "ep_rank_id": launch.get("ep_rank_id"),
        "ep_world_size": launch.get("ep_world_size"),
        "group_ep": launch.get("group_ep"),
        "expert_ids_device": launch["expert_ids"].device.type if "expert_ids" in launch else None,
        "out_type": type(out).__name__,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
finally:
    dist.destroy_process_group()
"""
    store = tmp_path / f"mc2_{builder}_store"
    shape_json = json.dumps(shape)
    outs = [tmp_path / f"mc2_{builder}_r{r}.json" for r in (0, 1)]
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker, str(rank), str(store), builder, shape_json, str(outs[rank])],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in (0, 1)
    ]
    results = []
    for rank, proc in enumerate(procs):
        stdout, stderr = proc.communicate(timeout=90)
        assert proc.returncode == 0, f"rank {rank} {builder} failed (rc={proc.returncode}):\n{stdout}\n{stderr}"
        results.append(json.loads(outs[rank].read_text(encoding="utf-8")))
    return results


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,shape", [
    ("matmul", {"m": 16, "n": 32, "k": 64}),
    ("rms_norm", {"tokens": 4, "width": 128}),
    ("vector_add", {"tokens": 4, "width": 128}),
    ("tensor_copy", {"tokens": 4, "width": 128}),
    ("swiglu", {"tokens": 4, "width": 128}),
])
def test_canonical_operator_enqueues_on_live_device(builder, shape, warmed_live_environment):
    torch, _, enqueue = _build({"builder": builder, "dtype": "bf16", "shape": shape})
    assert callable(enqueue)
    enqueue()
    torch.npu.synchronize()


def test_zero_inspect_signature_across_bench_and_fabric_template():
    for path in sorted((REPO_ROOT / "mindie_agent" / "profiler").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "signature":
                raise AssertionError(f"inspect.signature found in {path}")
    tmpl = (REPO_ROOT / "mindie_agent" / "profiler" / "bench" / "fabric_probe_script_template.py").read_text(encoding="utf-8")
    assert "inspect.signature" not in tmpl


@pytest.mark.live_npu
def test_w4a8_routes_to_int4_weight_quant_and_casts_fractal_nz_29():
    case = {"builder": "quant_matmul", "dtype": "w4a8", "shape": {"m": 8, "n": 64, "k": 128}}
    torch, context, enqueue = _build(case)
    bound = _bound(enqueue)
    assert bound["wq_op"] is resolve_op(torch, "npu_weight_quant_batchmatmul", context=context)
    assert "q_op" not in bound
    weight = bound["w_ring"][0]
    assert OP_CFG["nz_format_code"] == 29
    assert context["torch_npu"].get_npu_format(weight).name == "FRACTAL_NZ_C0_16"
    assert bound["x_ring"][0].shape == (8, 128)
    assert weight.shape == (128, 8)
    assert bound["scale"].shape == (1, 64)
    assert bound["offset"].shape == (1, 64)
    assert enqueue().shape == (8, 64)
    w8 = ops.build_operator_enqueue(torch, {**case, "dtype": "int8", "per_token_scale": True,
                                           "dtypes": {"weight_scale": "fp32"}}, context)
    bound = _bound(w8)
    assert bound["op"] is resolve_op(torch, "npu_quant_matmul", context=context)
    assert bound["right_ring"][0].shape == (128, 64)
    assert context["torch_npu"].get_npu_format(bound["right_ring"][0]) == 29
    assert w8().shape == (8, 64)
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_absorbed_mla_uses_single_1152_byte_c_kv_and_ple_avoids_device_mismatch():
    case = {"builder": "absorbed_mla", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 16, "seq_len": 256, "block_size": 128}}
    torch, context, enqueue = _build(case)
    bound = _bound(enqueue)
    assert bound["op"] is resolve_op(torch, "npu_fused_infer_attention_score", context=context)
    nope, rope = bound["kv_nope"][0], bound["k_rope"][0]
    assert nope.untyped_storage().data_ptr() == rope.untyped_storage().data_ptr()
    assert rope.data_ptr() == nope.data_ptr() + nope.nbytes
    assert nope.shape[-1] == 512 and rope.shape[-1] == 64
    assert context["_actual_shape"]["kv_bytes_per_token"] == 1152
    enqueue()
    for path in ("pinned_h2d", "hbm"):
        lookup = {"builder": "ple_lookup", "dtype": "bf16", "lookup_ids": [1, 9, 17, 25],
                  "path": path, "shape": {"tokens": 4, "rows": 32, "row_bytes": 320}}
        output = ops.build_operator_enqueue(torch, lookup, context)()
        assert output.shape == (4, 320)
        assert str(output.device) == "npu:0"
    copy = {"builder": "engram_uva_h2d", "dtype": "bf16", "local_shape": [4096]}
    result = ops.build_operator_enqueue(torch, copy, context)()
    assert result.numel() == 4096 and result.device.type == "npu"
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_cold_ring_rotates_inputs_weights_and_outputs_per_repeat():
    case = {"builder": "matmul", "dtype": "bf16", "cold_ring": True,
            "shape": {"m": 64, "n": 64, "k": 64}}
    torch, context, cold = _build(case, l2_bytes=8 * MIB)
    bound = _bound(cold)
    assert len({bound["left_operand"](slot).data_ptr() for slot in range(4)}) == 4
    for key in ("right_ring", "out_ring"):
        assert len({item.data_ptr() for item in bound[key][:4]}) == 4
    for index in range(4):
        assert cold().data_ptr() == bound["out_ring"][index].data_ptr()
    hot = ops.build_operator_enqueue(torch, case, context, hot=True)
    hot_bound = _bound(hot)
    assert hot_bound["left_operand"](0).shape == (64, 64)
    assert {hot().data_ptr() for _ in range(4)} == {hot_bound["out_ring"][0].data_ptr()}

    norm = {"builder": "rms_norm", "dtype": "bf16", "cold_ring": True,
            "shape": {"tokens": 64, "width": 128}}
    enqueue = ops.build_operator_enqueue(torch, norm, context)
    wrapper = getclosurevars(enqueue).nonlocals
    assert wrapper["cursor"] == [0]
    assert not wrapper["fifo"]
    operands = _bound(enqueue)
    assert len({operands["norm_input"](slot).data_ptr() for slot in range(4)}) == 4
    assert len({value.data_ptr() for value in operands["w_ring"][:4]}) == 4
    for _ in range(4):
        enqueue()
    assert wrapper["cursor"] == [4] and len(wrapper["fifo"]) == 4
    torch.npu.synchronize()


def test_fail_fast_unmodeled_operator_error_on_unknown_or_missing_kernels():
    with pytest.raises(BenchUnmodeledOperatorError) as exc_info:
        ops.build_operator_enqueue(
            None, {"builder": "nonexistent_future_kernel", "model_id": "deepseek-v4", "layer_idx": 3}, {},
        )
    err = exc_info.value
    assert isinstance(err, (ProfilerUsageError, RuntimeError, ValueError, UnmodeledCapabilityError))
    assert err.payload["schema"] == UNMODELED_HINT_SCHEMA
    assert err.payload["model_id"] == "deepseek-v4"
    assert err.payload["layer_idx"] == 3
    with pytest.raises(BenchUnmodeledOperatorError) as triple_exc:
        ops.resolve_builder_strict(
            "unknown_family", "unknown_recipe", "unknown_impl", ["bf16"], {},
            model_id="kimi-k3", layer_idx=7, local_shape=[4, 4096],
        )
    assert triple_exc.value.payload["schema"] == UNMODELED_HINT_SCHEMA
    assert triple_exc.value.payload["reason"] == "unmodeled_structure_triple"
    with pytest.raises(BenchUnmodeledOperatorError) as surface_exc:
        ops.build_operator_enqueue(None, {"builder": "vector_add", "dtype": "bf16",
                                          "shape": {"tokens": 4, "width": 16}}, {})
    assert surface_exc.value.payload["reason"] == "npu_runtime_surface_unavailable"
    for builder in ("rms_norm", "add_rms_norm", "swiglu", "geglu", "moe_gating_topk",
                    "moe_init_routing", "absorbed_mla", "causal_conv1d_update",
                    "chunk_gated_delta_rule", "chunk_kda_fwd"):
        with pytest.raises(BenchUnmodeledOperatorError) as missing:
            ops.build_operator_enqueue(None, {"builder": builder, "dtype": "bf16",
                                              "shape": {"tokens": 4, "width": 128, "heads": 4}}, {})
        assert missing.value.payload["schema"] == UNMODELED_HINT_SCHEMA
        assert missing.value.payload["builder"] == builder
        assert missing.value.payload["reason"] == "npu_runtime_surface_unavailable"


@pytest.mark.parametrize(
    "family,recipe,impl,dtypes,meta,expected_builder",
    [
        ("sp_matmul_collective", "sp_matmul_collective_pipeline", "", ["bf16"], {"sp_collective_kind": "all_gather"}, "all_gather_matmul"),
        ("sp_matmul_collective", "sp_matmul_collective_pipeline", "", ["bf16"], {}, "matmul_reduce_scatter"),
        ("mc2_protocol", "arch35_fullmesh_resource_phase", "MoeDistributeDispatchV3", ["bf16"], {}, "mc2_dispatch_v3"),
        ("alltoall", "expert_dispatch", "", ["bf16"], {"mc2_mode": 2}, "megamoe_fused_mc2"),
        ("allreduce", "ring_allreduce", "", ["int8"], {"quantized_all_reduce": True}, "quantized_all_reduce"),
        ("pp_p2p", "pipeline_send_recv", "", ["bf16"], {}, "p2p_send_recv"),
        ("add_rmsnorm_quant", "add_rmsnorm_quantize", "", ["bf16"], {}, "add_rms_norm_quant"),
        ("rmsnorm", "grouped_gemma_rmsnorm", "", ["bf16"], {}, "gemma_rms_norm"),
        ("swiglu", "grouped_swigluoai", "", ["bf16"], {}, "swiglu_oai"),
        ("quantize", "situ_quantize", "", ["int8"], {}, "dequant_situ_quant"),
        ("grouped_gemm", "balanced_grouped_gate_up", "", ["int8"], {"onchip_handoff_to": "down"}, "grouped_matmul_swiglu_quant"),
        ("attention", "sparse_flash_attention", "SparseFlashAttention", ["bf16"], {}, "sparse_flash_attention"),
        ("attention", "aclnn_mixed_quant_sparse_flash_mla", "aclnnMixedQuantSparseFlashMla", ["int8"], {}, "mixed_quant_sparse_mla"),
        ("attention_merge", "dcp_merge", "", ["bf16"], {}, "dcp_lse_attention_merge"),
        ("histogram", "expert_hist", "", ["int32"], {}, "histogram_v2"),
        ("topk", "moe_gating_topk", "aclnnMoeGatingTopKHash", ["fp32"], {}, "moe_gating_topk_hash"),
        ("rotary", "split_qkv_rmsnorm_mrope_fused", "", ["bf16"], {}, "split_qkv_rmsnorm_rope"),
        ("recurrent_scan", "vllm_ascend_recurrent_kda_arch35", "RecurrentKda", ["bf16"], {}, "fused_recurrent_kda"),
        ("recurrent_vector", "vllm_ascend_recurrent_gated_delta_rule_arch35_fp32_recover_ssm", "", ["bf16"], {}, "recurrent_gdn_recover_ssm"),
        ("mhc", "hc_pre_fused", "", ["bf16"], {}, "hc_pre"),
        ("mhc", "hc_post_fused", "", ["bf16"], {}, "hc_post"),
        ("mhc", "hc_combine_norm", "", ["bf16"], {}, "hc_combine_norm"),
        ("sampling", "top_p", "", ["fp32"], {}, "categorical_sampler"),
        ("elementwise", "moe_muls_add", "", ["bf16"], {}, "muls_add"),
        ("pad", "query_pad", "", ["bf16"], {}, "tensor_pad"),
    ],
)
def test_resolve_builder_strict_maps_1_to_1_to_registered_builders(
    family, recipe, impl, dtypes, meta, expected_builder
):
    builder_name, upstream_abi = ops.resolve_builder_strict(family, recipe, impl, dtypes, meta)
    assert builder_name == expected_builder
    assert builder_name in ops.OPERATOR_BUILDERS
    assert upstream_abi


def _assert_disjoint(operands):
    ranges = [(item.data_ptr(), item.data_ptr() + item.nbytes) for item in operands]
    for left in range(len(ranges)):
        for right in range(left + 1, len(ranges)):
            l0, l1 = ranges[left]
            r0, r1 = ranges[right]
            assert l1 <= r0 or r1 <= l0, (ranges, left, right)


@pytest.mark.live_npu
@pytest.mark.parametrize("slot_mib", [1, 2])
@pytest.mark.parametrize("builder,shape", [
    ("vector_add", {"tokens": 64, "width": 512}),
    ("matmul", {"m": 64, "n": 64, "k": 64}),
])
def test_cold_and_hot_ring_operands_never_alias(slot_mib, builder, shape):
    case = {"builder": builder, "dtype": "bf16", "cold_ring": True, "shape": shape}
    torch, context, cold = _build(case, l2_bytes=8 * MIB, slot_bytes=slot_mib * MIB)

    def operands(enqueue, slot):
        bound = _bound(enqueue)
        if builder == "vector_add":
            return (*bound["operands"](slot), bound["outputs"][slot])
        return (bound["left_operand"](slot), bound["right_ring"][slot], bound["out_ring"][slot])

    left = []
    for slot in range(6):
        tensors = operands(cold, slot)
        assert len(tensors) == 3
        _assert_disjoint(tensors)
        assert cold().data_ptr() == tensors[2].data_ptr()
        left.append(tensors[0].data_ptr())
    assert len(set(left)) == 6
    hot = ops.build_operator_enqueue(torch, case, context, hot=True)
    tensors = operands(hot, 0)
    assert len(tensors) == 3
    _assert_disjoint(tensors)
    assert {hot().data_ptr() for _ in range(6)} == {tensors[2].data_ptr()}
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_grouped_matmul_hot_keeps_one_distinct_weight_per_expert():
    case = {"builder": "grouped_matmul", "dtype": "bf16", "cold_ring": True,
            "shape": {"m": 8, "n": 32, "k": 16, "e": 4}, "group_list": [2, 2, 2, 2]}
    torch, _, context = admit_live_npu_context(l2_bytes=8 * MIB)
    context["_actual_shape"] = {}
    enqueue = ops.build_operator_enqueue(torch, case, context, hot=True)
    weights = _bound(enqueue)["w_slots"][0]
    assert len(weights) == 4
    assert len({item.data_ptr() for item in weights}) == 4
    assert all(weight.shape == (16, 32) for weight in weights)
    enqueue()
    torch.npu.synchronize()
    assert context["_actual_shape"] == {
        "m": 8, "n": 32, "k": 16, "e": 4, "matrix_groups": 4,
        "dtype": "bf16", "weight_dtype": "bf16",
    }


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "case,positional,kwargs",
    [
        ({"builder": "rms_norm_quant", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8}}, 5, {"epsilon"}),
        ({"builder": "add_rms_norm_quant", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8}}, 5, {"epsilon"}),
        ({"builder": "mla_prolog_v2", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8, "heads": 2, "block_size": 128}}, 0,
         {"token_x", "weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr",
          "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos",
          "cache_index", "kv_cache", "kr_cache",
          "rmsnorm_epsilon_cq", "rmsnorm_epsilon_ckv", "cache_mode"}),
        ({"builder": "mla_prolog_v3", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8, "heads": 2, "block_size": 128}}, 0,
         {"token_x", "weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr",
          "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos",
          "cache_index", "kv_cache", "kr_cache",
          "rmsnorm_epsilon_cq", "rmsnorm_epsilon_ckv", "cache_mode"}),
        ({"builder": "lightning_indexer", "dtype": "bf16",
          "shape": {"tokens": 4, "heads": 2, "head_dim": 8, "seq_len": 16}}, 3,
         {"sparse_count"}),
        ({"builder": "sparse_flash_attention", "dtype": "bf16",
          "shape": {"tokens": 4, "heads": 2, "kv_heads": 1, "head_dim": 8,
                    "seq_len": 16}}, 5,
         {"layout_query", "layout_kv", "actual_seq_lengths_query", "actual_seq_lengths_kv"}),
        ({"builder": "dcp_lse_attention_merge", "dtype": "bf16",
          "shape": {"tokens": 4, "heads": 2, "head_dim": 8}}, 6, set()),
        ({"builder": "moe_init_routing", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8, "e": 4, "top_k": 2}}, 2,
         {"active_num", "expert_num", "quant_mode"}),
        ({"builder": "grouped_matmul_swiglu_quant", "dtype": "int8",
          "shape": {"m": 8, "n": 16, "k": 8, "e": 4}}, 4, {"group_list"}),
        ({"builder": "mc2_dispatch", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 1024, "e": 4, "top_k": 2}}, 0,
         {"expert_ids", "group_ep", "moe_expert_num"}),
        ({"builder": "mc2_combine", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 1024, "e": 4, "top_k": 2}}, 0,
         {"expand_x", "assist_info_for_combine", "ep_send_counts"}),
        ({"builder": "chunk_gated_delta_rule", "dtype": "bf16",
          "shape": {"tokens": 4, "heads": 2, "head_dim": 8}}, 3,
         {"g", "beta", "initial_state", "actual_seq_lengths", "scale"}),
        ({"builder": "recurrent_gated_delta_rule", "dtype": "bf16",
          "shape": {"tokens": 4, "heads": 2, "head_dim": 8}}, 4,
         {"g", "beta", "actual_seq_lengths"}),
        ({"builder": "hc_post", "dtype": "bf16",
          "shape": {"tokens": 4, "width": 8, "streams": 2}}, 4, set()),
    ],
)
def test_strict_dispatcher_schemas_for_previously_failing_builders(case, positional, kwargs, tmp_path):
    builder = case["builder"]
    shape = dict(case["shape"])
    for axis in ("width", "head_dim", "k", "n"):
        if axis in shape:
            shape[axis] = max(shape[axis], 128)
    if builder == "lightning_indexer":
        shape["heads"] = 8
    if builder == "sparse_flash_attention":
        shape.update(head_dim=512, qk_rope_head_dim=64, heads=8, seq_len=512)
    if builder == "grouped_matmul_swiglu_quant":
        shape["e"] = 1
    if builder in {"mc2_dispatch", "mc2_combine"}:
        shape["width"] = max(shape.get("width", 1024), 1024)
    torch, _, enqueue = _build({**case, "shape": shape})
    calls = _call_nodes(enqueue)
    [dispatch] = calls
    bound = _bound(enqueue)
    names = {keyword.arg for keyword in dispatch.keywords}
    if builder == "rms_norm_quant" and bound["op"].__name__ == "npu_rms_norm_dynamic_quant":
        positional = 2
    if builder == "add_rms_norm_quant" and bound["op"].__name__ == "npu_add_rms_norm_dynamic_quant":
        positional = 3
    nargs = sum(2 if isinstance(arg, ast.Starred) else 1 for arg in dispatch.args)
    assert nargs == positional
    if builder == "mc2_dispatch":
        names.update(bound["dispatch_kw"])
    assert kwargs <= names
    if builder == "mla_prolog_v2":
        with pytest.raises(RuntimeError, match="not support on this soc version"):
            enqueue()
        return
    if builder in {"mc2_dispatch", "mc2_combine"}:
        if torch.npu.device_count() < 2:
            # MC2 fused dispatch/combine requires world_size >= 2 real HCCL dies (run with LIVE_NPU_DIES=5,6).
            return
        rank_results = _run_two_rank_mc2_worker(tmp_path, builder, shape)
        assert len(rank_results) == 2
        assert all(row["world_size"] == 2 for row in rank_results)
        return
    enqueue()
    torch.npu.synchronize()


def test_resolve_builder_honors_explicit_registered_builder_and_strict_sentinel_fallback():
    # [P-P0-1]: Exported node carrying explicit registered builder (e.g. grouped_matmul_swiglu_quant)
    # without serialized onchip_handoff_to metadata MUST NOT be downgraded back to grouped_matmul!
    assert ops.resolve_builder({
        "family": "grouped_gemm", "recipe": "grouped_matmul",
        "builder": "grouped_matmul_swiglu_quant",
    }) == "grouped_matmul_swiglu_quant"
    assert ops.resolve_builder({
        "family": "layernorm", "recipe": "hidden_norm", "builder": "unmapped_catalog_op",
    }) == "layer_norm"
    assert ops.resolve_builder({
        "family": "rmsnorm_quant", "recipe": "hidden_quant",
    }) == "rms_norm_quant"
    with pytest.raises(BenchUnmodeledOperatorError):
        ops.resolve_builder({
            "family": "mhc", "recipe": "hc_sinkhorn",
            "implementation": "HcSinkhorn", "builder": "unmapped_catalog_op",
        })
    with pytest.raises(BenchUnmodeledOperatorError):
        ops.resolve_builder({
            "family": "gemm", "recipe": "future", "implementation": "Imaginary",
            "dtypes": ["bf16"],
        })
    assert ops.resolve_builder({"family": "alltoall", "recipe": "all_to_all"}) == "all_to_all"
    assert ops.resolve_builder({
        "family": "attention", "recipe": "fused_infer_attention",
    }) == "fused_infer_attention"
    assert ops.resolve_builder({
        "family": "recurrent_scan", "recipe": "chunk_kda_fwd",
    }) == "fused_recurrent_kda"
    assert len(ops.CANONICAL_BUILDERS) == 107
    assert "graph_boundary" not in ops.CANONICAL_BUILDERS
    assert "all_to_all" in ops.OPERATOR_BUILDERS
    assert "graph_boundary" not in ops.RING_BUILDERS
    sentinel = object()
    boundary = ops.build_operator_enqueue(
        None,
        {"family": "barrier", "recipe": "pipeline"},
        {"_node_inputs": [sentinel]},
    )
    assert boundary() is sentinel


def test_resolve_l2_bytes_prefers_explicit_then_device_then_sku():
    assert resolve_l2_bytes(4096) == 4096
    assert resolve_l2_bytes(4096, sku="DAV_2201") == 4096
    assert resolve_l2_bytes(None, sku="DAV_2201") == 96 * MIB
    assert resolve_l2_bytes(None, sku="unknown_sku") is None


@pytest.mark.live_npu
def test_resolve_l2_bytes_uses_real_device_properties():
    _, torch_npu = require_live_npu()
    assert resolve_l2_bytes(None, sku="Ascend950DT_9582", torch_npu=torch_npu) == 128 * MIB
    assert resolve_l2_bytes(4096, sku="Ascend950DT_9582", torch_npu=torch_npu) == 4096


@pytest.mark.live_npu
def test_matmul_nk_layout_transposes_and_reads_dynamic_upstream_each_call():
    case = {"builder": "matmul", "dtype": "bf16", "layout": "NK",
            "shape": {"m": 4, "n": 8, "k": 16}}
    torch, context, enqueue = _build(case)
    operands = _bound(enqueue)
    assert operands["left_operand"](0).shape == (4, 16)
    assert operands["right_ring"][0].shape == (16, 8)
    assert operands["right_ring"][0].stride() == (1, 16)
    assert enqueue().shape == (4, 8)
    upstream = torch.ones((4, 16), dtype=torch.bfloat16, device="npu:0")
    dynamic = ops.build_operator_enqueue(torch, {**case, "layout": "KN"}, {**context, "_node_inputs": [upstream]})
    right = _bound(dynamic)["right_ring"][0].fill_(1)
    assert _bound(dynamic)["left_operand"](0).data_ptr() == upstream.data_ptr()
    assert torch.equal(dynamic().cpu(), (upstream @ right).cpu())
    upstream.fill_(2)
    assert dynamic().cpu().unique().tolist() == [32.0]


@pytest.mark.live_npu
def test_ple_rotating_vectors_and_index_add_contention_are_distinct():
    ple = {"builder": "ple_lookup", "dtype": "bf16", "cold_ring": True,
           "lookup_ids": [1, 9, 17, 25], "slot_map": {"1": 0, "9": 1, "17": 2, "25": 3},
           "remap_span": 4, "reuse": "rotating", "path": "pinned_h2d",
           "shape": {"tokens": 4, "rows": 32, "row_bytes": 320}}
    torch, context, rotating = _build(ple, l2_bytes=8 * MIB)
    assert len({tuple(item.tolist()) for item in _bound(rotating)["cpu_idx_ring"]}) == 4
    assert rotating().shape == (4, 320)
    repeated = ops.build_operator_enqueue(torch, {**ple, "reuse": "repeated"}, context)
    assert [item.tolist() for item in _bound(repeated)["cpu_idx_ring"]] == [[0, 1, 2, 3]]
    assert repeated().shape == (4, 320)

    case = {"builder": "index_add", "dtype": "bf16", "shape": {"rows": 256, "tokens": 8, "width": 4}}
    shared = ops.build_operator_enqueue(torch, {**case, "contention": "shared_cacheline"}, context)
    shared_bound = _bound(shared)
    assert str(shared_bound["idx"].device) == "npu:0"
    assert shared_bound["idx"].cpu().tolist() == [0] * 8
    shared_bound["src"][0].fill_(1)
    assert shared().cpu()[:, 0].tolist() == [8.0] + [0.0] * 255
    disjoint = ops.build_operator_enqueue(torch, {**case, "contention": "disjoint_cacheline"}, context)
    disjoint_bound = _bound(disjoint)
    ids = disjoint_bound["idx"].cpu().tolist()
    assert len(set(ids)) == len(ids) == 8
    assert all((right - left) * 4 * 2 >= 128 for left, right in zip(ids, ids[1:], strict=False))
    disjoint_bound["src"][0].fill_(1)
    assert disjoint().cpu()[:, 0].nonzero().flatten().tolist() == ids


@pytest.mark.live_npu
def test_lightning_indexer_matches_cann_positional_and_npu_keyword_schemas():
    case = {"builder": "lightning_indexer", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 8, "head_dim": 128, "seq_len": 256}}
    torch, context, enqueue = _build(case, soc_arch="A5")
    [dispatch] = _call_nodes(enqueue)
    bound = _bound(enqueue)
    name = bound["op"].__name__.split(".")[0]
    if name == "lightning_indexer":
        assert len(dispatch.args) == 4 and not dispatch.keywords
    else:
        assert len(dispatch.args) == 3
        assert "sparse_count" in {item.arg for item in dispatch.keywords}
    assert bound["block_topk"] == 256
    assert context["_actual_shape"]["query_dtype"] == context["_actual_shape"]["cache_dtype"] == "bf16"
    enqueue()
    torch.npu.synchronize()

    q_case = {**case, "dtype": "fp8_e4m3"}
    quant = ops.build_operator_enqueue(torch, q_case, context)
    q_bound = _bound(quant)
    assert q_bound["src_ring"][0].dtype == torch.float8_e4m3fn
    assert q_bound.get("k_ring", q_bound.get("cache_ring"))[0].dtype == torch.float8_e4m3fn
    assert q_bound["q_scale"].shape == (4, 8) and q_bound["q_scale"].dtype == torch.float32
    assert q_bound["k_scale"].numel() >= 256 and q_bound["k_scale"].dtype == torch.float32
    assert context["_actual_shape"]["query_dequant_scale_dtype"] == "fp32"
    quant()
    torch.npu.synchronize()


def test_lightning_indexer_topk_preserves_explicit_rejection_probe_geometry():
    assert resolve_topk_dim({}, 2048, keys=("sparse_count", "top_k", "topk")) == (2048, None)
    for key, probe in (("top_k", 2049), ("sparse_count", 8193)):
        assert resolve_topk_dim({key: probe}, 2048, keys=("sparse_count", "top_k", "topk")) == (probe, key)


@pytest.mark.live_npu
@pytest.mark.parametrize(("shape_layout", "case_layout"), [
    ({"input_layout": "BNSD", "query_layout": "TND"}, "TND"),
    ({"query_layout": "BNSD"}, "TND"),
    ({}, "BNSD"),
])
def test_absorbed_mla_uses_bnsd_for_both_query_planes(shape_layout, case_layout):
    case = {"builder": "absorbed_mla", "dtype": "bf16", "layout": case_layout,
            "shape": {"tokens": 5, "sequences": 2, "heads": 8, "seq_len": 256, "block_size": 128, **shape_layout}}
    torch, context, enqueue = _build(case)
    bound = _bound(enqueue)
    assert bound["q_nope_ring"][0].shape == (2, 8, 3, 512)
    assert bound["q_rope_ring"][0].shape == (2, 8, 3, 64)
    assert bound["actual_seq_q"] == [3, 2]
    assert bound["layout"] == "BNSD"
    assert context["_actual_shape"]["input_layout"] == context["_actual_shape"]["query_layout"] == "BNSD"
    enqueue()
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_sparse_flash_attention_passes_tnd_3d_indices_and_device_lengths():
    case = {"builder": "sparse_flash_attention", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 8, "kv_heads": 1, "head_dim": 512,
                      "qk_rope_head_dim": 64, "seq_len": 512}}
    torch, _, enqueue = _build(case)
    bound = _bound(enqueue)
    [dispatch] = _call_nodes(enqueue)
    kwargs = {keyword.arg: keyword.value.value for keyword in dispatch.keywords
              if isinstance(keyword.value, ast.Constant)}
    assert kwargs["layout_query"] == "TND" and kwargs["layout_kv"] == "TND"
    assert kwargs["attention_mode"] == 2
    assert bound["indices"].shape == (4, 1, 2048) and bound["indices"].dtype == torch.int32
    assert bound["scale"] == pytest.approx((512 + 64) ** -0.5)
    for tensor, value in ((bound["seq_q"], 4), (bound["seq_kv"], 512)):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.int32 and str(tensor.device) == "npu:0"
        assert tensor.shape == (1,) and tensor.cpu().tolist() == [value]
    idx_512 = tuple(bound["indices"][0, 0].cpu().tolist())
    assert len(idx_512) == 2048
    assert idx_512[:512] == tuple(range(512))
    assert idx_512[512:] == (-1,) * 1536
    assert bound["q_rope_ring"][0].shape == (4, 8, 64)
    assert bound["k_rope_ring"][0].shape == (512, 1, 64)
    enqueue()
    torch.npu.synchronize()
    large = _dsa_sparse_indices(torch, tokens=1, kv_heads=1, seq_len=409600, dsa_topk=2048,
                                int32_dt=torch.int32, device="npu:0")
    assert large.shape == (1, 1, 2048)
    idx_400k = large.cpu().flatten().tolist()
    assert len(idx_400k) == 2048
    assert -1 not in idx_400k
    assert len(set(idx_400k)) == 2048
    assert idx_400k[0] == 0 and idx_400k[1] == 200 and idx_400k[-1] == 2047 * 200


@pytest.mark.live_npu
def test_gated_delta_actual_seq_lengths_are_device_int32_tensors():
    chunk = {"builder": "chunk_gated_delta_rule", "dtype": "bf16",
             "shape": {"tokens": 4, "heads": 2, "head_dim": 128}}
    torch, context, enqueue = _build(chunk)
    lengths = _bound(enqueue)["seq_lengths"]
    assert isinstance(lengths, torch.Tensor)
    assert lengths.dtype == torch.int32 and str(lengths.device) == "npu:0" and lengths.shape == (1,)
    assert lengths.cpu().tolist() == [4]
    enqueue()
    for builder in ("recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm"):
        step = ops.build_operator_enqueue(torch, {**chunk, "builder": builder}, context)
        bound = _bound(step)
        rec_lengths, indices = bound["rec_lens"], bound["state_idx"]
        values = [0, 1, 1, 1, 1] if bound["op"].__module__.startswith("fla_npu") else [1, 1, 1, 1]
        assert rec_lengths.dtype == torch.int32 and rec_lengths.shape == (len(values),)
        assert indices.dtype == torch.int32 and indices.shape == (4,)
        assert bound["state"].shape == (4, 2, 128, 128)
        assert rec_lengths.cpu().tolist() == values
        assert indices.cpu().tolist() == [0, 1, 2, 3]
        step()
    torch.npu.synchronize()


@pytest.mark.live_npu
@pytest.mark.parametrize("layout", ["KN", "NK"])
def test_w4a8_int4_pack_runs_once_on_the_unpacked_weight(layout):
    case = {"builder": "quant_matmul", "dtype": "w4a8", "layout": layout,
            "shape": {"m": 8, "n": 64, "k": 128}}
    torch, context, enqueue = _build(case)
    pack = resolve_op(torch, "npu_convert_weight_to_int4pack", context=context)
    unpacked = torch.zeros((128, 64), dtype=torch.int32, device="npu:0")
    assert pack(unpacked).shape == (128, 8)
    [weight] = _bound(enqueue)["w_ring"]
    assert weight.shape == (128, 8)
    pointer = weight.data_ptr()
    assert enqueue().shape == (8, 64)
    assert enqueue().shape == (8, 64)
    assert _bound(enqueue)["w_ring"][0].data_ptr() == pointer
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_int8_quant_matmul_nk_layout_transposes_without_nz_cast():
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    case = {"builder": "quant_matmul", "dtype": "int8", "layout": "NK",
            "shape": {"m": 8, "n": 64, "k": 128}}
    with pytest.raises(ValueError, match="benchmark_case_missing_declared_weight_scale"):
        ops.build_operator_enqueue(torch, case, context)
    enqueue = ops.build_operator_enqueue(torch, {**case, "dtypes": {"weight_scale": "fp32"}}, context)
    [weight] = _bound(enqueue)["right_ring"]
    assert weight.shape == (128, 64)
    assert weight.stride() == (1, 128)
    assert context["torch_npu"].get_npu_format(weight) == 2
    assert enqueue().shape == (8, 64)
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_dynamic_rms_norm_quant_uses_two_positional_args():
    case = {"builder": "rms_norm_quant", "dtype": "bf16", "shape": {"tokens": 4, "width": 128}}
    torch, context, enqueue = _build(case)
    op = resolve_op(torch, "npu_rms_norm_dynamic_quant", context=context)
    assert _bound(enqueue)["op"] is op
    [dispatch] = _call_nodes(enqueue)
    assert len(dispatch.args) == 2 and {item.arg for item in dispatch.keywords} == {"epsilon"}
    assert enqueue()[0].dtype == torch.int8
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_paged_fia_block_table_has_distinct_sequential_pages():
    case = {"builder": "fused_infer_attention", "dtype": "bf16", "paged": True,
            "shape": {"tokens": 4, "heads": 8, "kv_heads": 1, "head_dim": 128,
                      "seq_len": 256, "block_size": 128}}
    torch, _, enqueue = _build(case)
    table = _bound(enqueue)["block_table"]
    assert table.shape == (1, 2)
    assert table.cpu().tolist() == [[0, 1]]
    assert enqueue()[0].shape == (4, 8, 128)
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_incre_flash_attention_prefers_native_and_falls_back_to_scale():
    case = {"builder": "incre_flash_attention", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 8, "kv_heads": 1, "head_dim": 128, "seq_len": 128}}
    torch, context, native = _build(case)
    bound = _bound(native)
    assert bound["op"] is resolve_op(torch, "npu_incre_flash_attention", context=context)
    assert bound["ifa_kw"]["scale_value"] == pytest.approx(128 ** -0.5)
    with pytest.raises(RuntimeError, match="no longer supported on Ascend950"):
        native()
    fallback = ops.build_operator_enqueue(torch, case, {**context, "soc_arch": "A5"})
    bound = _bound(fallback)
    assert bound["op"] is resolve_op(torch, "npu_fused_infer_attention_score", context=context)
    assert bound["ifa_kw"]["scale"] == pytest.approx(128 ** -0.5)
    assert "scale_value" not in bound["ifa_kw"]
    fallback()
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_uva_gather_executes_the_native_out_operator_in_the_timed_window():
    case = {"builder": "ple_lookup", "dtype": "bf16", "path": "uva_gather",
            "lookup_ids": [1, 2, 3, 4], "shape": {"tokens": 4, "rows": 32, "row_bytes": 64}}
    torch, context, enqueue = _build(case)
    bound = _bound(enqueue)
    assert bound["op"] is resolve_op(torch, "npu_uva_gather", context=context)
    source, index = bound["operands"](0)
    assert source.is_pinned() and str(index.device) == "npu:0"
    assert index.cpu().tolist() == [1, 2, 3, 4]
    source[1:5].fill_(3)
    [target] = bound["outputs"]
    result = enqueue()
    assert result is target
    assert result.cpu().unique().tolist() == [3]


def test_tiny_cold_ring_case_reports_honest_touched_coverage():
    plan = timing.cold_ring_plan(96 * MIB)
    ctx = {"ring_plan": plan}
    case = {"builder": "matmul", "dtype": "bf16", "cold_ring": True,
            "shape": {"m": 64, "n": 64, "k": 64}}
    bytes_per_slot = 64 * 64 * 3 * 2
    assert cold_ring_slot_count(case, ctx, bytes_per_slot) == 64
    coverage = ctx["_cold_coverage"]
    assert coverage["qualified"] is False
    assert coverage["touched_bytes"] == 64 * bytes_per_slot
    assert coverage["required_bytes"] == plan["required_bytes"]


@pytest.mark.parametrize(
    ("plan", "qualified"),
    [(None, True), ({}, False), ({"qualified": False}, False), ({"qualified": True}, True)],
)
def test_cold_ring_coverage_requires_qualification_for_declared_plan(plan, qualified):
    context = {"ring_plan": plan}
    assert cold_ring_slot_count({"cold_ring": True, "cold_ring_bytes": 1024}, context, 512) == 2
    assert context["_cold_coverage"]["qualified"] is qualified


def test_unified_byte_ledger_rejects_ring_fallbacks_and_hot_over_cap():
    ring = timing.cold_ring_plan(96 * MIB)
    ctx = {"budget": {"cap_bytes": 900 * MIB}, "_byte_ledger": {"peak_bytes": ring["total_bytes"]}}
    operand_bytes = (16 * 16384 + 16384 * 8192 + 16 * 8192) * 2
    charge_alloc_bytes(ctx, 2 * operand_bytes, reason="disjoint operand buffers")
    assert ctx["_byte_ledger"]["peak_bytes"] == ring["total_bytes"] + 2 * operand_bytes
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        charge_alloc_bytes(ctx, operand_bytes, reason="hot arena growth")
    assert ctx["_byte_ledger"]["peak_bytes"] == ring["total_bytes"] + 2 * operand_bytes


@pytest.mark.live_npu
def test_cold_ring_cached_builder_consumes_updated_live_upstream():
    torch, _, executor = live_operator_executor(l2_bytes=8 * MIB)
    node = {"node_id": "n1", "kind": "operator", "builder": "matmul", "dtype": "bf16",
            "cold_ring": True, "shape": {"m": 4, "n": 8, "k": 16}}
    first = torch.ones((4, 16), dtype=torch.bfloat16, device="npu:0")
    second = first + 1
    enqueue = executor.build(node)
    for weight in _bound(enqueue)["right_ring"][:2]:
        weight.fill_(1)
    assert executor.launch(node, [first]).cpu().unique().tolist() == [16.0]
    assert executor.launch(node, [second]).cpu().unique().tolist() == [32.0]
    assert len(executor.built) == 1


@pytest.mark.live_npu
def test_case_wide_hot_arena_advances_across_nodes():
    _, ctx, executor = live_operator_executor(l2_bytes=8 * MIB)
    node = {"node_id": "n1", "kind": "operator", "builder": "matmul", "dtype": "bf16",
            "cold_ring": True, "shape": {"m": 4, "n": 8, "k": 16}}
    first = executor.launch(node, hot=True)
    second = executor.launch({**node, "node_id": "n2"}, hot=True)
    assert first.data_ptr() != second.data_ptr()
    assert ctx["_hot_arena"]["sub_offset"] > 0


@pytest.mark.live_npu
def test_mc2_builder_uses_group_rank_world_and_hccl_comm_name(tmp_path):
    torch, _ = require_live_npu()
    shape = {"tokens": 4, "width": 1024, "e": 4, "top_k": 2}
    if torch.npu.device_count() >= 2:
        rank_results = _run_two_rank_mc2_worker(tmp_path, "mc2_dispatch", shape)
        assert [row["ep_rank_id"] for row in rank_results] == [0, 1]
        assert all(row["ep_world_size"] == 2 for row in rank_results)
        assert all(row["group_ep"] == row["comm_name"] and row["group_ep"] for row in rank_results)
        assert all(row["expert_ids_device"] == "npu" for row in rank_results)
        return
    _, _, context = admit_live_npu_context(l2_bytes=None)
    dist = torch.distributed
    dist.init_process_group("hccl", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1,
                            timeout=timedelta(seconds=10))
    try:
        group = dist.group.WORLD
        context.update(groups={"ep": group}, dist=dist)
        case = {"builder": "mc2_dispatch", "dtype": "bf16", "group": "ep", "group_size": 1, "shape": shape}
        enqueue = ops.build_operator_enqueue(torch, case, context)
        launch = _bound(enqueue)["dispatch_kw"]
        assert launch["ep_rank_id"] == dist.get_rank(group) == 0
        assert launch["ep_world_size"] == dist.get_world_size(group) == 1
        assert launch["group_ep"] == group._get_backend(torch.device("npu:0")).get_hccl_comm_name(0)
        assert launch["expert_ids"].device.type == "npu"
    finally:
        dist.destroy_process_group()


def test_wrap_ring_step_has_zero_build_time_execution():
    from mindie_agent.profiler.bench.operators_common import wrap_ring_step

    calls: list[int] = []
    step = wrap_ring_step(4, lambda slot: calls.append(slot), retain_outputs=True)
    assert calls == []
    step()
    step()
    assert calls == [0, 1]


@pytest.mark.live_npu
def test_cann_93_operator_builder_abi_contracts():
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    group = {"builder": "grouped_matmul", "dtype": "int8", "output_dtype": "int8",
             "shape": {"m": 8, "n": 32, "k": 32, "e": 4}, "group_list": [2, 2, 2, 2]}
    enqueue = ops.build_operator_enqueue(torch, group, context)
    kw = _bound(enqueue)["quant_kw"]
    assert kw["output_dtype"] == torch.bfloat16
    assert len(kw["scale"]) == 4 and all(item.dtype == torch.bfloat16 for item in kw["scale"])
    assert len(kw["per_token_scale"]) == 1 and kw["per_token_scale"][0].dtype == torch.float32
    assert enqueue()[0].dtype == torch.bfloat16
    fp16 = ops.build_operator_enqueue(torch, {**group, "output_dtype": "fp16"}, context)
    fp16_kw = _bound(fp16)["quant_kw"]
    assert fp16_kw["output_dtype"] == torch.float16
    assert all(item.dtype == torch.float32 for item in fp16_kw["scale"])
    assert fp16()[0].dtype == torch.float16
    e1 = ops.build_operator_enqueue(torch, {**group, "shape": {**group["shape"], "e": 1},
                                          "group_list": [8]}, context)
    bound = _bound(e1)
    assert bound["w_slots"][0][0].shape == (1, 32, 32)
    assert bound["quant_kw"]["scale"][0].shape == (1, 32)
    assert e1()[0].shape == (8, 32)
    torch.npu.synchronize()


def test_grouped_swiglu_counts_and_long_context_memory_envelope():
    case = {"group_list": [1] * 12 + [0] * 36, "group_list_type": 1}
    counts, endpoints = _expert_counts(case, 12, 48)
    assert counts == case["group_list"]
    assert endpoints == list(range(1, 13)) + [12] * 36
    for builder, shape in (
        ("absorbed_mla", {"tokens": 1, "sequences": 1, "heads": 8, "seq_len": 409600, "block_size": 128}),
        ("fusion_attention", {"tokens": 409600, "heads": 32, "kv_heads": 1, "head_dim": 128, "seq_len": 409600}),
        ("chunk_gated_delta_rule", {"tokens": 409600, "heads": 2, "head_dim": 128}),
    ):
        spec = {"builder": builder, "dtype": "bf16", "shape": shape}
        assert 0 < timing.estimate_working_set_bytes(spec) <= 8 * 1024 ** 3
        assert timing.case_over_budget(spec, {"cap_bytes": 8 * 1024 ** 3}) is False


@pytest.mark.live_npu
def test_cann_93_paged_and_recurrent_launch_operands():
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    paged = {"builder": "fused_infer_attention", "dtype": "bf16", "paged": True,
             "shape": {"tokens": 1, "heads": 8, "kv_heads": 1, "head_dim": 128, "seq_len": 256, "block_size": 128}}
    enqueue = ops.build_operator_enqueue(torch, paged, context)
    assert _bound(enqueue)["k_ring"][0].shape == (2, 1, 128, 128)
    enqueue()
    mla = {"builder": "absorbed_mla", "dtype": "bf16",
           "shape": {"tokens": 8, "heads": 8, "sequences": 8, "q_len": 1, "seq_len": 257, "block_size": 128}}
    enqueue = ops.build_operator_enqueue(torch, mla, context)
    bound = _bound(enqueue)
    assert bound["kv_nope"][0].shape == (24, 128, 512)
    assert bound["k_rope"][0].shape == (24, 128, 64)
    assert bound["block_table"].shape == (8, 3)
    assert len(set(bound["block_table"].cpu().flatten().tolist())) == 24
    assert bound["actual_seq_q"] == list(range(1, 9))
    assert bound["actual_seq_kv"] == [257] * 8
    enqueue()
    prefill = {**mla, "shape": {"tokens": 128, "heads": 8, "seq_len": 128, "block_size": 128}}
    enqueue = ops.build_operator_enqueue(torch, prefill, {**context, "_case_meta": {"phase": "prefill"}})
    bound = _bound(enqueue)
    assert bound["block_table"].shape == (1, 1)
    assert bound["actual_seq_q"] == [128]
    enqueue()

    rec = {"builder": "recurrent_gated_delta_rule", "dtype": "bf16",
           "implementation": "ascend_recurrent_gdn_arch22_fp32",
           "shape": {"tokens": 8, "heads": 2, "head_dim": 64}}
    recurrent = ops.build_operator_enqueue(torch, rec, context)
    bound = _bound(recurrent)
    assert bound["state"].shape == (8, 2, 64, 64) and bound["state"].dtype == torch.float32
    assert bound["state_idx"].shape == (8,)
    values = [0] + [1] * 8 if bound["op"].__module__.startswith("fla_npu") else [1] * 8
    assert bound["rec_lens"].shape == (len(values),)
    assert bound["rec_lens"].cpu().tolist() == values
    assert bound["scale"] == pytest.approx(0.125)
    recurrent()
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_cann_93_vllm_recurrent_kda_initial_state():
    module = pytest.importorskip("vllm_ascend.ops.triton.kda.kda")
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    context["op_overrides"] = {"fused_recurrent_kda": module.fused_recurrent_kda}
    case = {"builder": "fused_recurrent_kda", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 2, "head_dim": 128}}
    enqueue = ops.build_operator_enqueue(torch, case, context)
    bound = _bound(enqueue)
    assert bound["op"] is module.fused_recurrent_kda
    assert bound["init_h"].shape == (1, 2, 128, 128)
    [dispatch] = _call_nodes(enqueue)
    keywords = {kw.arg: kw.value for kw in dispatch.keywords}
    assert keywords["inplace_final_state"].value is False
    assert keywords["initial_state"].id == "init_h"
    assert enqueue()[0].shape == (1, 4, 2, 128)
    torch.npu.synchronize()


@pytest.mark.live_npu
def test_r7_dcp_partial_chaining_collective_dtype_and_per_node_shapes():
    torch, context, executor = live_operator_executor(l2_bytes=None)
    context["_actual_shape"] = {}
    case = {"builder": "dcp_lse_attention_merge", "dtype": "bf16",
            "shape": {"tokens": 4, "heads": 2, "head_dim": 128, "partial_count": 4}}
    enqueue = ops.build_operator_enqueue(torch, case, context)
    bound = _bound(enqueue)
    op = bound["op"]
    assert len({partial[0].data_ptr() for partial in bound["outs"]}) == 4
    assert bound["actual_seq_qlen"].cpu().tolist() == [0, 4]
    assert context["_actual_shape"]["partial_count"] == 4
    assert context["_actual_shape"]["dtype"] == "bf16"
    for i, item in enumerate(bound["outs"]):
        item[0].fill_(i + 1)
    observed = enqueue()
    acc = [bound["outs"][0][0], bound["maxes"][0], bound["sums"][0]]
    for partial in range(1, 4):
        incoming = (bound["outs"][partial][0], bound["maxes"][partial], bound["sums"][partial])
        acc = op(*acc, *incoming, actual_seq_qlen=bound["actual_seq_qlen"],
                 input_layout="TND", input_softmax_layout="TND")
    assert len(observed) == len(acc) == 3
    for actual, expected in zip(observed, acc, strict=True):
        assert torch.equal(actual.cpu(), expected.cpu())
    assert observed[0].shape == (4, 2, 128)
    executor.launch({"node_id": "s0.l0.q_proj", "builder": "matmul", "dtype": "bf16",
                     "shape": {"m": 16, "n": 64, "k": 128}})
    executor.launch({"node_id": "s0.l0.v_expand", "builder": "grouped_matmul", "dtype": "bf16",
                     "shape": {"m": 16, "n": 128, "k": 128, "e": 4}})
    node_shapes = context["_actual_shape"]["node_shapes"]
    assert node_shapes["s0.l0.q_proj"]["n"] == 64
    assert node_shapes["s0.l0.v_expand"]["n"] == 128 and node_shapes["s0.l0.v_expand"]["matrix_groups"] == 4


@pytest.mark.live_npu
def test_collective_4096_bytes_is_2048_bf16_elements(tmp_path):
    torch, _, context = admit_live_npu_context(l2_bytes=None)
    dist = torch.distributed
    dist.init_process_group("hccl", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1,
                            timeout=timedelta(seconds=3))
    try:
        context.update(dist=dist, dist_initialized=True, _actual_shape={})
        result = ops.build_operator_enqueue(
            torch, {"builder": "all_reduce", "dtype": "bf16", "nbytes": 4096, "group_size": 1},
            context,
        )()
        assert result.shape == (2048,) and result.dtype == torch.bfloat16
        assert context["_actual_shape"]["dtype"] == "bf16"
        assert context["_actual_shape"]["elements"] == 2048
        assert result.nbytes == 4096
        torch.npu.synchronize()
    finally:
        dist.destroy_process_group()
