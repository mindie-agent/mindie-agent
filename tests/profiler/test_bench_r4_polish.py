# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clock attribution and real bench builder regressions for Round 4."""

import os
from inspect import getclosurevars
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import env_fingerprint, subgraph_runtime, timing
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench import operators_moe_comm as moe
from mindie_agent.profiler.bench.operators_attention_mla import _mqsmla_packed_geometry
from mindie_agent.profiler.bench.operators_common import (
    BenchUnmodeledOperatorError,
    element_bytes,
    shape_evidence_problem,
    upstream_2d_input,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import admit_live_npu_context


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX executable")
def test_r4_09_clock_probe_rejects_ambiguous_multichip_without_mapping(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "npu-smi"
    smi.write_text(
        """#!/bin/sh
case "$*" in
  'info -t common -i 15') cat <<'EOF'
NPU ID : 7
Chip Count : 2
Chip ID : 0
Aicore Freq(MHZ) : 1650
Aicore curFreq(MHZ) : 1650
Chip ID : 1
Aicore Freq(MHZ) : 1650
Aicore curFreq(MHZ) : 800
EOF
    ;;
  'info -t common -i 3') cat <<'EOF'
NPU ID : 3
Chip ID : 0
Aicore Freq(MHZ) : 1650
Aicore curFreq(MHZ) : 1620
EOF
    ;;
  *) exit 1 ;;
esac
""",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    probe = env_fingerprint.probe_observed_clock
    mhz, source = probe(physical_id=15, allow_npu_smi=True, device_properties={"clock_mhz": 1650})
    assert mhz == 1650
    assert source == "device_properties_nominal_mhz"
    assert not env_fingerprint.is_live_clock_source(source)
    assert probe(physical_id=15, allow_npu_smi=True) == (None, "unavailable")
    assert probe(physical_id=3, allow_npu_smi=True) == (1620.0, "npu-smi_cur_freq_mhz")


def test_r4_10_int8_mc2_dispatch_checks_active_dynamic_scales_and_keeps_data_edge(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    expand_x = torch.full((16, 4096), 64, dtype=torch.int8)
    scales = torch.ones(16, dtype=torch.float32)
    expert_nums = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    ep_counts = expert_nums.cumsum(0).to(torch.int32)
    reference = (expand_x.narrow(0, 0, 8), scales.narrow(0, 0, 8), expert_nums, ep_counts)
    assert len(reference) == 4
    assert reference[0].shape == (8, 4096)
    assert reference[0].dtype == torch.int8
    assert reference[1].shape == (8,)
    assert reference[1].tolist() == [1.0] * 8
    assert upstream_2d_input({"_node_inputs": [reference]}, None, (8, 4096), dtype=torch.int8) is reference[0]
    snapshot = subgraph_runtime._detach(reference)
    expand_x[8:].fill_(-99)
    scales[8:].fill_(77)
    assert subgraph_runtime._same_outputs(snapshot, reference, torch) is True
    scales[:8].mul_(2)
    assert subgraph_runtime._same_outputs(snapshot, reference, torch) is False


def test_r4_11_fp8_p2p_send_recv_uses_real_1_byte_element_width(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    case = {"builder": "p2p_send_recv", "dtype": "fp8", "shape": {"bytes": 65536, "group_size": 2}}
    dtype = ops.torch_dtype(torch, case["dtype"])
    assert dtype == torch.float8_e4m3fn
    assert element_bytes(dtype) == 1
    dims = moe._byte_sized_collective_dims(case, case["shape"], 1, {}, builder="p2p_send_recv")
    assert dims == (512, 128)
    buf = torch.empty(dims, dtype=dtype)
    assert buf.element_size() == 1
    assert buf.nbytes == case["shape"]["bytes"]
    assert timing.estimate_working_set_bytes(case) >= buf.nbytes


@pytest.mark.parametrize("nbytes,width", [(2560, 1280), (2304, 1152)])
def test_r4_12_mc2_dispatch_byte_only_selects_abi_valid_width(nbytes, width):
    case = {"builder": "mc2_dispatch", "dtype": "bf16", "shape": {"bytes": nbytes, "group_size": 2}}
    dims = moe._mc2_dims(case, case["shape"], element_bytes("bf16"))
    assert dims == (1, width)
    assert dims[0] * dims[1] * element_bytes("bf16") == nbytes
    assert 1024 <= dims[1] <= 8192
    assert dims[1] % 128 == 0
    for invalid_bytes in (1024, 3):
        with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
            moe._mc2_dims(case | {"nbytes": invalid_bytes}, case["shape"], 2)


def test_r4_13_a2_int8_mc2_combine_forwards_comm_alg_to_setup_dispatch_and_combine():
    case = {
        "builder": "mc2_combine", "dtype": "int8", "comm_alg": "hierarchy", "group": "ep",
        "group_ranks": list(range(16)), "shape": {"tokens": 8, "width": 4096, "e": 16, "group_size": 16},
    }
    assert moe._resolve_mc2_comm_alg(case, case["shape"], {}) == "hierarchy"
    assert moe._resolve_mc2_comm_alg(case, {"comm_alg": "other"}, {}) == "hierarchy"
    assert moe._resolve_mc2_comm_alg({}, {}, {"_case_meta": {"mc2_comm_alg": "hierarchy"}}) == "hierarchy"
    assert moe._declared_group_size(case, {}) == 16
    assert moe.OP_CFG["mc2_combine_comm_quant_int8_mode"] == 2
    assert ops.resolve_builder(case) == "mc2_combine"


@pytest.fixture
def live_context(monkeypatch):
    toolkit = Path(os.environ["ASCEND_HOME_PATH"])
    monkeypatch.syspath_prepend(str(toolkit / "python" / "site-packages"))
    torch, torch_npu, ctx = admit_live_npu_context(allocate=False)
    return torch, torch_npu, {**ctx, "soc_arch": "A5", "_actual_shape": {}}


def _step_bindings(enqueue):
    return getclosurevars(getclosurevars(enqueue).nonlocals["step_fn"]).nonlocals


@pytest.mark.live_npu
def test_r4_14_multi_query_causal_incre_flash_attention_binds_right_aligned_mask(live_context):
    torch, _, ctx = live_context
    case = {
        "builder": "incre_flash_attention", "dtype": "bf16", "causal": True,
        "shape": {"tokens": 3, "sequences": 2, "heads": 4, "kv_heads": 1, "head_dim": 128, "kv_len": 10},
    }
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = _step_bindings(enqueue)
    kw = bound["ifa_kw"]
    assert bound["q_ring"][0].shape == (2, 2, 512)
    assert bound["k_ring"][0].shape == (2, 10, 128)
    assert kw["actual_seq_lengths"] == [2, 1]
    assert kw["actual_seq_lengths_kv"] == [10, 10]
    assert kw["sparse_mode"] == 3
    mask = kw["atten_mask"]
    assert mask.shape == (2048, 2048)
    assert mask.dtype == torch.uint8
    assert mask[:3, :3].cpu().tolist() == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    assert ctx["_actual_shape"]["sparse_mode"] == 3
    assert ctx["_actual_shape"]["query_key_pairs"] == 29
    assert timing.estimate_working_set_bytes(case) >= mask.nbytes
    out, *_ = enqueue()
    torch.npu.synchronize()
    assert out.shape == (2, 2, 512)


@pytest.mark.live_npu
@pytest.mark.parametrize("length,indexed", [(4, False), (8, False), (9, False), (9, True)])
def test_r4_15_and_16_recurrent_gdn_distinct_slots_and_max_seq_len_8_guard(live_context, length, indexed):
    torch, torch_npu, ctx = live_context
    native = torch_npu.npu_recurrent_gated_delta_rule
    ctx["op_overrides"] = {"npu_recurrent_gated_delta_rule": native}
    batch = 2 if length == 4 else 1
    shape = {"tokens": length * batch, "sequences": batch, "q_len": length, "heads": 8, "head_dim": 128}
    if indexed:
        shape["state_len"] = 16
    case = {"builder": "recurrent_gated_delta_rule", "op": "npu_recurrent_gated_delta_rule",
            "dtype": "bf16", "shape": shape}
    if length == 9:
        with pytest.raises(BenchUnmodeledOperatorError, match="recurrent_gdn_seq_len_exceeds_native_limit:9>8"):
            ops.build_operator_enqueue(torch, case, ctx)
        assert ctx["_actual_shape"] == {}
        return
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    bound = _step_bindings(enqueue)
    assert bound["op"] is native
    assert bound["rec_lens"].cpu().tolist() == [length] * batch
    indices = bound["state_idx"].cpu().tolist()
    assert indices == list(range(8))
    assert len(set(indices)) == 8
    assert bound["state"].shape[0] == 8
    assert bound["spec"]["num_accepted_tokens"].cpu().tolist() == [1] * batch
    enqueue()
    torch.npu.synchronize()
    assert ctx["_actual_shape"]["state_shape"][0] == 8


@pytest.mark.live_npu
def test_r4_17_mixed_quant_sparse_mla_resolves_cann_ops_transformer_and_608b_record(live_context):
    torch, _, ctx = live_context
    shape = {"tokens": 8, "sequences": 4, "q_len": 2, "heads": 8, "kv_heads": 1,
             "head_dim": 448, "qk_rope_head_dim": 64, "kv_len": 128}
    case = {"builder": "mixed_quant_sparse_mla", "dtype": "bf16", "kv_dtype": "int8", "shape": shape}
    assert _mqsmla_packed_geometry(shape, 448, 64, kv_eb=1, q_eb=2) == (512, 448, 608)
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    actual = ctx["_actual_shape"]
    assert actual["kv_dtype"] == "int8"
    assert actual["kv_bytes_per_token"] == 608
    assert actual["ori_kv_record_bytes"] == 608
    bound = _step_bindings(enqueue)
    assert "mixed_quant_sparse_flash_mla" in str(bound["op"])
    assert bound["q_ring"][0].shape == (8, 8, 512)
    assert bound["q_ring"][0].dtype == torch.bfloat16
    assert bound["ori_kv_ring"][0].shape == (4, 128, 1, 608)
    assert bound["ori_kv_ring"][0].dtype == torch.int8
    assert bound["quant_mode"] == 1
    assert bound["rope_dim"] == 64
    assert bound["sinks"].shape == (8,)
    assert bound["sinks"].dtype == torch.float32
    assert bound["mq_meta"].device.type == "npu"
    assert bound["seq_ori"].cpu().tolist() == [128] * 4
    assert actual["layout_q"] == "TND"
    assert actual["layout_kv"] == "PA_BBND"
    assert shape_evidence_problem(shape, actual) is None
    enqueue()
    torch.npu.synchronize()


@pytest.mark.parametrize("route", ["npu_quant_matmul", "npu_weight_quant_batchmatmul"])
def test_r4_18_w4a8_quant_matmul_validates_output_dtype_before_enqueueing(monkeypatch, route):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    case = {"builder": "quant_matmul", "op": route, "dtype": "w4a8",
            "output_dtype": "int8", "shape": {"m": 16, "n": 64, "k": 128}}
    with pytest.raises(ProfilerUsageError, match="bench_quant_matmul_output_dtype_unsupported"):
        moe._resolve_quant_matmul_output_dtype(
            torch, case, in_name="w4a8", allowed=frozenset({"bf16", "fp16"}),
        )
    label, dtype = moe._resolve_quant_matmul_output_dtype(
        torch, case | {"output_dtype": "fp16"}, in_name="w4a8", allowed=frozenset({"bf16", "fp16"}),
    )
    assert label == "fp16"
    assert dtype == torch.float16
    assert 16 * 64 * element_bytes(dtype) == 2048


@pytest.mark.live_npu
def test_hccl_binds_a_real_single_rank_group(live_context, tmp_path):
    from datetime import timedelta

    torch, _, ctx = live_context
    dist = torch.distributed
    dist.init_process_group(
        "hccl", init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0, world_size=1, timeout=timedelta(seconds=3),
    )
    try:
        group = dist.group.WORLD
        case = {"builder": "all_reduce", "group": "tp", "dtype": "bf16", "shape": {"bytes": 256}}
        ctx["groups"] = {"tp": group}
        enqueue = ops.build_operator_enqueue(torch, case, ctx)
        bound = _step_bindings(enqueue)
        assert bound["group"] is group
        assert dist.get_backend(group) == "hccl"
        assert dist.get_world_size(group) == 1
        assert moe._resolve_hccl_comm_name(torch, group, 0, "") != ""
        result = enqueue()
        torch.npu.synchronize()
        assert result.shape == (128,)
        assert result.dtype == torch.bfloat16
        assert result.device.type == "npu"
        assert ctx["_actual_shape"]["bytes"] == result.nbytes == 256
        assert ctx["_actual_shape"]["group_size"] == 1
    finally:
        dist.destroy_process_group()
    assert dist.is_initialized() is False


@pytest.mark.live_npu
def test_r4_w4a8_builder_validates_both_routes_before_allocating(live_context):
    torch, _, ctx = live_context
    for route in ("npu_quant_matmul", "npu_weight_quant_batchmatmul"):
        case = {"builder": "quant_matmul", "op": route, "dtype": "w4a8",
                "output_dtype": "int8", "shape": {"m": 16, "n": 64, "k": 128}}
        with pytest.raises(ProfilerUsageError, match="bench_quant_matmul_output_dtype_unsupported"):
            ops.build_operator_enqueue(torch, case, ctx)
        assert ctx["_actual_shape"] == {}
    fp16 = case | {"op": "npu_quant_matmul", "output_dtype": "fp16"}
    enqueue = ops.build_operator_enqueue(torch, fp16, ctx)
    assert _step_bindings(enqueue)["out_dt"] == torch.float16
    assert ctx["_actual_shape"]["output_dtype"] == "fp16"
    assert ctx["_actual_shape"]["output_bytes"] == 2048
    output = enqueue()
    torch.npu.synchronize()
    assert output.dtype == torch.float16
    assert output.nbytes == 2048
