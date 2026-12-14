# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the grouped mixed MX replay, including physical storage and a BF16 product."""

from __future__ import annotations

import os

import pytest
from mindie_agent.profiler.bench import campaign_runner, campaign_store, operators
from mindie_agent.profiler.bench.env_fingerprint import infer_soc_arch
from mindie_agent.profiler.bench.operators_moe_comm import _expert_counts, _mixed_mx_grouped_matmul
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import seal_raw_bench_plan


def _case() -> dict[str, object]:
    return {
        "builder": "grouped_matmul", "dtype": "fp8_e4m3", "weight_dtype": "mxfp4", "output_dtype": "bf16",
        "layout": "FRACTAL_NZ",
        "shape": {"m": 16, "k": 128, "n": 128, "e": 4}, "group_list": [4, 0, 11, 1], "group_list_type": 1,
    }


def test_mxfp4_replay_keeps_activation_and_expert_distribution() -> None:
    case = _case()
    assert _mixed_mx_grouped_matmul(case, {})
    counts, prefix = _expert_counts(case, 16, 4)
    assert counts == [4, 0, 11, 1] and prefix == [4, 4, 15, 16]
    case.update(dtype="mxfp8", group_list_type=0, group_list=prefix)
    case.pop("weight_dtype")
    case["canonical_key"] = {"dtypes": {"input": "fp8_e4m3", "weight": "mxfp4", "output": "bf16"}}
    assert _mixed_mx_grouped_matmul(case, {})
    assert _expert_counts(case, 16, 4) == (counts, prefix)
    assert not _mixed_mx_grouped_matmul({"dtype": "mxfp4"}, {})
    assert not _mixed_mx_grouped_matmul({"dtype": "mxfp8"}, {})


def test_grouped_plan_uses_weight_layout_and_keeps_the_declared_load() -> None:
    key = {
        "bench_builder": "grouped_matmul", "upstream_abi": "aclnnGroupedMatmulV5",
        "sku": "Ascend950DT_9582", "soc_arch": "A5", "abi_backend": "cann_aclnn",
        "canonical_shapes": _case()["shape"], "per_expert_token_counts": [4, 0, 11, 1],
        "dtypes": {"input": "fp8_e4m3", "weight": "mxfp4", "output": "bf16"},
        "layouts": {"input": "ND", "weight": "FRACTAL_NZ", "output": "ND"},
    }
    item = {"canonical_key": key}
    plan = {"schema": campaign_store.PLAN_V2_SCHEMA, "sku": key["sku"], "cases": [item]}
    normalized = campaign_runner.normalize_plan(seal_raw_bench_plan(plan))
    node, = normalized["cases"][0]["nodes"]
    assert node["layout"] == "ND"
    assert _mixed_mx_grouped_matmul(node, {})
    assert node["group_list_type"] == 1 and node["group_list"] == [4, 0, 11, 1]
    item["nodes"] = [{"group_list_type": 0, "group_list": [4, 4, 15, 16]}]
    prefixed = campaign_runner.normalize_plan(seal_raw_bench_plan(plan))
    assert prefixed["cases"][0]["nodes"][0]["group_list_type"] == 0
    item["nodes"] = [{"group_list_type": 1, "group_list": [4, 4, 4, 4]}]
    with pytest.raises(ProfilerUsageError, match="bench_effective_key_mismatch: group_list"):
        campaign_runner.normalize_plan(seal_raw_bench_plan(plan))


@pytest.mark.parametrize(("override", "reason"), [
    ({"group_list": []}, "groups"),
    ({"group_list": [8, 8]}, "groups"),
    ({"group_list": [4, 0.5, 11, 1]}, "groups"),
    ({"group_list_type": 2}, "groups"),
    ({"group_list_type": None}, "groups"),
    ({"group_list": [2, 1, 12, 16], "group_list_type": 0}, "group_list_mismatch"),
    ({"group_list": [4, 0, 11, 0]}, "group_list_mismatch"),
    ({"layout": "ND"}, "layout"),
    ({"format_code": 2}, "layout"),
    ({"dtype": "fp8_e5m2"}, "input"),
    ({"shape": {"m": 16, "k": 96, "n": 128, "e": 4}}, "gmm_k"),
    ({"output_dtype": "int8"}, "output"),
    ({"output_dtype": None}, "output"),
])
def test_bad_grouped_replay_is_rejected_before_device_setup(override: dict[str, object], reason: str) -> None:
    with pytest.raises(ProfilerUsageError, match=reason):
        operators.build_operator_enqueue(None, {**_case(), **override}, hot=True)


@pytest.fixture
def live_mx_runtime():
    """Check the leased device before constructing a native FP8/MXFP4 workload."""
    from tests.profiler.live_npu_bench_support import require_live_npu

    torch, npu = require_live_npu()
    if infer_soc_arch(torch.npu.get_device_name(0)) != "A5":
        pytest.skip("Native FP8 and MXFP4 need A5")
    return torch, npu


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="Requires a leased A5")
def test_live_mixed_mx_grouped_matmul(live_mx_runtime) -> None:
    torch, npu = live_mx_runtime
    context = {"device": {"ordinal": 0}, "torch_npu": npu, "soc_arch": "A5", "_actual_shape": {}}
    case = _case()
    for mode, groups in ((1, [4, 0, 11, 1]), (0, [4, 4, 15, 16])):
        case.update(group_list_type=mode, group_list=groups)
        enqueue = operators.build_operator_enqueue(torch, case, context, hot=True)
        assert context["_actual_shape"]["active_experts"] == 3
        assert context["_actual_shape"]["max_tokens_per_expert"] == 11
        operands = {t.name: t for t in enqueue.describe_operands()}
        assert operands["x"].dtype == "float8_e4m3fn"
        assert operands["x"].shape == (16, 128)
        assert operands["weight"].storage_format in (29, 50)  # NZ or NZ_C0_16
        assert operands["weight"].shape == (4, 64, 128)
        assert operands["antiquant_scale"].dtype == "float8_e8m0fnu"
        assert operands["antiquant_scale"].shape == (4, 2, 128, 2)
        assert operands["per_token_scale"].shape == (16, 2, 2)
        result, = enqueue()
        assert result.dtype == torch.bfloat16
        assert result.shape == (16, 128)
        assert (result.cpu() == 128).all().item()
