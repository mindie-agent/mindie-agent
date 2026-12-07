# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for A5 950DT Wave-13 kernel classification."""

from __future__ import annotations

import csv
from pathlib import Path

from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.profiler import analyze_profile
from mindie_agent.profiler.analyze.classify import (
    EVENT_BLOCKS,
    SEMANTIC_BLOCKS,
    classify_event,
    classify_ordered,
    operator_family,
)
from mindie_agent.profiler.sources.events import Event

_KERNELS = (
    ("_hc_gate_mix_row_block_kernel", "", "AI_VECTOR_CORE"),
    ("aclnnForeachAddListV2_ForeachAddListV2_ForeachAddList", "ForeachAddListV2", "AI_VECTOR_CORE"),
    ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE"),
    ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE"),
)


def test_a5_wave13_kernel_classification_and_hotspots(tmp_path: Path) -> None:
    direct = [classify_event(name=name, op_type=op_type, core=core) for name, op_type, core in _KERNELS]
    expected_blocks = ["Norm", "Norm", "Unclassified", "Unclassified"]
    assert [result.block for result in direct] == expected_blocks
    assert [result.execution_engine for result in direct] == ["aiv", "aiv", "aic", "aic"]

    events = [
        Event(
            rank_id="rank_0", rank_index=0, name=name, op_type=op_type,
            task_type=core, core=core, stream_id="1", task_id=str(index), device_id="0",
            start_ns=20_000 * index, end_ns=20_000 * index + 10_000,
            source_kind="csv", table="kernel_details",
        )
        for index, (name, op_type, core) in enumerate(_KERNELS, start=1)
    ]
    assert [operator_family(event) for event in events] == ["", "", "matmul", "matmul"]
    ordered = list(classify_ordered(events))
    assert [event.block for event in ordered] == expected_blocks
    assert [event.in_ffn_pattern for event in ordered] == [False, False, True, True]
    assert all(event.block in EVENT_BLOCKS for event in ordered)

    source = tmp_path / "kernel_details.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)"))
        for event in events:
            writer.writerow((event.name, event.op_type, event.core, event.start_ns // 1000, 10))

    report = analyze_profile(source, source="csv", full_range=True)
    hotspots = {row["kernel_name"]: row["semantic_block"] for row in report["top_hotspot_kernels"]}
    assert hotspots == {
        name: block for (name, _, _), block in zip(_KERNELS, ("Norm", "Norm", "FFN", "FFN"), strict=True)
    }
    assert {row["block"] for row in report["semantic_block_breakdown"]} == set(SEMANTIC_BLOCKS)


def test_hc_combine_and_foreach_use_norm_without_changing_moe_combine() -> None:
    for name in ("_hc_combine_kernel", "aclnnForeachMulScalar", "aclnnForeachSubList"):
        assert classify_event(name=name).block == "Norm"
    assert classify_event(name="aclnnForeachCopy").block == "Copy_Layout"
    assert classify_event(name="aclnnForeachAdamW").block == "Unclassified"
    assert classify_event(name="aclnnMoeCombine").block == "MoE"


def test_mqsmla_device_launcher_is_attention() -> None:
    launcher = (
        "_Z30kernel_MqsmlaKernel___call___042KernelArgTensor_bfloat16_t_2d_Device_ds_ssS_"
        "37KernelArgTensor_float_2d_Device_ss_ss43KernelArgTensor_uint8_t_4d_Device_ddss_dsss"
    )
    assert classify_cann_op(launcher).family == "Attention_MLA_LinearAttn"
    assert classify_event(name=launcher).block == "Attention"
    assert classify_cann_op("kernel_MqsmlaKernel").status == "classified"
    assert classify_cann_op("kernel_MqsmlaKernelOther").status == "unknown_abi"
    assert classify_cann_op("SuperKernel").status == "unknown_abi"
