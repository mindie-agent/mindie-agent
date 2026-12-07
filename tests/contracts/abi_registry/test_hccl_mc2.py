# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify SIG-05 signatures against the profiler and simulator fixtures.

[Role]
  Check collective and fused MC2 coverage, slot order, and callsite metadata.

[Invariants]
  Fixture reads are local and the registry imports without a device runtime.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Read checked-in fixtures without modifying them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry.hccl_mc2 import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

pytestmark = pytest.mark.tier0

_ROOT = Path(__file__).resolve().parents[3]
_REGISTRY = AbiSignatureRegistry(TEMPLATES)
_REQUIRED = {
    "HcclAllGather",
    "HcclAllGatherV",
    "HcclAllReduce",
    "HcclAlltoAll",
    "HcclAlltoAllV",
    "HcclReduceScatter",
    "HcclBroadcast",
    "HcclSend",
    "HcclRecv",
    "aclnnAllGatherMatmulV2",
    "aclnnMatmulReduceScatterV2",
    "aclnnMatmulAllReduce",
    "MoeDistributeDispatchV3",
    "MoeDistributeCombineV3",
    "aclnnMoeDistributeDispatchV2",
    "aclnnMoeDistributeCombineV2",
    "aclnnDispatchFFNCombineBF16",
    "aclnnMegaMoe",
    "aclnnAlltoAllAllGatherBatchMatMul",
    "aclnnBatchMatMulReduceScatterAlltoAll",
}


def test_profiler_slot_parity() -> None:
    assert {template.abi_id for template in TEMPLATES} == _REQUIRED
    profiler_path = _ROOT / "mindie_agent/profiler/data/ascend_op_abi_registry.json"
    operators = json.loads(profiler_path.read_text(encoding="utf-8"))["operators"]
    shared_ops = _REQUIRED & operators.keys()
    assert {
        "HcclAllGather",
        "HcclAllReduce",
        "HcclAlltoAllV",
        "HcclReduceScatter",
        "MoeDistributeDispatchV3",
        "MoeDistributeCombineV3",
    } <= shared_ops
    for name in sorted(shared_ops):
        template = _REGISTRY.get(name)
        assert template is not None
        profiler_slots = operators[name]["c_abi_slots"]["slot_specs"]
        for direction in ("inputs", "outputs"):
            actual = getattr(template, direction)
            expected = profiler_slots[direction]
            assert [slot.name for slot in actual] == [slot["name"] for slot in expected], name
            if operators[name]["c_abi_slots"]["pinned"]:
                for slot, spec in zip(actual, expected, strict=True):
                    assert (slot.c_name, slot.role, slot.optional) == (
                        spec["c_name"],
                        spec["role"],
                        spec["optional"],
                    )
                    assert slot.undefined_means_null == spec.get("undefined_means_null", False)


@pytest.mark.parametrize("chip", ("a2", "a3", "a5"))
def test_simulator_matrix_covers_each_hccl_mc2_symbol(chip: str) -> None:
    matrix_path = _ROOT / f"mindie_agent/sim/_data/abi/cann_abi_matrix_{chip}.json"
    entries = json.loads(matrix_path.read_text(encoding="utf-8"))["entries"]
    matched = [entry for entry in entries if entry["backend_kind"] == "hccl_mc2"]
    assert matched
    for entry in matched:
        abi_id = entry["abi_id"]
        native_symbol = entry["symbol_or_kernel"]
        abi = _REGISTRY.resolve(op_type=abi_id)
        native = _REGISTRY.resolve(name=native_symbol)
        assert abi is not None, entry["entry_id"]
        assert native is not None, entry["entry_id"]
        assert _REGISTRY.resolve(op_type=abi_id, name=native_symbol) is native
        if native_symbol in {"aclnnMoeDistributeDispatchV3", "aclnnMoeDistributeCombineV3"}:
            assert abi is not native
            assert native.abi_id == native_symbol.removeprefix("aclnn")
            assert native.inputs[: len(abi.inputs)] == abi.inputs
        else:
            assert abi is native


def test_fused_matmul_and_megamoe_projections() -> None:
    expected_slots = {
        "aclnnAllGatherMatmulV2": ("x1", "x2", "bias", "x1Scale", "x2Scale", "quantScale"),
        "aclnnMatmulReduceScatterV2": ("x1", "x2", "bias", "x1Scale", "x2Scale", "quantScale"),
    }
    for name, c_names in expected_slots.items():
        template = _REGISTRY.get(name)
        assert template is not None
        assert tuple(slot.c_name for slot in template.inputs) == c_names
        assert tuple(slot.name for slot in template.input_slots_for_arity(3, 1)) == (
            "input",
            "weight",
            "bias",
        )
        assert tuple(slot.name for slot in template.output_slots_for_arity(3, 1)) == ("output",)
    mega_moe = _REGISTRY.get("aclnnMegaMoe")
    assert mega_moe is not None
    assert tuple(slot.c_name for slot in mega_moe.outputs) == ("yOut", "expertTokenNumsOut")
    assert tuple(slot.name for slot in mega_moe.input_slots_for_arity(4, 1)) == (
        "x",
        "expert_ids",
        "w1",
        "w2",
    )
    assert all(slot.is_list for slot in mega_moe.inputs[4:6])


def test_callsite_fixed_attributes_match_declarations() -> None:
    for template in TEMPLATES:
        declared = {attr.name: attr.value_kind for attr in template.attrs}
        for fixed in template.callsite_fixed_attrs:
            assert fixed.framework == "vllm-ascend"
            assert declared[fixed.attr_name] == fixed.value_kind
            assert re.fullmatch(r"vllm-ascend:[^#]+\.py#L[1-9][0-9]*", fixed.source_ref)

    mmrs = _REGISTRY.get("aclnnMatmulReduceScatterV2")
    assert mmrs is not None
    assert [(attr.attr_name, attr.value) for attr in mmrs.callsite_attrs_for("vllm_ascend")] == [
        ("reduce_op", "sum"),
    ]
    for name in (
        "aclnnMoeDistributeDispatchV2",
        "MoeDistributeDispatchV3",
        "aclnnMoeDistributeCombineV2",
        "MoeDistributeCombineV3",
    ):
        template = _REGISTRY.get(name)
        assert template is not None
        assert {attr.attr_name: attr.value for attr in template.callsite_fixed_attrs} == {
            "expert_shard_type": 0,
            "shared_expert_rank_num": 0,
        }


def test_aicpu_and_graph_aliases_resolve_to_canonical_owners() -> None:
    assert _REGISTRY.resolve(op_type="alltoallvAicpuKernel") is _REGISTRY.get("HcclAlltoAllV")
    assert _REGISTRY.resolve(op_type="allgather_vAicpuKernel") is _REGISTRY.get("HcclAllGatherV")
    assert _REGISTRY.resolve(name="hcom_allGatherv__503_416_1") is _REGISTRY.get("HcclAllGatherV")
    assert _REGISTRY.resolve(op_type="MatmulReduceScatterV2") is _REGISTRY.get(
        "aclnnMatmulReduceScatterV2"
    )
