# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the FLA-NPU and torch_npu shard against its repository contracts.

[Role]
  Verify shard ownership, catalog coverage, slot order, and fixed attributes.

[Invariants]
  Read the checked-in catalogs without importing simulation or profiler code.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Read local test fixtures without modifying them.
"""

import json
import re
from pathlib import Path

from mindie_agent.contracts.abi_registry.fla_npu_torch_npu import TEMPLATES

_PACKAGE = Path(__file__).resolve().parents[3] / "mindie_agent"
_NATIVE_IDS = {
    "AddRmsNormDynamicMxQuant",
    "AttnResFwd",
    "ChunkGatedDeltaRule",
    "GroupedMatmulSwigluQuantV2",
    "HcPost",
    "HcPre",
    "MoeGatingTopKSoftmax",
    "MoeInitRoutingV3",
    "QuantBatchMatmulV3",
    "QuantGroupMatmul",
    "RecurrentGatedDeltaRule",
}
_PREFIXES = ("torch_npu.", "fla_npu.", "fla_npu::", "fla_npu_stable.")
_BY_ID = {template.abi_id: template for template in TEMPLATES}


def _owns(abi_id: str) -> bool:
    return abi_id in _NATIVE_IDS or abi_id.startswith(_PREFIXES)


def test_registry_ids_and_slot_directions() -> None:
    assert len(_BY_ID) == len(TEMPLATES)
    assert _BY_ID.keys() >= _NATIVE_IDS
    for template in TEMPLATES:
        assert _owns(template.abi_id)
        assert template.ecosystem in {"fla_npu", "torch_npu"}
        assert template.inputs and template.outputs
        assert all(slot.direction == "input" for slot in template.inputs)
        assert all(slot.direction == "output" for slot in template.outputs)


def test_profiler_slot_parity() -> None:
    path = _PACKAGE / "profiler/data/ascend_op_abi_registry.json"
    operators = json.loads(path.read_text(encoding="utf-8"))["operators"]
    assert operators.keys() >= _NATIVE_IDS
    for abi_id, operator in operators.items():
        if not _owns(abi_id):
            continue
        template = _BY_ID[abi_id]
        abi = operator["c_abi_slots"]
        assert [slot.name for slot in template.inputs] == abi["input_slots"], abi_id
        assert [slot.name for slot in template.outputs] == abi["output_slots"], abi_id
        for slots, specs in (
            (template.inputs, abi["slot_specs"]["inputs"]),
            (template.outputs, abi["slot_specs"]["outputs"]),
        ):
            for slot, spec in zip(slots, specs, strict=True):
                assert slot.c_name == spec["c_name"], abi_id
                assert slot.role == spec["role"], abi_id
                assert slot.optional == spec["optional"], abi_id
                assert slot.is_list == (spec["cat"] == "tensor_list"), abi_id
                assert slot.undefined_means_null == spec.get("undefined_means_null", False)


def test_all_simulator_matrices_have_shard_templates() -> None:
    for arch in ("a2", "a3", "a5"):
        path = _PACKAGE / f"sim/_data/abi/cann_abi_matrix_{arch}.json"
        entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        ids = {entry["abi_id"] for entry in entries if _owns(entry["abi_id"])}
        assert "fla_npu_stable.npu_chunk_kda_fwd" in ids
        assert "torch_npu.npu_moe_gating_top_k" in ids
        assert ids <= _BY_ID.keys(), (arch, ids - _BY_ID.keys())


def test_fixed_attributes_match_declared_kinds_and_source_refs() -> None:
    for template in TEMPLATES:
        kinds = {attr.name: attr.value_kind for attr in template.attrs}
        for fixed in template.callsite_fixed_attrs:
            assert fixed.framework == "vllm-ascend"
            assert fixed.value_kind == kinds[fixed.attr_name]
            assert re.fullmatch(r"vllm-ascend:vllm_ascend/[^#]+\.py#L[1-9][0-9]*", fixed.source_ref)

    chunk = _BY_ID["fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd"]
    fixed = {attr.attr_name: attr.value for attr in chunk.callsite_attrs_for("vllm-ascend")}
    assert fixed == {
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
        "allow_neg_eigval": False,
        "state_v_first": True,
    }


def test_gating_softmax_and_grouped_topk_have_distinct_inputs() -> None:
    softmax = _BY_ID["MoeGatingTopKSoftmax"]
    grouped = _BY_ID["torch_npu.npu_moe_gating_top_k"]
    assert [slot.name for slot in softmax.inputs] == ["x", "finished"]
    assert [slot.name for slot in grouped.inputs] == ["x", "bias"]
    assert grouped.abi_id not in softmax.aliases
