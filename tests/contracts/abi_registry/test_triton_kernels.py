# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the Triton registry against the simulator and profiler contracts.

[Role]
  Exercise matrix coverage, source-sensitive slot projections, and fixed attributes.

[Invariants]
  Tests require no Triton, torch, or accelerator runtime.

[Timeouts & Locks]
  Local fixture reads and in-memory comparisons require no waits or locks.

[Side-Effect Policy]
  Read the checked-in registries without modifying them.
"""

import json
import re
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry.triton_kernels import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_PACKAGE = Path(__file__).resolve().parents[3] / "mindie_agent"
_BY_ID = {template.abi_id: template for template in TEMPLATES}
_LOGICAL_IDS = {
    "triton::matmul",
    "triton::flash_attn",
    "triton::rmsnorm",
    "triton::swiglu",
}


@pytest.mark.tier1
def test_triton_matrix_coverage() -> None:
    matrix_ids = set()
    for arch in ("a2", "a3", "a5"):
        path = _PACKAGE / "sim" / "_data" / "abi" / f"cann_abi_matrix_{arch}.json"
        matrix = json.loads(path.read_text(encoding="utf-8"))
        matrix_ids.update(
            entry["abi_id"] for entry in matrix["entries"] if entry["backend_kind"] == "triton"
        )

    # The sealed matrices include Triton kernels from several signature packs.
    assert _BY_ID.keys() - matrix_ids == _LOGICAL_IDS
    assert len(TEMPLATES) == len(_BY_ID) == 70
    assert all(template.ecosystem == "triton" for template in TEMPLATES)


@pytest.mark.tier1
def test_triton_profiler_slot_parity() -> None:
    path = _PACKAGE / "profiler" / "data" / "ascend_op_abi_registry.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    matched = set()
    for table in ("operators", "builders"):
        for name, entry in profile[table].items():
            slots = entry["c_abi_slots"]
            candidates = (name, entry.get("abi_id"), entry.get("upstream_abi"), slots.get("symbol"))
            for abi_id in _BY_ID.keys() & set(candidates):
                matched.add(abi_id)
                template = _BY_ID[abi_id]
                # Bench builders may name a kernel without publishing its tensor slots.
                for field, declared in (
                    ("input_slots", template.inputs),
                    ("output_slots", template.outputs),
                ):
                    if field in slots:
                        assert [slot.name for slot in declared] == slots[field], (abi_id, field)
    assert {"fused_gdn_gating_kernel", "_layer_norm_fwd_1pass_kernel_npu"} <= matched


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("abi_id", "inputs", "outputs"),
    [
        (
            "_layer_norm_fwd_1pass_kernel_npu",
            ("X", "W", "B", "Z"),
            ("Y", "Mean", "Rstd"),
        ),
        ("fused_gdn_gating_kernel", ("A_log", "a", "b", "dt_bias"), ("g", "beta_output")),
        (
            "split_qkv_rmsnorm_mrope_kernel",
            (
                "in_qkv_ptr",
                "q_weight_ptr",
                "q_bias_ptr",
                "k_weight_ptr",
                "k_bias_ptr",
                "cos_sin_ptr",
            ),
            ("out_q_ptr", "out_k_ptr", "out_v_ptr", "out_gate_ptr"),
        ),
        (
            "_normalize_dcp_candidates",
            ("indices", "scores", "query_start_loc"),
            ("indices", "scores"),
        ),
        (
            "_triton_rope_siso",
            ("qk_ptr", "cos_ptr", "sin_ptr", "cos_sin_ptr", "pos_ptr"),
            ("qk_ptr",),
        ),
        ("_flash_attention_gate_kernel", ("projected", "gate"), ("projected",)),
        (
            "vllm_ascend.ops.triton.kda.kda.chunk_kda",
            ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens"),
            ("o", "final_state"),
        ),
    ],
)
def test_source_slot_order(abi_id: str, inputs: tuple[str, ...], outputs: tuple[str, ...]) -> None:
    template = _BY_ID[abi_id]
    for direction, slots, expected in (
        ("input", template.inputs, inputs),
        ("output", template.outputs, outputs),
    ):
        assert tuple(slot.name for slot in slots) == expected
        assert tuple(slot.c_name for slot in slots) == expected
        assert all(slot.direction == direction and not slot.is_list for slot in slots)


@pytest.mark.tier0
def test_optional_tensor_slots() -> None:
    norm = _BY_ID["_layer_norm_fwd_1pass_kernel_npu"]
    rope = _BY_ID["_triton_rope_siso"]
    assert {slot.name for slot in (*norm.inputs, *norm.outputs) if slot.optional} == {
        "B",
        "Z",
        "Mean",
    }
    assert {slot.name for slot in rope.inputs if slot.optional} == {
        "cos_ptr",
        "sin_ptr",
        "cos_sin_ptr",
        "pos_ptr",
    }
    for template in TEMPLATES:
        assert all(
            slot.optional == slot.undefined_means_null
            for slot in (*template.inputs, *template.outputs)
        )


@pytest.mark.tier0
def test_fixed_attributes() -> None:
    for template in TEMPLATES:
        assert template.inputs and template.outputs
        kinds = {attr.name: attr.value_kind for attr in template.attrs}
        fixed = template.callsite_attrs_for("vllm-ascend")
        assert (
            len({attr.attr_name for attr in fixed})
            == len(fixed)
            == len(template.callsite_fixed_attrs)
        )
        for attr in fixed:
            assert kinds[attr.attr_name] == attr.value_kind
            assert re.fullmatch(r"vllm-ascend:vllm_ascend/[^#]+\.py#L[1-9]\d*", attr.source_ref)

    fixed = _BY_ID["_normalize_dcp_candidates"].callsite_attrs_for("vllm-ascend")
    assert [(attr.attr_name, attr.value, attr.source_ref) for attr in fixed] == [
        ("BLOCK", 256, "vllm-ascend:vllm_ascend/ops/triton/sharded_indexer.py#L829"),
    ]
    chunk = _BY_ID["vllm_ascend.ops.triton.kda.kda.chunk_kda"]
    assert [(attr.attr_name, attr.value) for attr in chunk.callsite_fixed_attrs] == [
        ("chunk_size", 64)
    ]


@pytest.mark.tier0
def test_registry_lookup() -> None:
    registry = AbiSignatureRegistry(TEMPLATES)
    for template in TEMPLATES:
        assert registry.resolve(op_type=template.abi_id) is template
        for alias in template.aliases:
            assert registry.resolve(op_type=alias) is template
