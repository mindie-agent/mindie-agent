# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for the empirical CANN tail pack.

[Role]
  Verify trace alias lookup and source-grounded ABI distinctions.

[Invariants]
  Exercise the pack through the same registry interface used by the contracts.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  In-memory checks only.
"""

from __future__ import annotations

import pytest
from mindie_agent.contracts.abi_registry.cann_empirical_tail import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

pytestmark = pytest.mark.tier0
_REGISTRY = AbiSignatureRegistry(TEMPLATES)


@pytest.mark.parametrize(
    ("suffix", "aliases"),
    (
        ("Neg", ("Neg",)),
        ("AscendQuantV3", ("AscendQuantV2",)),
        ("PowTensorScalar", ("Pows",)),
        ("Rsqrt", ("Rsqrt",)),
        ("BitwiseOrTensor", ("LogicalOr",)),
        ("TransposeQuantBatchMatMul", ("TransposeQuantBatchMatMul",)),
        ("InplaceUniform", ("StatelessRandomUniformV2", "DSARandomUniform")),
        ("Maximum", ("Maximum",)),
        ("RotaryPositionEmbeddingV2", ("RotaryPositionEmbedding",)),
        ("Sort", ("Sort",)),
        ("Gelu", ("Gelu",)),
        ("GeluV2", ()),
        ("AttentionUpdate", ("AttentionUpdate",)),
        ("GeTensor", ()),
        ("InplaceIndexFill", ("IndexFill",)),
        ("InplaceOne", ("OnesLike",)),
        ("ApplyTopKTopP", ()),
        ("AntiMxQuant", ()),
        ("Softmax", ()),
    ),
)
def test_tail_lookup(suffix: str, aliases: tuple[str, ...]) -> None:
    abi_id = f"aclnn{suffix}"
    template = _REGISTRY.get(abi_id)
    assert template is not None
    assert template.ecosystem == "cann_aclnn"
    assert template.aliases == aliases
    assert _REGISTRY.resolve(name=f"{abi_id}_Kernel") is template
    for alias in aliases:
        assert _REGISTRY.resolve(op_type=alias) is template


def test_full_name_takes_precedence_over_kernel_type() -> None:
    assert _REGISTRY.resolve(op_type="GreaterEqual") is None
    assert _REGISTRY.resolve(
        op_type="GreaterEqual", name="aclnnGeTensor_GreaterEqual_GreaterEqual"
    ) is _REGISTRY.get("aclnnGeTensor")
    assert _REGISTRY.resolve(
        op_type="Sort", name="aclnnApplyTopKTopP_SortAiCoreForDavid_Sort"
    ) is _REGISTRY.get("aclnnApplyTopKTopP")


@pytest.mark.parametrize(
    "abi_id", ("aclnnInplaceUniform", "aclnnInplaceOne", "aclnnInplaceIndexFill")
)
def test_inplace_tensor_is_written_back(abi_id: str) -> None:
    template = _REGISTRY.get(abi_id)
    assert template is not None
    assert template.inputs[0].direction == "input"
    assert len(template.outputs) == 1
    assert template.outputs[0].direction == "output"
    assert template.inputs[0].c_name == template.outputs[0].c_name == "selfRef"


def test_tensor_lists_and_nullable_output_preserve_abi_order() -> None:
    template = _REGISTRY.get("aclnnAttentionUpdate")
    assert template is not None
    assert [(slot.c_name, slot.is_list) for slot in template.inputs] == [
        ("lse", True),
        ("localOut", True),
    ]
    assert [
        (slot.c_name, slot.optional, slot.undefined_means_null) for slot in template.outputs
    ] == [
        ("out", False, False),
        ("lseOut", True, True),
    ]


@pytest.mark.parametrize(
    ("abi_id", "expected"),
    (
        ("aclnnAscendQuantV3", ("offset",)),
        ("aclnnTransposeQuantBatchMatMul", ("bias", "x1Scale")),
        ("aclnnRotaryPositionEmbeddingV2", ("rotate",)),
        ("aclnnApplyTopKTopP", ("p", "k")),
    ),
)
def test_nullable_input_order(abi_id: str, expected: tuple[str, ...]) -> None:
    template = _REGISTRY.get(abi_id)
    assert template is not None
    assert tuple(slot.c_name for slot in template.inputs if slot.optional) == expected
    assert all(slot.undefined_means_null == slot.optional for slot in template.inputs)


def test_quantization_callsite_attrs_are_scoped_to_fxrt() -> None:
    template = _REGISTRY.get("aclnnAscendQuantV3")
    assert template is not None
    fixed = template.callsite_attrs_for("torch_npu-fxrt")
    assert {attr.attr_name: attr.value for attr in fixed} == {
        "sqrt_mode": False,
        "round_mode": "round",
    }
    assert all(attr.source_ref.startswith("torch_npu@6ddc0b1ab8b7") for attr in fixed)
    assert template.callsite_attrs_for("vllm-ascend") == ()
