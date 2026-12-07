# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise exact runtime identities and structural suffix generalization.

[Role]
  Verify profiler name resolution, structural suffix normalization, and tensor projections.
[Invariants]
  Use synthetic lookups and no external capture fixtures.
[Timeouts & Locks]
  No waits or locks.
[Side-Effect Policy]
  Construct an in-memory registry without filesystem or device access.
"""

from mindie_agent.contracts.abi_registry.aicpu_runtime_ops import TEMPLATES
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, build_abi_registry

_REGISTRY = build_abi_registry(TEMPLATES)


def test_exact_runtime_identities_and_unseen_memset_generalization() -> None:
    expected_ecosystems = {
        "MatmulReduceScatterV2Mc2AicpuKernel": "hccl",
        "MemSet": "cann_aclnn",
        "PadV3": "cann_aclnn",
        "_Z15metadata_kernel4Args_interface": "vllm_ascend_csrc",
        "_Z23_mqsmla_metadata_kernel19_MqsmlaMetadataArgs_interface": "vllm_ascend_csrc",
        "RunAicpuIndOpThreadInit": "hccl",
        "RunAicpuIndOpChannelInitV2": "hccl",
    }
    assert {template.abi_id: template.ecosystem for template in TEMPLATES} == expected_ecosystems
    for template in TEMPLATES:
        assert _REGISTRY.resolve(op_type=template.abi_id) is template
        assert template.notes

    assert _REGISTRY.resolve(name="aclnnHistc") is None
    memset = _REGISTRY.resolve(name="aclnnHistc_HistogramAiCore_MemSet")
    assert memset is _REGISTRY.get("MemSet")
    assert memset is not None
    assert memset.inputs == memset.outputs == ()
    assert tuple(attr.name for attr in memset.attrs if attr.required) == ("sizes",)

    # Unseen outer API *_MemSet resolves structurally to MemSet even in DEFAULT_ABI_REGISTRY
    assert DEFAULT_ABI_REGISTRY.resolve(name="aclnnFoo_BarAiCore_MemSet") is DEFAULT_ABI_REGISTRY.get(
        "MemSet"
    )
    assert DEFAULT_ABI_REGISTRY.resolve(
        op_type="MemSet", name="aclnnHistc_HistogramAiCore_MemSet"
    ) is DEFAULT_ABI_REGISTRY.get("MemSet")


def test_mc2_communication_names_resolve_structurally() -> None:
    name = "MatmulReduceScatterV2Mc2AicpuKernel"
    companion = _REGISTRY.resolve(op_type=name, task_type="AI_CPU")
    assert companion is not None
    assert companion.aliases == ()
    for suffix in ("_503_0_1", "_503_52_1", "_504_99_1"):
        assert (
            _REGISTRY.resolve(name=f"{name}{suffix}", task_type="COMMUNICATION") is companion
        )
    assert companion.inputs == companion.outputs == ()


def test_consolidated_collectives_and_slice_generalization() -> None:
    a2av = DEFAULT_ABI_REGISTRY.resolve(op_type="alltoallvAicpuKernel")
    assert a2av is DEFAULT_ABI_REGISTRY.get("HcclAlltoAllV")
    mmrs = DEFAULT_ABI_REGISTRY.resolve(op_type="MatmulReduceScatterV2")
    assert mmrs is DEFAULT_ABI_REGISTRY.get("aclnnMatmulReduceScatterV2")

    canonical_slice = DEFAULT_ABI_REGISTRY.get("aclnnSlice")
    assert canonical_slice is not None
    assert (
        DEFAULT_ABI_REGISTRY.resolve(
            name="Slice_ee29dafe4fe21e12bb8d56ae91626cba_high_performance_150"
        )
        is canonical_slice
    )
    assert (
        DEFAULT_ABI_REGISTRY.resolve(
            name="Slice_0123456789abcdef0123456789abcdef_high_performance_999"
        )
        is canonical_slice
    )


def test_pad_v3_tensor_order() -> None:
    pad = _REGISTRY.get("PadV3")
    assert pad is not None
    assert tuple(slot.name for slot in pad.inputs) == ("x", "paddings", "constant_values")
    assert tuple(slot.optional for slot in pad.inputs) == (False, False, True)
    assert tuple(attr.name for attr in pad.attrs) == ("mode", "paddings_contiguous")
