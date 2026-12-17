# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ABI templates for runtime companions and directly observed kernel identities.

[Role]
  Resolve exact profiler names for collective companions, runtime, and metadata launches.
[Invariants]
  Tensor slots follow the cited source. Identity-only entries record launches
  whose physical tensor layout cannot be established from source and capture.
[Timeouts & Locks]
  No waits or locks.
[Side-Effect Policy]
  Construct immutable templates in memory. Perform no runtime I/O.
"""

from ..abi_signature_types import AbiAttrTemplate, AbiSignatureTemplate, AbiSlotTemplate

_OPS_MATH = "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6"
_OPS_TRANSFORMER = "ops-transformer@b377889a417a96696d358aa5e1ffc9fc090236d0"
_HCOMM = "hcomm@00e08f22a484940df5d2cba5a30492ee8db7a59a"
_MC2_COMPANION = "MatmulReduceScatterV2Mc2AicpuKernel"

TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id=_MC2_COMPANION,
        family="matmul_reduce_scatter",
        ecosystem="hccl",
        notes=(
            f"{_HCOMM}:src/legacy/ascend910/framework/device/aicpu_kfc/framework/"
            "aicpu_kfc_process.cc:1791-1816 describes MC2 dispatch via a task "
            "context and tiling data. The AICPU companion exposes no tensor descriptors; "
            "numeric task-instance suffixes (_<stream>_<idx>_<rank>) resolve structurally."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MemSet",
        family="runtime",
        ecosystem="cann_aclnn",
        attrs=(
            AbiAttrTemplate("sizes", "int_array", required=True),
            AbiAttrTemplate("dtypes", "int_array"),
            AbiAttrTemplate("values_int", "int_array"),
            AbiAttrTemplate("values_float", "float_array"),
        ),
        notes=(
            f"{_OPS_MATH}:conversion/mem_set/op_host/mem_set_def.cpp:22-35 declares "
            "only attributes. conversion/mem_set/op_kernel/mem_set_apt.cpp:23 "
            "takes workspace and tiling pointers; auxiliary aclnn*_<Sub>_MemSet "
            "launches resolve structurally to MemSet."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="PadV3",
        family="padding",
        ecosystem="cann_aclnn",
        inputs=(
            AbiSlotTemplate("x", "x", "input", "activation"),
            AbiSlotTemplate("paddings", "paddings", "input", "paddings"),
            AbiSlotTemplate(
                "constant_values", "constant_values", "input", "pad_value", optional=True
            ),
        ),
        outputs=(AbiSlotTemplate("y", "y", "output", "activation"),),
        attrs=(
            AbiAttrTemplate("mode", "str"),
            AbiAttrTemplate("paddings_contiguous", "bool"),
        ),
        notes=f"{_OPS_MATH}:conversion/pad_v3/op_graph/pad_v3_proto.h:66-78 declares the PadV3 schema.",
    ),
    AbiSignatureTemplate(
        abi_id="_Z15metadata_kernel4Args_interface",
        family="attention_metadata",
        ecosystem="vllm_ascend_csrc",
        notes=(
            f"{_OPS_TRANSFORMER}:attention/quant_sparse_lightning_indexer/op_dsl/"
            "quant_sparse_lightning_indexer_metadata.py:47-75,414-425 and "
            "attention/quant_lightning_indexer_v2/op_dsl/"
            "quant_lightning_indexer_metadata.py:57-91,660-671 compile metadata_kernel(Args) "
            "in interface mode with different field orders. The trace provides no "
            "tensor descriptors to identify which Args layout applies."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_Z23_mqsmla_metadata_kernel19_MqsmlaMetadataArgs_interface",
        family="attention_metadata",
        ecosystem="vllm_ascend_csrc",
        notes=(
            f"{_OPS_TRANSFORMER}:attention/mixed_quant_sparse_flash_mla/torch_extension/"
            "mixed_quant_sparse_flash_mla.py:60-69 declares the public metadata "
            "wrapper. The generated _MqsmlaMetadataArgs layout is unavailable "
            "in the pinned sources and the trace provides no tensor descriptors."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="RunAicpuIndOpThreadInit",
        family="runtime",
        ecosystem="hccl",
        notes=(
            f"{_HCOMM}:src/coll_communicator_mgr/communicator/device/c_adpt/"
            "coll_comm_aicpu_kernel.cc:27-41 launches the AICPU device stream thread "
            "initialization runtime kernel with parameter descriptor args and no tensor descriptors."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="RunAicpuIndOpChannelInitV2",
        family="runtime",
        ecosystem="hccl",
        aliases=("RunAicpuIndOpChannelInit",),
        notes=(
            f"{_HCOMM}:src/coll_communicator_mgr/resource_mgr/remote/rank_pairs/"
            "channel_aicpu_interface.h:17 declares the AICPU collective channel "
            "initialization kernel with parameter descriptor args and no tensor descriptors."
        ),
    ),
)

__all__ = ["TEMPLATES"]
