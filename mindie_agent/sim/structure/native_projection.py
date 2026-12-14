# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project native calls from sealed physical operations and their measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_CALL_NAMESPACE,
    CANN_ENTRY_PREFIX,
)
from mindie_agent.sim.ir import canonical_json_value
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_value, project_json

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue

_NAMESPACES = {
    CANN_CALL_NAMESPACE: CANN_CALL_NAMESPACE,
    "aicpu": "cann_aicpu",
    "ascendc": "cann_kernel",
    "catlass": "catlass",
    "fla_npu": "third_party_wheel",
    "hccl": "hccl",
    "megamoe": "ascend_custom_ops",
    "pto": "pto",
    "shmem": "ascend_custom_ops",
    "third_party_wheel": "third_party_wheel",
    "tilelang": "third_party_wheel",
    "torch_composite": "torch",
    "torch_npu": "torch_npu",
    "triton": "triton",
    "ascend_custom_ops": "ascend_custom_ops",
}
_CORE_TYPES = {"AIC": "aic", "AIV": "aiv", "MIX": "mix", "HCCL": "hccl", "AICPU": "aicpu", "LAUNCH": "launch"}


def _render_canonical_json(value: JsonValue) -> PlainJsonValue:
    return plain_json_value(project_json(value))


def project_native_call_receipt(
    op: PhysicalKernelOp, receipt: EvaluatedKernelReceipt | None = None,
) -> dict[str, PlainJsonValue]:
    """Render the native call identity, typed tensors, and evaluated work."""
    if receipt is not None and receipt.occurrence_key != op.occurrence_key:
        raise ModelingError("native_call_receipt_occurrence_mismatch")
    replica, stage, rank, op_id = op.occurrence_key
    binding = op.abi_binding
    verified = binding.abi_available and binding.abi_verification_basis == "verified_shipping"
    symbol = binding.aclnn_symbol
    entry = symbol or binding.implementation_id
    buffers = (*op.inputs, *op.outputs)
    return {
        "schema": "mindie-sim/native-call-binding/1",
        "call_id": f"{replica}:{stage}:{rank}:{op_id}",
        "op_id": op_id,
        "family": op.family,
        "recipe": binding.implementation_id,
        "source_boundary": binding.launch_path,
        "api": {
            "namespace": _NAMESPACES[binding.launch_path], "entry": entry,
            "aclnn_symbol": symbol if symbol.startswith(CANN_ENTRY_PREFIX) else None,
            "verified": verified, "abi_id": binding.abi_id,
            "symbol": symbol, "verification_basis": binding.abi_verification_basis,
            "source_ref": binding.upstream_source_ref,
        },
        "source": {"ref": binding.upstream_source_ref} if binding.upstream_source_ref else None,
        "typed": {
            "dtype": buffers[0].dtype if buffers else None,
            "layout": buffers[0].storage_format if buffers else None,
            "shapes": {tensor.name: list(tensor.physical_shape) for tensor in buffers},
            "attrs": _render_canonical_json(canonical_json_value(op.spec)),
            "inputs": _render_canonical_json(canonical_json_value(op.inputs)), "outputs": _render_canonical_json(canonical_json_value(op.outputs)),
        },
        "occurrence": {"replica": replica, "stage": stage, "rank": rank},
        "observed_aliases": [],
        "kernels": [{"name": name, "evidence": "source_declared"} for name in binding.device_kernel_expansion],
        "members": {"op_ids": list(op.source_logical_ids), "charge": "call"},
        "timing_owner": {"op_id": op_id, "scope": "call"},
        "execution_core": _CORE_TYPES.get(receipt.core_type) if receipt is not None else None,
        "physical": {
            "basis": "evaluated_kernel_receipt" if receipt is not None else "physical_kernel_plan",
            "issued_work": (
                _render_canonical_json(canonical_json_value(receipt.issued_work.value))
                if receipt is not None and receipt.issued_work.present
                else None
            ),
            "evaluation": _render_canonical_json(canonical_json_value(receipt)),
        },
    }
