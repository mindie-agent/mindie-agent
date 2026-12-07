# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare the V4.1 partial rotary call."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Protocol

from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate, lookup_abi_signature
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.operators import OpSpec

IMPLEMENTATION = "v41_partial_rotary"


NATIVE_KIND = "InplacePartialRotaryMul"


ABI_IMPLEMENTATION = "inplace_partial_rotary_mul"


def _required_abi(name: str) -> AbiSignatureTemplate:
    signature = lookup_abi_signature(name=name)
    if signature is None:
        raise ModelingError(f"rotary_abi_signature_missing:{name}")
    return signature


ACLNN_SYMBOL = _required_abi(NATIVE_KIND).abi_id


_UPSTREAM_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_host/rope_regbase_tiling_a_and_b.cpp",
        source_sha256="c460ce395d075ef4a95a7d16ed855b601cdd77c1bbeefde5d9a135e3b749191a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_kernel/rotary_position_embedding_reg_a_and_b_mixed.h",
        source_sha256="4af72e46cfdfc1be5cf4a55f4e8d10a8725ef3e38966b67b9fb9d27e9fa883ef",
    ),
)


_COS_SIN_TENSORS = 2
_FORWARD_CALLER_LINE = 283
_INVERSE_CALLER_LINE = 596


_CALLER_SOURCE = DeclarationSource(
    name=IMPLEMENTATION,
    repository=SOURCES[0].repository,
    path="attention/dsa_v41.py",
    sha256="56d3ce83098babf585289d3e078d1efff0442547f61fb0955a11f0b42bfc6ba3",
)


def text_rotary(op: OpSpec, rotary_width: int, *, fused: bool) -> OpSpec:
    """Bind ordinary text rotary to the standalone Triton caller when materialized."""
    op = op.with_semantics(RotaryPositionalSemantics(
        "neox_1d", rotary_width, (), "cached_cos_sin_index",
    ))
    if fused:
        return op
    return op.with_execution(replace(
        op.execution, lowering=replace(
            op.execution.lowering, kernel=Slot.of(SymbolName("_triton_rope")),
            native_kind=Slot.of(SymbolName("_triton_rope_siso")),
        ),
    ))


def _owner_partition(tokens: int, heads: int, domain: int) -> dict[str, int]:
    """Single owner-partition helper shared by declaration and execution."""
    eff_domain = max(1, int(domain))
    if tokens > 1:
        block = max(1, -(-tokens // eff_domain))
        blocks = -(-tokens // block)
        head_owners = max(1, eff_domain // blocks) if tokens <= eff_domain // 2 else 1
        head_block = -(-heads // head_owners)
        head_blocks = -(-heads // head_block)
    else:
        block = head_block = max(1, -(-(tokens * heads) // eff_domain))
        blocks = 1
        head_blocks = max(1, -(-(tokens * heads) // block))
    return {
        "block_factor": block, "block_num_bs": blocks, "block_factor_n": head_block,
        "block_num_n": head_blocks, "owners": blocks * head_blocks, "coeff_groups": head_blocks,
    }


def validate(plan: LayerPlan, *, fused_prolog: bool) -> None:
    if (plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
            or not plan.qk_rope_head_dim or fused_prolog):
        raise ModelingError("partial_rotary_caller_requires_unfused_shared_kv_mqa")


class _RotaryBuilder(Protocol):
    model: ModelSpec
    ops: list[OpSpec]

    def work(self, name: str, deps: Iterable[str], shape: tuple[int, ...], *, family: str, dtype: str,
             vector: float, read: float, write: float) -> str: ...


def declare(
    builder: _RotaryBuilder, *, name: str, deps: Iterable[str], tokens: int, heads: int,
    head_dim: int, rotary_width: int, inverse: bool = False, vector_cores: int | None = None,
) -> str:
    """Append one BF16/FP32-coefficient in-place partial interleaved rotation.

    The caller selects this mechanism explicitly and supplies the full active
    tensor view. For Q/KV use independent dependencies and names ``q_rotary`` /
    ``kv_rotary``; output ``output_inverse_rotary`` depends on attention results.
    The shared vector resource counts semantic lanes, not ISA cycles: two
    multiplies, one add, two casts, one permutation and half-lane sign change.
    UB coefficient broadcast lanes are retained separately from HBM traffic.
    """
    dtype = builder.model.activation_dtype
    if (dtype != "bf16" or tokens < 0 or heads < 1 or head_dim < 1
            or rotary_width < 2 or rotary_width > head_dim or rotary_width % 2):
        raise ModelingError("partial_rotary_requires_bf16_even_slice_inside_head")
    elements = tokens * heads * rotary_width
    tensor_bytes = elements * dtype_bytes(dtype)
    # Without a bound target core count, declare the hardware-independent
    # compulsory minimum (1 coefficient load per token) so OpSpec.mte2_bytes
    # remains a sound lower bound across all AIV core counts; when target
    # vector_cores is given, derive exact groups via _owner_partition.
    groups = (
        _owner_partition(tokens, heads, vector_cores)["coeff_groups"]
        if vector_cores is not None
        else 1
    )
    coefficient_bytes = (_COS_SIN_TENSORS * tokens * groups * rotary_width
                         * dtype_bytes("fp32"))
    operations = {
        "multiply": 2 * elements, "add": elements,
        "cast": 2 * elements, "interleave_permutation": elements,
        "odd_lane_sign_change": elements // 2,
        "coefficient_broadcast": 2 * tokens * max(0, heads - 1) * rotary_width,
    }
    view = TensorGeometry(
        PortName("input"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((tokens, 1, heads, head_dim)),
        layout=Slot.of(TensorLayoutDeclaration(format="ND")),
    )
    coefficient_shape = Slot.of((tokens, 1, 1, rotary_width))
    coefficients = tuple(
        TensorGeometry(PortName(port), dtype=Slot.of(DTypeCode.FP32), shape=coefficient_shape)
        for port in ("cos", "sin")
    )
    caller = replace(_CALLER_SOURCE, line=Slot.of(_INVERSE_CALLER_LINE if inverse else _FORWARD_CALLER_LINE))
    selection = NativeSelection(
        implementation=IMPLEMENTATION, selector_label="one_inplace_partial_rotation", submitted_kernels=Slot.of(1),
    )
    result = builder.work(
        name, deps, (tokens, heads, head_dim), family="rotary", dtype=dtype,
        vector=sum(operations.values()), read=tensor_bytes + coefficient_bytes,
        write=tensor_bytes,
    )
    # Preserve the caller's invocation across generic fusion passes. This
    # boundary declares one kernel; its timing remains analytic resource work.
    # GM issue (MTE2) includes each owner's private cos/sin copy; HBM is the
    # unique tensor traffic plus one coefficient fetch, not a DRAM miss per
    # repeated broadcast owner.
    coefficient_once = 2 * tokens * rotary_width * dtype_bytes("fp32")
    op = builder.ops[-1]
    builder.ops[-1] = replace(
        op.with_semantics(RotaryPositionalSemantics(
            "interleaved_1d", rotary_width, (), "cached_cos_sin_index",
        )).with_ports(replace(op.ports, native_tensor_view=Slot.of(view))).with_execution(replace(
            op.execution,
            attention=replace(op.execution.attention, rotary_dim=Slot.of(rotary_width), inverse=Slot.of(inverse)),
            fusion=replace(op.execution.fusion, fusion_role=Slot.of(op_enums.parse_fusion_role(ABI_IMPLEMENTATION))),
            lowering=replace(
                op.execution.lowering,
                aclnn_symbol=Slot.of(SymbolName(ACLNN_SYMBOL)),
                native_implementation=Slot.of(NativeCallDeclaration(
                    abi_id=Slot.of(ACLNN_SYMBOL),
                    implementation=Slot.of(IMPLEMENTATION),
                    selection=Slot.of(selection),
                    source=Slot.of(caller),
                    inputs=(view, *coefficients),
                    native_kinds=(NATIVE_KIND,),
                )),
                native_source=Slot.of(caller),
            ),
        )),
        source_boundary="kernel",
        hbm_bytes=2 * tensor_bytes + coefficient_once,
        mte2_bytes=tensor_bytes + coefficient_bytes,
        mte3_bytes=tensor_bytes,
    )
    return result
