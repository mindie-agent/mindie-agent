# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cohesive structural dispatch helpers for window-compressed MLA frontend calls."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.cache import completed_rows
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName, parse_stack_revision
from mindie_agent.sim.ir.op_contracts import CacheRepresentation, ControlEdgeRecord, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import vector_port
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _NegSinBuilder(Protocol):
        @property
        def prefix(self) -> str: ...
        @property
        def common(self) -> BuilderCoordinates: ...
        def add(self, op: OpSpec, /) -> str: ...


_FP32_BYTES = int(dtype_bytes("fp32"))
_NEG_SIN_OPS_PER_ELEMENT = 1
_NEG_SIN_KERNEL = "Neg"


def _required_neg_abi_id() -> str:
    signature = lookup_abi_signature(name=_NEG_SIN_KERNEL)
    if signature is None:
        raise ModelingError(f"neg_abi_signature_missing:{_NEG_SIN_KERNEL}")
    return signature.abi_id


_NEG_SIN_ABI_ID = _required_neg_abi_id()
_SCATTER_ND_SK_ABI_ID = "_C_ascend.npu_scatter_nd_update_sk"
_SCATTER_ND_SK_KERNEL = "ScatterNdUpdateSk"
_SCATTER_ND_KERNEL = "ScatterNdUpdate"
_SCATTER_COORD_COLS = 2
_MQSMLA_A5_KERNEL = "MqsmlaKernel"
_SPARSE_FLASH_MLA_RC1_KERNEL = "SparseFlashMla"
_SPARSE_FLASH_MLA_NIGHTLY_KERNEL = "SparseFlashMlaVllm"
_TOPK_FAMILIES = frozenset({"index_select", "topk", "indexer"})


def uses_v41_partial_rotary(runtime: Software | None, plan: LayerPlan, model: ModelSpec) -> bool:
    """Return True when window-compressed BF16 partial rotary is structurally eligible."""
    return (
        runtime is not None
        and str(model.activation_dtype).strip().lower() == "bf16"
        and plan.mla_variant == "latent_mqa"
        and plan.cache_kind == "window_compressed"
    )


def emit_inverse_rotary_neg_sin(b: _NegSinBuilder, *, deps: tuple[str, ...], tokens: int, rope_dim: int) -> str:
    """Emit unary ``aclnnNeg`` for ``-sin`` ahead of inverse partial rotary (``dsa_v41.py:605``)."""
    sin_shape = (tokens, 1, 1, rope_dim)
    sin_bytes = float(tokens * rope_dim * _FP32_BYTES)
    self_geom = TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(sin_shape))
    out_geom = TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(sin_shape))
    controls = tuple(ControlEdgeRecord(NodeId(dep)) for dep in deps)
    ports = OpPortContract(
        control_edges=Slot.of(controls) if controls else EMPTY_SLOT,
        tensor_inputs=(self_geom,), tensor_outputs=(out_geom,),
    )
    semantics = VectorSemantics(
        inputs=((PortName("self"), vector_port("self", "fp32", sin_shape)),),
        terms=(VectorTermBinding("out", "unary", "neg", ("self",), sin_shape, DTypeCode.FP32),),
        outputs=((PortName("out"), vector_port("out", "fp32", sin_shape)),), independent_rows=tokens,
    )
    execution = OpExecutionContract(lowering=OpLoweringContract(
        native_kind=Slot.of(SymbolName(_NEG_SIN_KERNEL)), aclnn_symbol=Slot.of(SymbolName(_NEG_SIN_ABI_ID)),
        native_implementation=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(_NEG_SIN_ABI_ID), native_kinds=(_NEG_SIN_KERNEL,),
            inputs=(self_geom,), outputs=(out_geom,),
        )),
    ))
    return b.add(replace(
        vector_op(
            op_id=f"{b.prefix}.output_inverse_rotary_neg_sin", deps=deps, elements=tokens * rope_dim,
            ops_per_element=_NEG_SIN_OPS_PER_ELEMENT, family="elementwise",
            recipe="output_inverse_rotary_neg_sin", dtype="fp32", shape=Slot.of(sin_shape),
            read_bytes_override=Slot.of(sin_bytes), write_bytes_override=Slot.of(sin_bytes), **b.common,
        ),
        ports=ports, semantics=Slot.of(semantics), execution=execution, source_boundary="kernel",
    ))


def attach_control_predecessor(op: OpSpec, predecessor: str) -> OpSpec:
    """Append ``predecessor`` as a pure control-edge scheduling dependency on ``op``."""
    existing = op.ports.control_edges.value_or(())
    edge = ControlEdgeRecord(NodeId(predecessor))
    edges = existing if edge in existing else (*existing, edge)
    deps = op.deps if predecessor in op.deps else (*op.deps, predecessor)
    return replace(op, deps=deps, ports=replace(op.ports, control_edges=Slot.of(edges)))


def build_window_compressed_scatter(item: OpSpec, *, rows: int, width: int, arch: str = "") -> OpSpec:
    """Bind BF16 window-compressed KV store per ``dsa_attn_kv_plan.py:114-126`` & ``dsa_v41.py:226``.

    A5 BF16 uses ``torch_npu.npu_scatter_nd_update_`` (``int64`` ``[T, 2]`` indices);
    A3 BF16 uses ``_C_ascend.npu_scatter_nd_update_sk`` (``int32`` ``[T, 2]`` indices).
    """
    is_a5 = str(arch or "").strip().upper() == "A5"
    abi_id = cann_symbols.ScatterNdUpdate if is_a5 else _SCATTER_ND_SK_ABI_ID
    kernel = _SCATTER_ND_KERNEL if is_a5 else _SCATTER_ND_SK_KERNEL
    index_dtype = DTypeCode.INT64 if is_a5 else DTypeCode.INT32
    shape = (rows, width)
    dtype = DTypeCode(item.dtype)
    cache = TensorGeometry(PortName("var"), Slot.of(dtype), Slot.of(shape))
    indices = TensorGeometry(PortName("indices"), Slot.of(index_dtype), Slot.of((rows, _SCATTER_COORD_COLS)))
    producer = Slot.of(NodeId(item.deps[0])) if item.deps else EMPTY_SLOT
    inputs = (cache, indices, replace(cache, port=PortName("updates"), producer=producer))
    outputs = (cache,)
    declaration = NativeCallDeclaration(
        abi_id=Slot.of(abi_id), native_kinds=(kernel,), inputs=inputs, outputs=outputs,
    )
    return replace(
        item, ports=replace(item.ports, tensor_inputs=inputs, tensor_outputs=outputs),
        execution=replace(item.execution, lowering=replace(
            item.execution.lowering, native_kind=Slot.of(SymbolName(kernel)),
            native_implementation=Slot.of(declaration),
        )),
    )


def resolve_sparse_mla_kernel_name(runtime: Software | None, *, is_bf16_sparse: bool) -> str:
    """Dispatch BF16 SparseFlashMla kernel symbol by typed ``StackReleasePin`` (A5 uses MqsmlaKernel)."""
    if not is_bf16_sparse:
        return _MQSMLA_A5_KERNEL
    raw_version = runtime.stack_version.strip() if runtime is not None else ""
    if raw_version and parse_stack_revision(raw_version) == StackReleasePin.ASCEND_NIGHTLY:
        return _SPARSE_FLASH_MLA_NIGHTLY_KERNEL
    return _SPARSE_FLASH_MLA_RC1_KERNEL


_DSL_WINDOW_GROUP_SIZE = 32
_DSL_COMPRESSED_GROUP_SIZE = 16
_DSL_COMPRESSED_REPRESENTATION = CacheRepresentation(
    region="compressed_kv", dtype=DTypeCode.FP4_E2M1, group_size=Slot.of(_DSL_COMPRESSED_GROUP_SIZE),
    packed_elements=Slot.of(1), scale_dtype=Slot.of(DTypeCode.BF16),
)


def resolve_mqsmla_cache_representations(
    ops: Sequence[OpSpec], dependencies: tuple[str, ...],
) -> tuple[CacheRepresentation, ...]:
    """Resolve ``(window, compressed_kv)`` representations from native store ``cache_format`` contracts."""
    by_region: dict[str, CacheRepresentation] = {}
    dep_set = set(dependencies)
    for op in ops:
        if op.op_id not in dep_set:
            continue
        fmt_slot = op.execution.attention.cache_format
        if fmt_slot.present and fmt_slot.value.region in {"window", "compressed_kv"}:
            by_region.setdefault(fmt_slot.value.region, fmt_slot.value)
    if "window" in by_region and "compressed_kv" not in by_region:
        win = by_region["window"]
        is_dsl_window = (
            win.dtype == DTypeCode.FP8_E4M3
            and win.group_size.value_or(0) == _DSL_WINDOW_GROUP_SIZE
            and win.scale_dtype.text_or("") == DTypeCode.BF16.value
        )
        by_region["compressed_kv"] = (
            _DSL_COMPRESSED_REPRESENTATION if is_dsl_window else replace(win, region="compressed_kv")
        )
    return tuple(by_region[r] for r in ("window", "compressed_kv") if r in by_region)


def synthesize_mqsmla_cache_inputs(
    ops: Sequence[OpSpec], dependencies: tuple[str, ...], views: Sequence[RequestView],
    plan: LayerPlan, representations: tuple[CacheRepresentation, ...], *, topk_present: bool,
) -> tuple[TensorGeometry, ...]:
    """Derive ``(ori_kv, [cmp_kv], [cmp_sparse_indices])`` operands from typed & cross-layer producers."""
    local_by_id = {op.op_id: op for op in ops}
    dep_ops = [local_by_id[dep] for dep in dependencies if dep in local_by_id]
    external_deps = [dep for dep in dependencies if dep not in local_by_id]
    by_region = {rep.region: rep for rep in representations}
    store_id = next((op.op_id for op in dep_ops if op.execution.attention.cache_format.present
                     and op.execution.attention.cache_format.value.region == "window"), None)
    long_store_id = next((op.op_id for op in dep_ops if op.execution.attention.cache_format.present
                          and op.execution.attention.cache_format.value.region == "compressed_kv"), None)
    if store_id is None:
        store_id = next((op.op_id for op in dep_ops if op.family == "cache_transfer" and op.recipe == "kv_cache_transfer"), None)
    if long_store_id is None:
        long_store_id = next((op.op_id for op in dep_ops if op.family == "cache_transfer" and op.recipe == "compressed_cache_transfer"), None)
    topk_id = (
        next(
            (op.op_id for op in dep_ops if op.family in _TOPK_FAMILIES
             or (op.family == "cache_transfer" and op.recipe == "topk_transfer")),
            None,
        )
        if topk_present else None
    )
    ext_iter = iter(external_deps)
    if (
        store_id is None and plan.cache_kind != "window_compressed"
        and plan.kv_owner_layer_id >= 0 and plan.kv_owner_layer_id != plan.index
    ):
        store_id = next(ext_iter, None)
    if long_store_id is None and plan.compress_ratio > 0 and not plan.owns_long_kv:
        long_store_id = next(ext_iter, None)
    if topk_present and topk_id is None:
        topk_id = next(ext_iter, None)
    inputs: list[TensorGeometry] = []
    for role, region, rows, producer in (
        ("ori_kv", "window", sum(min(plan.window, v.kv_len) for v in views), store_id),
        ("cmp_kv", "compressed_kv", sum(completed_rows(v.kv_len, max(1, plan.compress_ratio)) for v in views), long_store_id),
    ):
        if (role == "cmp_kv" and plan.compress_ratio <= 0) or region not in by_region:
            continue
        inputs.append(TensorGeometry(
            PortName(role), dtype=Slot.of(by_region[region].dtype),
            shape=Slot.of((rows, plan.num_kv_heads, plan.cache_row_elements)),
            producer=Slot.of(NodeId(producer)) if producer is not None else EMPTY_SLOT,
        ))
    if topk_id is not None:
        inputs.append(TensorGeometry(
            PortName("cmp_sparse_indices"), dtype=Slot.of(DTypeCode.INT32),
            shape=Slot.of((sum(v.q_len for v in views), plan.num_kv_heads, plan.index_topk)),
            producer=Slot.of(NodeId(topk_id)),
        ))
    return tuple(inputs)
