# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Minimal SSA LogicalGraphBuilder and pure shape/scale transfer rules.

[Role] Construct strongly-typed LogicalOpNode SSA graphs directly from typed
  TensorValue handles across the domain-typed planning-compiler primitives,
  attaching AffinePortRealization on view-to-dense boundaries and emitting native
  LogicalOpNode graphs via ``emit_logical_nodes``.
[Invariants] Every primitive derives output geometry exclusively via pure
  ``infer_outputs``. Zero-copy views (narrow/permute/reshape) emit zero
  kernels and hand off non-dense consumer edges to ``legalize_affine_edge``.
[Timeouts & Locks] Pure O(ops) metadata construction; no I/O or locks.
[Side-Effect Policy] Mutates only builder-owned node lists; all emitted IR
  records and TensorValue handles are frozen.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal, overload

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import (
    leaf_linkage,
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.assemble import (
    _build_logical_node,
    _ssa_role,
    _tensor_geometry,
)
from mindie_agent.sim.prediction.ssa.infer import (
    _build_vector_semantics,
    _infer_vector,
    _is_affine_view,
    _validate_storage_layout,
    bit_affine_index_map,
    build_affine_realization,
    infer_outputs,
    scale_tensor_shape,
)
from mindie_agent.sim.prediction.ssa.params import (
    _DEFAULT_MATRIX_SPLIT_ALIGNMENT,
    _DEFAULT_MX_GROUP_SIZE,
    _DEFAULT_MX_SCALE_PACK,
    _DEFAULT_OUTPUT_PORT,
    _ELEMENTWISE_FAMILY,
    _FP32_VARIANCE_TREE,
    _RESIDUAL_PORT,
    _VIEW_PORT,
    AttentionMetadataParams,
    AttentionParams,
    CacheStoreParams,
    CollectiveParams,
    DynamicQuantParams,
    GroupedMatmulParams,
    InferredTensor,
    MatmulParams,
    MoeRoutingParams,
    MoeTransportParams,
    NarrowParams,
    NativeVectorParams,
    NormParams,
    NormResult,
    PermuteParams,
    QuantPair,
    RecurrentParams,
    ReshapeParams,
    SparseIndexerParams,
    SsaAttentionKind,
    SsaBridgePhase,
    SsaCacheStoreKind,
    SsaCollectiveKind,
    SsaIndexerKind,
    SsaMoeRoutingKind,
    SsaMoeTransportKind,
    SsaNormKind,
    SsaPrimitiveParams,
    SsaRecurrentKind,
    SsaShardingFactor,
    VectorSsaParams,
    _EmittedRecord,
    _logical_bytes,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue


class LogicalGraphBuilder:
    """First-class SSA LogicalOpNode graph builder with automatic view realization."""

    def __init__(self, *, prefix: str = "", layer_idx: int = 0, role: LogicalRole = "decode", stage: int = 0, requests: tuple[str, ...] = ()) -> None:
        self._prefix, self._layer_idx, self._role, self._stage, self._requests = prefix, layer_idx, role, stage, requests
        self._records: list[_EmittedRecord] = []
        self._node_index: dict[str, int] = {}
        self._view_temporaries: dict[TensorValue, str] = {}
        self._counter = 0

    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]:
        return tuple(record.node for record in self._records)

    def realizations_for(self, op_id: NodeId) -> tuple[AffinePortRealization, ...]:
        if op_id.value not in self._node_index:
            raise ModelingError(f"ssa_node_not_found:{op_id.value}")
        return self._records[self._node_index[op_id.value]].realizations

    def _lookup_temp(self, val: TensorValue, override: str = "") -> str:
        if override:
            return override
        if val in self._view_temporaries:
            return self._view_temporaries[val]
        return ""

    def _next_op_id(self, name: str, default_stem: str, recipe: str = "") -> tuple[NodeId, str]:
        stem = name if name else f"{default_stem}_{self._counter}"
        self._counter += 1
        full = f"{self._prefix}.{stem}" if self._prefix else stem
        if full in self._node_index:
            raise ModelingError(f"duplicate_ssa_op_id:{full}")
        return NodeId(full), (recipe if recipe else stem)

    def _emit_node(
        self, *, op_id: NodeId, semantic_kind: OpFamilyId, quant_role: op_enums.QuantRole,
        named_inputs: tuple[tuple[PortName, TensorValue], ...], inferred: tuple[InferredTensor, ...],
        params: Slot[SsaPrimitiveParams], recipe: str = "", semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        logical_attrs: op_domain_contracts.LogicalOpAttributes = op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES,
        accepts_strided: bool = False, explicit_realizations: tuple[AffinePortRealization, ...] = (),
        shared_temporaries: Mapping[PortName, str] | None = None,
        extra_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        explicit_ports = {item.port_name for item in explicit_realizations}
        producers_by_out: dict[str, set[str]] = {}
        for _, val in named_inputs:
            if val.producer:
                producers_by_out.setdefault(str(val.output), set()).add(val.producer)
        resolved_inputs, realizations = list[tuple[PortName, TensorValue]](), list(explicit_realizations)
        for port_name, val in named_inputs:
            temp = self._lookup_temp(val, shared_temporaries[port_name] if shared_temporaries is not None and port_name in shared_temporaries else "")
            needs_real = _is_affine_view(val) and not accepts_strided and val.layout.elements > 0 and port_name.value not in explicit_ports
            if needs_real and val.producer and len(producers_by_out[str(val.output)]) > 1:
                stem = op_id.value[len(self._prefix) + 1:] if self._prefix and op_id.value.startswith(f"{self._prefix}.") else op_id.value
                resolved_inputs.append((port_name, self.materialize_view(val, name=f"{stem}.{port_name.value}_view", shared_temporary=temp)))
            else:
                resolved_inputs.append((port_name, val))
                if needs_real:
                    realizations.append(build_affine_realization(val, port_name, accepts_strided=False, shared_temporary=temp))

        data_deps, input_producers, logical_inputs, source_views = [], [], [], []
        for index, (port_name, val) in enumerate(resolved_inputs):
            val_dtype = val.dtype
            logical_inputs.append(TensorSpec(str(val.output) if val.producer else port_name.value, val.layout.shape, val_dtype, _logical_bytes(val.layout.shape, val_dtype)))
            if val.producer:
                if val.producer not in data_deps:
                    data_deps.append(val.producer)
                input_producers.append((index, val.producer, str(val.output)))
            if _is_affine_view(val):
                source_views.append(_tensor_geometry(port_name, val))
        for dep in extra_deps:
            if dep.value and dep.value not in data_deps:
                data_deps.append(dep.value)
        logical_outputs = tuple(TensorSpec(o.port.value, o.shape, o.dtype, o.logical_bytes) for o in inferred)
        attrs = replace(logical_attrs, source_views=(*logical_attrs.source_views, *source_views)) if source_views else logical_attrs
        node = LogicalOpNode(op_id.value, op_enums.parse_kernel_family(semantic_kind.value), self._layer_idx, self._role, tuple(logical_inputs), logical_outputs, tuple(data_deps), (), quant_role, semantics=semantics, input_producers=tuple(input_producers), logical_attrs=attrs)
        outputs = tuple(TensorValue(op_id.value, o.dtype, o.layout, o.port.value, layout_kind="ND" if o.layout.is_contiguous else "strided") for o in inferred)
        self._node_index[op_id.value] = len(self._records)
        self._records.append(_EmittedRecord(node, params, tuple(resolved_inputs), outputs, tuple(realizations), recipe, stream, capture))
        return outputs

    def input(
        self, name: str, shape: Sequence[int], dtype: DTypeCode, *, producer: NodeId | None = None,
        port: PortName = _DEFAULT_OUTPUT_PORT, layout: TensorLayout | None = None,
        layout_kind: Literal["strided", "nz", "fractal", "ND", "TND", "PA_NZ"] = "ND",
        binding: Literal["static", "symbolic", "event", "external"] = "external",
    ) -> TensorValue:
        dims = tuple(shape)
        if any(type(d) is not int or d < 0 for d in dims):
            raise ModelingError(f"ssa_input_invalid_shape:{name}:{dims}")
        eff_layout = TensorLayout.contiguous(dims) if layout is None else _validate_storage_layout(layout, dims, tag=f"ssa_input:{name}")
        eff_binding: Literal["static", "symbolic", "event", "external"] = "static" if producer is not None and binding == "external" else binding
        return TensorValue(producer.value if producer is not None else "", dtype, eff_layout, port.value, layout_kind=layout_kind, binding=eff_binding, binding_name=name if eff_binding != "static" else "")

    def matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int], transpose_b: bool = True,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, semantic_n: Slot[int] = EMPTY_SLOT, tile_alignment: int = 1,
        name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue:
        params = MatmulParams(weight_shape, transpose_b, output_dtype, weight_dtype, compute_dtype, accum_dtype, has_bias, semantic_n, tile_alignment)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "matmul", recipe)
        in_dtype, w_dtype = x.dtype, weight_dtype.value_or(x.dtype)
        m_dim = math.prod(x.layout.shape[:-1]) if len(x.layout.shape) > 1 else 1
        semantics = op_semantics.LinearSemantics(transpose_b=transpose_b, has_bias=has_bias, accum_dtype=accum_dtype, act_quant=op_semantics.QuantPlaneSpec("unquantized", in_dtype), weight_quant=op_semantics.QuantPlaneSpec("unquantized", w_dtype), output_quant=op_semantics.QuantPlaneSpec("unquantized", inferred[0].dtype))
        attrs = op_domain_contracts.LogicalOpAttributes(matrix_geometry=Slot.of(op_domain_contracts.LogicalMatrixGeometry(m_dim, inferred[0].shape[-1], x.layout.shape[-1])), transpose_b=Slot.of(transpose_b), weight_dtype=Slot.of(w_dtype))
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("gemm"), quant_role="linear", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, stream=stream, capture=capture)[0]

    def grouped_matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int, int], group_rows: Sequence[int] = (),
        transpose_b: bool = False, capacity_rows: Slot[int] = EMPTY_SLOT,
        weight_storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT, weight_layout: op_enums.TensorLayout = "NZ",
        group_list_encoding: Literal["none", "cumsum", "count", "key_value"] = "count",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, epilogue: Slot[op_domain_contracts.MatrixEpilogueContract] = EMPTY_SLOT,
        mx_quant: Slot[leaf_specs.MxQuantEpilogueParams] = EMPTY_SLOT, tile_alignment: int = 1,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, shared_temporary: str = "",
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue:
        groups = tuple(group_rows)
        params = GroupedMatmulParams(
            weight_shape, groups, transpose_b, capacity_rows, weight_storage_shape, weight_layout,
            group_list_encoding, output_dtype, weight_dtype, compute_dtype, accum_dtype,
            has_bias, epilogue, mx_quant, tile_alignment,
        )
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "grouped_matmul", recipe)
        in_dtype, w_dtype = x.dtype, weight_dtype.value_or(x.dtype)
        m_dim = math.prod(x.layout.shape[:-1]) if len(x.layout.shape) > 1 else 1
        semantics = op_semantics.LinearSemantics(
            transpose_b=transpose_b, has_bias=has_bias, accum_dtype=accum_dtype,
            group_mode="grouped", group_list_encoding=group_list_encoding,
            act_quant=op_semantics.QuantPlaneSpec("unquantized", in_dtype),
            weight_quant=op_semantics.QuantPlaneSpec("unquantized", w_dtype),
            output_quant=op_semantics.QuantPlaneSpec("unquantized", inferred[0].dtype),
        )
        attrs = op_domain_contracts.LogicalOpAttributes(
            matrix_geometry=Slot.of(op_domain_contracts.LogicalMatrixGeometry(m_dim, inferred[0].shape[-1], x.layout.shape[-1], group_rows=groups)),
            transpose_b=Slot.of(transpose_b), weight_dtype=Slot.of(w_dtype), group_list_type=Slot.of(group_list_encoding),
        )
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("grouped_gemm"), quant_role="grouped_gemm",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics),
            logical_attrs=attrs, accepts_strided=accepts_strided,
            shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, stream=stream, capture=capture,
        )[0]

    def split_matrix(
        self, x: TensorValue, *, weight_shape: tuple[int, int] | tuple[int, int, int],
        axis: Literal["row", "col"], cut: int,
        group_rows_parts: tuple[tuple[int, ...], tuple[int, ...]] = ((), ()),
        transpose_b: bool = True, tile_alignment: int = _DEFAULT_MATRIX_SPLIT_ALIGNMENT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, name: str = "", overlap_suffix: str = "_overlap", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, TensorValue]:
        if type(cut) is not int or cut <= 0:
            raise ModelingError(f"ssa_split_matrix_invalid_cut:{cut}")
        base_name = name if name else f"split_matrix_{self._counter}"
        second_name = f"{base_name}{overlap_suffix}"
        def _gmm(inp: TensorValue, ws: tuple[int, int, int], groups: tuple[int, ...], op_name: str) -> TensorValue:
            return self.grouped_matmul(
                inp, weight_shape=ws, group_rows=groups, transpose_b=transpose_b, output_dtype=output_dtype,
                weight_dtype=weight_dtype, compute_dtype=compute_dtype, accum_dtype=accum_dtype,
                has_bias=has_bias, tile_alignment=tile_alignment, name=op_name, recipe=recipe,
                accepts_strided=accepts_strided, stream=stream, capture=capture,
            )

        def _mm(inp: TensorValue, ws: tuple[int, int], op_name: str) -> TensorValue:
            return self.matmul(
                inp, weight_shape=ws, transpose_b=transpose_b, output_dtype=output_dtype,
                weight_dtype=weight_dtype, compute_dtype=compute_dtype, accum_dtype=accum_dtype,
                has_bias=has_bias, tile_alignment=tile_alignment, name=op_name, recipe=recipe,
                accepts_strided=accepts_strided, stream=stream, capture=capture,
            )

        if axis == "row":
            if len(x.layout.shape) < 2 or cut >= x.layout.shape[0]:
                raise ModelingError(f"ssa_split_matrix_row_cut_oob:cut={cut}:rows={x.layout.shape[0] if x.layout.shape else 0}")
            x0, x1 = self.narrow(x, axis=0, start=0, length=cut), self.narrow(x, axis=0, start=cut, length=x.layout.shape[0] - cut)
            if len(weight_shape) == 3:
                g0, g1 = group_rows_parts
                return _gmm(x0, weight_shape, g0, base_name), _gmm(x1, weight_shape, g1, second_name)
            return _mm(x0, weight_shape, base_name), _mm(x1, weight_shape, second_name)
        if len(weight_shape) == 3:
            e_dim, w1, w2 = weight_shape
            n_dim, k_dim = (w1, w2) if transpose_b else (w2, w1)
            if cut >= n_dim:
                raise ModelingError(f"ssa_split_matrix_col_cut_oob:cut={cut}:n={n_dim}")
            rem = n_dim - cut
            ws0: tuple[int, int, int] = (e_dim, cut, k_dim) if transpose_b else (e_dim, k_dim, cut)
            ws1: tuple[int, int, int] = (e_dim, rem, k_dim) if transpose_b else (e_dim, k_dim, rem)
            g0, g1 = group_rows_parts
            return _gmm(x, ws0, g0, base_name), _gmm(x, ws1, g1, second_name)
        w0, w1 = weight_shape
        n_dim, k_dim = (w0, w1) if transpose_b else (w1, w0)
        if cut >= n_dim:
            raise ModelingError(f"ssa_split_matrix_col_cut_oob:cut={cut}:n={n_dim}")
        rem = n_dim - cut
        m_ws0: tuple[int, int] = (cut, k_dim) if transpose_b else (k_dim, cut)
        m_ws1: tuple[int, int] = (rem, k_dim) if transpose_b else (k_dim, rem)
        return _mm(x, m_ws0, base_name), _mm(x, m_ws1, second_name)

    def collective(
        self, x: TensorValue, *, kind: SsaCollectiveKind, axis: MeshAxisName, group_size: int, dim: int = 0,
        ordered_group_ranks: tuple[int, ...] = (), received_extent: Slot[int] = EMPTY_SLOT,
        padded_extent: Slot[int] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, name: str = "", recipe: str = "",
        accepts_strided: bool = False, shared_temporary: str = "",
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue:
        params = CollectiveParams(kind, axis, group_size, dim, ordered_group_ranks, received_extent, padded_extent, output_layout, sharding_spec)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.CollectiveSemantics(collective_kind=kind, comm_domain=axis, ordered_group_ranks=ordered_group_ranks)
        attrs = op_domain_contracts.LogicalOpAttributes(group_axis=Slot.of(AxisName(axis)), world_size=Slot.of(group_size), dim=Slot.of(dim), comm_dtype=Slot.of(inferred[0].dtype))
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="collective", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, stream=stream, capture=capture)[0]

    @overload
    def attention(
        self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *,
        kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        return_lse: Literal[False] = False, kv_layout: op_enums.TensorLayout = "ND",
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT,
        attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT,
        global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT,
        physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue: ...

    @overload
    def attention(
        self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *,
        kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        return_lse: Literal[True], kv_layout: op_enums.TensorLayout = "ND",
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT,
        attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT,
        global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT,
        physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, TensorValue]: ...

    @overload
    def attention(
        self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *,
        kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        return_lse: bool, kv_layout: op_enums.TensorLayout = "ND",
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT,
        attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT,
        global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT,
        physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]: ...

    def attention(
        self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *,
        kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        return_lse: bool = False, kv_layout: op_enums.TensorLayout = "ND",
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT,
        attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT,
        global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT,
        physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        params = AttentionParams(
            kind, v_head_dim, output_dtype, return_lse, kv_layout, output_layout,
            attention_spec, attention_contract, semantics, global_kv_rows,
            physical_query_rows, physical_heads, physical_kv_rows,
        )
        pos_inputs: list[TensorValue] = [query]
        named_inputs: list[tuple[PortName, TensorValue]] = [(PortName("q"), query)]
        if key is not None:
            pos_inputs.append(key)
            named_inputs.append((PortName("k"), key))
        if value is not None:
            pos_inputs.append(value)
            named_inputs.append((PortName("v"), value))
        named_inputs.extend(extra_inputs)
        inferred = infer_outputs(tuple(pos_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attn_geom = (
            attention_contract.value.geometry
            if attention_contract.present
            else attention_spec.value if attention_spec.present else None
        )
        q_heads = (
            attn_geom.num_q_heads if attn_geom is not None and attn_geom.num_q_heads > 0
            else semantics.value.q_heads_local if semantics.present
            else query.layout.shape[-2] if len(query.layout.shape) >= 3 else 0
        )
        h_dim = (
            attn_geom.head_dim if attn_geom is not None and attn_geom.head_dim > 0
            else query.layout.shape[-1] if query.layout.shape else 0
        )
        attrs = op_domain_contracts.LogicalOpAttributes(
            num_tokens=Slot.of(query.layout.shape[0]),
            local_q_heads=Slot.of(q_heads) if q_heads > 0 else EMPTY_SLOT,
            head_dim=Slot.of(h_dim) if h_dim > 0 else EMPTY_SLOT,
            native_kind=Slot.of(attention_contract.value.abi) if attention_contract.present else EMPTY_SLOT,
        )
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        outputs = self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="attention",
            named_inputs=tuple(named_inputs), inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )
        return (outputs[0], outputs[1]) if return_lse else outputs[0]

    @overload
    def sparse_indexer(
        self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer",
        spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: Literal[False] = False,
        values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue: ...

    @overload
    def sparse_indexer(
        self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer",
        spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: Literal[True],
        values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, TensorValue]: ...

    @overload
    def sparse_indexer(
        self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer",
        spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: bool,
        values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]: ...

    def sparse_indexer(
        self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer",
        spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: bool = False,
        values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        params = SparseIndexerParams(kind, spec, output_dtype, output_layout, return_values, values_dtype, semantics, native_call, msa_head_major)
        named_inputs: list[tuple[PortName, TensorValue]] = [(PortName("q"), query)]
        pos_inputs: list[TensorValue] = [query]
        if key is not None:
            named_inputs.append((PortName("k"), key))
            pos_inputs.append(key)
        named_inputs.extend(extra_inputs)
        inferred = infer_outputs(tuple(pos_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        sem = semantics.value if semantics.present else op_semantics.SparseIndexerSemantics(
            "quant_lightning_int8" if spec.query_dtype == DTypeCode.INT8 else "lightning_fp16",
            spec.index_heads, spec.index_dim, spec.topk_items,
            spec.manager_block_size or spec.page_size or max(1, spec.block_size),
            self._layer_idx, _FP32_VARIANCE_TREE,
        )
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind, head_dim=Slot.of(spec.index_dim), top_k=Slot.of(spec.topk_items))
        outputs = self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="indexer",
            named_inputs=tuple(named_inputs), inferred=inferred, params=Slot.of(params), semantics=Slot.of(sem),
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )
        return (outputs[0], outputs[1]) if return_values else outputs[0]

    def attention_metadata(
        self, inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]] = (), *,
        metadata_call: op_domain_contracts.NativeCallDeclaration, heads: int, head_dim: int,
        sel_topk: int = 0, sequences: Sequence[op_contracts.SequenceLengthPair] = (),
        schedule: Slot[op_enums.MetadataSchedule] = EMPTY_SLOT, region_csa: bool = False,
        batch_query_grid: bool = False, extra_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", stream: str = "",
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = AttentionMetadataParams(metadata_call, heads, head_dim, sel_topk, tuple(sequences), schedule, region_csa, batch_query_grid)
        inferred = infer_outputs(tuple(v for _, v in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, "attention_metadata", recipe)
        nat_sym = (
            Slot.of(SymbolName(metadata_call.abi_id.value)) if metadata_call.abi_id.present and metadata_call.abi_id.value
            else Slot.of(SymbolName(metadata_call.native_kinds[0])) if metadata_call.native_kinds
            else EMPTY_SLOT
        )
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_sym, head_dim=Slot.of(head_dim), local_q_heads=Slot.of(heads))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("attention_metadata"), quant_role="attention_metadata",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), logical_attrs=attrs,
            extra_deps=extra_deps, stream=stream, capture=capture,
        )

    def cache_store(
        self, x: TensorValue, *, kind: SsaCacheStoreKind = "cache_store",
        cache_format: Slot[op_contracts.CacheRepresentation] = EMPTY_SLOT,
        cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT, direct_cache_write: bool = False,
        kv_plane_count: Slot[int] = EMPTY_SLOT, kv_layout: op_enums.TensorLayout = "ND",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, row_bytes: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue:
        params = CacheStoreParams(kind, cache_format, cache_kind, direct_cache_write, kv_plane_count, kv_layout, output_dtype, row_bytes)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attrs = op_domain_contracts.LogicalOpAttributes(cache_kind=cache_kind, kv_plane_count=kv_plane_count)
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="cache_store",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), logical_attrs=attrs,
            accepts_strided=accepts_strided, stream=stream, capture=capture,
        )[0]

    def moe_transport(
        self, x: TensorValue, *, kind: SsaMoeTransportKind, axis: MeshAxisName = "ep", world_size: int = 1,
        stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine"] = "dispatch",
        output_rows: Slot[int] = EMPTY_SLOT, capacity_rows: Slot[int] = EMPTY_SLOT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        family: Slot[OpFamilyId] = EMPTY_SLOT, dispatch_spec: Slot[leaf_specs.MoeDispatchKernelSpec] = EMPTY_SLOT,
        megamoe_geometry: Slot[op_contracts.FusedExpertTransportGeometry] = EMPTY_SLOT,
        routing: Slot[leaf_linkage.RoutingRealizationContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.MoeRoutingSemantics | op_semantics.CollectiveSemantics] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), ungated: bool = False,
        mode_one: bool = False, name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = MoeTransportParams(
            kind, axis, world_size, stage, output_rows, capacity_rows, output_dtype, output_layout,
            family, dispatch_spec, megamoe_geometry, routing, semantics, tuple(extra_outputs), ungated, mode_one,
        )
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        eff_family = family.value if family.present else OpFamilyId("grouped_gemm" if kind == "megamoe" else kind)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(
            group_axis=Slot.of(AxisName(axis)) if world_size > 1 else EMPTY_SLOT,
            world_size=Slot.of(world_size) if world_size > 1 else EMPTY_SLOT,
            comm_dtype=Slot.of(inferred[0].dtype),
        )
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=eff_family, quant_role="moe_transport",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )

    def moe_routing(
        self, x: TensorValue, *, kind: SsaMoeRoutingKind = "routing",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_width: Slot[int] = EMPTY_SLOT,
        single_block_launch: Slot[bool] = EMPTY_SLOT, routing_spec: Slot[leaf_specs.MoeRoutingKernelSpec] = EMPTY_SLOT,
        semantics: Slot[op_semantics.MoeRoutingSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = MoeRoutingParams(kind, output_dtype, output_width, single_block_launch, routing_spec, semantics, native_call, tuple(extra_outputs))
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind)
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="routing",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )

    def recurrent(
        self, x: TensorValue, *, kind: SsaRecurrentKind = "recurrent_scan",
        recurrent_spec: Slot[leaf_specs.RecurrentKernelSpec] = EMPTY_SLOT,
        semantics: Slot[op_semantics.RecurrentSemantics] = EMPTY_SLOT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        output_ports: Sequence[PortName] = (), family: Slot[OpFamilyId] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (),
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        name: str = "", recipe: str = "", accepts_strided: bool = False,
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = RecurrentParams(
            kind, recurrent_spec, semantics, output_dtype, output_layout,
            tuple(output_ports), family, tuple(extra_outputs), native_call,
        )
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        eff_family = family.value if family.present else OpFamilyId(kind)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind)
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=eff_family, quant_role="recurrent",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )

    def native_vector(
        self, inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]] = (), *,
        family: OpFamilyId = _ELEMENTWISE_FAMILY, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, reduce_axes: Sequence[int] = (),
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, shared_temporaries: Mapping[PortName, str] | None = None,
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = NativeVectorParams(
            family, output_dtype, output_layout, tuple(reduce_axes), sharding_spec,
            native_call, semantics, tuple(extra_outputs),
        )
        inferred = infer_outputs(tuple(v for _, v in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, family.value, recipe)
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind) if nat_kind.present else op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="vector",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=semantics,
            logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries=shared_temporaries,
            extra_deps=extra_deps, stream=stream, capture=capture,
        )

    def dynamic_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.INT8, scale_dtype: DTypeCode = DTypeCode.FP32, group: int = 0, pack: int = 1, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=False), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def dynamic_mx_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.FP8_E4M3, scale_dtype: DTypeCode = DTypeCode.FP8_E8M0, group: int = _DEFAULT_MX_GROUP_SIZE, pack: int = _DEFAULT_MX_SCALE_PACK, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=True), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def _emit_quant(self, x: TensorValue, params: DynamicQuantParams, *, name: str, recipe: str, accepts_strided: bool, shared_temporary: str) -> QuantPair:
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "dynamic_mx_quant" if params.mx_block else "dynamic_quant", recipe)
        native = SymbolName("DynamicMxQuant" if params.mx_block else "DynamicQuant")
        payload, scales = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("quantize"), quant_role="quantize", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), logical_attrs=op_domain_contracts.LogicalOpAttributes(native_kind=Slot.of(native)), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)
        return QuantPair(payload=payload, scale=scales)

    def norm(
        self, x: TensorValue, *, kind: SsaNormKind = "rmsnorm", residual: TensorValue | None = None,
        eps: Slot[float] = EMPTY_SLOT, gamma_offset: float = 0.0, has_weight: bool = True,
        has_norm_bias: bool = False, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, name: str = "",
        recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
    ) -> NormResult:
        has_res = residual is not None
        params = NormParams(kind, has_res, eps, gamma_offset, has_weight, has_norm_bias, output_dtype)
        inferred = infer_outputs((x, residual) if residual is not None else (x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.NormPointwiseSemantics(kind, eps, gamma_offset, has_weight, has_norm_bias, "pre_add_emit_both" if has_res else "none", "norm_before_gate" if kind == "gated_rmsnorm" else "none", Slot.of(_FP32_VARIANCE_TREE), op_semantics.ActivationScalarSpec("none"), EMPTY_SLOT)
        named_inputs: tuple[tuple[PortName, TensorValue], ...] = ((PortName("x"), x), (_RESIDUAL_PORT, residual)) if residual is not None else ((PortName("x"), x),)
        family = OpFamilyId("add_rmsnorm" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "layernorm" if kind == "layernorm" else "rmsnorm")
        outputs = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="norm", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)
        return NormResult(normed=outputs[0], residual=Slot.of(outputs[1]) if has_res else EMPTY_SLOT)

    def _alias_view(self, source: TensorValue, layout: TensorLayout, *, shared_temporary: str = "") -> TensorValue:
        origin = source.alias_of if source.alias_of else f"{source.producer or source.binding_name}:{source.output}"
        view = replace(source, layout=layout, layout_kind="ND" if layout.is_contiguous else "strided", alias_of=origin)
        if shared_temporary:
            self._view_temporaries[view] = shared_temporary
        return view

    def narrow(self, x: TensorValue, *, axis: int, start: int, length: int, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), NarrowParams(axis, start, length))[0].layout, shared_temporary=shared_temporary)

    def permute(self, x: TensorValue, axes: Sequence[int], *, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), PermuteParams(tuple(axes)))[0].layout, shared_temporary=shared_temporary)

    def materialize_view(self, x: TensorValue, *, name: str = "", recipe: str = "", required_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_shape: tuple[int, ...] | None = None, shared_temporary: str = "") -> TensorValue:
        dst_dtype, out_shape = required_dtype.value_or(x.dtype), x.layout.shape if output_shape is None else output_shape
        op_id, resolved_recipe = self._next_op_id(name, "materialize", recipe)
        in_port, temp = PortName(str(x.output)) if x.producer else _VIEW_PORT, self._lookup_temp(x, shared_temporary)
        explicit = (build_affine_realization(x, in_port, required_dtype=Slot.of(dst_dtype), accepts_strided=False, shared_temporary=temp),) if x.layout.elements > 0 else ()
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("view"), quant_role="view", named_inputs=((in_port, x),), inferred=(InferredTensor(_DEFAULT_OUTPUT_PORT, dst_dtype, TensorLayout.contiguous(out_shape)),), params=EMPTY_SLOT, logical_attrs=op_domain_contracts.LogicalOpAttributes(view=Slot.of(True)), explicit_realizations=explicit)[0]

    def reshape(self, x: TensorValue, shape: Sequence[int], *, name: str = "", recipe: str = "", shared_temporary: str = "") -> TensorValue:
        target_shape = tuple(shape)
        inferred = infer_outputs((x,), ReshapeParams(target_shape))[0]
        if not inferred.requires_materialization:
            return self._alias_view(x, inferred.layout, shared_temporary=shared_temporary)
        return self.materialize_view(x, name=name, recipe=recipe, output_shape=target_shape, shared_temporary=shared_temporary)

    def vector_ssa_multi(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        output_bindings: Sequence[tuple[PortName, PortName]] = (), *, independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, extra_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = VectorSsaParams(tuple(terms), tuple(p for p, _ in named_inputs), tuple(output_bindings), independent_rows, situ, native_call, compute_dtype, output_layout, sharding_spec)
        semantics = _build_vector_semantics(tuple(val for _, val in named_inputs), params)
        inferred = _infer_vector(tuple(val for _, val in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, "vector_ssa", recipe)
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind) if nat_kind.present else op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="vector", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries=shared_temporaries, extra_deps=extra_deps, stream=stream, capture=capture)

    def vector_ssa(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        *, output_bindings: Sequence[tuple[PortName, PortName]] = (), independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, extra_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> TensorValue:
        outputs = self.vector_ssa_multi(terms, inputs, output_bindings, independent_rows=independent_rows, name=name, recipe=recipe, accepts_strided=accepts_strided, family=family, native_call=native_call, situ=situ, compute_dtype=compute_dtype, output_layout=output_layout, sharding_spec=sharding_spec, extra_deps=extra_deps, stream=stream, capture=capture, shared_temporaries=shared_temporaries)
        if len(outputs) != 1:
            raise ModelingError(f"ssa_vector_expected_single_output:{len(outputs)}")
        return outputs[0]

    def mark_component_exit(self, value: TensorValue, *, published_port: PortName | None = None) -> None:
        if value.producer not in self._node_index:
            raise ModelingError(f"ssa_exit_producer_not_found:{value.producer}")
        idx = self._node_index[value.producer]
        rec = self._records[idx]
        pub = Slot.of(published_port.value) if published_port is not None else rec.node.published_call_output_port
        self._records[idx] = replace(rec, node=replace(rec.node, is_component_exit=True, published_call_output_port=pub))

    def add_control_dep(self, target: TensorValue, predecessor: TensorValue | NodeId) -> None:
        if target.producer not in self._node_index:
            raise ModelingError(f"ssa_control_target_not_found:{target.producer}")
        pred_id = predecessor.value if isinstance(predecessor, NodeId) else predecessor.producer
        if not pred_id:
            raise ModelingError("ssa_control_predecessor_missing")
        idx = self._node_index[target.producer]
        rec = self._records[idx]
        if pred_id not in rec.node.control_deps:
            self._records[idx] = replace(rec, node=replace(rec.node, control_deps=(*rec.node.control_deps, pred_id)))

    def emit_logical_nodes(
        self, *, stage: int | None = None, requests: tuple[str, ...] | None = None,
        phase: SsaBridgePhase | None = None, layer_idx: int | None = None, stream: str = "",
    ) -> tuple[LogicalOpNode, ...]:
        """Emit complete, strongly-typed SSA ``LogicalOpNode`` records."""
        return emit_logical_nodes(
            self, stage=stage, requests=requests, phase=phase, layer_idx=layer_idx, stream=stream,
        )


def emit_logical_nodes(
    builder: LogicalGraphBuilder, *, stage: int | None = None, requests: tuple[str, ...] | None = None,
    phase: SsaBridgePhase | None = None, layer_idx: int | None = None, stream: str = "",
) -> tuple[LogicalOpNode, ...]:
    """Emit complete, strongly-typed SSA ``LogicalOpNode`` records from ``builder``."""
    eff_stage = builder._stage if stage is None else stage
    eff_reqs = builder._requests if requests is None else requests
    eff_role = _ssa_role(builder._role if phase is None else phase)
    return tuple(
        _build_logical_node(
            r, stage=eff_stage, requests=eff_reqs, role=eff_role, layer_idx=layer_idx, stream=stream,
        )
        for r in builder._records
    )


__all__ = (
    "AttentionMetadataParams", "AttentionParams", "CacheStoreParams", "CollectiveParams",
    "DynamicQuantParams", "GroupedMatmulParams", "InferredTensor", "LogicalGraphBuilder",
    "MatmulParams", "MoeRoutingParams", "MoeTransportParams", "NarrowParams",
    "NativeVectorParams", "NormParams", "NormResult", "PermuteParams", "QuantPair",
    "RecurrentParams", "ReshapeParams", "SparseIndexerParams", "SsaAttentionKind",
    "SsaBridgePhase", "SsaCacheStoreKind", "SsaCollectiveKind", "SsaIndexerKind",
    "SsaMoeRoutingKind", "SsaMoeTransportKind", "SsaNormKind", "SsaPrimitiveParams",
    "SsaRecurrentKind", "SsaShardingFactor", "VectorSsaParams",
    "bit_affine_index_map", "build_affine_realization", "emit_logical_nodes",
    "infer_outputs", "scale_tensor_shape",
)
