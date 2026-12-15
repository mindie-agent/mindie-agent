# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind standalone matrix declarations to Track A kernel programs via pure SSA cores."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.ascend import profile_spec
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    ComputePeakAliasEntry,
    DTypePeakEntry,
    PipeRateEntry,
    PrimitiveTableBinding,
    ResolvedAbiCapability,
    ResourceKey,
    ServiceModeRateEntry,
    ServiceModeRoleEntry,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    MatrixTilingDeclaration,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
)
from mindie_agent.sim.prediction.operators.grouped_moe import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.stages import KernelProgram, ParallelProgram, Stage
from mindie_agent.sim.prediction.runtime.engine import Engine, Event
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafResourceBinding,
    LoweredLeafProgram,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.prediction.streams import StreamOwners
from mindie_agent.sim.primitives.loader import (
    bind_loaded_primitive_table,
    bind_primitive_table,
    validate_table_sku_compatibility,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.abi import SocArch
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec

if TYPE_CHECKING:
    from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram

_PER_GIGA = 1e9
_PER_TERA = 1e12
_MS_PER_S = 1_000
_ABSENT_SLOT_DTYPES = frozenset(("", "none", "undefined", "null", "absent", "not_present"))


def _hardware(context: RecipeContext, dp: DatapathCapabilitySpec) -> ResolvedHardwareEnv:
    if not dp.memory_access.present:
        raise ModelingError("matrix_replay_memory_access_required")
    access = dp.memory_access.value
    buffers = dict(dp.buffers)
    rates = {role: context.rates[name] * _MS_PER_S for role, name in context.resource_names.items()}
    match context.primitive_table:
        case PrimitiveTable() as table:
            sku = dp.sku or table.sku
            if sku != table.sku and table.source.present and table.source.value.mode == "bundled":
                validate_table_sku_compatibility(table, sku)
                binding = bind_primitive_table(sku, mode="bundled", datapath=Slot.of(dp))
            else:
                binding = bind_loaded_primitive_table(sku, table, dp)
        case PrimitiveTableBinding() as binding:
            sku = binding.sku_id
        case None:
            sku = str(dp.arch_id)
            binding = PrimitiveTableBinding("disabled", sku, "", (), ())
    # RecipeContext declares service modes in bytes/s and Engine resource
    # rates in bytes/ms. Retain the physical alias (e.g. UB→L1 on MTE3).
    modes = tuple((name, role, rate) for name, (role, rate) in sorted(context.service_modes.items()) if role in rates)
    arch = DieMicroarchSpec(
        dp.aic_count, dp.aiv_count, dp.require_clock_hz(),
        buffers["l1"], buffers["l0a"], buffers["l0b"], buffers["l0c"], buffers["ub"],
        l2_val if (l2_val := buffers.get("l2")) is not None else 0,
        l2_line_bytes=access.l2_line_bytes, l2_sector_bytes=access.l2_sector_bytes,
        hbm_read_gbps=dp.require_hbm_read_bytes_per_s() / _PER_GIGA,
        hbm_write_gbps=dp.require_hbm_write_bytes_per_s() / _PER_GIGA,
        hbm_rw_alpha=dp.hbm_rw_alpha, has_l0c_to_ub=dp.has_l0c_to_ub, has_ub_to_l1=dp.has_ub_to_l1,
        pipe_rate_entries=tuple(PipeRateEntry(ResourceKey(pipe), rate) for pipe, rate in sorted(rates.items())),
        service_mode_rate_entries=tuple(ServiceModeRateEntry(ResourceKey(name), rate) for name, _, rate in modes),
        service_mode_role_entries=tuple(ServiceModeRoleEntry(ResourceKey(name), ResourceKey(role)) for name, role, _ in modes),
        hbm_burst_granule_bytes=access.hbm_burst_granule_bytes,
        simt_ub_carveout_bytes=dp.simt_ub_carveout_bytes,
        compute_peak_alias_entries=tuple(
            ComputePeakAliasEntry(ResourceKey(alias), ResourceKey(dtype))
            for alias, dtype in dp.compute_peak_aliases
        ),
    )
    profile = profile_spec(sku)
    soc: SocArch
    if profile.present:
        match profile.value["architecture"]:
            case "A2" | "A3" | "A5" as declared:
                soc = declared
            case invalid:
                raise ModelingError(f"matrix_replay_unsupported_arch:{invalid}")
    elif dp.has_ub_to_l1 and dp.has_l0c_to_ub:
        soc = "A5"
    else:
        raise ModelingError(f"matrix_replay_arch_profile_required:{sku}")
    return ResolvedHardwareEnv(
        sku, soc, 1, 0, 1.0,
        tuple(DTypePeakEntry(ResourceKey(dtype), rate / _PER_TERA) for dtype, rate in dp.compute_peaks),
        # Match the Ascend byte-lane contract in hub.hardware_env._vector_peaks.
        tuple(DTypePeakEntry(ResourceKey(mode), rates["vector"] / _PER_TERA) for mode in ("vector", "fp32", "int8")),
        min(arch.hbm_read_gbps, arch.hbm_write_gbps), (), binding, Slot.of(arch),
    )


def _normalize_scale_dtype(value: str) -> str:
    key = value.strip().lower().replace("-", "_").removeprefix("dt_")
    match key:
        case "float" | "float32" | "single":
            return "fp32"
        case "bfloat16":
            return "bf16"
        case "half" | "float16":
            return "fp16"
        case _:
            return key


def _weight_scale_shape_logical(node: LogicalOpNode, columns: int) -> tuple[int, ...]:
    """Resolve weight scale extent purely from SSA ``LogicalOpNode`` contracts."""
    native = node.execution.lowering.native_call
    act_port = weight_port = None
    if native.present:
        ports = {item.port.value.strip().lower(): item for item in native.value.inputs}
        offset = ports.get("offset")
        if offset is not None and (
            offset.shape.present or (offset.dtype.present and offset.dtype.value.value not in _ABSENT_SLOT_DTYPES)
        ):
            raise ModelingError("matrix_epilogue_typed_scale_offset_not_supported")
        act_port = ports.get("pertoken_scale") or ports.get("activation_scale")
        weight_port = ports.get("scale") or ports.get("weight_scale")
    comp_fmt = node.quant.compute_format.text_or(node_primary_dtype(node).value).strip().lower()
    if (comp_fmt in {"int8", "w8a8"} and act_port is not None and weight_port is not None
            and act_port.dtype.present and weight_port.dtype.present):
        act_fmt = _normalize_scale_dtype(act_port.dtype.value.value)
        wt_fmt = _normalize_scale_dtype(weight_port.dtype.value.value)
        if act_fmt not in _ABSENT_SLOT_DTYPES and wt_fmt not in _ABSENT_SLOT_DTYPES:
            try:
                dtype_bytes(wt_fmt)
                dtype_bytes(act_fmt)
            except ModelingError as exc:
                raise ModelingError(f"matrix_epilogue_typed_scale_dtype_unsupported:{wt_fmt},{act_fmt}") from exc
            mat = node_matrix_shape(node)
            m_dim, n_dim = (mat[0], mat[1]) if len(mat) >= 2 else (0, columns)
            groups = node.execution.lowering.matrix_groups.value_or(1) or 1
            row_shape = act_port.shape.value_or((m_dim,))
            col_shape = weight_port.shape.value_or((groups * n_dim,))
            if (m_dim < 0 or n_dim < 0 or groups < 1
                    or any(type(dim) is not int or dim < 0 for dim in (*row_shape, *col_shape))):
                raise ModelingError("matrix_epilogue_typed_scale_geometry_invalid")
            return col_shape
    if weight_port is not None and weight_port.shape.value_or(()):
        return weight_port.shape.value
    groups = max(1, node.execution.lowering.matrix_groups.value_or(1))
    return node.quant.weight_scale_shape.value_or(()) or (groups, columns)


def weight_port_logical(node: LogicalOpNode, spec: MatrixKernelSpec, banks: int) -> TensorPortContract:
    """Derive weight ``TensorPortContract`` purely from an SSA ``LogicalOpNode``."""
    weight = next((port for port in node.ports.tensor_inputs if port.port.value == "weight"), None)
    shape = (weight.shape.value_or(()) if weight else ()) or (
        (banks, spec.n, spec.k) if spec.grouped.present else (spec.n, spec.k)
    )
    payload = int(prod(shape) * dtype_bytes(spec.dtype_b))
    scale_dtype = spec.weight_scale_format
    scale_shape = node.quant.weight_scale_shape.value_or(())
    if scale_dtype and not scale_shape:
        scale_shape = _weight_scale_shape_logical(node, spec.n)
    scale_bytes = int(prod(scale_shape) * dtype_bytes(scale_dtype)) if scale_shape and scale_dtype else 0
    scale_code = "" if scale_dtype == "none" else parse_optional_dtype_code(scale_dtype)
    scale = ScalePlane("per_channel_fp32" if scale_bytes else "none", scale_code, "", scale_shape, scale_bytes, 0)
    return TensorPortContract(
        "weight", spec.layout_b, parse_dtype_code(spec.dtype_b), shape, shape, payload, payload, scale,
    )


def matrix_kernel_spec_logical(
    node: LogicalOpNode, matrix: MatrixExecutionDeclaration, *,
    dims: tuple[int, int, int] | None = None, padded_m_override: int | None = None,
) -> MatrixKernelSpec:
    """Derive ``MatrixKernelSpec`` purely from an SSA ``LogicalOpNode`` and matrix contract."""
    if dims is not None:
        m, n, k = dims
    else:
        mat = node_matrix_shape(node)
        if len(mat) < 3:
            raise ModelingError(f"matrix_replay_shape_missing:{node.op_id}")
        m, n, k = mat[0], mat[1], mat[2]
    lowering, quant = node.execution.lowering, node.quant
    tiling = matrix.tiling.value_or(MatrixTilingDeclaration())
    rows = (
        lowering.matrix_group_rows or node.sharding.group_rows
        or matrix.expert_rows.value_or(()) or matrix.group_list_values.value_or(())
    )
    is_grouped = matrix.grouped.present or bool(rows) or node.semantic_kind in {"grouped_gemm", "grouped_moe"}
    if is_grouped and not rows and not matrix.grouped.present:
        banks = lowering.matrix_groups.value_or(1)
        width, tail = divmod(m, banks)
        rows = (width + 1,) * tail + (width,) * (banks - tail)
    grouped = matrix.grouped
    if is_grouped and not grouped.present:
        grouped = Slot.of(GroupedMatrixParams(
            group_rows=rows, allocated_rows=matrix.matrix_capacity_rows.value_or(m),
            group_list=rows, group_list_type="count",
        ))
    activation_scale = quant.activation_scale_format.text_or("")
    weight_scale = quant.weight_scale_format.text_or(
        quant.scale_dtype.value.value if quant.scale_dtype.present else "",
    )
    activation_scale_code = "" if activation_scale == "none" else parse_optional_dtype_code(activation_scale)
    weight_scale_code = "" if weight_scale == "none" else parse_optional_dtype_code(weight_scale)
    epilogue = matrix.mx_quant
    if not epilogue.present and (quant.matrix_epilogue.present or weight_scale_code or activation_scale_code):
        epilogue = Slot.of(MxQuantEpilogueParams(
            weight_scale_dtype=weight_scale_code,
            act_mx_scaled=activation_scale in {"e8m0", "fp8_e8m0"},
            weight_mx_scaled=weight_scale in {"e8m0", "fp8_e8m0"},
        ))
    storage_rows = (
        node.ports.output_layout.value.storage_shape.value[0]
        if (node.ports.output_layout.present and node.ports.output_layout.value.storage_shape.present
            and node.ports.output_layout.value.storage_shape.value)
        else m
    )
    padded_m = (
        padded_m_override if padded_m_override is not None
        else matrix.matrix_capacity_rows.value
        if matrix.matrix_capacity_rows.present and matrix.matrix_capacity_rows.value > m
        else storage_rows
    )
    default_dtype = quant.compute_format.text_or(node_primary_dtype(node).value)
    weight_geom = next((port for port in node.ports.tensor_inputs if port.port.value == "weight"), None)
    weight_fmt_layout = (
        weight_geom.layout.value.format
        if weight_geom is not None and weight_geom.layout.present else ""
    )
    layout_b_raw = quant.weight_layout.text_or(weight_fmt_layout)
    return MatrixKernelSpec(
        variant=matrix.variant.value_or("grouped_gemm" if is_grouped else "dense_gemm"), m=m, n=n, k=k,
        padded_m=padded_m,
        dtype_a=quant.activation_format.value if quant.activation_format.present else parse_dtype_code(default_dtype),
        dtype_b=parse_dtype_code(quant.weight_format.text_or(default_dtype)),
        compute_dtype=parse_dtype_code(quant.compute_format.text_or(default_dtype)),
        output_dtype=parse_dtype_code(quant.output_format.text_or(default_dtype)),
        layout_b="NZ" if layout_b_raw in {"NZ", "FRACTAL_NZ"} else "ND",
        transpose_b=matrix.b_transposed.value_or(True), grouped=grouped, mx_quant=epilogue,
        activation_scale_format=activation_scale_code, weight_scale_format=weight_scale_code,
        tile_m=tiling.tile_m.value_or(0), tile_n=tiling.tile_n.value_or(0), tile_k=tiling.tile_k.value_or(0),
        split_k=tiling.split_k.value_or(1),
    )


@dataclass(frozen=True, slots=True)
class _RankMatrixProgram:
    leaf: LoweredLeafProgram
    context: RecipeContext

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        binding = LeafResourceBinding(engine.resources, self.context.resource_names, self.context.pool_names)
        return self.leaf.bind_rank(binding).start(engine, name, ready, owner=owner)


@dataclass(frozen=True, slots=True)
class MatrixReplayRecipe:
    """Run the matrix leaf on the existing declared-call engine and resource names."""

    owner_cohorts: bool = True
    candidates: tuple[tuple[int, int, int], ...] = ()

    def lower_logical(self, node: LogicalOpNode, context: RecipeContext) -> KernelProgram:
        """Lower one pure SSA matrix ``LogicalOpNode`` into a Track A ``KernelProgram``."""
        dp = context.datapath
        if not isinstance(dp, DatapathCapabilitySpec):
            raise ModelingError("matrix_replay_requires_operator_and_datapath")
        matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
        if matrix.native_matrix_mode.text_or("") == "k_axis":
            return self._lower_k_groups_logical(node, matrix, dp, context)
        return self._lower_matrix_node_logical(node, matrix, dp, context)

    def lower(self, context: RecipeContext) -> KernelProgram:
        """Lower one pure SSA matrix ``LogicalOpNode`` from ``RecipeContext``."""
        op = context.op
        if not isinstance(op, LogicalOpNode):
            raise ModelingError("matrix_replay_requires_operator_and_datapath")
        return self.lower_logical(op, context)

    def _lower_matrix_node_logical(
        self, node: LogicalOpNode, matrix: MatrixExecutionDeclaration, dp: DatapathCapabilitySpec,
        context: RecipeContext, *, dims: tuple[int, int, int] | None = None, padded_m: int | None = None,
    ) -> KernelProgram:
        spec = matrix_kernel_spec_logical(node, matrix, dims=dims, padded_m_override=padded_m)
        symbol_slot = node.execution.lowering.aclnn_symbol
        native_symbol = symbol_slot.value.value if symbol_slot.present else ""
        if spec.grouped.present:
            descriptor = GROUPED_MOE_DESCRIPTOR
            symbol = native_symbol or cann_symbols.GroupedMatmul
            implementation = "grouped_gemm"
        elif native_symbol in MX_QUANT_MATRIX_DESCRIPTOR.owned_implementation_ids:
            descriptor = MX_QUANT_MATRIX_DESCRIPTOR
            symbol = implementation = native_symbol
        else:
            descriptor = MATRIX_DESCRIPTOR
            symbol = implementation = native_symbol or cann_symbols.Matmul
        abi = ResolvedAbiCapability(
            implementation, symbol, True, EMPTY_SLOT, cann_symbols.CANN_CALL_NAMESPACE, "caller", EMPTY_SLOT,
            abi_verification_basis="caller_unverified",
        )
        owners = context.stream_owners
        stream = StreamOverlapContract(
            0, "compute_main",
            aic_core_partition=owners.units_for("aic") if isinstance(owners, StreamOwners) else (),
            aiv_core_partition=owners.units_for("aiv") if isinstance(owners, StreamOwners) else (),
        )
        physical = PhysicalKernelOp(
            (0, node.stage, 0, node.op_id), (node.op_id,), parse_kernel_family(descriptor.family_name), abi, (), (), spec,
            0, EMPTY_SLOT, 0, "eager", (), (),
            input_ports=(weight_port_logical(node, spec, node.execution.lowering.matrix_groups.value_or(1)),),
            stream_overlap=Slot.of(stream),
        )
        hw = _hardware(context, dp)
        if self.candidates and not spec.grouped.present and not spec.tile_m:
            programs = (
                descriptor.kernel.build_program(replace(physical, spec=replace(
                    spec, tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
                )), hw)
                for tile_m, tile_n, tile_k in self.candidates
            )

            def bound_us(program: LeafExecutionProgram) -> float:
                return program.lineage.theoretical_bound.l_star_us

            leaf = min(programs, key=bound_us)
        else:
            leaf = descriptor.kernel.build_program(physical, hw)
        lowered = lower_leaf_program(
            replace(leaf, hbm_bus_policy="legacy_scalar",
                    use_c11_wave_accel=leaf.use_c11_wave_accel and self.owner_cohorts), hw,
        )
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("matrix", after=("setup",), program=Slot.of(_RankMatrixProgram(lowered, context))),
        ), minimum_ms=context.minimum_ms)

    def _lower_k_groups_logical(
        self, node: LogicalOpNode, matrix: MatrixExecutionDeclaration,
        dp: DatapathCapabilitySpec, context: RecipeContext,
    ) -> KernelProgram:
        """K-axis groups consume disjoint input slices and publish one matrix each."""
        mat = node_matrix_shape(node)
        if len(mat) < 3:
            raise ModelingError(f"matrix_replay_shape_missing:{node.op_id}")
        m, n, k = mat[0], mat[1], mat[2]
        lengths = matrix.group_list_values.value_or(())
        if not lengths or sum(lengths) != k:
            raise ModelingError("matrix_replay_k_groups_must_partition_inner_dimension")
        stripped_matrix = replace(
            matrix, native_matrix_mode=EMPTY_SLOT, group_list_values=EMPTY_SLOT,
            grouped=EMPTY_SLOT, variant=EMPTY_SLOT,
        )
        execution = replace(
            node.execution,
            matrix=Slot.of(stripped_matrix),
            lowering=replace(node.execution.lowering, matrix_groups=EMPTY_SLOT, aclnn_symbol=EMPTY_SLOT),
        )
        ports = replace(node.ports, tensor_inputs=tuple(
            port for port in node.ports.tensor_inputs if port.port.value != "weight"
        ))
        calls = []
        for index, width in enumerate(lengths):
            if not width:
                continue
            part = replace(node, op_id=f"{node.op_id}.k{index}", semantic_kind="gemm", execution=execution, ports=ports)
            slice_context = replace(context, setup_ms=0, minimum_ms=0)
            calls.append(self._lower_matrix_node_logical(part, stripped_matrix, dp, slice_context, dims=(m, n, width), padded_m=m))
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("groups", after=("setup",), program=Slot.of(ParallelProgram(tuple(calls)))),
        ), minimum_ms=context.minimum_ms)
