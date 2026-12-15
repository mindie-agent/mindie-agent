# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Context-parallel and quantized AllReduce runtime validation helpers.

[Role] Validate quantized AllReduce runtime configuration without depending on
  deprecated frontend geometry modules.
[Invariants] Pure validation over immutable runtime settings.
[Timeouts & Locks] In-memory checks; no locks or I/O.
[Side-Effect Policy] Read-only validation.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from mindie_agent.sim.ir import op_enums, op_execution_contracts
from mindie_agent.sim.ir.bindings import NodeId, OpFamilyId, PortName, parse_dtype_code
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype, node_primary_shape
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

FP32_BYTES = 4
ATTENTION_UPDATE_LSE_EXP_OPS = 4

QUANTIZED_ALLREDUCE_MIN_NUMEL = 16_777_216
QUANTIZED_ALLREDUCE_MAX_WORLD = 8

def _parse_bool_flag(value: JsonValue) -> bool:
    """Parse explicit boolean flags without treating string ``'false'`` as truthy."""
    match value:
        case bool() | int() | float():
            return bool(value)
        case str():
            norm = value.strip().lower()
            if norm in {"true", "1", "yes", "on"}:
                return True
            if norm in {"false", "0", "no", "off", ""}:
                return False
    raise ModelingError(f"invalid_boolean_config_value:{value!r}")


def _extract_quantized_allreduce_dict(
    configuration: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue] | None:
    key = "quantized_all_reduce_config"
    extra = configuration.get("stack_extra_config")
    nested = extra.get(key) if isinstance(extra, Mapping) else None
    raw = nested if isinstance(nested, Mapping) else configuration.get(key)
    return raw if isinstance(raw, Mapping) else None


def validate_quantized_allreduce_runtime(
    configuration: Mapping[str, JsonValue], *, arch: str, tp: int,
) -> None:
    """Validate explicit ``stack_extra_config.quantized_all_reduce_config`` at parse time."""
    cfg = _extract_quantized_allreduce_dict(configuration)
    if cfg is None:
        return
    raw_enable = cfg.get("enable")
    enabled = _parse_bool_flag(raw_enable) if raw_enable is not None else False
    if not enabled:
        return
    raw_min = cfg.get("min_numel")
    min_numel = QUANTIZED_ALLREDUCE_MIN_NUMEL if raw_min is None else _quantized_min_numel(raw_min)
    if min_numel < 1:
        raise ModelingError(
            "quantized_all_reduce_config.min_numel must be >= 1"
        )
    arch_norm = str(arch or "").strip().lower()
    if arch_norm != "a2":
        raise ModelingError(
            f"quantized_all_reduce_config_unsupported_arch:{arch_norm}"
        )
    if int(tp) > QUANTIZED_ALLREDUCE_MAX_WORLD:
        raise ModelingError(
            f"quantized_all_reduce_config_unsupported_tp:{int(tp)}"
        )


def _quantized_min_numel(value: JsonValue) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ModelingError("operator_integer_expected:min_numel")


def _dcp_lse_eager_chain(
    op_id: str, base_deps: tuple[str, ...], cp: int, shape: tuple[int, ...], op_dtype: str,
    *, include_stack: bool, local_ids: bool,
) -> list[tuple[str, tuple[str, ...], str, int, int, tuple[tuple[str, int | float], ...], tuple[str, int | float, bool, bool], tuple[str, ...], str]]:
    if len(shape) >= 3:
        rows, heads, dim = max(1, shape[0]), max(1, shape[1]), max(1, shape[2])
    elif len(shape) == 2:
        rows, heads, dim = 1, max(1, shape[0]), max(1, shape[1])
    else:
        rows, heads, dim = 1, 1, max(1, shape[0])
    out_b = dtype_bytes(op_dtype)
    n_lse, n_out = cp * rows * heads, cp * rows * heads * dim
    lse_b, red_b = n_lse * FP32_BYTES, rows * heads * FP32_BYTES
    ol_in_b, ol_32_b = n_out * out_b, n_out * FP32_BYTES
    res_32_b, res_out_b = rows * heads * dim * FP32_BYTES, rows * heads * dim * out_b

    def cid(suffix: str) -> str:
        return suffix if local_ids else f"{op_id}.{suffix}"

    specs: list[tuple[str, tuple[str, ...], str, int, int, tuple[tuple[str, int | float], ...], tuple[str, int | float, bool, bool], tuple[str, ...], str]] = []
    amax_deps: tuple[str, ...]
    if include_stack:
        specs.append(("lse_stack", base_deps, "fp32", n_lse, n_lse, (("lse_in", lse_b),), ("lse_buf", lse_b, True, False), (), ""))
        amax_deps, lse_key = (cid("lse_stack"),), "lse_buf"
    else:
        amax_deps, lse_key = base_deps, "lse_in"
    specs.extend((
        ("amax", amax_deps, "fp32", n_lse, n_lse, ((lse_key, lse_b),), ("red_lse", red_b, True, False), (), ""),
        ("sub", (cid("amax"),), "fp32", n_lse, n_lse, ((lse_key, lse_b), ("red_lse", red_b)), ("sub_lse", lse_b, True, False), ("red_lse", *(() if lse_key == "lse_in" else ("lse_buf",))), ""),
        ("exp", (cid("sub"),), "fp32", n_lse, ATTENTION_UPDATE_LSE_EXP_OPS * n_lse, (("sub_lse", lse_b),), ("exp_lse", lse_b, True, False), ("sub_lse",), ""),
        ("wsum", (cid("exp"),), "fp32", n_lse, n_lse, (("exp_lse", lse_b),), ("wsum_lse", red_b, True, False), (), ""),
        ("wdiv", (cid("wsum"),), "fp32", n_lse, n_lse, (("exp_lse", lse_b), ("wsum_lse", red_b)), ("weights", lse_b, True, False), ("exp_lse", "wsum_lse"), ""),
        ("cast32", (cid("wdiv"),), "fp32", n_out, n_out, (("ol_in", ol_in_b),), ("ol_fp32", ol_32_b, True, False), (), ""),
    ))
    if include_stack:
        specs.append(("o_stack", (cid("cast32"),), "fp32", n_out, n_out, (("ol_fp32", ol_32_b),), ("ol_stacked", ol_32_b, True, False), ("ol_fp32",), ""))
        mul_deps, ol_key = (cid("o_stack"),), "ol_stacked"
    else:
        mul_deps, ol_key = (cid("cast32"),), "ol_fp32"
    specs.extend((
        ("mul", mul_deps, "fp32", n_out, n_out, ((ol_key, ol_32_b), ("weights", lse_b)), ("mul_out", ol_32_b, True, False), (ol_key, "weights"), "broadcast_elementwise"),
        ("osum", (cid("mul"),), "fp32", n_out, n_out, (("mul_out", ol_32_b),), ("res_fp32", res_32_b, True, False), ("mul_out",), "outer_axis_reduction"),
        ("cast16", (cid("osum"),), op_dtype, rows * heads * dim, rows * heads * dim, (("res_fp32", res_32_b),), ("res_out", res_out_b, False, True), ("res_fp32",), ""),
    ))
    return specs


def expand_dcp_lse_eager_kernels_logical(
    node: LogicalOpNode, *, include_stack: bool = False, local_ids: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Expand a ``dcp_lse_merge`` SSA node into pure SSA eager LSE combine ``LogicalOpNode`` chain."""
    cp = max(2, node.sharding.cp.value_or(2))
    shape = tuple(int(d) for d in (node_primary_shape(node) or node.sharding.assembled_shape.value_or(()) or (1, 1, 1)))
    op_dtype = node_primary_dtype(node).value
    base_deps = () if local_ids else tuple(node.data_deps)
    specs = _dcp_lse_eager_chain(node.op_id, base_deps, cp, shape, op_dtype, include_stack=include_stack, local_ids=local_ids)
    builder = LogicalGraphBuilder(layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests)
    for suffix, deps, dt, numel, _, _, _, _, _ in specs:
        dt_code = parse_dtype_code(dt)
        builder.native_vector(
            ((PortName("x"), builder.input("x", (numel,), dt_code)),), family=OpFamilyId("vector"),
            output_dtype=Slot.of(dt_code), extra_deps=tuple(NodeId(d) for d in deps),
            name=suffix if local_ids else f"{node.op_id}.{suffix}", stream=node.stream,
        )
    sharding = replace(node.sharding, cp=Slot.of(cp))
    return tuple(
        replace(
            emitted, data_deps=deps, sharding=sharding,
            execution=replace(node.execution, lowering=op_execution_contracts.OpLoweringContract(
                program_execution=Slot.of(op_execution_contracts.NativeProgramExecution(execution_class=Slot.of("aiv_only"))),
                vector_submode=Slot.of(op_enums.parse_vector_submode(vsub)) if vsub else EMPTY_SLOT,
            )),
        )
        for emitted, (_, deps, _, _, _, _, _, _, vsub) in zip(builder.emit_logical_nodes(), specs, strict=True)
    )


def expand_dcp_merge_call_logical(node: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
    """Expand a ``dcp_lse_merge`` SSA node with local kernel identifiers."""
    return expand_dcp_lse_eager_kernels_logical(node, local_ids=True)
