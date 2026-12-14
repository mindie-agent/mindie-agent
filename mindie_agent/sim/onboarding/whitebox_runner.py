# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay sealed L1/L2/L3 observations on a single Engine and verify operand parity."""
from __future__ import annotations

import hashlib
import re
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.ir.types import Phase
from mindie_agent.sim.backends import ascend, parse_hardware
from mindie_agent.sim.backends.ascend import ResolvedSkuProfile as ResolvedSkuProfile
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.evaluator import submit_iteration_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, CompiledInvocation
from mindie_agent.sim.ir.abi_derivation import derive_modeled_abi_invocation
from mindie_agent.sim.ir.feature_plan import SubgraphRegion
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan as PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling import ModelingExecution, build_device_problem, capture_execution
from mindie_agent.sim.observations import multilevel
from mindie_agent.sim.observations.multilevel import EngineInterval, FrozenFitManifest, GateCase
from mindie_agent.sim.observations.multilevel import evaluate as evaluate_multilevel
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.parallel import local_kv_heads as compute_local_kv_heads
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

from . import contracts
from .contracts import _Document, _DocumentDict, _DocumentValue
from .scoped_profiles import resolve_sku_profile as resolve_sku_profile
from .scoped_profiles import temporary_scaffold_profile as temporary_scaffold_profile

if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import ResolvedAbiCapability, ResolvedHardwareEnv
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.ir.hub_contracts import (
        CannAbiSnapshot,
        LayerQuantBinding,
        StackBindingPolicy,
    )
    from mindie_agent.sim.observations.multilevel import EvaluationRunner
    from mindie_agent.sim.schema.abi import AbiQueryKey
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.stack import ManifestBinding

_MIN_WORKLOAD_TRACE_LIMIT = 65536
_TRACE_PER_OP_FACTOR, _TRACE_PER_SEQ_FACTOR, _TRACE_KV_PAGE_SIZE = 256, 128, 128
_TRACE_PER_KV_PAGE_FACTOR = 6
_MAX_WORKLOAD_TRACE_LIMIT = 1_048_576
_MAX_DIAG_OP_IDS = 64
_BLOCK_TABLE_PAIR_LEN = 2
_MIN_DCP_PARTIALS = 2
_P90_QUANTILE = 0.90
_TOPO_TOKEN_RE = re.compile(r"(tp|pp|dp|ep|pcp|dcp)(\d+)")
_GEMM_FAMILIES = frozenset({"gemm", "grouped_gemm", "qkv_projection", "output_projection", "gate_up_projection", "down_projection"})
_INDEXER_FAMILIES = frozenset({"indexer", "lightning_indexer", "sparse_indexer"})
_UNQUANTIZED_GEMM_MODES = frozenset({"none", "dense"})
_QUANT_MODE_ALIASES: Mapping[str, str] = {"mxfp8": "mx_fp8", "mxfp4": "mx_fp4"}
_ACTUAL_SEQ_SHAPE_KEYS = frozenset({"q_len", "query_tokens", "seq_len", "kv_len", "context_len"})

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModelingError(message)

def materialize_sku_hardware(sku: str, *, profile_override: ResolvedSkuProfile | None = None) -> Hardware:
    return parse_hardware(ascend({"sku": sku, "num_devices": 1}, resolved_profile=Slot.of(profile_override) if profile_override is not None else EMPTY_SLOT))

def compose_onboarding_case(model: _DocumentValue | Path | ModelSpec, sku: str, *, profile_override: ResolvedSkuProfile | None = None, **options: _DocumentValue) -> _DocumentDict:
    """Compose against the same candidate SKU declaration used for calibration."""
    from mindie_agent.sim.compose import compose_case
    with temporary_scaffold_profile(sku, profile_override):
        # Forward captured keyword arguments using compose_case's own call binding.
        compose: partial[_DocumentDict] = partial(compose_case)
        return compose(model, sku, **options)

def check_no_service_regimes(payload: _DocumentValue, *, path: str = "case") -> None:
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            ks = str(k)
            _require(not (ks == "service_regimes" and v), f"whitebox_service_regimes_forbidden:{path}")
            check_no_service_regimes(v, path=f"{path}.{ks}")
    elif contracts._is_list_or_tuple(payload):
        for i, item in enumerate(payload):
            check_no_service_regimes(item, path=f"{path}[{i}]")


def _build_executed_witness_program_dag(
    execution: ModelingExecution, *, device_ranks: tuple[int, ...],
) -> tuple[_DocumentDict, _DocumentDict]:
    """Serialize the exact device-clock obligations without consulting elapsed time."""
    program, dag = build_device_problem(execution, device_ranks=device_ranks)
    return {
        "num_resources": program.num_resources,
        "global_work": list(program.global_work),
        "site_modes": [[list(mode) for mode in site] for site in program.site_modes],
    }, {
        "node_quantum_ns": list(dag.node_quantum_ns),
        "edges": [{"src": edge.src, "dst": edge.dst, "wire_ns": edge.wire_ns} for edge in dag.edges],
    }


class _AbiOptions(typing.TypedDict):
    logical_op: LogicalOpNode
    cann_abi_snapshot: CannAbiSnapshot
    stack_policy: StackBindingPolicy
    quant_binding: LayerQuantBinding
    requested_layout: str
    feature_plan: typing.NotRequired[Slot[ResolvedFeaturePlan]]
    abi_query: typing.NotRequired[Slot[AbiQueryKey]]
    manifest_bindings: typing.NotRequired[tuple[ManifestBinding, ...]]

class _TemplateAbiResolver(DefaultAbiCapabilityResolver):
    """Use the scaffold template's ABI identity with the candidate's hardware."""

    def __init__(self, template_sku: str) -> None:
        self.template_sku = template_sku
    def resolve_abi(self, *, hw: ResolvedHardwareEnv, **options: typing.Unpack[_AbiOptions]) -> ResolvedAbiCapability:
        return super().resolve_abi(hw=replace(hw, canonical_sku=self.template_sku), **options)

def compile_onboarding_plan(case: Case, request: StepRequest, *, primitive_table: PrimitiveTable | None = None,
    profile_override: ResolvedSkuProfile | None = None,) -> tuple[CanonicalOriginSpine, CompiledInvocation]:
    """Lower a device-timed observation using the canonical physical compiler."""
    if primitive_table is not None and primitive_table.sku != case.machine.sku:
        raise ModelingError(f"primitive_table_sku_mismatch:table={primitive_table.sku}:case={case.machine.sku}")
    runtime = replace(case.runtime, submission={**case.runtime.submission, "device_only": True})
    spine = CanonicalOriginSpine(replace(case, runtime=runtime), primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT, resource_fusion=False)
    invocation = spine.resolve_invocation(request)
    sku = case.machine.sku
    template_sku = profile_override.abi_template_sku if profile_override is not None else sku
    resolver = Slot.of(_TemplateAbiResolver(template_sku)) if template_sku != sku else EMPTY_SLOT
    return spine, spine.compile_invocation(invocation.program, invocation, abi_resolver=resolver)

class _HasOpId(Protocol):
    @property
    def op_id(self) -> str: ...


def select_physical_region(
    kernels: tuple[PhysicalKernelOp, ...], ops: Sequence[_HasOpId], *, region_id: str, hook_id: str,
) -> tuple[SubgraphRegion, tuple[PhysicalKernelOp, ...]]:
    """Project a set of compiled operators and its external tensor ports."""
    op_ids = {op.op_id for op in ops}
    selected = tuple(kernel for kernel in kernels if kernel.occurrence_key[-1] in op_ids)
    selected_ids = {kernel.occurrence_key[-1] for kernel in selected}
    if missing := op_ids - selected_ids:
        raise ModelingError(f"whitebox_physical_region_missing_ops:{region_id}:{sorted(missing)}")
    external_uses = {(port.producer_op_id, port.producer_port_name)
        for kernel in kernels if kernel.occurrence_key[-1] not in selected_ids for port in kernel.input_ports}
    internal_uses = {(port.producer_op_id, port.producer_port_name) for kernel in selected for port in kernel.input_ports}
    region = SubgraphRegion(region_id=region_id, hook_id=hook_id, op_ids=tuple(kernel.occurrence_key[-1] for kernel in selected), input_port_ids=tuple(
            f"{kernel.occurrence_key[-1]}:{port.port_name}" for kernel in selected for port in kernel.input_ports
            if port.producer_op_id not in selected_ids), output_port_ids=tuple(f"{kernel.occurrence_key[-1]}:{port.port_name}"
            for kernel in selected for port in kernel.output_ports if (kernel.occurrence_key[-1], port.port_name) in external_uses
            or (kernel.occurrence_key[-1], port.port_name) not in internal_uses),)
    return region, selected
def _bind_region_dependencies(selected: tuple[PhysicalKernelOp, ...], all_kernels: Sequence[PhysicalKernelOp],
) -> tuple[tuple[PhysicalKernelOp, ...], dict[str, float]]:
    """Treat inputs produced outside the measured region as ready at its boundary."""
    selected_keys = {(kernel.occurrence_key[0], kernel.occurrence_key[-1]) for kernel in selected}
    compiled_keys = {(kernel.occurrence_key[0], kernel.occurrence_key[-1]) for kernel in all_kernels}
    boundary_keys = compiled_keys - selected_keys
    external_signals = {signal.event_id for kernel in all_kernels
        if (kernel.occurrence_key[0], kernel.occurrence_key[-1]) in boundary_keys and kernel.stream_overlap.present
        for signal in kernel.stream_overlap.value.signal_events}
    external_events = {wait.event_id: 0.0 for kernel in selected if kernel.stream_overlap.present
        for wait in kernel.stream_overlap.value.wait_events if wait.event_id in external_signals}
    return tuple(replace(kernel, data_deps=tuple(dep for dep in kernel.data_deps if (kernel.occurrence_key[0], dep) not in boundary_keys),
            control_deps=tuple(dep for dep in kernel.control_deps if (kernel.occurrence_key[0], dep) not in boundary_keys),) for kernel in selected), external_events
def _as_map(value: _DocumentValue) -> _Document:
    return value if isinstance(value, Mapping) else {}
def _is_seq(value: _DocumentValue) -> typing.TypeGuard[Sequence[_DocumentValue]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))
def _opt_pos_int(*values: _DocumentValue) -> int | None:
    return next((n for value in values if (n := contracts._optional_wire_int(value)) is not None and n > 0), None)
def _attention_kv_length(op: LogicalOpNode) -> int | None:
    attn = op.execution.attention
    if attn.kv_lens:
        return attn.kv_lens[0]
    return seqs[0][1] if attn.attention_contract.present and (seqs := attn.attention_contract.value.geometry.sequences) else None
def _attention_page_count(op: LogicalOpNode) -> int | None:
    c = op.execution.attention.attention_contract
    return pages[0] if c.present and c.value.geometry.paged.present and (pages := c.value.geometry.paged.value.page_counts) else None
def _attention_query_layout(op: LogicalOpNode) -> str:
    view = op.execution.attention.attention_tensor_view
    return view.value.query_layout.text_or("") if view.present else ""
def _attention_partial_count(op: LogicalOpNode) -> int | None:
    attn = op.execution.attention
    if attn.attention_traffic_plan.present and attn.attention_traffic_plan.value.kv_splits.present:
        return attn.attention_traffic_plan.value.kv_splits.value
    return attn.attention_contract.value.geometry.paged.value.kv_splits if attn.attention_contract.present and attn.attention_contract.value.geometry.paged.present else None
def _indexer_top_k(op: LogicalOpNode) -> int | None:
    attn = op.execution.attention
    if attn.indexed_attention_geometry.present and attn.indexed_attention_geometry.value.top_k.present:
        return attn.indexed_attention_geometry.value.top_k.value
    return attn.sel_topk.value if attn.sel_topk.present else None
def _is_phase(value: str) -> typing.TypeGuard[Phase]:
    phases: tuple[str, ...] = typing.get_args(Phase)
    return value in phases
def _norm_node_op_id(raw: str, cid: str) -> str:
    clean = str(raw or "").strip()
    if ":" in clean:
        pfx, op_part = clean.split(":", 1)
        _require(not (pfx != cid or not op_part.strip()), f"whitebox_node_foreign_prefix:{cid}:{clean}")
        return op_part.strip()
    return clean
def _assert_bind_eq(cid: str, field: str, measured: _DocumentValue, lowered: _DocumentValue) -> None:
    if measured is None or lowered is None or measured != lowered:
        raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:{field}:measured={measured}:lowered={lowered}")
def _assert_optional_bind_eq(cid: str, field: str, measured: _DocumentValue, lowered: _DocumentValue) -> None:
    if measured is not None:
        _assert_bind_eq(cid, field, measured, lowered)
def _verify_attention_binding(
    node: LogicalOpNode, kernel: PhysicalKernelOp | None, sim_case: Case, nb: _Document, actual: _Document, *,
    local_kv: int, cid: str, step_tokens: int, step_seqs: int,
) -> None:
    aspec = kernel.spec if kernel is not None and isinstance(kernel.spec, AttentionKernelSpec) else None
    lowered_rec = node.execution.lowering.implementation.text_or("") or (aspec.variant if aspec is not None else "")
    _assert_bind_eq(cid, "recipe", str(nb["recipe"]) if nb.get("recipe") else None, lowered_rec)
    is_paged_or_mla = ((aspec is not None and (aspec.paged.present or aspec.mla.present))
        or (node.execution.attention.attention_contract.present and node.execution.attention.attention_contract.value.geometry.paged.present)
        or "paged" in node.op_id)
    if nb.get("paged") is False and is_paged_or_mla:
        raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:layout:measured_unpaged_vs_lowered_paged")
    meas_seqs, bt = _opt_pos_int(actual.get("sequences"), actual.get("batch_size"), actual.get("actual_sequences")), actual.get("block_table")
    bt_ok = _is_seq(bt) and len(bt) >= _BLOCK_TABLE_PAIR_LEN
    bt_seqs, bt_pages = ((bt[0] if type(bt[0]) is int else None, bt[1] if type(bt[1]) is int else None) if bt_ok and _is_seq(bt) else (None, None))
    _assert_bind_eq(cid, "sequences", _opt_pos_int(meas_seqs, bt_seqs), step_seqs)
    _assert_optional_bind_eq(cid, "block_table_sequences", bt_seqs, step_seqs)
    _assert_bind_eq(cid, "q_len", _opt_pos_int(actual.get("q_len"), actual.get("query_tokens"), actual.get("actual_q_len")), step_tokens)
    primary = node_primary_shape(node)
    low_kv_len = _opt_pos_int(_attention_kv_length(node), aspec.sequences[0][1] if aspec is not None and aspec.sequences else None, primary[1] if len(primary) >= 2 else None)
    _assert_bind_eq(cid, "kv_len", _opt_pos_int(actual.get("seq_len"), actual.get("kv_len")), low_kv_len)
    low_pages = _opt_pos_int(_attention_page_count(node), aspec.paged.value.page_counts[0] if aspec is not None and aspec.paged.present and aspec.paged.value.page_counts else None)
    if low_pages is not None or nb.get("paged") is True or bt_ok:
        _assert_bind_eq(cid, "page_count", _opt_pos_int(actual.get("page_count"), bt_pages), low_pages)
        _assert_optional_bind_eq(cid, "block_table_pages", bt_pages, low_pages)
    low_layout = _attention_query_layout(node).strip().upper() or None
    meas_layout = str(actual.get("query_layout") or actual.get("input_layout") or "").strip().upper() or None
    if low_layout is not None or meas_layout is not None or nb.get("query_layout"):
        _assert_bind_eq(cid, "query_layout", meas_layout, low_layout)
    _assert_bind_eq(cid, "kv_heads", _opt_pos_int(actual.get("kv_heads")), max(1, local_kv))
    _assert_bind_eq(cid, "heads", _opt_pos_int(actual.get("heads")), max(1, int(sim_case.model.num_heads or 1) // max(1, int(sim_case.runtime.parallel.tp or 1))))
def _norm_quant_mode(raw: _DocumentValue) -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    return hit if (hit := _QUANT_MODE_ALIASES.get(tok)) is not None else tok
def _first_normalized_text(mapping: _Document, *keys: str) -> str:
    return next((str(value).strip().lower() for key in keys if str(value := mapping.get(key) or "").strip()), "")
def _verify_gemm_binding(node: LogicalOpNode, kernel: PhysicalKernelOp | None, n_act: _Document, *, cid: str, oid: str) -> None:
    lowering, quant = node.execution.lowering, node.quant
    mspec = kernel.spec if kernel is not None and isinstance(kernel.spec, MatrixKernelSpec) else None
    grouped_n = (len(mspec.grouped.value.group_rows) or len(mspec.grouped.value.group_list)) if mspec is not None and mspec.grouped.present else 0
    groups = lowering.matrix_weight_bank_groups.value_or(0) or lowering.matrix_groups.value_or(0) or grouped_n or 1
    _assert_bind_eq(cid, f"matrix_groups:{oid}", _opt_pos_int(n_act.get("matrix_groups"), n_act.get("e")), max(1, groups))
    dims = (mspec.m, mspec.n, mspec.k) if mspec is not None and mspec.m > 0 else (node_matrix_shape(node) or node_primary_shape(node))
    for idx, dim in enumerate(("m", "n", "k")):
        _assert_bind_eq(cid, f"weight_{dim}:{oid}", _opt_pos_int(n_act.get(dim)), int(dims[idx]) if idx < len(dims) else None)
    low_dt = str((mspec.dtype_a.value if mspec is not None else "") or node_primary_dtype(node).value).strip().lower()
    low_wdt = str((mspec.dtype_b.value if mspec is not None else "") or (quant.weight_dtype.value.value if quant.weight_dtype.present else "") or quant.weight_format.text_or("") or low_dt).strip().lower()
    low_odt = str(quant.output_format.text_or("") or (mspec.output_dtype.value if mspec is not None and not quant.output_format.present else "")).strip().lower() or None
    low_q = _norm_quant_mode(quant.linear_method.value_or("dense"))
    for field, measured, lowered in (("dtype", _first_normalized_text(n_act, "dtype", "input_dtype"), low_dt),
        ("weight_dtype", _first_normalized_text(n_act, "weight_dtype"), low_wdt), ("output_dtype", _first_normalized_text(n_act, "output_dtype"), low_odt)):
        if field != "output_dtype" or measured or lowered is not None:
            _assert_bind_eq(cid, f"{field}:{oid}", measured or None, lowered or None)
    act_q = _norm_quant_mode(_first_normalized_text(n_act, "quant_mode", "quantization"))
    if act_q not in ((_UNQUANTIZED_GEMM_MODES | {low_dt}) if low_q in _UNQUANTIZED_GEMM_MODES else {low_q}):
        raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:quant_mode:{oid}:measured={act_q}:lowered={low_q}")
    low_ws = str(quant.weight_scale_format.text_or("") or (mspec.weight_scale_format.value if mspec is not None and mspec.weight_scale_format else "")).strip().lower()
    low_as = str(quant.activation_scale_format.text_or("") or (mspec.activation_scale_format.value if mspec is not None and mspec.activation_scale_format else "")).strip().lower()
    low_scale_dts = {x for x in (low_ws, low_as) if x}
    low_needs_scales = bool(low_scale_dts) or quant.weight_scale_bytes.value_or(0.0) > 0.0
    act_scale_dt, act_ws, act_as = _first_normalized_text(n_act, "scale_dtype"), _first_normalized_text(n_act, "weight_scale_dtype"), _first_normalized_text(n_act, "act_scale_dtype", "activation_scale_dtype")
    act_has_scales = n_act.get("has_scales")
    if not low_needs_scales and (act_has_scales is True or act_scale_dt or act_ws or act_as):
        raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:unexpected_quant_scales:{oid}")
    if low_needs_scales:
        _require(act_has_scales is not False, f"whitebox_measured_binding_mismatch:{cid}:missing_quant_scales:{oid}")
        if low_ws or act_ws:
            _assert_bind_eq(cid, f"weight_scale_dtype:{oid}", act_ws or None, low_ws or None)
        if low_as or act_as:
            _assert_bind_eq(cid, f"act_scale_dtype:{oid}", act_as or None, low_as or None)
        if act_scale_dt and low_scale_dts and act_scale_dt not in low_scale_dts:
            raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:scale_dtype:{oid}:measured={act_scale_dt}:lowered={sorted(low_scale_dts)}")
def _verify_measured_binding(
    chosen_nodes: tuple[LogicalOpNode, ...], kernels_by_id: Mapping[str, PhysicalKernelOp], sim_case: Case, payload: _Document, *,
    local_kv: int, expected_level: str, cid: str, step_tokens: int, step_seqs: int,
) -> None:
    binding, actual = _as_map(payload.get("measured_binding")), _as_map(payload.get("actual_shape"))
    nodes_by_id, raw_timed = {str(node.op_id): node for node in chosen_nodes}, payload.get("timed_nodes")
    if expected_level in {"L1", "L2", "L3"} and _is_seq(raw_timed) and raw_timed and {_norm_node_op_id(str(x), cid) for x in raw_timed} != set(nodes_by_id):
        raise ModelingError(f"whitebox_measured_binding_mismatch:{cid}:{expected_level.lower()}_op_set_mismatch")
    raw_ns = actual.get("node_shapes")
    node_shapes = {_norm_node_op_id(str(k), cid): v for k, v in raw_ns.items() if isinstance(v, Mapping)} if isinstance(raw_ns, Mapping) else {}
    nb_by_id = {str(nb["op_id"]): nb for nb in contracts._wire_items(binding.get("node_bindings") or ()) if isinstance(nb, Mapping) and nb.get("op_id")}
    for node in chosen_nodes:
        oid = str(node.op_id)
        kernel = kernels_by_id.get(oid)
        nb = nb_hit if (nb_hit := nb_by_id.get(oid)) is not None else (binding if expected_level == "L1" else {})
        n_act = ns_hit if (ns_hit := node_shapes.get(oid)) is not None else (actual if (expected_level == "L1" or not node_shapes) else {})
        if node.semantic_kind == "attention":
            _verify_attention_binding(node, kernel, sim_case, nb, n_act, local_kv=local_kv, cid=cid, step_tokens=step_tokens, step_seqs=step_seqs)
        elif node.semantic_kind in _GEMM_FAMILIES or (kernel is not None and isinstance(kernel.spec, MatrixKernelSpec)):
            _verify_gemm_binding(node, kernel, n_act, cid=cid, oid=oid)
        elif node.semantic_kind in _INDEXER_FAMILIES:
            low_tk = _indexer_top_k(node)
            meas_tk = _opt_pos_int(n_act.get("sparse_count"), n_act.get("top_k"), n_act.get("topk"), nb.get("sparse_count"), nb.get("topk"), payload.get("topk"))
            if low_tk is not None:
                _assert_optional_bind_eq(cid, "topk", meas_tk, low_tk)
            for dt_k, dtype in (("query_dtype", node.quant.query_dtype), ("cache_dtype", node.quant.kv_cache_dtype)):
                ld = dtype.value.value if dtype.present else ""
                model = str(n_act.get(dt_k) or nb.get(dt_k) or "").strip().lower()
                if model and ld:
                    _assert_bind_eq(cid, dt_k, model, ld)
        elif node.semantic_kind == "attention_merge" and (nb or n_act):
            declared_partials = _attention_partial_count(node)
            low_p = declared_partials or max(1, int(sim_case.runtime.parallel.dcp or 1))
            if declared_partials is not None or low_p >= _MIN_DCP_PARTIALS:
                _assert_optional_bind_eq(cid, f"partial_count:{oid}", _opt_pos_int(n_act.get("partial_count"), nb.get("partial_count")), low_p)
            got_dt = str(n_act.get("dtype") or nb.get("dtype") or "").strip().lower()
            _assert_optional_bind_eq(cid, f"dtype:{oid}", got_dt or None, node_primary_dtype(node).value.strip().lower() or None)
def _is_fused_indexer_op(node: LogicalOpNode) -> bool:
    return node.semantic_kind == "lightning_indexer" or (node.semantic_kind in _INDEXER_FAMILIES and _indexer_top_k(node) is not None)
def _family_matches(node: LogicalOpNode, target_fam: str) -> bool:
    return _is_fused_indexer_op(node) if target_fam in {"lightning_indexer", "sparse_indexer"} else (node.semantic_kind == target_fam or (target_fam == "indexer" and _is_fused_indexer_op(node)))
def _select_level_ops(all_nodes: tuple[LogicalOpNode, ...], *, level: str, payload: _Document, cid: str) -> tuple[LogicalOpNode, ...]:
    if level == "L3":
        return all_nodes
    if level == "L1":
        binding = _as_map(payload.get("measured_binding"))
        tid = str(payload.get("target_op_id") or binding.get("target_op_id") or "").strip()
        tfam, raw_timed = str(payload.get("target_family") or binding.get("family") or "").strip(), payload.get("timed_nodes")
        timed_ids = {_norm_node_op_id(str(x), cid) for x in raw_timed if str(x).strip()} if _is_seq(raw_timed) else set()
        tlayer = payload.get("target_layer")
        matches = ([n for n in all_nodes if n.op_id == tid] if tid else [n for n in all_nodes if n.op_id in timed_ids] if timed_ids
            else [n for n in all_nodes if _family_matches(n, tfam) and (tlayer is None or int(n.layer_idx) == contracts._as_int(tlayer))] if tfam
            else ([all_nodes[0]] if len(all_nodes) == 1 else []))
        if not matches:
            raise ModelingError(f"whitebox_l1_target_not_found:{cid}:{tid or sorted(timed_ids) or tfam}")
        if len(matches) > 1:
            raise ModelingError(f"whitebox_l1_target_ambiguous:{cid}:{[n.op_id for n in matches[:_MAX_DIAG_OP_IDS]]}")
        chosen = matches[0]
        if tlayer is not None and int(chosen.layer_idx) != contracts._as_int(tlayer):
            raise ModelingError(f"whitebox_l1_layer_mismatch:{cid}:expected={contracts._as_int(tlayer)}:got={int(chosen.layer_idx)}")
        _require(not (tfam and not _family_matches(chosen, tfam)), f"whitebox_l1_family_mismatch:{cid}:expected={tfam}:got={chosen.semantic_kind}")
        return (replace(chosen, data_deps=()),)
    if level == "L2":
        tids = payload.get("target_op_ids")
        if _is_seq(tids) and tids:
            wanted = {str(x) for x in tids}
            chosen_list = [n for n in all_nodes if n.op_id in wanted]
            _require(len(chosen_list) == len(wanted), f"whitebox_l2_target_op_ids_missing:{cid}")
        elif payload.get("target_layer") is not None:
            chosen_list = [n for n in all_nodes if int(n.layer_idx) == contracts._as_int(payload["target_layer"])]
        else:
            raise ModelingError(f"whitebox_l2_requires_subgraph_target:{cid}")
        _require(not (not chosen_list or (len(chosen_list) >= len(all_nodes) and len(all_nodes) > 1)), f"whitebox_l2_subgraph_invalid:{cid}")
        cids = {n.op_id for n in chosen_list}
        return tuple(replace(n, data_deps=tuple(d for d in n.data_deps if d in cids)) for n in chosen_list)
    raise ModelingError(f"whitebox_level_unsupported:{level}")
def _distribute_total_tokens(total_tokens: int, seqs: int, *, ctx: int, phase: str, cid: str,) -> tuple[int, int, tuple[RequestView, ...]]:
    _require(not (total_tokens < seqs), f"whitebox_tokens_below_sequences:{cid}:tokens={total_tokens}:seqs={seqs}")
    base, rem = divmod(total_tokens, seqs)
    if rem == 0:
        return base, total_tokens, ()
    reqs = tuple(RequestView.create(f"req-{i}", base + (1 if i < rem else 0), ctx, True, phase) for i in range(seqs))
    return base, total_tokens, reqs
def _resolve_step_dims(payload: _Document, *, local_kv: int, cid: str, phase: str = "decode",) -> tuple[int, int, int, int, int, tuple[RequestView, ...]]:
    ctx = max(0, contracts._as_int(payload.get("context_len") or payload.get("context") or 0))
    batch = max(1, contracts._as_int(payload.get("batch_size") or payload.get("sequences") or 1))
    axis = str(payload.get("axis") or "").strip()
    bxkv_raw = payload.get("batch_x_kv_heads") if payload.get("batch_x_kv_heads") is not None else (payload.get("value") if axis == "batch_x_kv_heads" else None)
    kv_per = max(1, int(local_kv))
    if bxkv_raw is not None and not isinstance(bxkv_raw, bool):
        bxkv = contracts._as_int(bxkv_raw)
        _require(not (bxkv < 1 or bxkv % kv_per != 0), f"whitebox_batch_x_kv_heads_indivisible:{cid}:target={bxkv}:local_kv={kv_per}")
        seqs = bxkv // kv_per
    else:
        seqs, bxkv = batch, batch * kv_per
    q_raw, tok_raw = payload.get("query_tokens"), payload.get("tokens")
    q_val = contracts._as_int(q_raw) if (q_raw is not None and not isinstance(q_raw, bool)) else None
    tok_val = contracts._as_int(tok_raw) if (tok_raw is not None and not isinstance(tok_raw, bool)) else None
    if axis == "tokens":
        total = tok_val if (tok_val is not None and tok_val > 0) else max(1, contracts._as_int(payload.get("value") or 1))
        per_seq, total_tok, reqs = _distribute_total_tokens(total, seqs, ctx=ctx, phase=phase, cid=cid)
        return per_seq, ctx, seqs, bxkv, total_tok, reqs
    act, mb = _as_map(payload.get("actual_shape")), _as_map(payload.get("measured_binding"))
    eff_fam = str(mb.get("family") or payload.get("target_family") or "").strip()
    act_m = _opt_pos_int(act.get("m"))
    synth_q1 = (q_val == 1 and tok_val is not None and tok_val > 1 and eff_fam in _GEMM_FAMILIES and act_m is not None and act_m >= tok_val and act_m % tok_val == 0
        and _ACTUAL_SEQ_SHAPE_KEYS.isdisjoint(act) and "tokens" not in act and "q_len" not in mb and "query_tokens" not in mb)
    if q_val is not None and not synth_q1:
        _require(not (q_val < 1), f"whitebox_query_tokens_invalid:{cid}:{q_val}")
        return q_val, ctx, seqs, bxkv, q_val * seqs, ()
    if tok_val is not None and tok_val > 0:
        per_seq, total_tok, reqs = _distribute_total_tokens(tok_val, seqs, ctx=ctx, phase=phase, cid=cid)
        return per_seq, ctx, seqs, bxkv, total_tok, reqs
    return 1, ctx, seqs, bxkv, seqs, ()

def eligible_replay_cases(cases: Sequence[GateCase]) -> list[GateCase]:
    return [c for c in cases if not c.is_counterfactual and c.has_matched_capture and (c.level not in {"L2", "L3"} or c.block_capture_present)]

class WhiteboxSpineRunner:
    """Level-specific L1/L2/L3 ``EvaluationRunner`` over one real workload ``Engine``."""

    def __init__(self, *, clock_operator: str = contracts.DEFAULT_CLOCK_OPERATOR, primitive_table: PrimitiveTable | None = None,
        profile_override: ResolvedSkuProfile | None = None,) -> None:
        _require(clock_operator in contracts.VALID_CLOCK_OPERATORS, f"whitebox_clock_operator_invalid:{clock_operator}")
        self.clock_operator = clock_operator
        self.primitive_table = primitive_table
        self.profile_override = profile_override
    @staticmethod
    def _apply_model_overrides(composed: _Document, overrides: _Document) -> _DocumentDict:
        model = contracts._copy_document(composed["model"])
        if "layers" in overrides:
            nl = contracts._as_int(overrides["layers"])
            model["layers"], model["body_layers"], model["layer_plans"] = nl, nl, list(contracts._wire_items(model["layer_plans"]))[:nl]
        if "index_topk" in overrides:
            tk = contracts._as_int(overrides["index_topk"])
            model["mla"] = {**contracts._copy_document(model.get("mla") or {}), "index_topk": tk}
            layers = model.get("layer_plans")
            if isinstance(layers, list):
                layer_plans: Sequence[_DocumentValue] = layers
                model["layer_plans"] = [{**lp, "index_topk": tk} if isinstance(lp, Mapping) and lp.get("index_topk") is not None else lp for lp in layer_plans]
        if "index_dtype" in overrides:
            model["quant"] = {**contracts._copy_document(model.get("quant") or {}), "index_dtype": str(overrides["index_dtype"]).strip()}
        return {**composed, "model": model}
    def _materialize_case(self, case: GateCase, payload: Mapping[str, _DocumentValue | Case]) -> Case:
        from mindie_agent.sim.prediction.structure import parse_case
        raw = payload.get("sim_case")
        if raw is None:
            raise ModelingError(f"whitebox_sim_case_required:{case.case_id}")
        topo_str = str(payload.get("parallel_topology") or case.cohort.parallel_topology or "tp1").strip().lower()
        topo_tokens: list[tuple[str, str]] = _TOPO_TOKEN_RE.findall(topo_str)
        topo_req = {k: int(v) for k, v in topo_tokens}
        if isinstance(raw, Case):
            sim_case = raw
        elif isinstance(raw, Mapping):
            check_no_service_regimes(raw, path=f"{case.case_id}.sim_case")
            if "compose_model" in raw:
                opts = {**topo_req, **contracts._copy_document(raw.get("compose_options") or {})}
                overrides, sku = raw.get("model_overrides"), str(raw.get("compose_hardware", case.cohort.sku))
                profile = self.profile_override if sku == case.cohort.sku else None
                declared = compose_onboarding_case(raw["compose_model"], sku, profile_override=profile, **opts)
                if isinstance(overrides, Mapping) and overrides:
                    declared = self._apply_model_overrides(declared, overrides)
                sim_case = parse_case(declared)
            else:
                sim_case = parse_case(dict(raw))
        else:
            raise ModelingError(f"whitebox_case_invalid_type:{case.case_id}")
        if str(sim_case.machine.sku).strip() != str(case.cohort.sku).strip():
            raise ModelingError(f"whitebox_materialized_sku_mismatch:{case.case_id}:expected={case.cohort.sku}:got={sim_case.machine.sku}")
        parallel = sim_case.runtime.parallel
        axes = {"tp": parallel.tp, "pp": parallel.pp, "dp": parallel.dp, "ep": parallel.ep, "pcp": parallel.pcp, "dcp": parallel.dcp}
        for axis_name, expected_val in topo_req.items():
            actual_val = int(axes[axis_name] or 1)
            if actual_val != expected_val:
                raise ModelingError(f"whitebox_materialized_parallel_mismatch:{case.case_id}:{axis_name}:expected={expected_val}:got={actual_val}")
        return sim_case
    def _run_level(self, case: GateCase, *, expected_level: str) -> EngineInterval:
        with temporary_scaffold_profile(case.cohort.sku, self.profile_override):
            return self._replay_level(case, expected_level=expected_level)
    def _replay_level(self, case: GateCase, *, expected_level: str) -> EngineInterval:
        payload = dict(case.payload)
        sim_case = self._materialize_case(case, payload)
        local_kv = int(compute_local_kv_heads(int(sim_case.model.num_kv_heads or 1), max(1, int(sim_case.runtime.parallel.tp or 1))))
        phase = str(payload.get("phase") or case.cohort.phase or "decode")
        tokens, context, seqs, bxkv, total_tokens, step_reqs = _resolve_step_dims(payload, local_kv=local_kv, cid=case.case_id, phase=phase)
        if not _is_phase(phase):
            raise ValueError("operator_analysis_requires_prefill_or_decode")
        step_req = StepRequest(phase=phase, tokens=tokens, context=context, sequences=seqs, requests=step_reqs, scope="body")
        spine, compiled = compile_onboarding_plan(sim_case, step_req, primitive_table=self.primitive_table, profile_override=self.profile_override,)
        plan = compiled.physical_plan
        by_replica: dict[int, list[PhysicalKernelOp]] = {}
        for _, kernels in plan.kernels_by_rank:
            for kernel in kernels:
                by_replica.setdefault(kernel.occurrence_key[0], []).append(kernel)
        graphs: dict[int, tuple[LogicalOpNode, ...]] = {}
        regions: list[SubgraphRegion] = []
        physical_kernels: list[PhysicalKernelOp] = []
        for replica, logical_ops in compiled.logical_nodes:
            chosen = _select_level_ops(logical_ops, level=expected_level, payload=payload, cid=case.case_id)
            rep_kernels = tuple(hit) if (hit := by_replica.get(replica)) is not None else ()
            region, selected = select_physical_region(rep_kernels, chosen, region_id=f"{case.case_id}:r{replica}", hook_id=expected_level)
            _verify_measured_binding(chosen, {str(k.occurrence_key[-1]): k for k in selected}, compiled.case, payload, local_kv=local_kv, expected_level=expected_level, cid=case.case_id, step_tokens=tokens, step_seqs=seqs)
            regions.append(region)
            physical_kernels.extend(selected)
            graphs[replica] = chosen
        _require(bool(physical_kernels), f"whitebox_physical_region_empty:{case.case_id}")
        abi_invocations = tuple(derive_modeled_abi_invocation(kernel).invocation for kernel in physical_kernels)
        replay_kernels, external_events = _bind_region_dependencies(tuple(physical_kernels), tuple(kernel for kernels in by_replica.values() for kernel in kernels),)
        table = spine._replay_primitive_table(plan)
        submitted = submit_iteration_plan(plan, replay_kernels, spine.lower_kernel,
            runner_step=False, primitive_table=table, external_events=external_events, record_execution=True,)
        engine = submitted.engine
        try:
            kv_pages = seqs * max(1, (context + _TRACE_KV_PAGE_SIZE) // _TRACE_KV_PAGE_SIZE + 1)
            trace_limit = min(_MAX_WORKLOAD_TRACE_LIMIT, max(_MIN_WORKLOAD_TRACE_LIMIT, len(physical_kernels) * _TRACE_PER_OP_FACTOR,
                seqs * _TRACE_PER_SEQ_FACTOR, kv_pages * _TRACE_PER_KV_PAGE_FACTOR,))
            engine.trace = type(engine.trace)(maxlen=trace_limit)
            start_ev = engine.submit(case.boundary.start_event)
            end_ev = engine.submit(case.boundary.end_event, after=tuple(submitted.completion.values()))
            engine.advance(until=(start_ev, end_ev), first=False)
            base_interval = multilevel.bind_engine_interval(case, engine, start_ev, end_ev, source_level=expected_level)
            execution = capture_execution(engine, primitive_table=table.value)
        finally:
            engine.close()
        elapsed_ns = base_interval.elapsed_span_ns
        if elapsed_ns is None or elapsed_ns <= 0:
            raise ModelingError(f"whitebox_prediction_nonpositive:{case.case_id}")
        busy_ns = base_interval.busy_union_ns
        bound_clock = str(base_interval.clock_operator)
        witness_clock = "busy_union" if (bound_clock == "busy_union" or str(payload.get("clock_operator") or "") == "busy_union") else bound_clock
        target_ns = busy_ns if witness_clock == "busy_union" else elapsed_ns
        _require(target_ns is not None and target_ns > 0, f"whitebox_selected_clock_nonpositive:{case.case_id}:{witness_clock}")
        lp, ld = _build_executed_witness_program_dag(execution, device_ranks=tuple(case.boundary.device_ranks))
        region_docs = [contracts._dataclass_document(region) for region in regions]
        invocation_docs = [contracts._compact_invocation(invocation) for invocation in abi_invocations]
        diag: tuple[tuple[str, _DocumentValue], ...] = (("clock_operator", bound_clock), ("busy_union_ns", busy_ns), ("elapsed_span_ns", elapsed_ns),
            ("replay_level", expected_level), ("engine_uid", str(engine.uid)),
            ("physical_plan_sha256", plan.physical_plan_sha256), ("subgraph_regions", region_docs), ("abi_invocations", invocation_docs),
            ("program_dag_sha256", contracts.program_dag_sha256(lp, ld)), ("lean_program", lp), ("lean_dag", ld),
            ("executed_op_families", sorted({str(node.semantic_kind) for nodes in graphs.values() for node in nodes})),
            ("executed_op_ids", [str(node.op_id) for nodes in graphs.values() for node in nodes][:_MAX_DIAG_OP_IDS]),
            ("lowered_dimensions", {"materialized_sku": str(sim_case.machine.sku), "tokens": total_tokens, "context": context, "sequences": seqs, "batch_x_kv_heads": bxkv}),
        )
        return replace(base_interval, diagnostics=diag)
    def run_l1(self, case: GateCase) -> EngineInterval:
        return self._run_level(case, expected_level="L1")
    def run_l2(self, case: GateCase) -> EngineInterval:
        return self._run_level(case, expected_level="L2")
    def run_l3(self, case: GateCase) -> EngineInterval:
        return self._run_level(case, expected_level="L3")

def validate_disjoint_lineage(cases: Sequence[GateCase], *, external_train_roots: Sequence[str] = (), require_disjoint_level_roots: bool = True,) -> _DocumentDict:
    train_roots = {c.boundary.acquisition_uid for c in cases if c.split == "train"} | {str(r).strip() for r in external_train_roots if str(r).strip()}
    held_roots = {c.boundary.acquisition_uid for c in cases if c.split == "heldout"}
    overlap = sorted(train_roots & held_roots)
    if overlap:
        raise ModelingError(f"train_heldout_lineage_leakage:{','.join(overlap)}")
    by_level: dict[str, set[str]] = {}
    for c in cases:
        if c.split == "heldout":
            by_level.setdefault(c.level, set()).add(c.boundary.acquisition_uid)
    if require_disjoint_level_roots and len(by_level) > 1:
        lvls = sorted(by_level)
        for i, l1 in enumerate(lvls):
            for l2 in lvls[i + 1:]:
                _require(not by_level[l1] & by_level[l2], f"multilevel_shared_acquisition_root:{l1}:{l2}")
    return {"train_roots": sorted(train_roots), "heldout_roots": sorted(held_roots), "heldout_roots_by_level": {k: sorted(v) for k, v in sorted(by_level.items())}}
def _resolve_row_clock_operator(row: _Document, plan_pt: _Document | None, *, cid: str, default_clock_operator: str,) -> str:
    b_raw, p_raw = row.get("boundary"), row.get("payload")
    b_clock = str(b_raw.get("clock_operator") or "").strip() if isinstance(b_raw, Mapping) else ""
    r_clock = str(row.get("clock_operator") or "").strip()
    p_clock = str(p_raw.get("clock_operator") or "").strip() if isinstance(p_raw, Mapping) else ""
    plan_clock = str((plan_pt or {}).get("clock_operator") or "").strip()
    declared = [c for c in (b_clock, r_clock, p_clock) if c]
    if len(set(declared)) > 1:
        raise ModelingError(f"clock_operator_conflict:{cid}:declared={sorted(set(declared))}")
    clock_op = (declared[0] if declared else "") or plan_clock or default_clock_operator
    _require(clock_op in contracts.VALID_CLOCK_OPERATORS, f"clock_operator_invalid:{cid}:{clock_op}")
    _require(not (plan_clock and plan_clock != clock_op), f"clock_operator_plan_mismatch:{cid}:plan={plan_clock}:got={clock_op}")
    return clock_op
def _validate_row_against_plan_point(row: _Document, plan_pt: _Document | None, *, cid: str,) -> None:
    if not plan_pt:
        return
    pl, coh = _as_map(row.get("payload")), _as_map(row.get("cohort"))
    plan_topo = str(plan_pt.get("parallel_topology") or "").strip().lower()
    row_topo = str(row.get("parallel_topology") or pl.get("parallel_topology") or coh.get("parallel_topology") or "").strip().lower()
    if plan_topo and row_topo and row_topo != plan_topo:
        raise ModelingError(f"observation_plan_geometry_mismatch:{cid}:parallel_topology:expected={plan_topo}:got={row_topo}")
    axis = str(plan_pt.get("axis") or "").strip()
    if axis and plan_pt.get("value") is not None:
        exp_val = contracts._as_int(plan_pt["value"])
        got_val = _opt_pos_int(row.get("context_len"), row.get("context"), pl.get("context_len"), pl.get("context")) if axis == "context_len" else _opt_pos_int(row.get(axis), pl.get(axis))
        _require(got_val == exp_val, f"observation_plan_geometry_mismatch:{cid}:{axis}:expected={exp_val}:got={got_val}")
    if plan_pt.get("batch_size") is not None and axis != "batch_x_kv_heads":
        exp_b, got_b = contracts._as_int(plan_pt["batch_size"]), _opt_pos_int(row.get("batch_size"), row.get("sequences"), pl.get("batch_size"), pl.get("sequences"))
        if (got_b is not None and got_b != exp_b) or (got_b is None and exp_b > 1):
            raise ModelingError(f"observation_plan_geometry_mismatch:{cid}:batch_size:expected={exp_b}:got={got_b}")
    for field, skip_axis in (("query_tokens", "tokens"), ("topk", "")):
        if plan_pt.get(field) is not None and axis != skip_axis:
            exp, got = contracts._as_int(plan_pt[field]), _opt_pos_int(row.get(field), pl.get(field))
            _require(got is None or got == exp, f"observation_plan_geometry_mismatch:{cid}:{field}:expected={exp}:got={got}")

_OBSERVATION_PAYLOAD_FIELDS = ("sim_case", "target_op_id", "target_family", "target_op_ids", "measured_binding", "actual_shape",
    "timed_nodes", "context_len", "context", "tokens", "batch_size", "sequences", "query_tokens", "batch_x_kv_heads", "parallel_topology", "topk",)

def _attach_plan_payload(pl: _DocumentDict, *, clock_op: str, topo: str, plan_pt: _Document | None) -> _DocumentDict:
    pl["clock_operator"] = clock_op
    if topo:
        pl.setdefault("parallel_topology", topo)
    if plan_pt:
        pl.setdefault("axis", str(plan_pt.get("axis") or ""))
        if plan_pt.get("value") is not None:
            pl.setdefault("value", contracts._as_int(plan_pt["value"]))
    return pl
def _validate_observation_rank_count(ranks: Sequence[int], plan_topology: str, cid: str) -> None:
    if plan_topology:
        expected, actual = contracts.validate_parallel_topology(plan_topology), len(set(ranks))
        _require(actual == expected, f"observation_participating_ranks_mismatch:{cid}:expected={expected}:got={actual}")
def _row_to_gate_case(row: _Document, *, sku: str, idx: int, plan_pt: _Document | None = None,
    default_clock_operator: str = contracts.DEFAULT_CLOCK_OPERATOR,) -> GateCase:
    cid = str(row.get("case_id") or row.get("point_id") or f"obs-{idx}")
    for fk in contracts.FORBIDDEN_CALLER_PREDICTION_KEYS:
        if row.get(fk) is not None:
            raise ModelingError(f"caller_prediction_forbidden:{cid}:{fk}")
    check_no_service_regimes(row, path=cid)
    clock_op = _resolve_row_clock_operator(row, plan_pt, cid=cid, default_clock_operator=default_clock_operator)
    _validate_row_against_plan_point(row, plan_pt, cid=cid)
    plan_topo = str((plan_pt or {}).get("parallel_topology") or "").strip().lower()
    boundary, cohort = row.get("boundary"), row.get("cohort")
    if isinstance(boundary, Mapping) and isinstance(cohort, Mapping):
        raw_copy = {**row, "boundary": {**boundary, "clock_operator": clock_op}, "cohort": ({**cohort, "parallel_topology": plan_topo} if plan_topo and not str(cohort.get("parallel_topology") or "").strip() else dict(cohort))}
        pl = contracts._copy_document(raw_copy.get("payload") or {})
        for key in _OBSERVATION_PAYLOAD_FIELDS:
            if (value := row.get(key)) is not None:
                pl.setdefault(key, value)
        raw_copy["payload"] = _attach_plan_payload(pl, clock_op=clock_op, topo=plan_topo, plan_pt=plan_pt)
        gc = multilevel.parse_gate_case(raw_copy)
        _require(gc.cohort.sku == sku, f"observation_sku_mismatch:{cid}:expected={sku}:got={gc.cohort.sku}")
        _validate_observation_rank_count(gc.boundary.device_ranks, plan_topo, cid)
        return gc
    row_sku = str(row.get("sku") or "").strip()
    _require(not (row_sku and row_sku != sku), f"observation_sku_mismatch:{cid}:expected={sku}:got={row_sku}")
    level = str(row.get("level") or "L1").strip().upper()
    _require(level in contracts.STANDARD_LEVEL_BOUNDARY_KINDS, f"observation_level_invalid:{cid}:{level}")
    split, acq = str(row.get("split") or "heldout").strip().lower(), str(row.get("acquisition_uid") or row.get("acquisition_root") or "").strip()
    run_uid, raw_sha = str(row.get("run_uid") or "").strip(), str(row.get("raw_sha256") or "").strip()
    _require(bool(acq and run_uid and raw_sha), f"observation_provenance_missing:{cid}")
    bkind = str(row.get("boundary_kind") or contracts.STANDARD_LEVEL_BOUNDARY_KINDS[level]).strip()
    meas_ns = int(round(contracts._as_float(row["measured_ns"]))) if row.get("measured_ns") is not None else int(round(contracts._as_float(row.get("busy_union_ns" if clock_op == "busy_union" else "elapsed_span_ns") or 0)))
    _require(bkind == "paired_rung_delta" or meas_ns > 0, f"observation_measured_ns_nonpositive:{cid}")
    ranks = tuple(contracts._as_int(r) for r in contracts._wire_items(row.get("device_ranks") or (0,)))
    ev_ids = tuple(str(e) for e in contracts._wire_items(row.get("event_ids") or (f"{cid}-s", f"{cid}-e")))
    eff_topo = str(row.get("parallel_topology") or plan_topo or "tp1").strip().lower()
    _validate_observation_rank_count(ranks, plan_topo, cid)
    payload = _attach_plan_payload({key: row[key] for key in (*_OBSERVATION_PAYLOAD_FIELDS, "target_layer", "phase") if row.get(key) is not None}, clock_op=clock_op, topo=eff_topo, plan_pt=plan_pt)
    stack_prov = {k: row[k] for k in (contracts.OBSERVATION_REVISION_FIELD, "cann_toolkit", "stack") if row.get(k)}
    eff_stack_digest = str(row.get("stack_digest") or "").strip() or (contracts.sha256_bytes(contracts.canonical_json_bytes(stack_prov)) if stack_prov else f"unpinned:{raw_sha[:contracts.SHORT_DIGEST_LEN]}")
    compact_doc: _DocumentDict = {"case_id": cid, "level": level, "split": split, "debug_cross_level": bool(row.get("debug_cross_level")), "boundary": {
            "raw_sha256": raw_sha, "acquisition_uid": acq, "run_uid": contracts.sanitize_public_run_id(run_uid),
            "parent_digests": list(contracts._wire_items(row.get("parent_digests") or ())), "event_ids": list(ev_ids),
            "device_ranks": list(ranks), "clock_domain": str(row.get("clock_domain") or "device_ns"),
            "start_event": str(row.get("start_event") or "start"), "end_event": str(row.get("end_event") or "end"), "boundary_kind": bkind, "unit": "ns",
            "capture_uri": contracts.sanitize_public_capture_uri(str(row.get("capture_uri") or ""), raw_sha256=raw_sha), "clock_operator": clock_op,},
        "input_digest": str(row.get("input_digest") or raw_sha), "stack_digest": eff_stack_digest, "implementation": str(row.get("implementation") or "whitebox_spine"),
        "cohort": {"level": level, "cohort_name": str(row.get("cohort_name") or "onboarding_cliff"), "sku": sku, "phase": str(row.get("phase") or "decode"), "mode": str(row.get("mode") or "eager"), "shape_regime": str(row.get("regime_tag") or "cliff"), "parallel_topology": eff_topo},
        "measured_ns": meas_ns, "payload": payload, **{k: row[k] for k in ("is_counterfactual", "has_matched_capture", "block_capture_present", "rung_arm_a_measured_ns", "rung_arm_b_measured_ns") if k in row}}
    return multilevel.parse_gate_case(compact_doc)
def _verify_optional_capture_files(cases: Sequence[GateCase], capture_root: Path | None, require_capture_files: bool, raw_by_id: Mapping[str, _Document] | tuple[()] = ()) -> bool:
    if capture_root is None:
        _require(not require_capture_files, "capture_file_missing:capture_root_not_provided")
        return False
    root, raw_map = Path(capture_root), (dict(raw_by_id) if raw_by_id else {})
    _require(bool(root.is_dir()), f"capture_file_missing:{root.name}")
    for c in cases:
        sha, cand = c.boundary.raw_sha256.lower(), root / f"{c.boundary.raw_sha256.lower()}.json"
        if not cand.is_file():
            raise ModelingError(f"capture_file_missing:{c.case_id}:{sha[:contracts.SHORT_DIGEST_LEN]}")
        raw_bytes = cand.read_bytes()
        _require(hashlib.sha256(raw_bytes).hexdigest().lower() == sha, f"capture_file_sha256_mismatch:{c.case_id}")
        src = raw_map.get(c.case_id, {})
        if (id_err := contracts.verify_capture_file_identity(raw_bytes, cid=c.case_id, sku=c.cohort.sku, split=c.split, level=c.level, measured_ns=c.measured_ns,
            measured_p99_ns=None, clock_operator=c.boundary.clock_operator,
            stack_revision=str(src.get(contracts.OBSERVATION_REVISION_FIELD) or ""), cann_toolkit=str(src.get("cann_toolkit") or ""),)):
            raise ModelingError(id_err)
    return True

def score_sealed_gate_cases(rows: Sequence[_Document], *, sku: str, runner: EvaluationRunner | None = None,
    threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT, atol_ns: int = contracts.DEFAULT_PHYSICAL_ATOL_NS,
    clock_operator: str = contracts.DEFAULT_CLOCK_OPERATOR, primitive_table: PrimitiveTable | None = None,
    profile_override: ResolvedSkuProfile | None = None, external_train_roots: Sequence[str] = (),
    manifest_lineage_edges: Sequence[_DocumentValue] = (), fits_manifest: FrozenFitManifest | _Document | str | Path | None = None,
    expected_points: Sequence[_Document] = (), expected_train_points: Sequence[_Document] = (),
    expected_point_ids: Sequence[str] = (), expected_levels: Mapping[str, str] | None = None, expected_family: str = "", require_disjoint_level_roots: bool = True,
    capture_root: str | Path | None = None, require_capture_files: bool = False,) -> _DocumentDict:
    """Score sealed silicon observations via real ``multilevel_gate.evaluate`` and ``WhiteboxSpineRunner``."""
    cap_pct = contracts.validate_strict_threshold_pct(threshold_pct)
    eff_atol = contracts.validate_strict_atol_ns(atol_ns)
    planned_heldout = set(expected_point_ids) | {str(p["point_id"]) for p in expected_points}
    planned_train = {str(p["point_id"]) for p in expected_train_points}
    score_context: _DocumentDict = {"sku": sku, "threshold_pct": cap_pct, "atol_ns": eff_atol}
    plan_by_id = {str(p["point_id"]): p for p in (*expected_train_points, *expected_points) if isinstance(p, Mapping) and p.get("point_id")}
    cases = [_row_to_gate_case(r, sku=sku, idx=i, plan_pt=plan_by_id.get(str(r.get("case_id") or r.get("point_id") or "")), default_clock_operator=clock_operator) for i, r in enumerate(rows)]
    if not cases:
        return {"ok": False, "status": "insufficient_evidence", **score_context, "capture_files_verified": False, "fits_sha256": "", "lineage": {},
            "missing_plan_points": sorted(planned_heldout), "missing_train_points": sorted(planned_train), "over_budget_points": [],
            "failing_cases": [], "heldout_summary": None, "train_summary": None, "residuals": [],}
    for c in cases:
        if expected_levels and c.case_id in expected_levels and c.level != expected_levels[c.case_id]:
            raise ModelingError(f"observation_plan_level_mismatch:{c.case_id}:expected={expected_levels[c.case_id]}:got={c.level}")
    lineage_summary = validate_disjoint_lineage(cases, external_train_roots=external_train_roots, require_disjoint_level_roots=require_disjoint_level_roots)
    m_edges = contracts.parse_lineage_edges(manifest_lineage_edges)
    if m_edges:
        lineage_summary["lineage_edges"] = [[p, c] for p, c in m_edges]
    manifest = multilevel.Manifest(f"onboarding-{contracts.sanitize_public_alias(sku, 'sku')}", "mindie-multilevel-manifest/1", tuple(cases), lineage_edges=m_edges, strict_three_level_blind=require_disjoint_level_roots)
    fits, fits_sha = contracts.load_frozen_fit_manifest(fits_manifest, default_fit_id=f"onboarding-fits-{contracts.sanitize_public_alias(sku, 'sku')}")
    multilevel.validate_lineage(manifest, fits)
    raw_by_id = {str(r.get("case_id") or r.get("point_id") or f"obs-{i}"): r for i, r in enumerate(rows)}
    cap_verified = _verify_optional_capture_files(cases, Path(capture_root) if capture_root is not None else None, require_capture_files, raw_by_id)
    active_runner = runner if runner is not None else WhiteboxSpineRunner(clock_operator=clock_operator, primitive_table=primitive_table, profile_override=profile_override)
    case_by_id = {c.case_id: c for c in cases}
    diag_by_id: dict[str, _DocumentDict] = {}

    class _TapRunner:
        def _run(self, run: Callable[[GateCase], EngineInterval], c: GateCase) -> EngineInterval:
            iv = run(c)
            d = dict(iv.diagnostics)
            families = d.get("executed_op_families")
            if expected_family and contracts._is_list_or_tuple(families) and families and expected_family not in families:
                raise ModelingError(f"operator_family_replay_mismatch:{c.case_id}:expected={expected_family}:executed={list(families)}")
            diag_by_id[c.case_id] = d
            return iv
        def run_l1(self, case: GateCase) -> EngineInterval:
            return self._run(active_runner.run_l1, case)
        def run_l2(self, case: GateCase) -> EngineInterval:
            return self._run(active_runner.run_l2, case)
        def run_l3(self, case: GateCase) -> EngineInterval:
            return self._run(active_runner.run_l3, case)
    eval_rows = list(evaluate_multilevel(manifest, fits, _TapRunner(), target_split="all"))
    residuals: list[_DocumentDict] = []
    failing, over_budget, held_apes, train_apes, provenance_mismatches = [], [], [], [], []
    covered_heldout_ids: set[str] = set()
    covered_train_ids: set[str] = set()
    for rec in eval_rows:
        src, d, gc = raw_by_id.get(rec.case_id, {}), diag_by_id.get(rec.case_id, {}), case_by_id[rec.case_id]
        eff_clock = str(rec.clock_operator)
        _require(eff_clock in contracts.VALID_CLOCK_OPERATORS, f"clock_operator_invalid:{rec.case_id}:{eff_clock}")
        if d.get("clock_operator") and str(d["clock_operator"]) != eff_clock:
            raise ModelingError(f"whitebox_clock_operator_mismatch:{rec.case_id}:expected={eff_clock}:got={d['clock_operator']}")
        is_delta = gc.boundary.boundary_kind == "paired_rung_delta"
        pred_ns = int(rec.predicted_ns)
        if not is_delta and rec.status in {"ok", "debug_only", "near_zero_delta"} and pred_ns <= 0:
            raise ModelingError(f"whitebox_selected_clock_missing:{rec.case_id}:{eff_clock}")
        meas_ns = int(rec.measured_ns)
        if (is_delta and meas_ns != 0) or (not is_delta and meas_ns > 0 and pred_ns > 0):
            ape = round(abs(pred_ns - meas_ns) / float(abs(meas_ns)) * contracts.PERCENT_SCALE, contracts.DISPLAY_ROUND_DIGITS)
        else:
            ape = 0.0 if is_delta and pred_ns == 0 else contracts.PERCENT_SCALE
        over = contracts.exceeds_physical_tolerance(pred_ns, meas_ns, threshold_pct=cap_pct, atol_ns=eff_atol, allow_signed=is_delta) if rec.status == "ok" else False
        prov_reason = contracts.observation_revision_mismatch(src)
        residuals.append({"case_id": rec.case_id, "level": rec.level, "split": gc.split, "sku": sku, "boundary_kind": gc.boundary.boundary_kind,
            "status": "provenance_mismatch" if prov_reason else rec.status, "excluded_reason": prov_reason or rec.excluded_reason,
            "measured_ns": meas_ns, "measured_p99_ns": contracts._as_int(src["measured_p99_ns"]) if src.get("measured_p99_ns") else None,
            "predicted_ns": pred_ns, "ape_pct": ape, "over_budget": over, "clock_operator": eff_clock,
            "engine_receipt": str(rec.engine_receipt or ""), "program_dag_sha256": str(d.get("program_dag_sha256") or ""),
            "executed_op_families": list(contracts._wire_items(d.get("executed_op_families") or ())), "executed_op_ids": list(contracts._wire_items(d.get("executed_op_ids") or ())),
            "raw_sha256": gc.boundary.raw_sha256, "acquisition_root": gc.boundary.acquisition_uid,
            "run_uid": gc.boundary.run_uid, "parent_digests": list(gc.boundary.parent_digests),
            "capture_uri": contracts.sanitize_public_capture_uri(str(src.get("capture_uri") or gc.boundary.capture_uri), raw_sha256=gc.boundary.raw_sha256),
            "implementation": str(src.get("implementation") or "whitebox_spine"), "target_family": str(src.get("target_family") or expected_family),
            "operator_id": str(src.get("operator_id") or ""), "upstream_abi": str(src.get("upstream_abi") or ""),})
        if prov_reason:
            provenance_mismatches.append(rec.case_id)
            failing.append(rec.case_id)
        if rec.status != "ok":
            continue
        if gc.split == "heldout":
            covered_heldout_ids.add(rec.case_id)
            held_apes.append(ape)
            if over:
                over_budget.append(rec.case_id)
                if rec.case_id not in failing:
                    failing.append(rec.case_id)
        else:
            covered_train_ids.add(rec.case_id)
            train_apes.append(ape)
    miss_ho = sorted(planned_heldout - covered_heldout_ids)
    miss_tr = sorted(planned_train - covered_train_ids)

    def _summ(apes: list[float]) -> _DocumentDict | None:
        if not apes:
            return None
        s = sorted(apes)
        return {"count": len(s), "max_ape_pct": s[-1], "p90_ape_pct": s[min(len(s) - 1, int(len(s) * _P90_QUANTILE))], "median_ape_pct": s[len(s) // 2]}
    ok = not miss_ho and not miss_tr and not failing and not provenance_mismatches and bool(held_apes)
    out: _DocumentDict = {"ok": ok, "status": "insufficient_evidence" if (miss_ho or miss_tr or not held_apes) else ("pass" if ok else "fail"),
        **score_context, "capture_files_verified": cap_verified, "fits_sha256": fits_sha, "lineage": lineage_summary, "missing_plan_points": miss_ho,
        "missing_train_points": miss_tr, "over_budget_points": sorted(over_budget), "provenance_mismatches": sorted(provenance_mismatches),
        "failing_cases": sorted(failing), "heldout_summary": _summ(held_apes), "train_summary": _summ(train_apes), "residuals": residuals,}
    contracts.assert_sanitized_payload(out, field_name="sealed_gate_score")
    return out
