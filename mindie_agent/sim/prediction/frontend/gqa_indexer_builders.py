# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble sparse GQA index preparation and selection graphs."""
from __future__ import annotations

import math
from collections.abc import Mapping, MutableSequence, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.attention_common import local_kv_heads
from mindie_agent.sim.catalog.cache import completed_rows
from mindie_agent.sim.catalog.context_parallel import cp_interleave, dcp_indexer_sharded
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PackedProjectionSlice,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    MemoryAccessDeclaration,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gqa_indexer_geometry import (
    _index_view_work,
    _is_block_msa_indexer,
    _is_qsa_pooled_indexer,
    _is_region_csa_indexer,
)
from mindie_agent.sim.prediction.frontend.gqa_indexer_scores import (
    build_index_score_and_topk_logical,
)
from mindie_agent.sim.prediction.frontend.index_cache_builders import (
    _is_arch22_target,
    emit_index_cache_write_logical,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.parallel import GlobalRank
from mindie_agent.sim.schema.parallel import ParallelSpec as ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.prefix_reads import PrefixReadPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

DEFAULT_KV_BLOCK_SIZE: int = 128
SINGLE_INDEX_KV_HEAD = 1
_UNQUANTIZED_INDEX_DTYPES: frozenset[str] = frozenset({"bf16", "bfloat16", "fp16", "float16"})
_REGION_SCORE_NATIVE_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp8_e4m3"})
_DTYPE_ALIASES: dict[str, str] = {"bfloat16": "bf16", "float16": "fp16", "fp8": "fp8_e4m3"}


@dataclass(frozen=True, slots=True)
class LogicalGqaIndexerResult:
    """Typed return bundle of ``lower_gqa_indexer_logical``."""

    prep_nodes: tuple[LogicalOpNode, ...]
    store_nodes: tuple[LogicalOpNode, ...]
    pcp_nodes: tuple[LogicalOpNode, ...]
    tail_nodes: tuple[LogicalOpNode, ...]
    eff_topk: int
    sel_topk: int
    block_size: int
    index_store_id: str | None
    topk_id: str | None
    candidate_id: str | None
    scores_anchor: str | None
    fused_flag: bool
    idx_heads: int
    idx_dim: int
    idx_ratio: int
    row_bytes: float
    rows_by_view: tuple[int, ...]
    user_pinned_idx: bool
    region_dtype: str | None
    region_scale_dtype: str | None
    native_region_supported: bool
    global_idx_rows: int
    prefix_plans: Mapping[str, PrefixReadPlan | None]


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _canonical_dtype(raw: str | None, default: str = "bf16") -> str:
    token = str(raw or "").strip().lower()
    if not token:
        return default
    return _DTYPE_ALIASES.get(token, token)


def _resolve_stage_rank(
    machine: Hardware | None, physical_rank: int | None,
    stage: int | None, parallel: ParallelSpec | None,
) -> int | None:
    """Map a replica and lane to the same lane on the requested stage."""
    if stage is None or parallel is None:
        return physical_rank
    if not 0 <= stage < parallel.pp:
        raise ModelingError(f"placement_coordinate_unknown:stage:{stage}")
    if machine is None:
        return physical_rank
    placement = machine.validate_placement(parallel)
    if physical_rank is None:
        return placement.coord_for(0, stage, 0).global_rank
    source = placement.coord_for_physical_rank(GlobalRank(physical_rank))
    return placement.coord_for(source.replica, stage, source.local_rank).global_rank


def _target_device_for_rank(
    machine: Hardware | Device | None, physical_rank: int | None, *,
    stage: int | None = None, parallel: ParallelSpec | None = None,
) -> Hardware | Device | None:
    """Resolve the physical die for ``(physical_rank, stage)`` on heterogeneous multi-die machines."""
    placement_hw = None if isinstance(machine, Device) else machine
    resolved_rank = _resolve_stage_rank(placement_hw, physical_rank, stage, parallel)
    if placement_hw is None or resolved_rank is None:
        return machine
    for die in placement_hw.dies:
        if die.rank == resolved_rank:
            return die
    raise ModelingError(f"hardware_placement_unknown:{resolved_rank}")


def _machine_supports_fp8(runtime: Software | None, machine: Hardware | Device | None) -> bool:
    """True unless target is Arch22 (A2/A3) or declares a ComputeArchSpec without native FP8."""
    if _is_arch22_target(runtime, machine):
        return False
    if isinstance(machine, Device):
        compute_arch = machine.compute_arch
    elif machine is not None and machine.dies:
        compute_arch = machine.dies[0].compute_arch
    else:
        compute_arch = None
    if compute_arch is not None and compute_arch.has_native_modes():
        return bool(compute_arch.supports_native("matrix", "fp8_e4m3"))
    return True


def _region_csa_precision(quant: QuantSpec, runtime: Software | None, machine: Hardware | Device | None) -> tuple[str, str]:
    """Resolve ``(cache_dtype, scale_dtype)`` for Step-5 region-CSA indexers."""
    if _machine_supports_fp8(runtime, machine):
        return "fp8_e4m3", "none"
    raw_dtype = quant.index_dtype.strip().lower()
    raw_scale = str(((quant.index_scale_dtype if quant is not None else "") if quant is not None else "") or "").strip().lower()
    eff_dtype = _DTYPE_ALIASES.get(raw_dtype, raw_dtype)
    dtype_bytes(eff_dtype)
    if eff_dtype in _UNQUANTIZED_INDEX_DTYPES:
        eff_scale = "none"
    elif raw_scale:
        eff_scale = raw_scale
    else:
        eff_scale = "fp32"
    return eff_dtype, eff_scale


def _build_index_proj_logical(
    *, op_id: str, dep: str, stage: int, layer: int, requests: tuple[str, ...],
    phase: str, m: int, n: int, k: int, quant: QuantSpec, category: str,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
) -> LogicalOpNode:
    act_dt, w_dt, out_dt, comp_dt, q_c, exec_c = resolve_quant_matmul_contracts_logical(quant, category, m, n, k)
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_val = ssa.input("x", (m, k), act_dt, producer=NodeId(dep))
    ssa.matmul(
        x_val, weight_shape=(n, k), transpose_b=True,
        output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt),
        compute_dtype=Slot.of(comp_dt), name=op_id,
    )
    (emitted,) = ssa.emit_logical_nodes()
    return replace(
        emitted,
        semantic_kind="index_projection",
        data_deps=(dep,),
        ports=ports,
        quant=q_c,
        execution=replace(exec_c, lowering=replace(exec_c.lowering, semantic_family=Slot.of(OpFamilyId("index_projection")))),
    )


def _emit_index_store_logical(
    *, prefix: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, rows: int, completed_rows: int | None = None,
    views: Sequence[RequestView] | None = None, row_bytes: float, idx_dim: int,
    idx_kv_heads: int = 1, cache_dtype: str | None = None, scale_dtype: str | None = None,
    plan: LayerPlan | None, model: ModelSpec, quant: QuantSpec,
    runtime: Software | None, machine: Hardware | Device | None,
) -> tuple[LogicalOpNode, ...]:
    if not is_raw_eager(runtime):
        return emit_index_cache_write_logical(
            op_id=prefix + ".index_store", prefix=prefix, deps=deps, stage=stage, layer=layer,
            requests=requests, phase=phase, rows=rows, completed_rows=completed_rows, views=views,
            dim=idx_dim, index_dim=idx_dim, heads=idx_kv_heads, cache_dtype=cache_dtype,
            scale_dtype=scale_dtype, row_bytes=row_bytes, plan=plan, model=model, quant=quant,
            runtime=runtime, machine=machine,
        )
    if plan is not None and not ((plan.owns_index_k if plan is not None else False) or (plan.indexer if plan is not None else False)):
        return ()
    fallback_rows = max(0, int(rows if completed_rows is None else completed_rows))
    eff_row_bytes = max(1, int(round(row_bytes)))
    dt = parse_dtype_code(canonical_format(cache_dtype or quant.index_dtype))
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_val = ssa.input("x", (max(1, fallback_rows), eff_row_bytes), dt)
    ssa.cache_store(
        x_val, kind="cache_store", cache_kind=Slot.of("index_store"),
        row_bytes=Slot.of(eff_row_bytes), name=prefix + ".index_store",
    )
    (emitted,) = ssa.emit_logical_nodes()
    return (replace(
        emitted,
        data_deps=deps,
        ports=EMPTY_OP_PORT_CONTRACT,
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                cache_kind=Slot.of("index_store"), cache_visible=Slot.of(True),
                valid_store_rows=Slot.of(fallback_rows),
            ),
            memory=OpMemoryContract(
                cache_row_bytes=Slot.of(float(eff_row_bytes)),
                memory_accesses=(MemoryAccessDeclaration("index_store", "write", fallback_rows * eff_row_bytes, residency=Slot.of("cache")),),
            ),
        ),
    ),)


def _region_csa_prep_logical(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    padded_tokens: int, idx_heads: int, idx_dim: int, local_k_heads: int,
    idx_wq: LogicalOpNode, idx_wk: LogicalOpNode, model: ModelSpec, quant: QuantSpec,
    mode: str, region_dtype: str = "fp8_e4m3",
) -> tuple[tuple[LogicalOpNode, ...], str, str, tuple[str, ...]]:
    """Emit pure SSA Step-5 region CSA Z/weight projections, Q/K norms, RoPE, and query quant/cast."""
    act_dtype = model.activation_dtype
    act_dt = parse_dtype_code(canonical_format(act_dtype))
    act_fmt = op_enums.parse_numeric_format(act_dtype)
    idx_wz = _build_index_proj_logical(
        op_id=prefix + ".index_wz", dep=deps, stage=stage, layer=plan.index, requests=requests,
        phase=mode, m=padded_tokens, n=local_k_heads * idx_dim, k=model.hidden_size,
        quant=quant, category="indexer",
    )
    idx_weights = _build_index_proj_logical(
        op_id=prefix + ".index_weights", dep=deps, stage=stage, layer=plan.index, requests=requests,
        phase=mode, m=padded_tokens, n=idx_heads, k=model.hidden_size,
        quant=quant, category="indexer.weights",
    )
    ssa = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
    w_in = ssa.input("x", (padded_tokens, idx_heads), act_dt, producer=NodeId(idx_weights.op_id))
    (w_fp32_val,) = ssa.native_vector(
        ((PortName("x"), w_in),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP32),
        name=prefix + ".index_weights_fp32",
    )
    q_in = ssa.input("x", (padded_tokens, idx_heads, idx_dim), act_dt, producer=NodeId(idx_wq.op_id))
    (q_norm_val,) = ssa.native_vector(
        ((PortName("x"), q_in),), family=OpFamilyId("rmsnorm"), output_dtype=Slot.of(act_dt),
        name=prefix + ".index_q_norm",
    )
    k_in = ssa.input("x", (padded_tokens, local_k_heads, idx_dim), act_dt, producer=NodeId(idx_wk.op_id))
    (k_norm_val,) = ssa.native_vector(
        ((PortName("x"), k_in),), family=OpFamilyId("layernorm"), output_dtype=Slot.of(act_dt),
        name=prefix + ".index_k_norm",
    )
    (qk_rope_val,) = ssa.native_vector(
        ((PortName("q"), q_norm_val), (PortName("k"), k_norm_val)), family=OpFamilyId("rotary"),
        output_dtype=Slot.of(act_dt),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(act_dt), Slot.of((padded_tokens, idx_heads + local_k_heads, idx_dim))),
        ))),
        name=prefix + ".index_qk_rope",
    )
    eff_region_dt = _canonical_dtype(region_dtype, default=_canonical_dtype(act_dtype))
    has_convert = eff_region_dt != _canonical_dtype(act_dtype)
    q_conv_id = ""
    if has_convert:
        is_quant = eff_region_dt not in _UNQUANTIZED_INDEX_DTYPES
        reg_dt = parse_dtype_code(canonical_format(eff_region_dt))
        conv_in = ssa.input("x", (padded_tokens, idx_heads, idx_dim), act_dt, producer=NodeId(qk_rope_val.producer))
        (q_conv_val,) = ssa.native_vector(
            ((PortName("x"), conv_in),), family=OpFamilyId("quantize" if is_quant else "cast"),
            output_dtype=Slot.of(reg_dt), name=prefix + (".index_q_quant" if is_quant else ".index_q_cast"),
        )
        q_conv_id = q_conv_val.producer
    emitted = ssa.emit_logical_nodes()
    patched: list[LogicalOpNode] = [idx_wq, idx_wk, idx_wz, idx_weights]
    for node in emitted:
        if node.op_id == w_fp32_val.producer:
            patched.append(replace(
                node, data_deps=(idx_weights.op_id,), ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=Slot.of(act_fmt), output_format=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
            ))
        elif node.op_id == q_norm_val.producer:
            patched.append(replace(
                node, data_deps=(idx_wq.op_id,), ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=Slot.of(act_fmt), output_format=Slot.of(act_fmt)),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rmsnorm")))),
            ))
        elif node.op_id == k_norm_val.producer:
            patched.append(replace(
                node, data_deps=(idx_wk.op_id,), ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=Slot.of(act_fmt), output_format=Slot.of(act_fmt)),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("layernorm")))),
            ))
        elif node.op_id == qk_rope_val.producer:
            patched.append(replace(
                node, data_deps=(q_norm_val.producer, k_norm_val.producer), ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=Slot.of(act_fmt), output_format=Slot.of(act_fmt)),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rotary")))),
            ))
        else:
            fam_id = OpFamilyId(node.semantic_kind)
            patched.append(replace(
                node, data_deps=(qk_rope_val.producer,), ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(
                    input_format=Slot.of(act_fmt),
                    output_format=Slot.of(op_enums.parse_numeric_format(eff_region_dt)),
                ),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(fam_id))),
            ))
    q_ready_id = q_conv_id if has_convert else qk_rope_val.producer
    return tuple(patched), q_ready_id, w_fp32_val.producer, (qk_rope_val.producer, idx_wz.op_id)


def _index_cache_inputs_logical(
    prefix: str, deps: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    padded_tokens: int, idx_heads: int, idx_dim: int, model: ModelSpec, quant: QuantSpec,
    mode: str, valid: int, new_idx_rows: int, row_bytes: float, runtime: Software | None,
    machine: Hardware | Device | None, pcp_prefill: bool, views: Sequence[RequestView],
    idx_ratio: int, parallel: ParallelSpec, *, local_idx_kv_heads: int = 1,
    region_dtype: str | None = None, region_scale_dtype: str | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str, str | None, tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...], str | None, str, int]:
    local_k_heads = max(1, int(local_idx_kv_heads))
    is_qsa = _is_qsa_pooled_indexer(plan)
    q_width, k_width = idx_heads * idx_dim, local_k_heads * idx_dim
    qk_width = q_width + k_width
    qk_ports = (
        OpPortContract(packed_projection_slices=(
            PackedProjectionSlice(PortName("q"), IntSpan(0, padded_tokens), IntSpan(0, q_width)),
            PackedProjectionSlice(PortName("k"), IntSpan(0, padded_tokens), IntSpan(q_width, qk_width)),
        ))
        if is_qsa else EMPTY_OP_PORT_CONTRACT
    )
    idx_wq = _build_index_proj_logical(
        op_id=prefix + ".index_wq", dep=deps, stage=stage, layer=plan.index, requests=requests,
        phase=mode, m=padded_tokens, n=qk_width if is_qsa else q_width, k=model.hidden_size,
        quant=quant, category="indexer", ports=qk_ports,
    )
    is_region = _is_region_csa_indexer(plan)
    if is_qsa:
        prep_nodes: tuple[LogicalOpNode, ...] = (idx_wq,)
        q_ready_id, weights_ready_id, k_ready_id = idx_wq.op_id, None, idx_wq.op_id
        store_deps: tuple[str, ...] = (k_ready_id,)
        store_cache_dtype = store_scale_dtype = None
    else:
        idx_wk = _build_index_proj_logical(
            op_id=prefix + ".index_wk", dep=deps, stage=stage, layer=plan.index, requests=requests,
            phase=mode, m=padded_tokens, n=local_k_heads * idx_dim, k=model.hidden_size,
            quant=quant, category="indexer",
        )
        if is_region:
            eff_region_dt, eff_region_scale = (
                (region_dtype, region_scale_dtype)
                if (region_dtype is not None and region_scale_dtype is not None)
                else _region_csa_precision(quant, runtime, machine)
            )
            prep_nodes, q_ready_id, weights_ready_id, store_deps = _region_csa_prep_logical(
                prefix=prefix, deps=deps, stage=stage, plan=plan, requests=requests,
                padded_tokens=padded_tokens, idx_heads=idx_heads, idx_dim=idx_dim,
                local_k_heads=local_k_heads, idx_wq=idx_wq, idx_wk=idx_wk,
                model=model, quant=quant, mode=mode, region_dtype=eff_region_dt,
            )
            k_ready_id = store_deps[0]
            store_cache_dtype, store_scale_dtype = eff_region_dt, eff_region_scale
        else:
            prep_nodes = (idx_wq, idx_wk)
            q_ready_id, weights_ready_id, k_ready_id = idx_wq.op_id, None, idx_wk.op_id
            store_deps = (k_ready_id,)
            store_cache_dtype = store_scale_dtype = None
    store_nodes = _emit_index_store_logical(
        prefix=prefix, deps=store_deps, stage=stage, layer=plan.index, requests=requests,
        phase=mode, rows=valid, completed_rows=new_idx_rows, views=views, row_bytes=row_bytes,
        idx_dim=idx_dim, idx_kv_heads=local_k_heads, cache_dtype=store_cache_dtype,
        scale_dtype=store_scale_dtype, plan=plan, model=model, quant=quant,
        runtime=runtime, machine=machine,
    )
    idx_store_id = store_nodes[-1].op_id if store_nodes else None
    pcp_nodes: tuple[LogicalOpNode, ...] = ()
    idx_ready = idx_store_id or k_ready_id
    global_idx_rows = 0
    if pcp_prefill:
        if plan.index_kpool > 1:
            global_idx_rows = sum(
                (v.context + (v.global_q_len or v.q_len)) // plan.index_kpool - v.context // plan.index_kpool
                for v in views if v.phase == "prefill"
            )
        else:
            global_idx_rows = sum(
                completed_rows(v.context + (v.global_q_len or v.q_len), idx_ratio) - completed_rows(v.context, idx_ratio)
                for v in views if v.phase == "prefill"
            )
        wire_dt_str = (
            store_nodes[-1].logical_outputs[0].dtype.value
            if store_nodes and store_nodes[-1].logical_outputs
            else store_cache_dtype or quant.index_dtype
        )
        wire_dt = parse_dtype_code(canonical_format(wire_dt_str))
        wire_shape = (max(1, global_idx_rows), idx_dim)
        wire_bytes = round(math.prod(wire_shape) * dtype_bytes(wire_dt.value))
        pcp_size = max(1, int(parallel.pcp or 1))
        idx_gather = LogicalOpNode(
            op_id=prefix + ".pcp_index_gather", semantic_kind="allgather",
            layer_idx=plan.index, role=_logical_role(mode),
            logical_inputs=(TensorSpec("x", wire_shape, wire_dt, wire_bytes),),
            logical_outputs=(TensorSpec("output", wire_shape, wire_dt, wire_bytes),),
            data_deps=(idx_ready,), control_deps=(), quant_role="collective",
            semantics=Slot.of(CollectiveSemantics(
                collective_kind="allgather", comm_domain="pcp",
                ordered_group_ranks=tuple(range(pcp_size)),
            )),
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName("pcp")), comm_axis=Slot.of(AxisName("pcp")),
            ),
            stage=stage, requests=requests,
        )
        pcp_nodes = (idx_gather,)
        idx_ready = idx_gather.op_id
    return prep_nodes, q_ready_id, weights_ready_id, store_nodes, pcp_nodes, idx_store_id, idx_ready, global_idx_rows


def lower_gqa_indexer_logical(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    deps: str, model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec,
    mode: str, padded_tokens: int, valid: int, pcp_prefill: bool,
    runtime: Software | None = None, topk_ids: Mapping[int, str] | None = None,
    index_cache_ids: Mapping[int, str] | None = None,
    machine: Hardware | Device | None = None, physical_rank: int | None = None,
    declare_structure_group: bool = False,
) -> LogicalGqaIndexerResult:
    """Lower GQA sparse indexer into pure SSA ``LogicalOpNode``s."""
    plans = model.layer_plans
    idx_raw, sel_raw = int(plan.index_k_owner_layer_id), int(plan.topk_owner_layer_id)
    if plan.indexer:
        idx_owner = sel_owner = plan.index
    else:
        idx_owner = idx_raw if 0 <= idx_raw < plan.index else -1
        sel_owner = (
            sel_raw
            if 0 <= sel_raw < min(plan.index, len(plans))
            and (plans[sel_raw].indexer or plans[sel_raw].owns_topk)
            else idx_owner
        )
    has_indexer = bool(plan.indexer or plan.owns_topk or idx_owner >= 0 or sel_owner >= 0)
    eff_topk = int(plan.index_topk) if has_indexer else 0
    index_store_id = candidate_id = scores_anchor = None
    topk_id = (topk_ids or {}).get(sel_owner) if sel_owner >= 0 else None
    idx_ratio = max(1, int(plan.compress_ratio or 1), int(plan.index_kpool or 1))
    cand_topk = int((plan.candidate_topk_blocks if plan is not None else 0) or 0)
    if _is_block_msa_indexer(plan) and cand_topk > 0:
        sel_topk = cand_topk
    else:
        sel_topk = max(1, eff_topk // idx_ratio) if idx_ratio > 1 else eff_topk
    block_size = max(1, int((runtime.kv_block_size if runtime is not None else DEFAULT_KV_BLOCK_SIZE) or DEFAULT_KV_BLOCK_SIZE))
    user_pinned_idx = (
        is_caller_pinned_binding(runtime, "families", "indexer")
        or is_caller_pinned_binding(runtime, "recipes", "index_scores")
    )
    requests = tuple(view.request_id for view in views)
    if eff_topk > 0 and (plan.indexer or plan.owns_index_k or plan.owns_topk):
        tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
        if _is_region_csa_indexer(plan):
            attn_local_kv = local_kv_heads(max(1, int((plan.num_kv_heads if plan is not None else 1) or 1)), tp)
            if attn_local_kv != 1:
                raise ModelingError(
                    f"step5_region_csa_requires_single_local_kv_head:"
                    f"num_kv_heads={plan.num_kv_heads}:tp={tp}:local={attn_local_kv}"
                )
        local_idx_kv_heads = local_kv_heads(max(1, SINGLE_INDEX_KV_HEAD), tp)
        eff_dcp = (
            max(1, int((parallel.cp if parallel is not None else 1) or 1))
            if dcp_indexer_sharded(model, Slot.of(runtime) if runtime is not None else EMPTY_SLOT) else 1
        )
        target_hw = _target_device_for_rank(machine, physical_rank, stage=stage, parallel=parallel)
        is_region = _is_region_csa_indexer(plan)
        region_dtype, region_scale_dtype = _region_csa_precision(quant, runtime, target_hw) if is_region else (None, None)
        native_region_supported = (
            _machine_supports_fp8(runtime, target_hw) and region_dtype in _REGION_SCORE_NATIVE_DTYPES
        ) if is_region else False
        work = _index_view_work(
            model, plan, views, idx_ratio, valid, block_size,
            local_idx_kv_heads=local_idx_kv_heads, parallel=parallel, eff_dcp=eff_dcp,
            tp=tp, runtime=runtime, region_dtype=region_dtype, region_scale_dtype=region_scale_dtype,
        )
        (row_bytes, idx_heads, idx_dim, new_idx_rows, rows_by_view,
         shared_idx_by_view, scored_rows, pairs_by_view) = work
        (prep_nodes, q_ready_id, weights_ready_id, store_nodes, pcp_nodes,
         idx_store_id, idx_ready, global_idx_rows) = _index_cache_inputs_logical(
            prefix, deps, stage, plan, requests, padded_tokens, idx_heads, idx_dim,
            model, quant, mode, valid, new_idx_rows, row_bytes, runtime, target_hw,
            pcp_prefill, views, idx_ratio, parallel, local_idx_kv_heads=local_idx_kv_heads,
            region_dtype=region_dtype, region_scale_dtype=region_scale_dtype,
        )
        tail_nodes, scores_anchor, topk_anchor, fused_flag, prefix_plans = build_index_score_and_topk_logical(
            prefix=prefix, plan=plan, views=views, stage=stage, requests=requests,
            quant=quant, mode=mode, valid=valid, padded_tokens=padded_tokens,
            idx_heads=idx_heads, idx_dim=idx_dim, row_bytes=row_bytes,
            rows_by_view=rows_by_view, shared_idx_by_view=shared_idx_by_view,
            scored_rows=scored_rows, idx_wq_id=q_ready_id, idx_weights_id=weights_ready_id,
            idx_ready=idx_ready, idx_ratio=idx_ratio, sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx, runtime=runtime, pairs_by_view=pairs_by_view,
            eff_dcp=eff_dcp,
            cp_stride=(cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT) if runtime is not None else block_size),
            region_dtype=region_dtype, native_region_supported=native_region_supported,
        )
        if _is_qsa_pooled_indexer(plan) and tail_nodes:
            score_node = tail_nodes[0]
            if score_node.semantic_kind == "indexer" and score_node.data_deps == (q_ready_id, idx_ready):
                idx_dt = Slot.of(DTypeCode(quant.index_dtype))
                key_rows = max(valid, new_idx_rows)
                qsa_call = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.LightningIndexer),
                    native_kinds=(cann_symbols.LightningIndexerV2,),
                    inputs=(
                        TensorGeometry(PortName("query"), idx_dt, Slot.of((padded_tokens, idx_heads, idx_dim))),
                        TensorGeometry(PortName("key"), idx_dt, Slot.of((key_rows, local_idx_kv_heads, idx_dim))),
                        TensorGeometry(PortName("weights"), idx_dt, Slot.of((padded_tokens, idx_heads))),
                    ),
                    outputs=(
                        TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((padded_tokens, sel_topk))),
                        TensorGeometry(PortName("sparse_values"), Slot.of(DTypeCode.FP32), Slot.of((padded_tokens, sel_topk))),
                    ),
                )
                tail_nodes = (
                    replace(score_node, execution=replace(
                        score_node.execution,
                        lowering=replace(score_node.execution.lowering, native_implementation=Slot.of(qsa_call)),
                    )),
                    *tail_nodes[1:],
                )
        elif _is_block_msa_indexer(plan) and fused_flag and tail_nodes:
            k_src = pcp_nodes[-1] if pcp_nodes else (store_nodes[-1] if store_nodes else None)
            if k_src is not None:
                idx_dt = Slot.of(DTypeCode(quant.index_dtype))
                k_shape = node_primary_shape(k_src)
                patched_tail: list[LogicalOpNode] = []
                for node in tail_nodes:
                    if node.execution.lowering.native_kind.present and node.execution.lowering.native_kind.value.value == cann_symbols.MsaIndexScore:
                        q_rows = node.execution.attention.physical_query_rows.value_or(padded_tokens)
                        out_dt = node.quant.output_dtype.value_or(DTypeCode.FP32)
                        msa_call = NativeCallDeclaration(
                            abi_id=Slot.of(cann_symbols.MsaIndexScore),
                            native_kinds=(cann_symbols.MsaIndexScore,),
                            inputs=(
                                TensorGeometry(PortName("q"), idx_dt, Slot.of((q_rows, idx_heads, idx_dim))),
                                TensorGeometry(PortName("k"), idx_dt, Slot.of(k_shape)),
                            ),
                            outputs=(
                                TensorGeometry(PortName("scores"), Slot.of(out_dt), Slot.of((idx_heads, q_rows, sel_topk))),
                            ),
                        )
                        node = replace(node, execution=replace(
                            node.execution,
                            lowering=replace(node.execution.lowering, native_implementation=Slot.of(msa_call)),
                        ))
                    patched_tail.append(node)
                tail_nodes = tuple(patched_tail)
        if declare_structure_group and (prep_nodes or store_nodes or pcp_nodes or tail_nodes):
            if scores_anchor is None or topk_anchor is None:
                raise ModelingError("gqa_indexer_missing_anchors")
            tail_list = list(tail_nodes)
            declare_gqa_indexer_group_logical(
                tail_list, prefix=prefix, plan=plan, parallel=parallel, model=model,
                quant=quant, views=views, padded_tokens=padded_tokens,
                idx_heads=idx_heads, idx_dim=idx_dim, sel_topk=sel_topk,
                idx_ratio=idx_ratio, scores_id=scores_anchor, topk_id=topk_anchor,
                fused_topk=fused_flag, region_dtype=region_dtype,
                region_scale_dtype=region_scale_dtype,
                native_region_supported=native_region_supported,
            )
            tail_nodes = tuple(tail_list)
        return LogicalGqaIndexerResult(
            prep_nodes=prep_nodes, store_nodes=store_nodes, pcp_nodes=pcp_nodes, tail_nodes=tail_nodes,
            eff_topk=eff_topk, sel_topk=sel_topk, block_size=block_size,
            index_store_id=idx_store_id, topk_id=topk_anchor, candidate_id=candidate_id,
            scores_anchor=scores_anchor, fused_flag=fused_flag,
            idx_heads=idx_heads, idx_dim=idx_dim, idx_ratio=idx_ratio, row_bytes=row_bytes,
            rows_by_view=tuple(rows_by_view), user_pinned_idx=user_pinned_idx,
            region_dtype=region_dtype, region_scale_dtype=region_scale_dtype,
            native_region_supported=native_region_supported, global_idx_rows=global_idx_rows,
            prefix_plans=prefix_plans,
        )
    if idx_owner >= 0:
        index_store_id = (index_cache_ids or {}).get(idx_owner)
    return LogicalGqaIndexerResult(
        prep_nodes=(), store_nodes=(), pcp_nodes=(), tail_nodes=(),
        eff_topk=eff_topk, sel_topk=sel_topk, block_size=block_size,
        index_store_id=index_store_id, topk_id=topk_id, candidate_id=candidate_id,
        scores_anchor=None, fused_flag=False, idx_heads=0, idx_dim=0, idx_ratio=idx_ratio,
        row_bytes=0.0, rows_by_view=(), user_pinned_idx=user_pinned_idx,
        region_dtype=None, region_scale_dtype=None, native_region_supported=False,
        global_idx_rows=0, prefix_plans={},
    )


def declare_gqa_indexer_group_logical(
    nodes: MutableSequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, parallel: ParallelSpec,
    model: ModelSpec, quant: QuantSpec, views: Sequence[RequestView], padded_tokens: int,
    idx_heads: int, idx_dim: int, sel_topk: int, idx_ratio: int, scores_id: str, topk_id: str,
    fused_topk: bool = False,
    region_dtype: str | None = None,
    region_scale_dtype: str | None = None,
    native_region_supported: bool = True,
) -> None:
    """Declare the GQA sparse indexer semantic subgraph directly on ``LogicalOpNode``s."""
    quantized = quant.index_dtype not in {"bf16", "fp16"}
    is_region = _is_region_csa_indexer(plan)
    if is_region:
        role, family = "pool_key_indexer", "pooled_indexer"
        native_kind = "IndexerRegionScore" if native_region_supported else "AnalyticalRegionScore"
    elif _is_block_msa_indexer(plan):
        role, family, native_kind = "lightning_indexer", "dsa", "MsaIndexScore"
    elif _is_qsa_pooled_indexer(plan):
        role, family, native_kind = "pool_key_indexer", "pooled_indexer", "LightningIndexerV2"
    elif int(plan.index_kpool or 1) > 1:
        role, family, native_kind = "pool_key_indexer", "pooled_indexer", "PoolKeyIndexer"
    elif quantized:
        role, family, native_kind = (
            "quant_lightning_indexer", "dsa", "VllmAscendQuantLightningIndexerV2")
    else:
        role, family, native_kind = "lightning_indexer", "dsa", "LightningIndexer"
    partition = tuple(
        {"query": v.q_len, "context": v.context, "kv_length": v.kv_len}
        for v in views
    )
    members = (scores_id,) if scores_id == topk_id else (scores_id, topk_id)
    single_op = fused_topk and scores_id == topk_id
    is_qsa = _is_qsa_pooled_indexer(plan)
    eff_query_dtype = (region_dtype or quant.index_dtype) if is_region else quant.index_dtype
    eff_scale_dtype = (
        region_scale_dtype
        if (is_region and region_scale_dtype is not None)
        else quant.index_scale_dtype
    )
    if is_region or is_qsa:
        eff_weight_dtype = "fp32"
    elif quant.index_dtype == "int8":
        eff_weight_dtype = "fp16"
    else:
        eff_weight_dtype = model.activation_dtype
    declare_group(
        nodes, key=prefix + "." + role, role=role, family=family,
        members=members, entries=(scores_id,), anchor=topk_id,
        block="attention",
        view=freeze_json(project_json({
            "tokens": sum(v.q_len for v in views), "physical_tokens": padded_tokens,
            "sequence_partition": partition, "compression_ratio": max(1, idx_ratio),
            "heads": idx_heads, "width": idx_dim, "topk": sel_topk,
            "query_dtype": eff_query_dtype,
            "weight_dtype": eff_weight_dtype,
            "cache_dtype": eff_query_dtype,
            "selection_output_dtype": "int32",
            "scale_dtype": eff_scale_dtype,
        })),
        implementation=freeze_json(project_json({
            "native_kind": native_kind,
            "conditions": {
                "cp": int(parallel.cp), "pcp": int(parallel.pcp),
                "candidate_filter": bool(plan.candidate_filter),
                "source_selection": "gqa_fused_score_topk" if fused_topk else "gqa_semantic_score_and_topk_projection",
                "timing_boundary": "fused_single_op" if single_op else "separate_declared_operators",
            },
        })),
        source=freeze_json(project_json({"kind": "semantic_builder",
                "module": __name__})),
        fusion_status="fused_single_op" if single_op else "unfused_decomposed",
        fusion_reason=(
            ("region_csa_single_op" if native_region_supported else "region_csa_analytical_arch22")
            if (single_op and is_region)
            else ("qsa_lightning_indexer_v2_fused_topk_then_pack" if fused_topk else "gqa_indexer_separate_score_and_topk")
        ),
        native_fusion_eligible=(single_op and (native_region_supported or not is_region)),
    )
