# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA head padding and slicing calls."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.ops import CUBE_TILE_ALIGN, compute_dtype_for
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MatrixProjectionGeometry,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import context_parallel_geometry as _cp_geo
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _logical_role
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.lowering import Builder, BuilderCoordinates
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import MlaHeadPaddingLayerSpec, MlaHeadPaddingSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')


_CALLER_ATTENTION_MLA_V1_PY = SourceRef('', '', 'vllm_ascend/attention/mla_v1.py', '')


FIA_ABSORBED_LATENT_DIM = 512


FIA_ABSORBED_ROPE_DIM = 64


IMPLEMENTATION = "ascend_mla_head_padding"


SOURCE = {
    "repository": _CALLER_ASCEND_CALLER_REPOSITORY.repository, "path": _CALLER_ATTENTION_MLA_V1_PY.relative_path,
    "sha256": "d808b7b41203cbcc4458b55b83f35d7db7152891fd87a49b4a1376eca1f64194",
    "lines": "846-849,973-979,1011-1162,1635-1712,1799-1808",
    "scope": "unquantized native prolog weights retained for local prefill; BF16 FIA decode",
    "identity": "retained_source; capture_binary_dispatch_not_proven",
}


def _heads(plan: LayerPlan, parallel: ParallelSpec | None) -> tuple[int, int]:
    if parallel is None and plan.num_heads > 0:
        raise AttributeError("'NoneType' object has no attribute 'tp'")
    if plan.num_heads <= 0 or parallel is None or plan.num_heads % parallel.tp:
        raise ModelingError("mla_head_padding_requires_integral_local_heads")
    logical = plan.num_heads // parallel.tp
    return logical, 1 << (logical - 1).bit_length()


def prepare_model(model: ModelSpec, runtime: Software) -> ModelSpec:
    lowerings = runtime.kernels.get("lowerings", {})
    if not isinstance(lowerings, Iterable):
        raise TypeError(f"argument of type '{type(lowerings).__name__}' is not iterable")
    if any(key in lowerings for key in ("mla_decode", "mla_prolog")):
        # This caller owns its native prolog and FIA padding. A separately
        # selected Triton kernel or SFA prolog has a different interface.
        raise ModelingError("mla_head_padding_conflicts_with_explicit_mla_implementation")
    expected_dtypes = ("bf16", "bf16")
    layer_specs: list[MlaHeadPaddingLayerSpec] = []
    for plan in model.layer_plans:
        if plan.attention != "mla":
            continue
        quant = projection_quant(model.quant.value, plan)
        if (plan.mla_variant != "latent_mla" or plan.cache_kind != "dense"
                or plan.index_topk or plan.window or plan.noncausal_attention
                or not plan.q_lora_rank or not plan.qk_rope_head_dim
                or runtime.parallel.cp != 1
                or model.activation_dtype != "bf16" or quant.kv_dtype != "bf16"
                or any(compute_dtype_for(quant, category) != expected_dtypes
                       for category in ("mla.q_a", "mla.q_b", "mla.kv_a", "mla_absorb"))):
            raise ModelingError("mla_head_padding_requires_native_bf16_dense_latent_domain")
        logical, physical = _heads(plan, runtime.parallel)
        capacity_basis = (
            "upper_bound_nd_parent_aliasing_unresolved" if logical == 1
            else "distinct_contiguous_weight_allocations"
        )
        layer_specs.append(MlaHeadPaddingLayerSpec(
            layer_index=plan.index,
            logical_heads=logical,
            physical_heads=physical,
            tp=runtime.parallel.tp,
            prepared_weight_policy="retain_original_prefill_weights",
            capacity_basis=capacity_basis,
        ))
    timing_boundary = "expanded_semantic_prolog_and_attention; no_native_fused_timing_claim"
    padding_spec = MlaHeadPaddingSpec(
        implementation=IMPLEMENTATION,
        layers=tuple(layer_specs),
        timing_boundary=timing_boundary,
        provenance=OpaqueProvenance.from_pairs(tuple(SOURCE.items())),
    )
    updated_cache_policy = replace(model.cache_policy, mla_head_padding=Slot.of(padding_spec))
    updated_coverage = model.coverage
    has_single_head = any(spec.logical_heads == 1 for spec in layer_specs)
    if has_single_head:
        # At one head, UK may alias its ND parent. If the checkpoint tensor
        # was NZ, format_cast creates a full ND parent retained by that view;
        # if already ND, no parent copy is needed. Keep simulation available
        # and declare the conservative storage bound until layout is explicit.
        updated_coverage = replace(
            model.coverage,
            status="partial",
            unmodeled_features=tuple(sorted(set(model.coverage.unmodeled_features) | {
                "prepared_weight_aliasing:single_head_original_kv_b_layout_unspecified",
            })),
        )
    return replace(
        model,
        coverage=updated_coverage,
        cache_policy=updated_cache_policy,
    )


@dataclass(frozen=True, slots=True)
class HeadPadding:
    logical_heads: int
    physical_heads: int
    tp: int


def contract(
    model: ModelSpec, plan: LayerPlan, views: Sequence[RequestView],
) -> HeadPadding | None:
    profile_slot = model.cache_policy.mla_head_padding
    if not profile_slot.present or not any(view.phase == "decode" for view in views):
        return None
    selected = profile_slot.value.layer_for(plan.index)
    if not selected.present:
        return None
    if any(view.phase != "decode" or view.q_len != 1 for view in views):
        raise ModelingError("mla_head_padding_requires_single_token_decode_batch")
    row = selected.value
    logical, physical, tp = row.logical_heads, row.physical_heads, row.tp
    if logical < 1 or physical < 1 or tp < 1:
        raise ModelingError("mla_head_padding_layer_geometry_invalid")
    return HeadPadding(logical, physical, tp)


def _validate_head_padding_domain(
    *, plan: LayerPlan, tokens: int, input_dtype: str, logical: int, physical: int,
) -> None:
    if type(tokens) is not int or isinstance(tokens, bool) or tokens < 0:
        raise ModelingError("mla_head_padding_requires_nonnegative_token_rows")
    if input_dtype != "bf16":
        raise ModelingError("mla_head_padding_requires_bf16_query_rows")
    if (plan.kv_lora_rank, plan.qk_rope_head_dim) != (FIA_ABSORBED_LATENT_DIM, FIA_ABSORBED_ROPE_DIM):
        raise ModelingError(
            "mla_head_padding_requires_latent512_rope64:"
            f"{plan.kv_lora_rank}:{plan.qk_rope_head_dim}")
    if not 1 <= logical <= physical or physical < 1:
        raise ModelingError("mla_head_padding_requires_logical_le_physical_heads")


def query_inputs_logical(
    *, prefix: str, layer: int, stage: int, requests: tuple[str, ...], phase: str,
    activation_dtype: str, declaration: HeadPadding, tokens: int,
    query: str, rotary: str, plan: LayerPlan,
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    """Emit pure SSA native prolog slice -> contiguous copy -> FIA F.pad ``LogicalOpNode``s."""
    logical, physical = declaration.logical_heads, declaration.physical_heads
    if logical == physical:
        return (), (query, rotary)
    _validate_head_padding_domain(
        plan=plan, tokens=tokens, input_dtype=activation_dtype,
        logical=logical, physical=physical,
    )
    dt = parse_dtype_code(activation_dtype)
    byte = dtype_bytes(activation_dtype)
    common = output_execution(declaration)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase),
        stage=stage, requests=requests,
    )
    deps_list: list[tuple[str, ...]] = []
    execs: list[OpExecutionContract] = []
    cur_query = query
    # A [B,P,D] -> [:,:L] slice retains row stride P*D. It is contiguous
    # when B=1, otherwise the source's q_nope.contiguous() allocates/copies.
    if tokens > 1:
        q_in = ssa.input("q_nope", (tokens, logical, plan.kv_lora_rank), dt)
        (q_contig,) = ssa.native_vector(
            ((PortName("x"), q_in),), family=OpFamilyId("copy"), name="mla_query_contiguous",
        )
        cur_query = q_contig.producer
        deps_list.append((query,))
        execs.append(common)
    for suffix, source, width in (
        ("nope", cur_query, plan.kv_lora_rank),
        ("rope", rotary, plan.qk_rope_head_dim),
    ):
        src_val = ssa.input(f"q_{suffix}", (tokens, logical, width), dt)
        pad_call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of((tokens, physical, width))),),
        )
        ssa.native_vector(
            ((PortName("x"), src_val),), family=OpFamilyId("copy"),
            native_call=Slot.of(pad_call), name="mla_query_pad_" + suffix,
        )
        deps_list.append((source,))
        execs.append(replace(
            common,
            memory=OpMemoryContract(zero_fill_bytes=Slot.of(tokens * (physical - logical) * width * byte)),
        ))
    emitted = ssa.emit_logical_nodes()
    nodes = tuple(
        replace(node, data_deps=deps, ports=EMPTY_OP_PORT_CONTRACT, execution=execution)
        for node, deps, execution in zip(emitted, deps_list, execs, strict=True)
    )
    return nodes, (nodes[-2].op_id, nodes[-1].op_id)


def output_execution(declaration: HeadPadding | None) -> OpExecutionContract:
    if declaration is None:
        return OpExecutionContract()
    return OpExecutionContract(
        attention=OpAttentionContract(mla_head_padding=Slot.of(MatrixProjectionGeometry(
            logical_heads=Slot.of(declaration.logical_heads),
            physical_heads=Slot.of(declaration.physical_heads),
        ))),
        lowering=OpLoweringContract(
            implementation=Slot.of(IMPLEMENTATION),
            source=Slot.of(DeclarationSource(
                IMPLEMENTATION, repository=SOURCE["repository"], path=SOURCE["path"], sha256=SOURCE["sha256"],
            )),
        ),
    )


@dataclass(frozen=True, slots=True)
class LogicalAttentionResult:
    """Pure SSA attention lowering result."""

    nodes: tuple[LogicalOpNode, ...] = ()
    last: str = ""
    cache_store_id: Slot[str] = EMPTY_SLOT
    index_store_id: Slot[str] = EMPTY_SLOT
    topk_id: Slot[str] = EMPTY_SLOT
    candidate_id: Slot[str] = EMPTY_SLOT
    prefix_rebound_ids: frozenset[str] = frozenset()


class LogicalMlaBuilder:
    """Pure SSA builder for MLA layer lowering."""

    prefix: str
    plan: LayerPlan
    model: ModelSpec
    placement: BuilderCoordinates
    common: BuilderCoordinates
    effective_l2_bytes: float
    nodes: list[LogicalOpNode]

    def __init__(
        self, prefix: str, plan: LayerPlan, stage: int, views: Sequence[RequestView],
        model: ModelSpec, mode: str,
    ) -> None:
        self._base = Builder(prefix, plan, stage, views, model, mode)
        self.prefix = prefix
        self.plan = plan
        self.model = model
        requests = tuple(view.request_id for view in views)
        self.placement = {"stage": stage, "layer": plan.index, "requests": requests, "phase": mode}
        self.common = {"stage": stage, "layer": plan.index, "requests": requests, "phase": mode}
        self.effective_l2_bytes = 0.0
        self.nodes = []

    @property
    def quant(self) -> QuantSpec:
        return self._base.quant

    def add(self, node: LogicalOpNode, /) -> str:
        self.nodes.append(node)
        return node.op_id

    def add_logical(self, node: LogicalOpNode, /) -> str:
        return self.add(node)

    def extend(self, items: Iterable[LogicalOpNode], /) -> None:
        self.nodes.extend(items)

    def matrix(
        self, name: str, deps: Iterable[str], m: int, n: int, k: int,
        category: str = "mla", *, weight_count: int = 1,
        weight_bytes_override: Slot[float] = EMPTY_SLOT,
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    ) -> str:
        node = self._base.matrix_logical(
            name, deps, m, n, k, category,
            weight_count=weight_count, weight_bytes_override=weight_bytes_override,
            ports=ports, execution=execution,
        )
        padded_m = align_up(m, CUBE_TILE_ALIGN)
        if padded_m > m and node.execution.matrix.present and not node.execution.matrix.value.matrix_capacity_rows.present:
            node = replace(
                node,
                execution=replace(
                    node.execution,
                    matrix=Slot.of(replace(node.execution.matrix.value, matrix_capacity_rows=Slot.of(padded_m))),
                ),
            )
        return self.add(node)

    def vector(
        self, name: str, deps: Iterable[str], elements: int, operations: float, *,
        family: str = "elementwise", shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
        read_bytes_override: Slot[float] = EMPTY_SLOT,
        write_bytes_override: Slot[float] = EMPTY_SLOT,
    ) -> str:
        node = self._base.vector_logical(
            name, deps, elements, operations, family=family, shape=shape,
            read_bytes_override=read_bytes_override, write_bytes_override=write_bytes_override,
        )
        return self.add(node)

    def store(
        self, name: str, deps: Iterable[str], rows: int, row_bytes: float, dtype: str,
        *, cache_kind: op_enums.CacheKind,
    ) -> str:
        return self.add(self._base.store_logical(name, deps, rows, row_bytes, dtype, cache_kind=cache_kind))

    def communicate(
        self, name: str, deps: Iterable[str], volume: float, family: str,
        axis: str = "tp", *, dtype: str | None = None, shape: Iterable[int] | None = None,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        pcp_peer_rows: int | None = None, source_stage: int | None = None,
        destination_stage: int | None = None, comm_group_size: int | None = None,
        source: str = "",
    ) -> str:
        node = self._base.communicate_logical(
            name, deps, volume, family, axis=axis, dtype=dtype, shape=shape,
            sharding=sharding, execution=execution, pcp_peer_rows=pcp_peer_rows,
            source_stage=source_stage, destination_stage=destination_stage,
            comm_group_size=comm_group_size, source=source,
        )
        return self.add(node)


_COMPUTE_PRECISION_MAP: dict[str, ComputePrecision] = {
    "bf16": "bf16",
    "fp16": "fp16",
    "fp32": "fp32",
    "hf32": "hf32",
    "int8": "int8",
    "fp8": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "hifloat8": "hifloat8",
    "fp4": "fp4_e2m1",
    "fp4_e2m1": "fp4_e2m1",
}


def parse_compute_precision(dtype: str) -> ComputePrecision:
    """Validate and narrow a dtype string into a typed ``ComputePrecision``."""
    key = dtype.strip().lower()
    if key in _COMPUTE_PRECISION_MAP:
        return _COMPUTE_PRECISION_MAP[key]
    raise ModelingError(f"unsupported_compute_precision:{dtype}")


def build_resource_work(
    *,
    aic_flops: tuple[tuple[ComputePrecision, float], ...] = (),
    aiv_ops: float = 0.0,
    mte2_aic_bytes: float = 0.0,
    mte2_aiv_bytes: float = 0.0,
    write_bytes: float = 0.0,
    hbm_read_bytes: float = 0.0,
    hbm_write_bytes: float = 0.0,
    hccl_bytes: float = 0.0,
) -> ResourceWorkTerms:
    """Construct pure SSA ``ResourceWorkTerms`` without legacy scalar field coupling."""
    return ResourceWorkTerms(
        aic_flops=aic_flops,
        aiv_ops=aiv_ops,
        mte2_aic_bytes=mte2_aic_bytes,
        mte2_aiv_bytes=mte2_aiv_bytes,
        mte3_bytes=write_bytes,
        hbm_read_bytes=hbm_read_bytes,
        hbm_write_bytes=hbm_write_bytes,
        hccl_bytes=hccl_bytes,
    )


def resource_work_write_bytes(work: ResourceWorkTerms) -> float:
    """Read output write-back bytes from ``ResourceWorkTerms``."""
    return float(work.mte3_bytes)


def with_collective_wire_bytes_logical(node: LogicalOpNode, wire_bytes: float) -> LogicalOpNode:
    """Attach exact ``sharding.wire_bytes`` onto a pure SSA collective ``LogicalOpNode``."""
    wire = float(max(0.0, wire_bytes))
    return replace(node, sharding=replace(node.sharding, wire_bytes=Slot.of(wire)))


def attach_dcp_query_wire_bytes_logical(
    nodes: Sequence[LogicalOpNode], *, rows: int, local_heads: int, eff_heads: int,
    head_width: int, act_dtype: str, tp_gather: int, dp_width: int,
    peer_rows: Sequence[int] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Attach exact wire_bytes to ``emit_dcp_query_gather_logical`` collective nodes."""
    if not nodes:
        return ()
    eb = dtype_bytes(act_dtype)
    peers = (
        tuple(max(0, int(r)) for r in peer_rows)
        if peer_rows is not None else (max(0, int(rows)),) * max(1, int(dp_width))
    )
    max_peer = max(peers, default=0)
    out: list[LogicalOpNode] = []
    for node in nodes:
        stem = node.op_id.rsplit(".", 1)[-1]
        if stem == "dcp_query_allgather":
            out.append(with_collective_wire_bytes_logical(
                node, float(rows * local_heads * head_width) * eb * float(max(0, tp_gather - 1)),
            ))
        elif stem == "dcp_dp_query_allgather":
            out.append(with_collective_wire_bytes_logical(
                node, float(max_peer * eff_heads * head_width) * eb * float(max(0, dp_width - 1)),
            ))
        else:
            out.append(node)
    return tuple(out)


def attach_pcp_hidden_wire_bytes_logical(
    nodes: Sequence[LogicalOpNode], *, hidden: int, pcp: int, act_dtype: str,
) -> tuple[LogicalOpNode, ...]:
    """Attach exact wire_bytes to ``emit_pcp_hidden_gather_restore_logical`` allgather node."""
    if not nodes:
        return ()
    quantized = nodes[0].semantic_kind == "quantize"
    ag_idx = 1 if quantized else 0
    if ag_idx >= len(nodes):
        return tuple(nodes)
    ag = nodes[ag_idx]
    per_peer = ag.sharding.pcp_peer_rows.value_or(0)
    shard_b = (
        float(per_peer * hidden + per_peer * 4)
        if quantized else float(per_peer * hidden) * dtype_bytes(act_dtype)
    )
    updated = list(nodes)
    updated[ag_idx] = with_collective_wire_bytes_logical(ag, shard_b * float(max(0, pcp - 1)))
    return tuple(updated)


def attach_dcp_exchange_wire_bytes_logical(
    nodes: Sequence[LogicalOpNode], *, rows: int, local_heads: int, v_dim: int,
    act_dtype: str, pcp_factor: int, tp_gather: int, dp_width: int,
    defer_combine: bool = False,
    peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
) -> tuple[LogicalOpNode, ...]:
    """Attach exact wire_bytes to ``emit_dcp_output_exchange_combine_logical`` collective nodes."""
    if not nodes:
        return ()
    a2a_degree = max(1, int(tp_gather) * int(dp_width))
    peers = (
        tuple(max(0, int(r)) for r in peer_rows)
        if peer_rows is not None else (max(0, int(rows)),) * max(1, int(dp_width))
    )
    local_rows = peers[local_dp_pos] if 0 <= int(local_dp_pos) < len(peers) else max(0, int(rows))
    eb = dtype_bytes(act_dtype)
    fast = _cp_geo.is_fast_sfa_dcp_exchange(
        pcp_factor=pcp_factor, dp_width=dp_width, tp_gather=tp_gather,
        local_heads=local_heads, v_dim=v_dim, act_dtype=act_dtype, defer_combine=defer_combine,
    )
    lse_wire = (
        _cp_geo.FAST_LSE_WIRE_BYTES
        if (fast or int(eb) == _cp_geo.FP32_BYTES) else _cp_geo.GENERIC_LSE_WIRE_BYTES
    )
    row_b = float(v_dim) * eb + float(lse_wire)
    dcp_total = max(1, int(pcp_factor) * a2a_degree)
    out: list[LogicalOpNode] = []
    for node in nodes:
        stem = node.op_id.rsplit(".", 1)[-1]
        if stem == "dcp_output_pack":
            if node.execution.lowering.resource_work.present:
                out.append(node)
                continue
            p_rows, p_heads, _ = node_primary_shape(node)
            r_b = float(p_rows * p_heads) * (float(v_dim) * eb + float(_cp_geo.FP32_BYTES))
            w_b = float(p_rows * p_heads) * row_b
            rw = build_resource_work(
                aiv_ops=float(p_rows * p_heads * _cp_geo.PACK_LSE_OPS),
                mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b,
            )
            out.append(replace(
                node,
                execution=replace(node.execution, lowering=replace(node.execution.lowering, resource_work=Slot.of(rw))),
            ))
        elif stem == "dcp_output_alltoall":
            if node.sharding.wire_bytes.present:
                out.append(node)
                continue
            wire = (
                float(sum(node.sharding.peer_traffic.value.rows[int(local_dp_pos) * max(1, int(tp_gather))].payload_bytes))
                if node.sharding.peer_traffic.present
                else float(local_rows * local_heads) * row_b * float(max(0, a2a_degree - 1))
            )
            out.append(with_collective_wire_bytes_logical(node, wire))
        elif stem == "dcp_pcp_allgather":
            if node.sharding.wire_bytes.present:
                out.append(node)
                continue
            wire = float(local_rows * local_heads * a2a_degree) * row_b * float(max(0, pcp_factor - 1))
            out.append(with_collective_wire_bytes_logical(node, wire))
        elif stem == "dcp_lse_merge" and node.execution.kernels.present and node.execution.kernels.value.dcp_lse_merge.present:
            if node.execution.lowering.resource_work.present:
                out.append(node)
                continue
            merge_params = node.execution.kernels.value.dcp_lse_merge.value
            m_read = float(dcp_total * local_rows * local_heads) * row_b
            m_write = float(local_rows * local_heads * v_dim) * (float(_cp_geo.FP32_BYTES) if fast else eb)
            rw = build_resource_work(
                aiv_ops=float(merge_params.arithmetic(local_rows * local_heads, v_dim)),
                mte2_aiv_bytes=m_read, write_bytes=m_write, hbm_read_bytes=m_read, hbm_write_bytes=m_write,
            )
            out.append(replace(
                node,
                execution=replace(node.execution, lowering=replace(node.execution.lowering, resource_work=Slot.of(rw))),
            ))
        else:
            out.append(node)
    return tuple(out)
