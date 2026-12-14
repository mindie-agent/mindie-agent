# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower a dual/single-stream denoiser forward pass and its timestep schedule."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.ops import precision_abi_for_gemm
from mindie_agent.sim.catalog.projection_placement import placed_weight_shape
from mindie_agent.sim.catalog.weight_layer_terms import (
    dit_dual_stream_terms,
    dit_output_terms,
    dit_single_stream_terms,
)
from mindie_agent.sim.ir import (
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
)
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import AuxiliaryModelSemantics, RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.body_defaults import LogicalTargetGraphSet
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaCollectiveKind,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import activation_quantization_logical
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.weight_terms import WeightTerm
    from mindie_agent.sim.schema.case import Case, DiffusionRequestedOptions
    from mindie_agent.sim.schema.model_types import DitModelConfig
    from mindie_agent.sim.schema.workload import RequestView

PHASE: Literal["denoise_step"] = "denoise_step"
_SPARSE_ATTENTION_SYMBOL = cann_symbols.BlockSparseAttention
_KV_PORTS = ("key", "value")
_QKV_PORTS = ("query", *_KV_PORTS)
_ATTENTION_GATE_SLOT = 2
_FFN_GATE_SLOT = 5
_CUBE_TILE_ALIGN = 16


def _computed_steps(features: DiffusionFeatureConfig, distances: tuple[float, ...]) -> tuple[int, ...]:
    steps, method = features.infer_steps, features.dit_cache_method
    if method == "none":
        return tuple(range(steps))
    warmup = features.teacache_warmup_steps
    if method == "step_cache":
        interval = features.step_cache_interval
        if interval < 1 or not 0 <= warmup <= steps:
            raise ModelingError("dit_step_cache_interval_or_warmup_invalid")
        return tuple(step for step in range(steps)
                     if step < warmup or step == steps - 1 or (step - warmup) % interval == 0)
    if method != "teacache":
        raise ModelingError(f"dit_cache_method_unsupported:{method}")
    threshold = features.teacache_rel_l1_thresh
    if not isfinite(threshold) or threshold <= 0 or type(warmup) is not int or not 1 <= warmup <= steps:
        raise ModelingError("dit_teacache_threshold_or_warmup_invalid")
    if len(distances) != steps - 1:
        raise ModelingError(f"dit_teacache_requires_rescaled_rel_l1_trace:{steps - 1}")
    computed = [0]
    accumulated = 0.0
    for step, distance in enumerate(distances, start=1):
        if not isfinite(distance) or distance < 0:
            raise ModelingError(f"dit_teacache_distance_invalid:{step}:{distance}")
        accumulated += distance
        if step < warmup or step == steps - 1 or accumulated >= threshold:
            computed.append(step)
            accumulated = 0.0
    return tuple(computed)


@dataclass(frozen=True, slots=True)
class _DenoiserStage:
    """An inclusive/exclusive timestep interval using one set of denoiser weights."""

    weight_set: Literal["target", "high_noise", "low_noise"]
    start_step: int
    stop_step: int
    computed_steps: tuple[int, ...]


def _denoising_stages(
    features: DiffusionFeatureConfig, distances: tuple[float, ...], switch_step: Slot[int],
) -> tuple[_DenoiserStage, ...]:
    steps = features.infer_steps
    if not switch_step.present:
        return (_DenoiserStage("target", 0, steps, _computed_steps(features, distances)),)
    split = switch_step.value
    if not 0 < split < steps:
        raise ModelingError("dit_denoiser_switch_step_out_of_range")
    if features.dit_cache_method == "teacache":
        if len(distances) != steps - 1:
            raise ModelingError(f"dit_teacache_requires_rescaled_rel_l1_trace:{steps - 1}")
        if any(not isfinite(distance) or distance < 0 for distance in distances):
            raise ModelingError("dit_teacache_distance_invalid")

    def stage(weight_set: Literal["high_noise", "low_noise"], start: int, stop: int) -> _DenoiserStage:
        count = stop - start
        local_features = replace(
            features, infer_steps=count, teacache_warmup_steps=min(features.teacache_warmup_steps, count),
        )
        computed = _computed_steps(local_features, distances[start:stop - 1])
        return _DenoiserStage(weight_set, start, stop, tuple(start + step for step in computed))

    return stage("high_noise", 0, split), stage("low_noise", split, steps)


@dataclass(frozen=True, slots=True)
class DenoiserPlan:
    infer_steps: int
    computed_steps: tuple[int, ...]
    image_tokens: int
    text_tokens: int
    dual_layers: int
    rope_axes: tuple[int, ...]
    latent_width: int
    cfg_branches: int
    cfg_degree: int
    ulysses: int
    ring: int
    sparse_block_size: int | None
    sparse_keep_blocks: int | None
    stages: tuple[_DenoiserStage, ...] = ()

    @classmethod
    def from_case(
        cls, case: Case, tokens: int, *,
        features: DiffusionFeatureConfig | None = None,
        teacache_distances: tuple[float, ...] = (),
    ) -> DenoiserPlan:
        if not case.model.lowering_hints.dit_config.present:
            raise ModelingError("dit_config_required")
        dit = case.model.lowering_hints.dit_config.value
        overrides = (
            case.runtime.spine_contract.value.requested_options.diffusion_options.value
            if (case.runtime.spine_contract.present
                and case.runtime.spine_contract.value.requested_options.diffusion_options.present)
            else None
        )
        if features is None:
            features = _deployment_features(dit, overrides)
        if overrides is not None and overrides.denoise_timesteps.present:
            features = replace(features, infer_steps=overrides.denoise_timesteps.value)
        text = dit.text_sequence_len
        steps, branches = features.infer_steps, features.cfg_branches
        if any(type(value) is not int or value < 1 for value in (text, steps, branches)):
            raise ModelingError("dit_text_step_or_cfg_count_invalid")
        ulysses, ring = features.ulysses_degree, features.ring_degree
        cfg = (dit.cfg_parallel if dit.cfg_parallel > 1 else branches) if features.cfg_parallel else 1
        if any(type(value) is not int or value < 1 for value in (ulysses, ring, cfg)):
            raise ModelingError("dit_parallel_degree_invalid")
        if ulysses * ring * cfg != case.runtime.parallel.pcp:
            raise ModelingError("dit_pcp_requires_ulysses_times_ring_times_cfg")
        tp = case.runtime.parallel.tp
        if case.runtime.parallel.pp != 1 or case.runtime.parallel.cp != 1 or case.runtime.parallel.ep != 1:
            raise ModelingError("dit_requires_unsharded_pp_dcp_ep")
        if tokens % (ulysses * ring) or text % (ulysses * ring) or branches % cfg:
            raise ModelingError("dit_tokens_or_cfg_not_divisible_by_parallel_degree")
        if case.model.num_heads % (tp * ulysses) or case.model.intermediate_size % tp:
            raise ModelingError("dit_heads_or_ffn_not_divisible_by_parallel_degree")
        block_size, keep_blocks = _sparse_geometry(features, (tokens + text) // ring)
        if block_size is not None and ring > 1:
            raise ModelingError("dit_ring_requires_dense_softmax_max_and_sum")
        switch_step = (
            overrides.wan22_weight_switch_step
            if overrides is not None and overrides.wan22_weight_switch_step.present
            else dit.wan22_weight_switch_step
        )
        latent_width = dit.latent_width()
        if latent_width < 1:
            raise ModelingError("dit_latent_width_required")
        distances = teacache_distances if features.dit_cache_method == "teacache" else ()
        stages = _denoising_stages(features, distances, switch_step)
        return cls(
            steps, tuple(step for stage in stages for step in stage.computed_steps), tokens, text,
            dit.double_stream_layers, dit.rope_axes, latent_width, branches, cfg,
            ulysses, ring, block_size, keep_blocks, stages,
        )


def _deployment_features(
    dit: DitModelConfig, overrides: DiffusionRequestedOptions | None,
) -> DiffusionFeatureConfig:
    """Project typed model and runtime diffusion declarations into ``DiffusionFeatureConfig``."""
    cfg_degree = dit.cfg_parallel
    if cfg_degree < 1:
        raise ModelingError(f"dit_parallel_degree_invalid:cfg_parallel={cfg_degree!r}")
    steps = (
        overrides.denoise_timesteps.value
        if overrides is not None and overrides.denoise_timesteps.present
        else (dit.denoise_timesteps or dit.infer_steps)
    )
    branches = (
        overrides.cfg_branches.value
        if overrides is not None and overrides.cfg_branches.present
        else dit.cfg_branches
    )
    method = dit.dit_cache_method or "none"
    sparse = (
        overrides.sparse_attention_op
        if overrides is not None and overrides.sparse_attention_op
        else (dit.sparse_attention_op or "none")
    )
    warmup = (
        overrides.step_cache_warmup.value
        if overrides is not None and overrides.step_cache_warmup.present
        else dit.teacache_warmup_steps
    )
    interval = (
        overrides.step_cache_interval.value
        if overrides is not None and overrides.step_cache_interval.present
        else dit.step_cache_interval
    )
    block_size = (
        overrides.block_size.value
        if overrides is not None and overrides.block_size.present
        else dit.sparse_attention_block_size
    )
    return DiffusionFeatureConfig(
        infer_steps=steps,
        ulysses_degree=dit.ulysses_degree,
        ring_degree=dit.ring_degree,
        cfg_parallel=cfg_degree > 1,
        cfg_branches=branches,
        dit_cache_method=operator_choice(
            "none" if method == "no_cache" else method, ("none", "teacache", "step_cache", "taylorseer"),
        ),
        teacache_rel_l1_thresh=dit.teacache_rel_l1_thresh,
        teacache_warmup_steps=warmup,
        step_cache_interval=interval,
        sparse_attention_op=operator_choice(
            "none" if sparse == "no_sparse" else sparse,
            ("none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"),
        ),
        sparse_attention_block_size=block_size,
        sparse_attention_keep_blocks=dit.sparse_attention_keep_blocks,
    )


def _sparse_geometry(features: DiffusionFeatureConfig, tokens: int) -> tuple[int | None, int | None]:
    method = features.sparse_attention_op
    if method == "none":
        return None, None
    if method not in {"block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"}:
        raise ModelingError(f"dit_sparse_attention_method_unsupported:{method}")
    block, keep = features.sparse_attention_block_size, features.sparse_attention_keep_blocks
    if type(block) is not int or block < 1 or tokens % block:
        raise ModelingError("dit_sparse_attention_block_size_requires_aligned_sequence")
    if type(keep) is not int or not 1 <= keep < tokens // block:
        raise ModelingError("dit_sparse_attention_keep_blocks_invalid")
    return block, keep


class _DenoisingStageSummary(TypedDict):
    weight_set: str
    start_step: int
    stop_step: int
    computed_steps: tuple[int, ...]


class _DenoisingCost(TypedDict):
    infer_steps: int
    computed_steps: tuple[int, ...]
    denoise_stages: tuple[_DenoisingStageSummary, ...]
    cfg_branches: int
    cfg_parallel: int
    dit_forward_ms: float
    kv_bytes: JsonValue
    matrix_weight_bytes_per_rank: dict[int, int | float]


def _packed_weight_bytes(node: LogicalOpNode) -> int | float:
    if not node.quant.packed_weight_bytes.present:
        raise ModelingError(f"dit_packed_weight_bytes_invalid:{node.op_id}")
    return node.quant.packed_weight_bytes.value


@runtime_checkable
class DenoiserCostSummary(Protocol):
    def cost_summary(
        self, case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], duration_ms: float,
    ) -> _DenoisingCost: ...


class DenoiserGraphs(LogicalTargetGraphSet):
    """Replica SSA DAGs for one denoiser evaluation, with the video timestep schedule."""

    def __init__(
        self, case: Case, plan: DenoiserPlan, graphs: Mapping[int, tuple[LogicalOpNode, ...]],
        request_views: Mapping[int, tuple[RequestView, ...]], scope: str,
    ) -> None:
        super().__init__(graphs, kernels=case.runtime.kernels,
                         selection={"profile": "diffusion_denoiser"}, scope=scope)
        self.plan = plan
        self.request_views = request_views

    def cost_summary(self, case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], duration_ms: float) -> _DenoisingCost:
        """Report one forward pass's footprint and the full denoising schedule cost."""
        from mindie_agent.sim.catalog.cache import request_cache_breakdown

        plan = self.plan
        stages: tuple[_DenoisingStageSummary, ...] = tuple({
            "weight_set": s.weight_set, "start_step": s.start_step, "stop_step": s.stop_step, "computed_steps": s.computed_steps,
        } for s in plan.stages)
        kv = request_cache_breakdown(
            case.model, case.runtime.parallel, plan.image_tokens + plan.text_tokens,
            runtime=Slot.of(case.runtime), phase=PHASE,
        )["total_bytes"]
        return {
            "infer_steps": plan.infer_steps, "computed_steps": plan.computed_steps, "denoise_stages": stages,
            "cfg_branches": plan.cfg_branches, "cfg_parallel": plan.cfg_degree,
            "dit_forward_ms": duration_ms * len(plan.computed_steps), "kv_bytes": kv,
            "matrix_weight_bytes_per_rank": {
                r: sum(_packed_weight_bytes(node) for node in items if node.semantic_kind == "gemm")
                for r, items in graphs.items()
            },
        }


@dataclass(frozen=True, slots=True)
class _Shard:
    case: Case
    plan: DenoiserPlan
    requests: tuple[str, ...]
    tp_group: tuple[int, ...]
    ulysses_group: tuple[int, ...]
    ring_group: tuple[int, ...]
    cfg_group: tuple[int, ...]

    @property
    def batch(self) -> int:
        return len(self.requests) * self.plan.cfg_branches // self.plan.cfg_degree

    @property
    def dtype(self) -> str:
        quant = self.case.model.quant.value
        return quant.activation_format if quant.activation_format == "fp16" else self.case.model.activation_dtype

    @property
    def element_bytes(self) -> int:
        return int(dtype_bytes(self.dtype))

    @property
    def tp(self) -> int:
        return self.case.runtime.parallel.tp

    @property
    def hidden(self) -> int:
        return self.case.model.hidden_size

    @property
    def heads(self) -> int:
        return self.case.model.num_heads // self.tp

    def _ssa(self, layer: int, prefix: str = "") -> LogicalGraphBuilder:
        return LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role="denoise", stage=0, requests=self.requests)

    def comm_logical(
        self, op_id: str, deps: tuple[str, ...], layer: int, family: SsaCollectiveKind, axis: str,
        group: tuple[int, ...], shape: tuple[int, ...], payload: int, abi: str,
    ) -> LogicalOpNode:
        dt = parse_dtype_code(self.dtype)
        mesh_axis: MeshAxisName = "tp" if axis == "tp" else "custom_subgroup"
        in_shape = (shape[0] // len(group), *shape[1:]) if family == "allgather" else shape
        ssa = self._ssa(layer)
        ssa.collective(
            ssa.input("x", in_shape, dt), kind=family, axis=mesh_axis, group_size=len(group),
            ordered_group_ranks=group, received_extent=Slot.of(shape[0]) if family == "alltoall" else EMPTY_SLOT, name=op_id,
        )
        (node,) = ssa.emit_logical_nodes(stage=0, requests=self.requests, phase=PHASE)
        proto = CollectiveKernelSpec(algorithm="ring" if axis == "ring" else "auto", payload_bytes=payload, dtype=dt)
        return replace(
            node, data_deps=deps, ports=op_contracts.EMPTY_OP_PORT_CONTRACT,
            quant=op_contracts.OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(self.dtype))),
            sharding=op_contracts.OpShardingContract(
                group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)),
                group_ranks=group, comm_group_size=Slot.of(len(group)), steps=EMPTY_SLOT if abi else Slot.of(1),
            ),
            execution=op_execution_contracts.OpExecutionContract(
                lowering=op_execution_contracts.OpLoweringContract(abi_id=Slot.of(abi) if abi else EMPTY_SLOT),
                transport=Slot.of(op_extended_contracts.TransportExecutionDeclaration(
                    collective=Slot.of(op_extended_contracts.CollectiveExecutionDeclaration(protocol=Slot.of(proto))),
                )),
            ),
        )

    def linear_logical(self, prefix: str, deps: tuple[str, ...], layer: int, rows: int, weight: WeightTerm) -> tuple[LogicalOpNode, ...]:
        op_id = f"{prefix}.{weight.name}"
        width, depth, _ = placed_weight_shape(weight, self.case.runtime.parallel, 1)
        quant = weight.runtime_quant.value if weight.runtime_quant.present else self.case.model.quant.value
        packed = quant.weight_format not in {"bf16", "fp16"}
        abi_id = cann_symbols.QuantMatmulV4 if packed else cann_symbols.Matmul
        compute = "mxfp8" if quant.execution_weight_scale_format() == "fp8_e8m0" else ""
        act_dt, w_dt, out_dt, comp_dt, q_c, execution = resolve_quant_matmul_contracts_logical(
            quant, weight.category, rows, width, depth, output_dtype=self.dtype, compute_format_override=compute,
        )
        if packed:
            scale_fmt = Slot.of(q_c.activation_scale_format.value) if q_c.activation_scale_format.present else EMPTY_SLOT
            prec = replace(precision_abi_for_gemm(
                quant, weight.category, activation_dtype=act_dt.value, output_dtype=out_dt.value,
                compute_dtype=q_c.compute_format.text_or(comp_dt.value), act_group=q_c.activation_group_size,
                act_scale_format=scale_fmt, act_scale_bytes=q_c.activation_scale_bytes,
            ), weight_layout="FRACTAL_NZ")
            q_c = replace(q_c, precision_abi_signature=Slot.of(prec.abi_signature))
        execution = replace(execution, lowering=replace(execution.lowering, abi_id=Slot.of(abi_id)))
        ssa = self._ssa(layer)
        ssa.matmul(
            ssa.input("x", (rows, depth), act_dt), weight_shape=(width, depth), output_dtype=Slot.of(out_dt),
            weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt),
            accum_dtype=q_c.accum_dtype.value_or(DTypeCode.FP32), tile_alignment=_CUBE_TILE_ALIGN, name=op_id,
        )
        (emitted,) = ssa.emit_logical_nodes(stage=0, requests=self.requests, phase=PHASE)
        node = replace(emitted, data_deps=deps, ports=op_contracts.EMPTY_OP_PORT_CONTRACT, quant=q_c, execution=execution)
        if weight.shard != "in_tp" or self.tp == 1:
            return (node,)
        return (node, self.comm_logical(
            op_id + ".allreduce", (op_id,), layer, "allreduce", "tp", self.tp_group,
            (rows, width), rows * width * self.element_bytes, "hcom_allReduce",
        ))

    def vector_logical(
        self, op_id: str, deps: tuple[str, ...], layer: int, shape: tuple[int, ...],
        family: str, *, abi: str = "", activation: Literal["gelu", "none"] = "none",
    ) -> LogicalOpNode:
        dt, num_fmt = parse_dtype_code(self.dtype), Slot.of(op_enums.parse_numeric_format(self.dtype))
        ssa = self._ssa(layer)
        ssa.native_vector(
            ((PortName("x"), ssa.input("x", shape, dt)),), family=OpFamilyId(family), output_dtype=Slot.of(dt),
            output_layout=Slot.of(TensorLayout.contiguous(shape)), extra_deps=tuple(NodeId(d) for d in deps), name=op_id,
        )
        (node,) = ssa.emit_logical_nodes(stage=0, requests=self.requests, phase=PHASE)
        return replace(
            node, ports=op_contracts.EMPTY_OP_PORT_CONTRACT,
            quant=op_contracts.OpQuantContract(input_format=num_fmt, output_format=num_fmt),
            execution=op_execution_contracts.OpExecutionContract(
                lowering=op_execution_contracts.OpLoweringContract(
                    semantic_family=Slot.of(OpFamilyId(family)), abi_id=Slot.of(abi) if abi else EMPTY_SLOT,
                ),
                pointwise=op_execution_contracts.OpPointwiseContract(
                    activation=Slot.of("gelu") if activation == "gelu" else EMPTY_SLOT,
                ),
            ),
        )


def _shard(case: Case, plan: DenoiserPlan, views: tuple[RequestView, ...],
           replica: int, rank: int | None) -> _Shard:
    ranks = tuple(Topology(case.machine, case.runtime.parallel).ranks(replica, 0))
    tp = case.runtime.parallel.tp
    t_step, u_step, r_step = 1, tp, tp * plan.ulysses
    c_step = r_step * plan.ring
    if rank is not None and rank not in ranks:
        raise ModelingError(f"dit_rank_outside_replica:{rank}:{replica}")
    index = ranks.index(rank) if rank is not None else 0
    groups = tuple(
        tuple(ranks[index - index // stride % degree * stride + peer * stride] for peer in range(degree))
        for stride, degree in ((t_step, tp), (u_step, plan.ulysses), (r_step, plan.ring), (c_step, plan.cfg_degree))
    )
    return _Shard(case, plan, tuple(view.request_id for view in views), *groups)


def _attention_score_logical(
    shard: _Shard, prefix: str, ports: Sequence[Mapping[str, str]], layer: int, seq: int,
) -> LogicalOpNode:
    plan = shard.plan
    heads, dim, kv_seq = shard.heads // plan.ulysses, shard.case.model.head_dim, seq * plan.ring
    sparse = plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None
    selected = plan.sparse_block_size * plan.sparse_keep_blocks if plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None else kv_seq
    abi = _SPARSE_ATTENTION_SYMBOL if sparse else cann_symbols.FusedInferAttentionScore
    pairs, dtype_code = shard.batch * seq * selected, parse_dtype_code(shard.dtype)
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role="denoise", stage=0, requests=shard.requests)
    builder.attention(
        builder.input("q", (shard.batch * seq, heads, dim), dtype_code),
        builder.input("k", (kv_seq, heads, dim), dtype_code),
        builder.input("v", (kv_seq, heads, dim), dtype_code),
        kind="attention", v_head_dim=dim, output_dtype=Slot.of(dtype_code), kv_layout="ND",
        output_layout=Slot.of(TensorLayout.contiguous((shard.batch * seq, heads * dim))), name="attention.0",
    )
    (emitted,) = builder.emit_logical_nodes(stage=0, requests=shard.requests, phase=PHASE)
    node = replace(
        emitted, data_deps=tuple({port["op"]: None for port in ports}),
        ports=replace(emitted.ports, input_bindings=EMPTY_SLOT, primary_output=Slot.of(PortName("out")) if sparse else EMPTY_SLOT),
        quant=op_contracts.OpQuantContract(kv_cache_dtype=Slot.of(DTypeCode(shard.dtype))),
        execution=op_execution_contracts.OpExecutionContract(
            lowering=op_execution_contracts.OpLoweringContract(abi_id=Slot.of(abi)),
            attention=op_execution_contracts.OpAttentionContract(
                query_rows=Slot.of(seq), context_rows=Slot.of(kv_seq), heads=Slot.of(heads), head_dim=Slot.of(dim),
                v_head_dim=Slot.of(dim), noncausal=Slot.of(True), attention_batch=Slot.of(shard.batch),
                kv_layout=Slot.of("ND"), sequences=(op_contracts.SequenceLengthPair(seq, kv_seq),) * shard.batch,
                local_pairs=Slot.of(pairs),
                kv_block_size=Slot.of(plan.sparse_block_size) if plan.sparse_block_size is not None else EMPTY_SLOT,
                sel_topk=Slot.of(plan.sparse_keep_blocks) if plan.sparse_keep_blocks is not None else EMPTY_SLOT,
            ),
            fusion=op_execution_contracts.OpFusionContract(
                fusion_role=Slot.of("block_sparse_attention") if sparse else EMPTY_SLOT,
            ),
            kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(
                block_shape=Slot.of((plan.sparse_block_size, plan.sparse_block_size)),
                sparse_keep_blocks=Slot.of(plan.sparse_keep_blocks),
            )) if plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None else EMPTY_SLOT,
        ),
    )
    return set_input_ports_logical(node, ports)


def _with_attention_ports_logical(
    node: LogicalOpNode, shard: _Shard, shape: tuple[int, ...], names: Iterable[str],
) -> LogicalOpNode:
    return replace(node, ports=replace(node.ports, tensor_outputs=tuple(
        op_domain_contracts.TensorGeometry(
            PortName(name), dtype=Slot.of(DTypeCode(shard.dtype)), shape=Slot.of(shape),
            layout=Slot.of(op_domain_contracts.TensorLayoutDeclaration(shape=Slot.of(shape), format="ND")),
        ) for name in names
    )))


def _sequence_exchange_logical(shard: _Shard, op_id: str, source: str, layer: int, elements: int) -> LogicalOpNode:
    return shard.comm_logical(
        op_id, (source,), layer, "alltoall", "ulysses", shard.ulysses_group,
        (elements,), elements * shard.element_bytes, "hcom_alltoall",
    )


def _gather_ring_kv_logical(
    shard: _Shard, prefix: str, layer: int, qkv_shape: tuple[int, ...], ports: Sequence[Mapping[str, str]],
) -> list[LogicalOpNode]:
    shape = (qkv_shape[0] * shard.plan.ring, *qkv_shape[1:])
    payload = prod(qkv_shape) * shard.element_bytes
    return [
        set_input_ports_logical(shard.comm_logical(
            f"{prefix}.ring_{name}", (port["op"],), layer, "allgather", "ring", shard.ring_group,
            shape, payload, "hcom_allGather",
        ), (port,))
        for name, port in zip(_KV_PORTS, ports, strict=True)
    ]


def _attention_logical(
    shard: _Shard, prefix: str, deps: tuple[str, ...], layer: int, image: int, text: int,
) -> list[LogicalOpNode]:
    plan, rows, heads, dim = shard.plan, shard.batch * (image + text), shard.heads, shard.case.model.head_dim
    norm_rope = DiffusionNormRopeParams(shard.batch, heads, dim, image, text, rope_axes=plan.rope_axes)
    rope = shard.vector_logical(
        prefix + ".qk_norm_rope", deps, layer, (2, rows, heads, dim), "norm_rope_concat", abi="RmsNormRopeConcatFused",
    )
    rope = replace(
        rope,
        execution=replace(
            rope.execution, attention=replace(rope.execution.attention, rotated_tokens=Slot.of(image)),
            kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(diffusion=Slot.of(DiffusionKernelSpec(
                variant="norm_rope_concat", dtype=parse_dtype_code(shard.dtype),
                output_dtype=parse_dtype_code(shard.dtype), norm_rope=Slot.of(norm_rope),
            )))),
        ),
        semantics=Slot.of(RotaryPositionalSemantics(
            "mrope_3d", sum(plan.rope_axes), plan.rope_axes, "cached_cos_sin_index",
        )),
    )
    seq = (image + text) * plan.ulysses
    qkv_shape = (seq, shard.batch, heads // plan.ulysses, dim)
    plane_elements = prod(qkv_shape)
    if plan.ulysses > 1:
        elements = len(_QKV_PORTS) * plane_elements
        rope = _with_attention_ports_logical(rope, shard, (elements,), ("output",))
        exchanged = _sequence_exchange_logical(shard, prefix + ".ulysses_qkv", rope.op_id, layer, elements)
        views = [
            _activation_view_logical(shard, f"{exchanged.op_id}.{name}", exchanged, layer, qkv_shape, None, i * plane_elements)
            for i, name in enumerate(_QKV_PORTS)
        ]
        nodes: list[LogicalOpNode] = [rope, exchanged, *views]
        ports = tuple({"op": v.op_id, "output": "output"} for v in views)
    else:
        nodes = [_with_attention_ports_logical(rope, shard, qkv_shape, _QKV_PORTS)]
        ports = tuple({"op": rope.op_id, "output": name} for name in _QKV_PORTS)
    if plan.ring > 1:
        gathers = _gather_ring_kv_logical(shard, prefix, layer, qkv_shape, ports[1:])
        nodes.extend(gathers)
        ports = (ports[0], *({"op": n.op_id, "output": "output"} for n in gathers))
    score = _attention_score_logical(shard, prefix, ports, layer, seq)
    nodes.append(score)
    if plan.ulysses > 1:
        packed = _activation_view_logical(shard, prefix + ".ulysses_send_view", score, layer, (plane_elements,), None, 0)
        exchanged = _sequence_exchange_logical(shard, prefix + ".ulysses_output", packed.op_id, layer, plane_elements)
        output = _activation_view_logical(shard, prefix + ".ulysses_output_view", exchanged, layer, (rows, heads * dim), None, 0)
        nodes.extend((packed, exchanged, output))
    return nodes


def _modulate_logical(
    shard: _Shard, prefix: str, ready: tuple[str, ...], layer: int, rows: int, weight: WeightTerm,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    mod, = shard.linear_logical(prefix, (), layer, shard.batch, weight)
    norm = shard.vector_logical(prefix + ".adaln_attention", (*ready, mod.op_id), layer, (rows, shard.hidden), "layernorm")
    return mod, replace(norm, semantics=Slot.of(AuxiliaryModelSemantics("dit_adaln", modulation_dim=shard.hidden)))


def _activation_view_logical(
    shard: _Shard, op_id: str, source: LogicalOpNode, layer: int, shape: tuple[int, ...],
    strides: tuple[int, ...] | None, offset: int,
) -> LogicalOpNode:
    dtype_code = parse_dtype_code(shard.dtype)
    source_port = source.ports.primary_output.value_or(PortName("output"))
    lay = TensorLayout(shape=shape, strides=strides, offset=offset) if strides is not None else TensorLayout.contiguous(shape)
    builder = LogicalGraphBuilder(layer_idx=layer, role="denoise", stage=0, requests=shard.requests)
    src_val = builder.input("x", shape, dtype_code, producer=NodeId(source.op_id), port=source_port, layout=lay)
    builder.materialize_view(src_val, name=op_id)
    (emitted,) = builder.emit_logical_nodes(stage=0, requests=shard.requests, phase=PHASE)
    return replace(
        emitted, semantic_kind="tensor_view",
        ports=op_contracts.OpPortContract(
            primary_output=Slot.of(PortName("output")), materialized=Slot.of(False),
            alias_of=Slot.of(NodeId(source.op_id)), tensor_inputs=emitted.ports.tensor_inputs,
            tensor_outputs=(op_domain_contracts.TensorGeometry(
                PortName("output"), dtype=Slot.of(dtype_code), shape=Slot.of(shape),
                layout=Slot.of(op_domain_contracts.TensorLayoutDeclaration(shape=Slot.of(shape), strides=strides or (), offset=offset)),
                producer=Slot.of(NodeId(source.op_id)), producer_port=Slot.of(source_port), storage_bytes=Slot.of(0),
            ),),
        ),
    )


def _gate_residual_logical(
    shard: _Shard, prefix: str, residual: tuple[str, ...], projection: LogicalOpNode, modulation: LogicalOpNode,
    layer: int, rows: int, gate_slot: int,
) -> tuple[LogicalOpNode, ...]:
    """Bind per-video modulation, then apply the binary residual addition."""
    width, tokens_per_video, mod_cols = shard.hidden, rows // shard.batch, node_matrix_shape(modulation)[1]
    gate = _activation_view_logical(
        shard, prefix + "_gate_view", modulation, layer, (shard.batch, 1, width), (mod_cols, width, 1), gate_slot * width,
    )
    projected = _activation_view_logical(
        shard, prefix + "_projection_view", projection, layer, (shard.batch, tokens_per_video, width),
        (tokens_per_video * width, width, 1), 0,
    )
    scaled = shard.vector_logical(prefix + "_gate_scale", (projected.op_id, gate.op_id), layer, node_primary_shape(projected), "mul")
    flat = _activation_view_logical(shard, prefix + "_scaled_view", scaled, layer, (rows, width), (width, 1), 0)
    nodes = (gate, projected, scaled, flat)
    return nodes if not residual else (*nodes, shard.vector_logical(
        prefix + "_gate_add", (*residual, flat.op_id), layer, (rows, width), "elementwise",
    ))


def _dual_output_logical(
    shard: _Shard, prefix: str, ready: tuple[str, ...], attention: str, mod: LogicalOpNode,
    layer: int, rows: int, weights: Sequence[WeightTerm],
) -> tuple[LogicalOpNode, ...]:
    out_proj, fc1_weight, fc2_weight = weights
    hidden, inner = shard.hidden, shard.case.model.intermediate_size // shard.tp
    out = shard.linear_logical(prefix, (attention,), layer, rows, out_proj)
    skip = _gate_residual_logical(shard, prefix + ".attention", ready, out[-1], mod, layer, rows, _ATTENTION_GATE_SLOT)
    ffn_norm = replace(
        shard.vector_logical(prefix + ".adaln_ffn", (skip[-1].op_id, mod.op_id), layer, (rows, hidden), "layernorm"),
        semantics=Slot.of(AuxiliaryModelSemantics("dit_adaln", modulation_dim=hidden)),
    )
    fc1 = shard.linear_logical(prefix, (ffn_norm.op_id,), layer, rows, fc1_weight)
    gelu = shard.vector_logical(prefix + ".gelu", (fc1[-1].op_id,), layer, (rows, inner), "activation", activation="gelu")
    fc2 = shard.linear_logical(prefix, (gelu.op_id,), layer, rows, fc2_weight)
    final = _gate_residual_logical(shard, prefix + ".ffn", (skip[-1].op_id,), fc2[-1], mod, layer, rows, _FFN_GATE_SLOT)
    return (*out, *skip, ffn_norm, *fc1, gelu, *fc2, *final)


def _dual_block_logical(
    shard: _Shard, layer: int, ready: tuple[str, ...], image: int, text: int,
) -> tuple[list[LogicalOpNode], tuple[str, ...]]:
    prefix = f"dit.l{layer}.dual"
    mod_weight, qkv_weight, *output_weights = dit_dual_stream_terms(shard.case.model)
    sides, lengths, streams = (prefix + ".image", prefix + ".text"), (shard.batch * image, shard.batch * text), (ready[:1], ready[1:])
    nodes: list[LogicalOpNode] = []
    inputs: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]] = []
    for side, rows, stream in zip(sides, lengths, streams, strict=True):
        mod, norm = _modulate_logical(shard, side, stream, layer, rows, mod_weight)
        qkv, = shard.linear_logical(side, (norm.op_id,), layer, rows, qkv_weight)
        inputs.append((mod, norm, qkv))
        nodes.extend((mod, norm, qkv))
    attention = _attention_logical(shard, prefix, tuple(qkv.op_id for _, _, qkv in inputs), layer, image, text)
    nodes.extend(attention)
    source, width, outputs, row_offset = attention[-1], shard.heads * shard.case.model.head_dim, [], 0
    for side, rows, stream, (mod, _, _) in zip(sides, lengths, streams, inputs, strict=True):
        view = _activation_view_logical(shard, side + ".attention_view", source, layer, (rows, width), (width, 1), row_offset * width)
        output = _dual_output_logical(shard, side, stream, view.op_id, mod, layer, rows, output_weights)
        nodes.extend((view, *output))
        outputs.append(output[-1].op_id)
        row_offset += rows
    return nodes, tuple(outputs)


def _single_block_logical(
    shard: _Shard, layer: int, ready: tuple[str, ...], image: int, text: int,
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    prefix = f"dit.l{layer}.single"
    mod_weight, expand_weight, output_weight = dit_single_stream_terms(shard.case.model)
    rows, hidden, inner = shard.batch * (image + text), shard.hidden, shard.case.model.intermediate_size // shard.tp
    joins: tuple[LogicalOpNode, ...] = ()
    if len(ready) > 1:
        merge = shard.vector_logical(prefix + ".join_residual", ready, layer, (rows, hidden), "copy")
        joins, ready = (merge,), (merge.op_id,)
    mod, norm = _modulate_logical(shard, prefix, ready, layer, rows, mod_weight)
    expand, = shard.linear_logical(prefix, (norm.op_id,), layer, rows, expand_weight)
    attention = _attention_logical(shard, prefix, (expand.op_id,), layer, image, text)
    gelu = shard.vector_logical(prefix + ".gelu", (expand.op_id,), layer, (rows, inner), "activation", activation="gelu")
    concat = shard.vector_logical(prefix + ".concat", (attention[-1].op_id, gelu.op_id), layer, (rows, hidden // shard.tp + inner), "copy")
    output = shard.linear_logical(prefix, (concat.op_id,), layer, rows, output_weight)
    final = _gate_residual_logical(shard, prefix, ready, output[-1], mod, layer, rows, _ATTENTION_GATE_SLOT)
    return (*joins, mod, norm, expand, *attention, gelu, concat, *output, *final), (final[-1].op_id,)


def _cfg_output_logical(shard: _Shard, layer: int, ready: tuple[str, ...], image: int) -> tuple[LogicalOpNode, ...]:
    plan, rows = shard.plan, shard.batch * image
    mod_weight, noise_weight = dit_output_terms(shard.case.model)
    mod, norm = _modulate_logical(shard, "dit.final", ready, layer, rows, mod_weight)
    noise = shard.linear_logical("dit", (norm.op_id,), layer, rows, noise_weight)
    nodes: tuple[LogicalOpNode, ...] = (mod, norm, *noise)
    if plan.cfg_branches == 1:
        return nodes
    ready, payload = (noise[-1].op_id,), rows * plan.latent_width * shard.element_bytes
    if plan.cfg_degree > 1:
        gather = shard.comm_logical(
            "dit.cfg_gather", ready, layer, "allgather", "cfg", shard.cfg_group,
            (rows * plan.cfg_degree, plan.latent_width), payload, "hcom_allGather",
        )
        nodes, ready = (*nodes, gather), (gather.op_id,)
    return (*nodes, shard.vector_logical(
        "dit.cfg_guidance", ready, layer, (len(shard.requests) * image, plan.latent_width), "elementwise",
    ))


def lower_denoiser_logical(
    case: Case, plan: DenoiserPlan, views: tuple[RequestView, ...], replica: int, physical_rank: int | None,
    layer_limit: int | None, scope: str,
) -> tuple[LogicalOpNode, ...]:
    """Lower the selected TP/SP/CFG rank's joint image-text DiT body strictly as SSA ``LogicalOpNode``s."""
    shard = _shard(case, plan, views, replica, physical_rank)
    image, text = plan.image_tokens // (plan.ulysses * plan.ring), plan.text_tokens // (plan.ulysses * plan.ring)
    layers = case.model.layers if layer_limit is None else layer_limit
    if not 1 <= layers <= case.model.layers:
        raise ModelingError(f"dit_layer_limit_invalid:{layers}")
    nodes: list[LogicalOpNode] = []
    ready_deps: tuple[str, ...] = ()
    for layer in range(layers):
        layer_nodes, ready_deps = (_dual_block_logical if layer < plan.dual_layers else _single_block_logical)(
            shard, layer, ready_deps, image, text,
        )
        nodes.extend(layer_nodes)
    side_exits = frozenset(ready_deps[1:] if scope == "model" else ready_deps)
    nodes = [
        replace(n, is_component_exit=True, ports=replace(n.ports, component_exit=Slot.of(True)))
        if n.op_id in side_exits else n for n in nodes
    ]
    if scope == "model":
        nodes.extend(_cfg_output_logical(shard, layers - 1, ready_deps[:1], image))
    result: tuple[LogicalOpNode, ...] = tuple(nodes)
    return activation_quantization_logical(result, shard.dtype) if case.model.quant.value.activation_format not in {"bf16", "fp16"} else result
