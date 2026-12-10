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
from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.ops import gemm_op, vector_op
from mindie_agent.sim.catalog.projection_placement import placed_weight_shape
from mindie_agent.sim.catalog.weight_layer_terms import (
    dit_dual_stream_terms,
    dit_latent_width,
    dit_output_terms,
    dit_single_stream_terms,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    gelu_work,
)
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import AuxiliaryModelSemantics, RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.body_defaults import TargetGraphSet
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import activation_quantization
from mindie_agent.sim.prediction.values.rewrite import add_input_ports
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import project_json, wire_mapping
from mindie_agent.sim.schema.operators import (
    OpSpec,
    operator_choice,
)

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.weight_terms import WeightTerm
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.workload import RequestView

PHASE = "denoise_step"
_SPARSE_ATTENTION_SYMBOL = cann_symbols.BlockSparseAttention
_QKV_PORTS = ("query", "key", "value")
_ATTENTION_GATE_SLOT = 2
_FFN_GATE_SLOT = 5
_SOFTMAX_OPS_PER_SCORE = 5
_CFG_OPS_PER_EXTRA_BRANCH = 3
_QK_NORM_OPS_PER_ELEMENT = 5
_QKV_PLANES = len(_QKV_PORTS)
_DEPLOYMENT_OPTIONS = frozenset({
    "infer_steps", "dit_cache_method", "teacache_rel_l1_thresh", "teacache_warmup_steps",
    "teacache_rel_l1_distances", "sparse_attention_method", "sparse_attention_block_size",
    "sparse_attention_keep_blocks", "ulysses_degree", "ring_degree", "cfg_branches", "cfg_parallel",
    "step_cache_interval", "sparse_attention_op",
    "denoise_timesteps", "wan22_weight_switch_step", "high_noise_weight_prefix",
    "low_noise_weight_prefix", "latent_patches", "cfg_scale",
})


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
    features: DiffusionFeatureConfig, distances: tuple[float, ...], switch_step: JsonValue,
) -> tuple[_DenoiserStage, ...]:
    steps = features.infer_steps
    if switch_step is JsonNull.NULL:
        return (_DenoiserStage("target", 0, steps, _computed_steps(features, distances)),)
    if type(switch_step) is not int or not 0 < switch_step < steps:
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

    return stage("high_noise", 0, switch_step), stage("low_noise", switch_step, steps)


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
    def from_case(cls, case: Case, tokens: int, *, features: DiffusionFeatureConfig | None = None) -> DenoiserPlan:
        dit_config = declared_field(case.model.metadata, "dit_config")
        config = wire_mapping(project_json(dit_config.value), "dit_config") if dit_config.present else {}
        single_spine = declared_field(case.runtime.metadata, "single_spine")
        spine = wire_mapping(project_json(single_spine.value), "single_spine") if single_spine.present else {}
        requested = _config_section(_config_section(spine, "contract_inputs"), "requested_options")
        overrides = _config_section(requested, "diffusion_options")
        unknown = overrides.keys() - _DEPLOYMENT_OPTIONS
        if unknown:
            raise ModelingError(f"dit_option_unknown:{sorted(unknown)}")
        options = {**config, **overrides}
        if features is None:
            features = _deployment_features(options)
        if "denoise_timesteps" in options:
            features = replace(features, infer_steps=_integer_option(options, "denoise_timesteps"))
        text = _integer_option(config, "text_sequence_len")
        steps, branches = features.infer_steps, features.cfg_branches
        if any(type(value) is not int or value < 1 for value in (text, steps, branches)):
            raise ModelingError("dit_text_step_or_cfg_count_invalid")
        ulysses, ring = features.ulysses_degree, features.ring_degree
        cfg = 1
        if features.cfg_parallel:
            degree = _integer_option(options, "cfg_parallel")
            cfg = degree if degree > 1 else branches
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
        distances = _teacache_distances(options) if features.dit_cache_method == "teacache" else ()
        stages = _denoising_stages(features, distances, options.get("wan22_weight_switch_step", JsonNull.NULL))
        return cls(
            steps, tuple(step for stage in stages for step in stage.computed_steps), tokens, text,
            _integer_option(config, "double_stream_layers"), _rope_axes(config.get("rope_axes", [])),
            dit_latent_width(config), branches, cfg,
            ulysses, ring, block_size, keep_blocks, stages,
        )


def _config_section(config: JsonObject, name: str) -> JsonObject:
    return wire_mapping(project_json(config[name]), name) if name in config else {}


def _number(value: JsonValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"dit_numeric_option_required:{value!r}")


def _rope_axes(value: JsonValue) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ModelingError("dit_rope_axes_required")
    return tuple(int(_number(axis)) for axis in value)


def _integer_option(options: JsonObject, key: str, default: int | None = None) -> int:
    value = options[key] if default is None else options.get(key, default)
    if type(value) is not int:
        raise ModelingError(f"dit_integer_option_required:{key}={value!r}")
    return value


def _deployment_features(options: JsonObject) -> DiffusionFeatureConfig:
    """Project the composed case into typed denoising features."""
    method = str(options.get("dit_cache_method", ""))
    cfg_degree = _integer_option(options, "cfg_parallel")
    if cfg_degree < 1:
        raise ModelingError(f"dit_parallel_degree_invalid:cfg_parallel={cfg_degree!r}")
    sparse = str(options.get("sparse_attention_op", options.get("sparse_attention_method", "")))
    return DiffusionFeatureConfig(
        infer_steps=_integer_option(options, "infer_steps"),
        ulysses_degree=_integer_option(options, "ulysses_degree"),
        ring_degree=_integer_option(options, "ring_degree"),
        cfg_parallel=cfg_degree > 1,
        cfg_branches=_integer_option(options, "cfg_branches"),
        dit_cache_method=operator_choice(
            "none" if method == "no_cache" else method, ("none", "teacache", "step_cache", "taylorseer"),
        ),
        teacache_rel_l1_thresh=_number(options.get("teacache_rel_l1_thresh", 0)),
        teacache_warmup_steps=_integer_option(options, "teacache_warmup_steps", 0),
        step_cache_interval=_integer_option(options, "step_cache_interval", 0),
        sparse_attention_op=operator_choice(
            "none" if sparse == "no_sparse" else sparse,
            ("none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"),
        ),
        sparse_attention_block_size=_integer_option(options, "sparse_attention_block_size", 0),
        sparse_attention_keep_blocks=_integer_option(options, "sparse_attention_keep_blocks", 0),
    )


def _teacache_distances(options: JsonObject) -> tuple[float, ...]:
    field = "teacache_rel_l1_distances"
    raw = options.get(field)
    if not isinstance(raw, list):
        raise ModelingError("dit_teacache_requires_rescaled_rel_l1_trace")
    return tuple(_number(value) for value in raw)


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


def _packed_weight_bytes(op: OpSpec) -> int | float:
    if not op.quant.packed_weight_bytes.present:
        raise ModelingError(f"dit_packed_weight_bytes_invalid:{op.op_id}")
    return op.quant.packed_weight_bytes.value


@runtime_checkable
class DenoiserCostSummary(Protocol):
    def cost_summary(
        self, case: Case, graphs: Mapping[int, tuple[OpSpec, ...]], duration_ms: float,
    ) -> _DenoisingCost: ...


class DenoiserGraphs(TargetGraphSet):
    """Replica DAGs for one denoiser evaluation, with the video timestep schedule."""

    def __init__(
        self, case: Case, plan: DenoiserPlan, graphs: Mapping[int, tuple[OpSpec, ...]],
        request_views: Mapping[int, tuple[RequestView, ...]], scope: str,
    ) -> None:
        super().__init__(graphs, kernels=case.runtime.kernels,
                         selection={"profile": "diffusion_denoiser"}, scope=scope)
        self.plan = plan
        self.request_views = request_views

    def cost_summary(
        self, case: Case, graphs: Mapping[int, tuple[OpSpec, ...]], duration_ms: float,
    ) -> _DenoisingCost:
        """Report one forward pass's footprint and the full denoising schedule cost."""
        from mindie_agent.sim.catalog.cache import request_cache_breakdown

        plan = self.plan
        return {
            "infer_steps": plan.infer_steps,
            "computed_steps": plan.computed_steps,
            "denoise_stages": tuple({
                "weight_set": stage.weight_set,
                "start_step": stage.start_step,
                "stop_step": stage.stop_step,
                "computed_steps": stage.computed_steps,
            } for stage in plan.stages),
            "cfg_branches": plan.cfg_branches,
            "cfg_parallel": plan.cfg_degree,
            "dit_forward_ms": duration_ms * len(plan.computed_steps),
            "kv_bytes": request_cache_breakdown(
                case.model, case.runtime.parallel, plan.image_tokens + plan.text_tokens,
                runtime=Slot.of(case.runtime), phase=PHASE,
            )["total_bytes"],
            "matrix_weight_bytes_per_rank": {
                r: sum(_packed_weight_bytes(op) for op in items if op.family == "gemm")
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

    def comm(
        self, op_id: str, deps: tuple[str, ...], layer: int, family: str, axis: str,
        group: tuple[int, ...], shape: tuple[int, ...], payload: int, sent: int, abi: str,
    ) -> OpSpec:
        return comm_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            family=family, phase=PHASE, recipe=family, shape=shape,
            link_bytes=sent, dtype=self.dtype,
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName(axis)), group_ranks=group, comm_group_size=Slot.of(len(group)),
                steps=EMPTY_SLOT if abi else Slot.of(1),
            ),
            quant_contract=OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(self.dtype))),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(abi_id=Slot.of(abi) if abi else EMPTY_SLOT),
                transport=Slot.of(TransportExecutionDeclaration(collective=Slot.of(
                    CollectiveExecutionDeclaration(protocol=Slot.of(CollectiveKernelSpec(
                        algorithm="ring" if axis == "ring" else "auto", payload_bytes=payload,
                        dtype=parse_dtype_code(self.dtype),
                    ))),
                ))),
            ),
        )

    def linear(
        self, prefix: str, deps: tuple[str, ...], layer: int, rows: int, weight: WeightTerm,
    ) -> tuple[OpSpec, ...]:
        op_id = f"{prefix}.{weight.name}"
        width, depth, _ = placed_weight_shape(weight, self.case.runtime.parallel, 1)
        quant = weight.runtime_quant.value if weight.runtime_quant.present else self.case.model.quant.value
        packed = quant.weight_format not in {"bf16", "fp16"}
        abi = cann_symbols.QuantMatmulV4 if packed else cann_symbols.Matmul
        compute = Slot.of("mxfp8") if quant.execution_weight_scale_format() == "fp8_e8m0" else EMPTY_SLOT
        op = gemm_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            m=rows, n=width, k=depth, quant=quant, output_dtype=self.dtype,
            category=weight.category, phase=PHASE,
            quant_contract=OpQuantContract(compute_format=compute.map(op_enums.parse_numeric_format)),
            execution=OpExecutionContract(lowering=OpLoweringContract(abi_id=Slot.of(abi))),
        )
        if packed:
            precision = replace(op.precision_abi.value, weight_layout="FRACTAL_NZ")
            op = replace(op, precision_abi=Slot.of(precision), quant=replace(
                op.quant, precision_abi_signature=Slot.of(precision.abi_signature),
            ))
        if weight.shard != "in_tp" or self.tp == 1:
            return (op,)
        payload = rows * width * self.element_bytes
        return (op, self.comm(
            op_id + ".allreduce", (op_id,), layer, "allreduce", "tp", self.tp_group,
            (rows, width), payload, 2 * (payload // self.tp) * (self.tp - 1), "hcom_allReduce",
        ))

    def vector(
        self, op_id: str, deps: tuple[str, ...], layer: int, shape: tuple[int, ...],
        ops_per_element: float, family: str, *, abi: str = "", read: float | None = None,
        recipe: str | None = None, activation: Literal["gelu", "none"] = "none",
    ) -> OpSpec:
        return vector_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            elements=prod(shape), ops_per_element=ops_per_element if activation == "none" else sum(gelu_work(1, activation)),
            dtype=self.dtype,
            family=family, phase=PHASE, recipe=recipe or family, shape=Slot.of(shape), read_bytes_override=Slot.of(read) if read is not None else EMPTY_SLOT,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(abi_id=Slot.of(abi) if abi else EMPTY_SLOT),
                pointwise=OpPointwiseContract(activation=Slot.of("gelu") if activation == "gelu" else EMPTY_SLOT),
            ),
        )


def _shard(case: Case, plan: DenoiserPlan, views: tuple[RequestView, ...],
           replica: int, rank: int | None) -> _Shard:
    topology = Topology(case.machine, case.runtime.parallel)
    # Explicit placement is ordered by (CFG branch, ring shard, Ulysses shard, TP lane).
    ranks = tuple(topology.ranks(replica, 0))
    tp = case.runtime.parallel.tp
    t_step, u_step, r_step = 1, tp, tp * plan.ulysses
    c_step = r_step * plan.ring
    if rank is not None and rank not in ranks:
        raise ModelingError(f"dit_rank_outside_replica:{rank}:{replica}")
    index = ranks.index(rank) if rank is not None else 0
    groups = tuple(
        tuple(ranks[index - index // stride % degree * stride + peer * stride] for peer in range(degree))
        for stride, degree in ((t_step, tp), (u_step, plan.ulysses),
                               (r_step, plan.ring), (c_step, plan.cfg_degree))
    )
    return _Shard(case, plan, tuple(view.request_id for view in views), *groups)


def _attention_score(
    shard: _Shard, prefix: str, ports: Sequence[Mapping[str, str]], layer: int, seq: int,
) -> OpSpec:
    plan = shard.plan
    heads, dim = shard.heads // plan.ulysses, shard.case.model.head_dim
    kv_seq = seq * plan.ring
    selected = kv_seq
    abi = cann_symbols.FusedInferAttentionScore
    mask_bytes = 0
    sparse = plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None
    if plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None:
        selected = plan.sparse_block_size * plan.sparse_keep_blocks
        mask_bytes = shard.batch * heads * (seq // plan.sparse_block_size) * plan.sparse_keep_blocks * 4
        abi = _SPARSE_ATTENTION_SYMBOL
    pairs = shard.batch * seq * selected
    shape = (seq, kv_seq, heads, dim)
    tensor_bytes = shard.batch * seq * heads * dim * shard.element_bytes
    read = tensor_bytes + 2 * tensor_bytes * plan.ring + mask_bytes
    op = OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=f"{prefix}.attention.0", family="attention", phase=PHASE,
        stage=0, layer=layer, requests=shard.requests,
        deps=tuple({port['op']: None for port in ports}),
        semantic_shape=shape,
        local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=4 * pairs * heads * dim, vector_ops=_SOFTMAX_OPS_PER_SCORE * pairs * heads,
        hbm_bytes=read + tensor_bytes, mte2_bytes=read, mte3_bytes=tensor_bytes,
        recipe="dit_flash_attention", dtype=shard.dtype,
        ports=OpPortContract(
            primary_output=Slot.of(PortName("out")) if sparse else EMPTY_SLOT,
            output_shape=Slot.of((shard.batch * seq, heads * dim)),
        ),
        quant=OpQuantContract(kv_cache_dtype=Slot.of(DTypeCode(shard.dtype))),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(abi_id=Slot.of(abi)),
            attention=OpAttentionContract(
                noncausal=Slot.of(True), attention_batch=Slot.of(shard.batch), kv_layout=Slot.of("ND"),
                sequences=(SequenceLengthPair(seq, kv_seq),) * shard.batch, local_pairs=Slot.of(pairs),
                kv_block_size=Slot.of(plan.sparse_block_size) if plan.sparse_block_size is not None else EMPTY_SLOT,
                sel_topk=Slot.of(plan.sparse_keep_blocks) if plan.sparse_keep_blocks is not None else EMPTY_SLOT,
            ),
            fusion=OpFusionContract(fusion_role=Slot.of("block_sparse_attention") if sparse else EMPTY_SLOT),
            kernels=Slot.of(KernelExecutionDeclarations(
                block_shape=Slot.of((plan.sparse_block_size, plan.sparse_block_size)),
                sparse_keep_blocks=Slot.of(plan.sparse_keep_blocks),
            )) if plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None else EMPTY_SLOT,
        ),
    )
    return add_input_ports(op, ports)


def _with_attention_ports(
    op: OpSpec, shard: _Shard, shape: tuple[int, ...], names: Iterable[str],
) -> OpSpec:
    return op.with_ports(replace(op.ports, tensor_outputs=tuple(
        TensorGeometry(
            PortName(name), dtype=Slot.of(DTypeCode(shard.dtype)), shape=Slot.of(shape),
            layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape), format="ND")),
        ) for name in names
    )))


def _sequence_exchange(shard: _Shard, op_id: str, source: str, layer: int, elements: int) -> OpSpec:
    degree = shard.plan.ulysses
    payload = elements * shard.element_bytes
    return shard.comm(op_id, (source,), layer, "alltoall", "ulysses", shard.ulysses_group, (elements,),
                      payload, payload // degree * (degree - 1), "hcom_alltoall")


def _gather_ring_kv(
    shard: _Shard, prefix: str, layer: int, qkv_shape: tuple[int, ...], ports: Sequence[Mapping[str, str]],
) -> list[OpSpec]:
    # The sealed FIA ABI provides a dense result over gathered KV.
    # Each ring allgather forwards one shard per hop.
    degree = shard.plan.ring
    shape = (qkv_shape[0] * degree, *qkv_shape[1:])
    payload = prod(qkv_shape) * shard.element_bytes
    gathers = []
    kv_names: tuple[str, ...] = _QKV_PORTS[1:]
    for name, port in zip(kv_names, ports, strict=True):
        op = shard.comm(
            f"{prefix}.ring_{name}", (port["op"],), layer, "allgather", "ring", shard.ring_group,
            shape, payload, payload * (degree - 1), "hcom_allGather",
        )
        gathers.append(add_input_ports(op, (port,)))
    return gathers


def _attention(
    shard: _Shard, prefix: str, deps: tuple[str, ...], layer: int, image: int, text: int,
) -> list[OpSpec]:
    plan = shard.plan
    rows = shard.batch * (image + text)
    heads, dim = shard.heads, shard.case.model.head_dim
    norm_rope = DiffusionNormRopeParams(shard.batch, heads, dim, image, text, rope_axes=plan.rope_axes)
    rope = shard.vector(
        prefix + ".qk_norm_rope", deps, layer, (2, rows, heads, dim), _QK_NORM_OPS_PER_ELEMENT, "norm_rope_concat",
        abi="RmsNormRopeConcatFused",
        read=(_QKV_PLANES * rows * heads * dim + 4 * shard.batch * image * dim + 2 * dim) * shard.element_bytes,
    )
    rope = replace(
        rope, execution=replace(
            rope.execution, attention=replace(rope.execution.attention, rotated_tokens=Slot.of(image)),
            kernels=Slot.of(KernelExecutionDeclarations(diffusion=Slot.of(DiffusionKernelSpec(
                variant="norm_rope_concat", dtype=parse_dtype_code(shard.dtype),
                output_dtype=parse_dtype_code(shard.dtype), norm_rope=Slot.of(norm_rope),
            )))),
        ),
        vector_ops=sum(norm_rope.arithmetic()),
        mte3_bytes=_QKV_PLANES * rows * heads * dim * shard.element_bytes,
        hbm_bytes=rope.mte2_bytes + _QKV_PLANES * rows * heads * dim * shard.element_bytes,
        semantics=Slot.of(RotaryPositionalSemantics(
            "mrope_3d", sum(plan.rope_axes), plan.rope_axes, "cached_cos_sin_index",
        )),
    )
    seq = (image + text) * plan.ulysses
    qkv_shape = (seq, shard.batch, heads // plan.ulysses, dim)
    plane_elements = prod(qkv_shape)
    if plan.ulysses > 1:
        elements = len(_QKV_PORTS) * plane_elements
        rope = _with_attention_ports(rope, shard, (elements,), ("output",))
        exchanged = _sequence_exchange(shard, prefix + ".ulysses_qkv", rope.op_id, layer, elements)
        views = [
            _activation_view(shard, f"{exchanged.op_id}.{name}", exchanged, layer,
                             qkv_shape, None, index * plane_elements)
            for index, name in enumerate(_QKV_PORTS)
        ]
        ops = [rope, exchanged, *views]
        ports = tuple({"op": view.op_id, "output": "output"} for view in views)
    else:
        ops = [_with_attention_ports(rope, shard, qkv_shape, _QKV_PORTS)]
        ports = tuple({"op": rope.op_id, "output": name} for name in _QKV_PORTS)
    if plan.ring > 1:
        gathers = _gather_ring_kv(shard, prefix, layer, qkv_shape, ports[1:])
        ops.extend(gathers)
        ports = (ports[0], *({"op": op.op_id, "output": "output"} for op in gathers))
    score = _attention_score(shard, prefix, ports, layer, seq)
    ops.append(score)
    if plan.ulysses > 1:
        packed = _activation_view(
            shard, prefix + ".ulysses_send_view", score, layer, (plane_elements,), None, 0,
        )
        exchanged = _sequence_exchange(shard, prefix + ".ulysses_output", packed.op_id, layer, plane_elements)
        output = _activation_view(
            shard, prefix + ".ulysses_output_view", exchanged, layer, (rows, heads * dim), None, 0,
        )
        ops.extend((packed, exchanged, output))
    return ops


def _modulate(
    shard: _Shard, prefix: str, ready: tuple[str, ...], layer: int, rows: int, weight: WeightTerm,
) -> tuple[OpSpec, OpSpec]:
    mod, = shard.linear(prefix, (), layer, shard.batch, weight)
    norm = shard.vector(
        prefix + ".adaln_attention", (*ready, mod.op_id), layer, (rows, shard.hidden), 8, "layernorm",
        read=(rows + 2 * shard.batch) * shard.hidden * shard.element_bytes,
    )
    return mod, norm.with_semantics(AuxiliaryModelSemantics("dit_adaln", modulation_dim=shard.hidden))


def _activation_view(
    shard: _Shard, op_id: str, source: OpSpec, layer: int, shape: tuple[int, ...],
    strides: tuple[int, ...] | None, offset: int,
) -> OpSpec:
    view = OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=op_id, family="tensor_view", phase=PHASE, stage=0, layer=layer,
        requests=shard.requests, deps=(source.op_id,), semantic_shape=shape,
        local_shape=shape, padded_shape=shape, launch_shape=shape, recipe="row_view", dtype=shard.dtype,
    )
    source_port = source.ports.primary_output.value_or(PortName("output"))
    return view.with_ports(OpPortContract(
        primary_output=Slot.of(PortName("output")), materialized=Slot.of(False),
        alias_of=Slot.of(NodeId(source.op_id)),
        tensor_outputs=(TensorGeometry(
            PortName("output"), dtype=Slot.of(DTypeCode(shard.dtype)), shape=Slot.of(shape),
            layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape), strides=strides or (), offset=offset)),
            producer=Slot.of(NodeId(source.op_id)), producer_port=Slot.of(source_port), storage_bytes=Slot.of(0),
        ),),
    ))


def _gate_residual(
    shard: _Shard, prefix: str, residual: tuple[str, ...], projection: OpSpec, modulation: OpSpec,
    layer: int, rows: int, gate_slot: int,
) -> tuple[OpSpec, ...]:
    """Bind per-video modulation, then apply the binary residual addition."""
    width = shard.hidden
    tokens_per_video = rows // shard.batch
    gate = _activation_view(
        shard, prefix + "_gate_view", modulation, layer, (shard.batch, 1, width),
        (modulation.local_shape[1], width, 1), gate_slot * width,
    )
    projected = _activation_view(
        shard, prefix + "_projection_view", projection, layer, (shard.batch, tokens_per_video, width),
        (tokens_per_video * width, width, 1), 0,
    )
    scaled = shard.vector(
        prefix + "_gate_scale", (projected.op_id, gate.op_id), layer, projected.local_shape, 1, "mul",
        read=(rows + shard.batch) * width * shard.element_bytes,
    )
    flat = _activation_view(shard, prefix + "_scaled_view", scaled, layer, (rows, width), (width, 1), 0)
    ops = (gate, projected, scaled, flat)
    if not residual:
        return ops
    return (*ops, shard.vector(
        prefix + "_gate_add", (*residual, flat.op_id), layer, (rows, width), 1, "elementwise",
    ))


def _dual_output(
    shard: _Shard, prefix: str, ready: tuple[str, ...], attention: str, mod: OpSpec,
    layer: int, rows: int, weights: Sequence[WeightTerm],
) -> tuple[OpSpec, ...]:
    out_proj, fc1_weight, fc2_weight = weights
    hidden, inner = shard.hidden, shard.case.model.intermediate_size // shard.tp
    shape = (rows, hidden)
    out = shard.linear(prefix, (attention,), layer, rows, out_proj)
    skip = _gate_residual(shard, prefix + ".attention", ready, out[-1], mod, layer, rows, _ATTENTION_GATE_SLOT)
    ffn_norm = shard.vector(prefix + ".adaln_ffn", (skip[-1].op_id, mod.op_id), layer, shape, 8, "layernorm",
                            read=(rows + 2 * shard.batch) * hidden * shard.element_bytes).with_semantics(
        AuxiliaryModelSemantics("dit_adaln", modulation_dim=hidden),
    )
    fc1 = shard.linear(prefix, (ffn_norm.op_id,), layer, rows, fc1_weight)
    gelu = shard.vector(prefix + ".gelu", (fc1[-1].op_id,), layer, (rows, inner), 0,
                        "activation", activation="gelu")
    fc2 = shard.linear(prefix, (gelu.op_id,), layer, rows, fc2_weight)
    final = _gate_residual(shard, prefix + ".ffn", (skip[-1].op_id,), fc2[-1], mod, layer, rows, _FFN_GATE_SLOT)
    return (*out, *skip, ffn_norm, *fc1, gelu, *fc2, *final)


def _dual_block(
    shard: _Shard, layer: int, ready: tuple[str, ...], image: int, text: int,
) -> tuple[list[OpSpec], tuple[str, ...]]:
    prefix = f"dit.l{layer}.dual"
    mod_weight, qkv_weight, *output_weights = dit_dual_stream_terms(shard.case.model)
    sides = (prefix + ".image", prefix + ".text")
    lengths = (shard.batch * image, shard.batch * text)
    streams = (ready[:1], ready[1:])
    ops: list[OpSpec] = []
    inputs: list[tuple[OpSpec, OpSpec, OpSpec]] = []
    for side, rows, stream in zip(sides, lengths, streams, strict=True):
        mod, norm = _modulate(shard, side, stream, layer, rows, mod_weight)
        qkv, = shard.linear(side, (norm.op_id,), layer, rows, qkv_weight)
        inputs.append((mod, norm, qkv))
        ops.extend((mod, norm, qkv))
    attention = _attention(shard, prefix, tuple(qkv.op_id for _, _, qkv in inputs), layer, image, text)
    ops.extend(attention)
    source = attention[-1]
    width = shard.heads * shard.case.model.head_dim
    outputs = []
    row_offset = 0
    for side, rows, stream, (mod, _, _) in zip(sides, lengths, streams, inputs, strict=True):
        view = _activation_view(shard, side + ".attention_view", source, layer,
                                (rows, width), (width, 1), row_offset * width)
        ops.append(view)
        output = _dual_output(shard, side, stream, view.op_id, mod, layer, rows, output_weights)
        ops.extend(output)
        outputs.append(output[-1].op_id)
        row_offset += rows
    return ops, tuple(outputs)


def _single_block(
    shard: _Shard, layer: int, ready: tuple[str, ...], image: int, text: int,
) -> tuple[tuple[OpSpec, ...], tuple[str, ...]]:
    prefix = f"dit.l{layer}.single"
    mod_weight, expand_weight, output_weight = dit_single_stream_terms(shard.case.model)
    rows = shard.batch * (image + text)
    hidden, inner = shard.hidden, shard.case.model.intermediate_size // shard.tp
    local_hidden = hidden // shard.tp
    joins: tuple[OpSpec, ...] = ()
    if len(ready) > 1:
        merge = shard.vector(prefix + ".join_residual", ready, layer, (rows, hidden), 0, "copy",
                             recipe="qkv_concatenate")
        joins = (merge,)
        ready = (merge.op_id,)
    mod, norm = _modulate(shard, prefix, ready, layer, rows, mod_weight)
    expand, = shard.linear(prefix, (norm.op_id,), layer, rows, expand_weight)
    attention = _attention(shard, prefix, (expand.op_id,), layer, image, text)
    gelu = shard.vector(prefix + ".gelu", (expand.op_id,), layer, (rows, inner), 0,
                        "activation", activation="gelu")
    concat = shard.vector(prefix + ".concat", (attention[-1].op_id, gelu.op_id),
                          layer, (rows, local_hidden + inner), 0, "copy", recipe="qkv_concatenate")
    output = shard.linear(prefix, (concat.op_id,), layer, rows, output_weight)
    final = _gate_residual(shard, prefix, ready, output[-1], mod, layer, rows, _ATTENTION_GATE_SLOT)
    return (*joins, mod, norm, expand, *attention, gelu, concat, *output, *final), (final[-1].op_id,)


def _cfg_output(shard: _Shard, layer: int, ready: tuple[str, ...], image: int) -> tuple[OpSpec, ...]:
    plan = shard.plan
    rows = shard.batch * image
    mod_weight, noise_weight = dit_output_terms(shard.case.model)
    mod, norm = _modulate(shard, "dit.final", ready, layer, rows, mod_weight)
    noise = shard.linear("dit", (norm.op_id,), layer, rows, noise_weight)
    ops = (mod, norm, *noise)
    if plan.cfg_branches == 1:
        return ops
    ready = (noise[-1].op_id,)
    payload = rows * plan.latent_width * shard.element_bytes
    if plan.cfg_degree > 1:
        gather = shard.comm(
            "dit.cfg_gather", ready, layer, "allgather", "cfg", shard.cfg_group,
            (rows * plan.cfg_degree, plan.latent_width),
            payload, payload * (plan.cfg_degree - 1), "hcom_allGather",
        )
        ops = (*ops, gather)
        ready = (gather.op_id,)
    videos = len(shard.requests) * image
    return (*ops, shard.vector(
        "dit.cfg_guidance", ready, layer, (videos, plan.latent_width), _CFG_OPS_PER_EXTRA_BRANCH * (plan.cfg_branches - 1), "elementwise",
        read=videos * plan.latent_width * plan.cfg_branches * shard.element_bytes,
    ))


def lower_denoiser(
    case: Case, plan: DenoiserPlan, views: tuple[RequestView, ...], replica: int, physical_rank: int | None,
    layer_limit: int | None, scope: str,
) -> tuple[OpSpec, ...]:
    """Lower the selected TP/SP/CFG rank's joint image-text DiT body."""
    shard = _shard(case, plan, views, replica, physical_rank)
    image = plan.image_tokens // (plan.ulysses * plan.ring)
    text = plan.text_tokens // (plan.ulysses * plan.ring)
    layers = case.model.layers if layer_limit is None else layer_limit
    if not 1 <= layers <= case.model.layers:
        raise ModelingError(f"dit_layer_limit_invalid:{layers}")
    ops: list[OpSpec] = []
    ready: tuple[str, ...]
    ready = ()
    for layer in range(layers):
        build = _dual_block if layer < plan.dual_layers else _single_block
        layer_ops, ready = build(shard, layer, ready, image, text)
        ops.extend(layer_ops)
    # Both streams are results of a dual-stream block. The image head consumes
    # only the image state, while the text state exits the joint block.
    side_exits = frozenset(ready[1:] if scope == "model" else ready)
    ops = [replace(op, ports=replace(op.ports, component_exit=Slot.of(True))) if op.op_id in side_exits else op
           for op in ops]
    if scope == "model":
        ops.extend(_cfg_output(shard, layers - 1, ready[:1], image))
    if case.model.quant.value.activation_format not in {"bf16", "fp16"}:
        ops = activation_quantization(ops, shard.dtype)
    return tuple(ops)
