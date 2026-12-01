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

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import Literal, cast

from mindie_agent.sim.catalog.ops import comm_op, gemm_op, vector_op
from mindie_agent.sim.catalog.projection_placement import placed_weight_shape
from mindie_agent.sim.catalog.weight_layer_terms import (
    dit_dual_stream_terms,
    dit_latent_width,
    dit_output_terms,
    dit_single_stream_terms,
)
from mindie_agent.sim.catalog.weight_terms import WeightTerm
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.prediction.body_defaults import TargetGraphSet
from mindie_agent.sim.prediction.operators.vector.ring_update import make_ring_update_op
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.transforms import activation_quantization
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

PHASE = "denoise_step"
_DEPLOYMENT_OPTIONS = frozenset({
    "infer_steps", "dit_cache_method", "teacache_rel_l1_thresh", "teacache_warmup_steps",
    "teacache_rel_l1_distances", "sparse_attention_method", "sparse_attention_block_size",
    "sparse_attention_keep_blocks", "ulysses_degree", "ring_degree", "cfg_branches", "cfg_parallel",
    "step_cache_interval", "sparse_attention_op",
})


def diffusion_lanes(options: Mapping[str, object]) -> int:
    lanes = 1
    for axis in ("ulysses_degree", "ring_degree", "cfg_parallel"):
        degree = options.get(axis, 1)
        if type(degree) is not int or degree < 1:
            raise ModelingError(f"dit_parallel_degree_invalid:{axis}={degree!r}")
        lanes *= degree
    return lanes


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
    accumulated = 0
    for step, distance in enumerate(distances, start=1):
        if not isfinite(distance) or distance < 0:
            raise ModelingError(f"dit_teacache_distance_invalid:{step}:{distance}")
        accumulated += distance
        if step < warmup or step == steps - 1 or accumulated >= threshold:
            computed.append(step)
            accumulated = 0
    return tuple(computed)


@dataclass(frozen=True, slots=True)
class DenoisingPlan:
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

    @classmethod
    def from_case(cls, case: Case, tokens: int, *, features: DiffusionFeatureConfig | None = None) -> "DenoisingPlan":
        config = dict(case.model.metadata)["dit_config"]
        spine = dict(case.runtime.metadata)["single_spine"]
        overrides = spine["contract_inputs"]["requested_options"].get("diffusion_options", ())
        unknown = dict(overrides).keys() - _DEPLOYMENT_OPTIONS
        if unknown:
            raise ModelingError(f"dit_option_unknown:{sorted(unknown)}")
        options = {**config, **dict(overrides)}
        if features is None:
            features = _deployment_features(options)
        text, steps, branches = config["text_sequence_len"], features.infer_steps, features.cfg_branches
        if any(type(value) is not int or value < 1 for value in (text, steps, branches)):
            raise ModelingError("dit_text_step_or_cfg_count_invalid")
        ulysses, ring = features.ulysses_degree, features.ring_degree
        cfg = options["cfg_parallel"] if features.cfg_parallel and options["cfg_parallel"] > 1 else (
            branches if features.cfg_parallel else 1)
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
        return cls(
            steps, _computed_steps(features, distances), tokens, text,
            config["double_stream_layers"], tuple(config["rope_axes"]),
            dit_latent_width(config), branches, cfg,
            ulysses, ring, block_size, keep_blocks,
        )


def _deployment_features(options: Mapping[str, object]) -> DiffusionFeatureConfig:
    """Project composed-case options at the legacy graph entry point."""
    method = options["dit_cache_method"]
    cfg_degree = options["cfg_parallel"]
    if type(cfg_degree) is not int or cfg_degree < 1:
        raise ModelingError(f"dit_parallel_degree_invalid:cfg_parallel={cfg_degree!r}")
    sparse = options.get("sparse_attention_op", options["sparse_attention_method"])
    return DiffusionFeatureConfig(
        infer_steps=cast(int, options["infer_steps"]),
        ulysses_degree=cast(int, options["ulysses_degree"]),
        ring_degree=cast(int, options["ring_degree"]),
        cfg_parallel=cfg_degree > 1,
        cfg_branches=cast(int, options["cfg_branches"]),
        dit_cache_method=cast(Literal["none", "teacache", "step_cache", "taylorseer"],
                              "none" if method == "no_cache" else method),
        teacache_rel_l1_thresh=float(cast(float, options.get("teacache_rel_l1_thresh", 0.0))),
        teacache_warmup_steps=cast(int, options.get("teacache_warmup_steps", 0)),
        step_cache_interval=cast(int, options.get("step_cache_interval", 0)),
        sparse_attention_op=cast(Literal["none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"],
                                 "none" if sparse == "no_sparse" else sparse),
        sparse_attention_block_size=cast(int, options.get("sparse_attention_block_size", 0)),
        sparse_attention_keep_blocks=cast(int, options.get("sparse_attention_keep_blocks", 0)),
    )


def _teacache_distances(options: Mapping[str, object]) -> tuple[float, ...]:
    match options.get("teacache_rel_l1_distances"):
        case tuple() | list() as distances:
            return tuple(distances)
        case _:
            raise ModelingError("dit_teacache_requires_rescaled_rel_l1_trace")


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


class DenoisingGraphs(TargetGraphSet):
    """Replica DAGs for one denoiser evaluation, with the video timestep schedule."""

    def __init__(self, case: Case, plan: DenoisingPlan, graphs, request_views, scope: str):
        super().__init__(graphs, kernels=case.runtime.kernels,
                         selection={"profile": "diffusion_denoiser"}, scope=scope)
        self.plan = plan
        self.request_views = request_views

    def cost_summary(
        self, case: Case, graphs: Mapping[int, tuple[OpSpec, ...]], duration_ms: float,
    ) -> dict[str, object]:
        """Report one forward pass's footprint and the full denoising schedule cost."""
        from mindie_agent.sim.catalog.cache import request_cache_breakdown

        plan = self.plan
        return {
            "infer_steps": plan.infer_steps,
            "computed_steps": plan.computed_steps,
            "cfg_branches": plan.cfg_branches,
            "cfg_parallel": plan.cfg_degree,
            "dit_forward_ms": duration_ms * len(plan.computed_steps),
            "kv_bytes": request_cache_breakdown(
                case.model, case.runtime.parallel, plan.image_tokens + plan.text_tokens,
                runtime=case.runtime, phase=PHASE,
            )["total_bytes"],
            "matrix_weight_bytes_per_rank": {
                r: sum(dict(op.metadata)["packed_weight_bytes"] for op in items if op.family == "gemm")
                for r, items in graphs.items()
            },
        }


@dataclass(frozen=True, slots=True)
class _Shard:
    case: Case
    plan: DenoisingPlan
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
        quant = self.case.model.quant
        return "fp16" if quant.activation_format == "fp16" else self.case.model.activation_dtype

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

    def comm(self, op_id, deps, layer, family, axis, group, shape, payload, sent, abi):
        stride = {
            "tp": 1, "ulysses": self.tp, "ring": self.tp * self.plan.ulysses,
            "cfg": self.tp * self.plan.ulysses * self.plan.ring,
        }[axis]
        return replace(comm_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            family=family, phase=PHASE, recipe=family, shape=shape,
            link_bytes=sent,
            metadata=(
                ("group_axis", axis), ("group_ranks", group), ("comm_group_size", len(group)),
                ("group_rank_stride", stride),
                ("comm_payload_bytes", payload), ("output_format", self.dtype),
                ("element_bytes", self.element_bytes),
            ) + ((("abi_id", abi),) if abi else (("steps", 1),)),
        ), dtype=self.dtype)

    def linear(self, prefix, deps, layer, rows, weight: WeightTerm):
        op_id = f"{prefix}.{weight.name}"
        width, depth, _ = placed_weight_shape(weight, self.case.runtime.parallel, 1)
        quant = weight.runtime_quant or self.case.model.quant
        packed = quant.weight_format not in {"bf16", "fp16"}
        abi = "aclnnQuantMatmulV4" if packed else "aclnnMatmul"
        meta = (("abi_id", abi),)
        if quant.execution_weight_scale_format() == "fp8_e8m0":
            meta += (("compute_format", "mxfp8"),)
        op = gemm_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            m=rows, n=width, k=depth, quant=quant, output_dtype=self.dtype,
            category=weight.category, phase=PHASE,
            metadata=meta,
        )
        if packed:
            precision = replace(op.precision_abi, weight_layout="FRACTAL_NZ")
            op = replace(op, precision_abi=precision, metadata=tuple({
                **dict(op.metadata), "precision_abi_signature": precision.abi_signature,
            }.items()))
        if weight.shard != "in_tp" or self.tp == 1:
            return (op,)
        payload = rows * width * self.element_bytes
        return (op, self.comm(
            op_id + ".allreduce", (op_id,), layer, "allreduce", "tp", self.tp_group,
            (rows, width), payload, 2 * (payload // self.tp) * (self.tp - 1), "hcom_allReduce",
        ))

    def vector(self, op_id, deps, layer, shape, ops_per_element, family, *, abi="", read=None):
        return vector_op(
            op_id=op_id, deps=deps, stage=0, layer=layer, requests=self.requests,
            elements=prod(shape), ops_per_element=ops_per_element, dtype=self.dtype,
            family=family, phase=PHASE, recipe=family, shape=shape, read_bytes_override=read,
            metadata=(("abi_id", abi),) if abi else (),
        )


def _shard(case: Case, plan: DenoisingPlan, views: tuple[RequestView, ...],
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


def _attention_score(shard: _Shard, prefix, deps, layer, seq, round_index):
    plan = shard.plan
    heads, dim = shard.heads // plan.ulysses, shard.case.model.head_dim
    selected = seq
    abi = "aclnnFusedInferAttentionScore"
    mask_bytes = 0
    if plan.sparse_block_size is not None:
        selected = plan.sparse_block_size * plan.sparse_keep_blocks
        mask_bytes = shard.batch * heads * (seq // plan.sparse_block_size) * plan.sparse_keep_blocks * 4
        abi = "aclnnGenericBlockSparseAttention"
    pairs = shard.batch * seq * selected
    shape = (seq, seq, heads, dim)
    tensor_bytes = shard.batch * seq * heads * dim * shard.element_bytes
    read = 3 * tensor_bytes + mask_bytes
    # Ring merges consume per-query online softmax statistics as well as the output.
    stats_bytes = shard.batch * seq * heads * 2 * 8 * 4 if plan.ring > 1 else 0
    write = tensor_bytes + stats_bytes
    native = (("abi_id", abi),)
    if plan.sparse_block_size is not None:
        native += (("fusion_role", "block_sparse"),)
    if plan.ring > 1:
        native = (("symbol_or_kernel", "aclnnFlashAttentionScore"),)
    return OpSpec(
        op_id=f"{prefix}.attention.{round_index}", family="attention", phase=PHASE,
        stage=0, layer=layer, requests=shard.requests, deps=deps,
        semantic_shape=(seq, seq * plan.ring, heads, dim),
        local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=4 * pairs * heads * dim, vector_ops=5 * pairs * heads,
        hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write,
        recipe="dit_flash_attention", dtype=shard.dtype,
        returns=("softmax_max", "softmax_sum") if stats_bytes else (),
        metadata=native + (
            ("noncausal", True), ("attention_batch", shard.batch),
            ("local_pairs", pairs), ("sparse_block_size", plan.sparse_block_size),
            ("sparse_keep_blocks", plan.sparse_keep_blocks),
        ),
    )


def _sequence_exchange(shard: _Shard, op_id, deps, layer, rows, planes):
    degree = shard.plan.ulysses
    shape = (planes, rows, shard.heads, shard.case.model.head_dim)
    payload = planes * rows * shard.heads * shard.case.model.head_dim * shard.element_bytes
    return shard.comm(op_id, deps, layer, "alltoall", "ulysses", shard.ulysses_group, shape,
                      payload, payload // degree * (degree - 1), "hcom_alltoall")


def _attention(shard: _Shard, prefix, deps, layer, image, text):
    plan = shard.plan
    rows = shard.batch * (image + text)
    heads, dim = shard.heads, shard.case.model.head_dim
    rope = shard.vector(
        prefix + ".qk_norm_rope", deps, layer, (2, rows, heads, dim), 5, "rotary",
        abi="RmsNormRopeConcatFused",
        read=(3 * rows * heads * dim + 4 * shard.batch * image * dim + 2 * dim) * shard.element_bytes,
    )
    rope = replace(
        rope, vector_ops=rope.vector_ops + 6 * shard.batch * image * heads * dim,
        mte3_bytes=3 * rows * heads * dim * shard.element_bytes,
        hbm_bytes=rope.mte2_bytes + 3 * rows * heads * dim * shard.element_bytes,
        metadata=rope.metadata + (("rope_axes", plan.rope_axes), ("rotated_tokens", image)),
    )
    ops = [rope]
    if plan.ulysses > 1:
        ops.append(_sequence_exchange(shard, prefix + ".ulysses_qkv", (rope.op_id,), layer, rows, 3))
    qkv = ops[-1].op_id
    seq = (image + text) * plan.ulysses
    local = _attention_score(shard, prefix, (qkv,), layer, seq, 0)
    ops.append(local)
    remote_key = qkv
    accumulated = local.op_id
    for step in range(1, plan.ring):
        shape = (2, shard.batch, seq, heads // plan.ulysses, dim)
        payload = 2 * rows * heads * dim * shard.element_bytes
        shift = shard.comm(
            f"{prefix}.ring_kv.{step}", (remote_key,), layer, "p2p_send_recv", "ring", shard.ring_group,
            shape, payload, payload, "",
        )
        partial = _attention_score(shard, prefix, (qkv, shift.op_id), layer, seq, step)
        merge = make_ring_update_op(
            shard.batch * seq, heads // plan.ulysses, dim, op_id=f"{prefix}.ring_merge.{step}",
            deps=(accumulated, partial.op_id), layer=layer, requests=shard.requests, dtype=shard.dtype,
        )
        ops.extend((shift, partial, replace(
            merge, phase=PHASE, hbm_bytes=merge.mte2_bytes + merge.mte3_bytes,
            metadata=merge.metadata + (("abi_id", "aclnnRingAttentionUpdateV2"),),
        )))
        remote_key, accumulated = shift.op_id, merge.op_id
    if plan.ulysses > 1:
        ops.append(_sequence_exchange(shard, prefix + ".ulysses_output", (accumulated,), layer, rows, 1))
    return ops


def _modulate(shard: _Shard, prefix, ready, layer, rows, weight: WeightTerm):
    mod, = shard.linear(prefix, (), layer, shard.batch, weight)
    norm = shard.vector(
        prefix + ".adaln_attention", (*ready, mod.op_id), layer, (rows, shard.hidden), 8, "layernorm",
        read=(rows + 2 * shard.batch) * shard.hidden * shard.element_bytes,
    )
    return mod, norm


def _dual_output(shard, prefix, ready, attention, mod, layer, rows, weights):
    out_proj, fc1_weight, fc2_weight = weights
    hidden, inner = shard.hidden, shard.case.model.intermediate_size // shard.tp
    shape = (rows, hidden)
    skip_read = (2 * rows + shard.batch) * hidden * shard.element_bytes
    out = shard.linear(prefix, (attention,), layer, rows, out_proj)
    skip = shard.vector(prefix + ".attention_gate_add", (*ready, out[-1].op_id, mod.op_id),
                        layer, shape, 2, "elementwise", read=skip_read)
    ffn_norm = shard.vector(prefix + ".adaln_ffn", (skip.op_id, mod.op_id), layer, shape, 8, "layernorm",
                            read=(rows + 2 * shard.batch) * hidden * shard.element_bytes)
    fc1 = shard.linear(prefix, (ffn_norm.op_id,), layer, rows, fc1_weight)
    gelu = shard.vector(prefix + ".gelu", (fc1[-1].op_id,), layer, (rows, inner), 8, "activation")
    fc2 = shard.linear(prefix, (gelu.op_id,), layer, rows, fc2_weight)
    final = shard.vector(prefix + ".ffn_gate_add", (skip.op_id, fc2[-1].op_id, mod.op_id),
                         layer, shape, 2, "elementwise", read=skip_read)
    return (*out, skip, ffn_norm, *fc1, gelu, *fc2, final)


def _dual_block(shard, layer, ready, image, text):
    prefix = f"dit.l{layer}.dual"
    mod_weight, qkv_weight, *output_weights = dit_dual_stream_terms(shard.case.model)
    sides = (prefix + ".image", prefix + ".text")
    lengths = (shard.batch * image, shard.batch * text)
    streams = (ready[:1], ready[1:])
    ops = []
    inputs = []
    for side, rows, stream in zip(sides, lengths, streams, strict=True):
        mod, norm = _modulate(shard, side, stream, layer, rows, mod_weight)
        qkv, = shard.linear(side, (norm.op_id,), layer, rows, qkv_weight)
        inputs.append((mod, norm, qkv))
        ops.extend((mod, norm, qkv))
    attention = _attention(shard, prefix, tuple(qkv.op_id for _, _, qkv in inputs), layer, image, text)
    ops.extend(attention)
    outputs = tuple(
        _dual_output(shard, side, stream, attention[-1].op_id, mod, layer, rows, output_weights)
        for side, rows, stream, (mod, _, _) in zip(sides, lengths, streams, inputs, strict=True)
    )
    ops.extend(op for output in outputs for op in output)
    return ops, tuple(output[-1].op_id for output in outputs)


def _single_block(shard, layer, ready, image, text):
    prefix = f"dit.l{layer}.single"
    mod_weight, expand_weight, output_weight = dit_single_stream_terms(shard.case.model)
    rows = shard.batch * (image + text)
    hidden, inner = shard.hidden, shard.case.model.intermediate_size // shard.tp
    local_hidden = hidden // shard.tp
    mod, norm = _modulate(shard, prefix, ready, layer, rows, mod_weight)
    expand, = shard.linear(prefix, (norm.op_id,), layer, rows, expand_weight)
    attention = _attention(shard, prefix, (expand.op_id,), layer, image, text)
    gelu = shard.vector(prefix + ".gelu", (expand.op_id,), layer, (rows, inner), 8, "activation")
    concat = shard.vector(prefix + ".concat", (attention[-1].op_id, gelu.op_id),
                          layer, (rows, local_hidden + inner), 0, "copy")
    output = shard.linear(prefix, (concat.op_id,), layer, rows, output_weight)
    final = shard.vector(
        prefix + ".gate_add", (*ready, output[-1].op_id, mod.op_id), layer, (rows, hidden), 2, "elementwise",
        read=(2 * rows + shard.batch) * hidden * shard.element_bytes,
    )
    return (mod, norm, expand, *attention, gelu, concat, *output, final), (final.op_id,)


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
            (rows, plan.latent_width), payload, payload * (plan.cfg_degree - 1), "hcom_allGather",
        )
        ops = (*ops, gather)
        ready = (gather.op_id,)
    videos = len(shard.requests) * image
    return (*ops, shard.vector(
        "dit.cfg_guidance", ready, layer, (videos, plan.latent_width), 3 * (plan.cfg_branches - 1), "elementwise",
        read=videos * plan.latent_width * plan.cfg_branches * shard.element_bytes,
    ))


def lower_denoiser(
    case: Case, plan: DenoisingPlan, views: tuple[RequestView, ...], replica: int, physical_rank: int | None,
    layer_limit: int | None, scope: str,
) -> tuple[OpSpec, ...]:
    """Lower the selected TP/SP/CFG rank's joint image-text DiT body."""
    shard = _shard(case, plan, views, replica, physical_rank)
    image = plan.image_tokens // (plan.ulysses * plan.ring)
    text = plan.text_tokens // (plan.ulysses * plan.ring)
    layers = case.model.layers if layer_limit is None else layer_limit
    if not 1 <= layers <= case.model.layers:
        raise ModelingError(f"dit_layer_limit_invalid:{layers}")
    ops = []
    ready = ()
    for layer in range(layers):
        build = _dual_block if layer < plan.dual_layers else _single_block
        layer_ops, ready = build(shard, layer, ready, image, text)
        ops.extend(layer_ops)
    if scope == "model":
        ops.extend(_cfg_output(shard, layers - 1, ready[:1], image))
    if case.model.quant.activation_format not in {"bf16", "fp16"}:
        ops = activation_quantization(ops, shard.dtype)
    return tuple(ops)
