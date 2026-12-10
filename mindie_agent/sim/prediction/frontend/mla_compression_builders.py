# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA compressor projection and ring-cache calls."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, overload

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import COMPRESSION_PROJECTION_POOL_PASSES, CompressionPoolParams
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.structure_groups import declare_group, source_reference
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec

    class _DeclareRotary(Protocol):
        def __call__(
            self, builder: _CompressionBuilder, /, *, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int, inverse: bool = ...,
        ) -> str: ...

    class _PartialRotaryModule(Protocol):
        declare: _DeclareRotary

    class _PartialRotarySelection(Protocol):
        @property
        def module(self) -> _PartialRotaryModule: ...

    class _CompressionBuilder(Protocol):
        ops: list[OpSpec]
        prefix: str
        common: BuilderCoordinates
        model: ModelSpec

        @property
        def quant(self) -> QuantSpec: ...

        def add(self, op: OpSpec, /) -> str: ...

        def vector(
            self, name: str, deps: tuple[str, ...], elements: int, operations: float, /, *,
            family: str = ..., dtype: str = ..., shape: Slot[tuple[int, ...]] = ...,
            vector_ops_override: Slot[float] = ..., read_bytes_override: Slot[float] = ...,
            write_bytes_override: Slot[float] = ...,
        ) -> str: ...

        def work(
            self, name: str, deps: Iterable[str], shape: tuple[int, ...], *,
            family: str, dtype: str, vector: float, read: float, write: float,
        ) -> str: ...

        def matrix(
            self, name: str, deps: tuple[str, ...], m: int, n: int, k: int, /, *,
            category: str,
        ) -> str: ...

    _CompressorField = str | bool | int | tuple[str, ...] | Mapping[str, str | bool]


_SOURCE_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/models/deepseek_v4/compressor.py",
        source_sha256="757e21d9e95a1bdc19c42921939830d8ba8d210cea635b7e5a694ce351c7a5ca",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/models/deepseek_v41/compressor.py",
        source_sha256="b5bda1c7a95952a6271effcd7b2af99110a6b75129d9c232df44f842ec1ab5e1",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/ops/triton/compressor/compressor_triton.py",
        source_sha256="3a4dc00693c7350d0da1bf85125f62d5fd25ce440f403d72bce2e7a13d740474",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/attention/dsa_v41.py",
        source_sha256="1da24c133d0fd473e367aea28419dabd7f42d5e90e4a9215c35e787c182cc195",
    ),
)


COMPRESSION_RECIPE = "compressor_bf16_runtime"


COMPRESSION_FP32_RECIPE = "compressor_fp32_runtime"


GATED_RING_COMPRESSOR = "gated_ring"


WEIGHTED_POOL_COMPRESSOR = "weighted_pool"


V4_COMPRESSOR_NATIVE_KIND = cann_symbols.Compressor


V4_COMPRESSOR_NATIVE_OP = "torch.ops._C_ascend.compressor"


CAST_VECTOR_OPS_PER_ELEMENT = 1




NORM_VECTOR_OPS_PER_ELEMENT = 5


ROTARY_VECTOR_OPS_PER_ELEMENT = 6


KV_SCORE_PAIR_STREAMS = 2


ROPE_TRIG_TABLES = 2


FP32_BYTES = int(dtype_bytes("fp32"))


TRITON_C2_COMPRESSOR_KERNELS: tuple[str, ...] = (
    "ZerosLike",
    "_pool_kernel",
    "_cache_update_kernel",
)


SOURCE: dict[str, str] = source_reference(SOURCES[0].relative_path, "Compressor.forward")


V41_SOURCE: dict[str, str] = source_reference(SOURCES[1].relative_path, "DeepseekV41Compressor.pool_projected")


def _compressor_weight_dtype(model: ModelSpec, recipe: str = COMPRESSION_RECIPE) -> str:
    quant = model.quant.value
    if quant is not None:
        fmt = str(quant.format_for(recipe) or "").strip()
        if fmt:
            return fmt
    if quant is not None:
        cat = quant.for_category(recipe)
        fmt = str(cat.weight_format or "").strip()
        if fmt:
            return fmt
    act = str((model.activation_dtype if model is not None else "") or "").strip()
    if not act:
        raise ModelingError("compressor_weight_dtype_unresolved")
    return act


def _resolve_compressor_kind(plan: LayerPlan | None) -> str:
    kind = str((plan.compressor_kind if plan is not None else "") or "").strip()
    return kind or WEIGHTED_POOL_COMPRESSOR


def _ring_update_rows(
    tokens: int, state_rows: int, tokens_by_view: Sequence[int] | None = None,
) -> int:
    if tokens_by_view is not None:
        if state_rows > 0:
            return sum(min(max(0, int(count)), state_rows) for count in tokens_by_view)
        return sum(max(0, int(count)) for count in tokens_by_view)
    return min(tokens, state_rows) if state_rows > 0 else tokens


def _compressor_implementation(
    *, c2_gated_ring: bool, gated: bool, comp_kind: str, norm_weight_dtype: str,
) -> tuple[dict[str, _CompressorField], dict[str, str]]:
    conditions: dict[str, str | bool] = {
        "scope": "projection_gate_pool_norm_rope_state",
        "cache_store_external": True,
        "gated_pool": gated,
        "norm_parameter_dtype": norm_weight_dtype,
    }
    if c2_gated_ring:
        return (
            {
                "native_kind": "_pool_kernel",
                "compressor_kind": comp_kind,
                "triton_c2_kernels": TRITON_C2_COMPRESSOR_KERNELS,
                "conditions": conditions,
            },
            V41_SOURCE,
        )
    if gated:
        return (
            {
                "native_kind": V4_COMPRESSOR_NATIVE_KIND,
                "native_op": V4_COMPRESSOR_NATIVE_OP,
                "compressor_kind": comp_kind,
                "triton_c2_kernels": (),
                "conditions": conditions,
            },
            SOURCE,
        )
    return (
        {
            "native_kind": "compress_values",
            "compressor_kind": comp_kind,
            "triton_c2_kernels": (),
            "conditions": conditions,
        },
        V41_SOURCE if comp_kind == GATED_RING_COMPRESSOR else SOURCE,
    )


@overload
def compressor(
    b: _CompressionBuilder, *, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    return_latent: Literal[False] = False, fused: bool = False, arch: str = "A5",
    tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    partial_rotary: _PartialRotarySelection | None = None,
) -> str: ...


@overload
def compressor(
    b: _CompressionBuilder, *, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    return_latent: Literal[True], fused: bool = False, arch: str = "A5",
    tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    partial_rotary: _PartialRotarySelection | None = None,
) -> tuple[str, str]: ...


@overload
def compressor(
    b: _CompressionBuilder, *, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    return_latent: bool, fused: bool = False, arch: str = "A5",
    tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    partial_rotary: _PartialRotarySelection | None = None,
) -> str | tuple[str, str]: ...


def compressor(
    b: _CompressionBuilder, *, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    return_latent: bool = False, fused: bool = False, arch: str = "A5",
    tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    partial_rotary: _PartialRotarySelection | None = None,
) -> str | tuple[str, str]:
    expansion, hidden = plan.compressor_width, model.hidden_size
    gated = plan.compress_ratio > 1
    do_rope = plan.mla_do_rope
    comp_kind = _resolve_compressor_kind(plan)
    c2_gated_ring = gated and comp_kind == GATED_RING_COMPRESSOR
    if fused:
        arch_norm = str(arch or "").strip().upper()
        if (arch_norm not in {"A2", "A3", "A5"} or shipping_available is None
                or not shipping_available(V4_COMPRESSOR_NATIVE_KIND, arch_norm)):
            raise ModelingError(f"compressor_fused_abi_unavailable:{V4_COMPRESSOR_NATIVE_KIND}:{arch_norm or 'unknown'}")
    act_dtype = str((model.activation_dtype if model is not None else "") or "").strip()
    if not act_dtype:
        raise ModelingError("compressor_activation_dtype_unresolved")
    act_bytes = dtype_bytes(act_dtype)
    proj_recipe = COMPRESSION_FP32_RECIPE if c2_gated_ring else COMPRESSION_RECIPE
    weight_dtype = _compressor_weight_dtype(model, proj_recipe)
    # V4.1 slices off capture-bucket padding before hidden_states.float()/wkv/wgate (dsa_v41.py:433).
    proj_tokens = tokens if comp_kind == GATED_RING_COMPRESSOR else padded_tokens
    proj_source = source
    input_cast = None
    if c2_gated_ring:
        input_cast = b.vector(
            name + "_input_cast", (source,), proj_tokens * hidden,
            CAST_VECTOR_OPS_PER_ELEMENT,
            family="cast", dtype="fp32", shape=Slot.of((proj_tokens, hidden)),
            read_bytes_override=Slot.of(proj_tokens * hidden * act_bytes),
            write_bytes_override=Slot.of(proj_tokens * hidden * FP32_BYTES),
        )
        op = b.ops[-1]
        b.ops[-1] = op.with_quant(replace(
            op.quant, input_dtype=Slot.of(DTypeCode(act_dtype)), output_dtype=Slot.of(DTypeCode.FP32),
        ))
        proj_source = input_cast

    def project(suffix: str) -> str:
        if not c2_gated_ring:
            return b.matrix(
                name + suffix, (proj_source,), proj_tokens, expansion * width, hidden, category=proj_recipe,
            )
        return b.add(gemm_op(
            op_id=b.prefix + "." + name + suffix, deps=(proj_source,), m=proj_tokens, n=expansion * width,
            k=hidden, quant=b.quant, category=proj_recipe, recipe=name + suffix, **b.common,
            activation_dtype="fp32", output_dtype="fp32", quant_contract=OpQuantContract(compute_format=Slot.of("fp32")),
        ))

    projection = project("_values")
    pooled = projection
    gates = None
    ring_update = None
    if gated:
        gates = project("_gates")
        state_rows = _ring_update_rows(tokens, plan.compressor_state_rows, tokens_by_view)
        state_bytes = state_rows * KV_SCORE_PAIR_STREAMS * expansion * width * FP32_BYTES
        if c2_gated_ring:
            completed_rows = max(0, int(valid_rows))
            pool_read_bytes = (
                completed_rows * plan.compress_ratio * KV_SCORE_PAIR_STREAMS * expansion * width * FP32_BYTES
                if completed_rows > 0 else 0
            )
            pool_write_bytes = (tokens + completed_rows) * width * act_bytes
            pool = CompressionPoolParams(completed_rows, plan.compress_ratio, width, expansion, tokens)
            pooled = b.vector(
                name + "_pool", (projection, gates), tokens * expansion * width,
                0,
                shape=Slot.of((tokens, width)), vector_ops_override=Slot.of(pool.arithmetic()),
                read_bytes_override=Slot.of(pool_read_bytes),
                write_bytes_override=Slot.of(pool_write_bytes),
            )
            op = b.ops[-1]
            b.ops[-1] = replace(
                op, quant=replace(op.quant, state_dtype=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(
                    attention=OpAttentionContract(valid_store_rows=Slot.of(completed_rows), compress_ratio=Slot.of(plan.compress_ratio)),
                    kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool))),
                    lowering=OpLoweringContract(
                        native_kinds=(SymbolName("ZerosLike"), SymbolName("_pool_kernel")),
                        kernel=Slot.of(SymbolName("_pool_kernel")),
                    ),
                    token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(tokens)),
                ),
            )
            ring_update = b.vector(
                name + "_ring_cache_update", (projection, gates, pooled),
                state_rows * KV_SCORE_PAIR_STREAMS * expansion * width, 0,
                family="cache_store", dtype="fp32",
                shape=Slot.of((state_rows, KV_SCORE_PAIR_STREAMS * expansion * width)),
                read_bytes_override=Slot.of(state_bytes),
                write_bytes_override=Slot.of(state_bytes),
            )
            op = b.ops[-1]
            b.ops[-1] = replace(
                op, quant=replace(op.quant, state_dtype=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(lowering=OpLoweringContract(
                    native_kind=Slot.of(SymbolName("_cache_update_kernel")),
                    kernel=Slot.of(SymbolName("_cache_update_kernel")),
                )),
            )
        else:
            pooled = b.vector(
                name + "_pool", (projection, gates), tokens * expansion * width,
                COMPRESSION_PROJECTION_POOL_PASSES,
                read_bytes_override=Slot.of((tokens + state_rows)
                                    * expansion * width * FP32_BYTES * KV_SCORE_PAIR_STREAMS
                                    + plan.compress_ratio * expansion * width * FP32_BYTES),
                write_bytes_override=Slot.of(valid_rows * width * act_bytes + state_bytes),
            )
            op = b.ops[-1]
            b.ops[-1] = replace(
                op, quant=replace(op.quant, state_dtype=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(
                    lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(V4_COMPRESSOR_NATIVE_KIND))),
                    recurrent=OpRecurrentContract(state_write_bytes=Slot.of(float(state_bytes))),
                    kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(
                        CompressionPoolParams(tokens, plan.compress_ratio, width, expansion,
                                              projection_passes=Slot.of(COMPRESSION_PROJECTION_POOL_PASSES)),
                    ))),
                ),
                provenance=OpaqueProvenance.from_diagnostic("ape_dtype", "fp32"),
            )
    norm_rows = tokens if c2_gated_ring else valid_rows
    norm_weight_dtype = "fp32" if (gated and not c2_gated_ring) else plan.compressor_norm_dtype
    norm_deps = (pooled, ring_update) if ring_update is not None else (pooled,)
    normalized = b.vector(
        name + "_norm", norm_deps, norm_rows * width, NORM_VECTOR_OPS_PER_ELEMENT,
        family="rmsnorm", shape=Slot.of((norm_rows, width)),
        read_bytes_override=Slot.of(norm_rows * width * act_bytes
                            + (width * dtype_bytes(norm_weight_dtype) if norm_rows else 0)),
        write_bytes_override=Slot.of(norm_rows * width * act_bytes),
    )
    op = b.ops[-1]
    b.ops[-1] = replace(
        op, quant=replace(op.quant, norm_weight_dtype=Slot.of(DTypeCode(norm_weight_dtype))),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(
            reduction_width=Slot.of(width), norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
        )),
    )
    rotary_rows = tokens if c2_gated_ring else valid_rows
    rotated = normalized
    if do_rope:
        rope_dim = plan.qk_rope_head_dim
        if partial_rotary is not None and act_dtype == "bf16":
            declare_rotary: _DeclareRotary = partial_rotary.module.declare
            rotated = declare_rotary(
                b, name=name + "_rotary", deps=(normalized,), tokens=rotary_rows,
                heads=1, head_dim=width, rotary_width=rope_dim,
            )
        else:
            rotated = b.vector(
                name + "_rotary", (normalized,), rotary_rows * rope_dim,
                ROTARY_VECTOR_OPS_PER_ELEMENT,
                family="rotary", shape=Slot.of((rotary_rows, width)),
                read_bytes_override=Slot.of(rotary_rows * (
                    rope_dim * act_bytes
                    + rope_dim * FP32_BYTES * ROPE_TRIG_TABLES)),
                write_bytes_override=Slot.of(rotary_rows * rope_dim * act_bytes),
            )
    raw_members = [op_id for op_id in (input_cast, projection, gates, pooled, ring_update, normalized, rotated)
                   if op_id is not None]
    members = tuple({op_id: None for op_id in raw_members})
    entries: tuple[str | None, ...] = (input_cast,) if input_cast is not None else ((projection, gates) if gated else (projection,))
    implementation, group_source = _compressor_implementation(
        c2_gated_ring=c2_gated_ring, gated=gated,
        comp_kind=comp_kind, norm_weight_dtype=norm_weight_dtype,
    )
    view: dict[str, _CompressorField] = {
        "tokens": tokens, "hidden": hidden, "width": width,
        "coff": expansion, "ratio": plan.compress_ratio,
        "compressor_kind": comp_kind, "output_valid_rows": valid_rows,
        "rope_width": plan.qk_rope_head_dim, "dtype": act_dtype,
        "weight_dtype": weight_dtype, "norm_dtype": norm_weight_dtype,
        "state_dtype": "fp32", "ape_dtype": "fp32",
        "has_ape": gated and not c2_gated_ring, "rope_dtype": "fp32", "gated_pool": gated,
    }
    declare_group(
        b.ops, key=b.prefix + "." + name + "or", role="compressor",
        family="compressed_attention", members=members,
        entries=tuple(entry for entry in entries if entry is not None), anchor=rotated, view=freeze_json(project_json(view)),
        implementation=freeze_json(project_json(implementation)),
        source=freeze_json(project_json(group_source)),
        coverage={"kind": "complete_subgraph",
                  "limitations": ["native_output_capacity_not_equal_valid_completed_rows",
                                  "native_dispatch_and_scalar_flags_not_observed"]},
    )
    # Some callers branch here: index projection consumes normalized pre-RoPE
    # latent, while cache insertion consumes the separately rotated value.
    return (normalized, rotated) if return_latent else rotated
