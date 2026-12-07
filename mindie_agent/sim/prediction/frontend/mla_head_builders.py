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

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.config import replace_declarations, sorted_declarations
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, MatrixProjectionGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import project_json, wire_mapping

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol, TypedDict

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _HeadPaddingPlan(TypedDict):
        logical_heads: int
        physical_heads: int
        tokens: int
        input_dtype: str
        latent: int
        rope: int
        copy_volume: float
        nope_read: float
        nope_write: float
        rope_read: float
        rope_write: float
        zero_fill_bytes: float
        mte2: float
        mte3: float


    class _QueryBuilder(Protocol):
        model: ModelSpec
        ops: list[OpSpec]

        def work(
            self, name: str, deps: tuple[str, ...], shape: tuple[int, ...], /, *,
            family: str, dtype: str, read: float, write: float,
        ) -> str: ...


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
    prepared = {}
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
        prepared[str(plan.index)] = {
            "logical_heads": logical, "physical_heads": physical,
            "tp": runtime.parallel.tp,
            "prepared_weight_policy": "retain_original_prefill_weights",
            "capacity_basis": ("upper_bound_nd_parent_aliasing_unresolved" if logical == 1
                               else "distinct_contiguous_weight_allocations"),
        }
    updates: dict[str, JsonValue] = {}
    updates["mla_head_padding"] = project_json({
        "implementation": IMPLEMENTATION, "layers": prepared, "source": SOURCE,
        "timing_boundary": "expanded_semantic_prolog_and_attention; no_native_fused_timing_claim",
    })
    if any(row["logical_heads"] == 1 for row in prepared.values()):
        # At one head, UK may alias its ND parent. If the checkpoint tensor
        # was NZ, format_cast creates a full ND parent retained by that view;
        # if already ND, no parent copy is needed. Keep simulation available
        # and declare the conservative storage bound until layout is explicit.
        updates["model_coverage"] = "partial"
        features = declared_field(model.metadata, "unmodeled_features").value_or([])
        existing = {str(feature) for feature in features} if isinstance(features, (tuple, list)) else set()
        updates["unmodeled_features"] = project_json(sorted(existing | {
            "prepared_weight_aliasing:single_head_original_kv_b_layout_unspecified"}))
        updates["capacity_coverage"] = "upper_bound_for_single_head_mla_prepared_nd_parent"
    updated = replace_declarations(model.metadata, updates)
    return replace(model, metadata=sorted_declarations(updated))


@dataclass(frozen=True, slots=True)
class HeadPadding:
    logical_heads: int
    physical_heads: int
    tp: int


def contract(
    model: ModelSpec, plan: LayerPlan, views: Sequence[RequestView],
) -> HeadPadding | None:
    profile = declared_field(model.metadata, "mla_head_padding").value_or(False)
    if not profile or not any(view.phase == "decode" for view in views):
        return None
    fields = wire_mapping(project_json(profile), "mla_head_padding")
    by_layer = wire_mapping(fields["layers"], "mla_head_padding.layers")
    selected = by_layer.get(str(plan.index))
    if selected is None:
        return None
    if any(view.phase != "decode" or view.q_len != 1 for view in views):
        raise ModelingError("mla_head_padding_requires_single_token_decode_batch")
    row = wire_mapping(selected, "mla_head_padding.layer")
    logical, physical, tp = row["logical_heads"], row["physical_heads"], row["tp"]
    if type(logical) is not int or type(physical) is not int or type(tp) is not int:
        raise ModelingError("mla_head_padding_layer_geometry_invalid")
    return HeadPadding(logical, physical, tp)


def _padding_plan(
    *, plan: LayerPlan, parallel: ParallelSpec | None = None, tokens: int, input_dtype: str = "bf16",
    logical_heads: int | None = None, physical_heads: int | None = None,
) -> _HeadPaddingPlan:
    logical, physical = (
        (int(logical_heads), int(physical_heads))
        if logical_heads is not None and physical_heads is not None
        else _heads(plan, parallel))
    if (type(tokens) is not int or isinstance(tokens, bool) or tokens < 0):
        raise ModelingError("mla_head_padding_requires_nonnegative_token_rows")
    if input_dtype != "bf16":
        raise ModelingError("mla_head_padding_requires_bf16_query_rows")
    if (plan.kv_lora_rank, plan.qk_rope_head_dim) != (FIA_ABSORBED_LATENT_DIM, FIA_ABSORBED_ROPE_DIM):
        raise ModelingError(
            "mla_head_padding_requires_latent512_rope64:"
            f"{plan.kv_lora_rank}:{plan.qk_rope_head_dim}")
    if not 1 <= logical <= physical or physical < 1:
        raise ModelingError("mla_head_padding_requires_logical_le_physical_heads")
    byte = dtype_bytes(input_dtype)
    latent, rope = plan.kv_lora_rank, plan.qk_rope_head_dim
    copy_volume: float
    nope_read: float
    nope_write: float
    rope_read: float
    rope_write: float
    if logical == physical:
        copy_volume = nope_read = nope_write = rope_read = rope_write = 0
    else:
        copy_volume = tokens * logical * latent * byte if tokens > 1 else 0
        nope_read = tokens * logical * latent * byte
        nope_write = tokens * physical * latent * byte
        rope_read = tokens * logical * rope * byte
        rope_write = tokens * physical * rope * byte
    return {
        "logical_heads": logical,
        "physical_heads": physical,
        "tokens": tokens,
        "input_dtype": input_dtype,
        "latent": latent,
        "rope": rope,
        "copy_volume": copy_volume,
        "nope_read": nope_read,
        "nope_write": nope_write,
        "rope_read": rope_read,
        "rope_write": rope_write,
        "zero_fill_bytes": tokens * (physical - logical) * (latent + rope) * byte,
        "mte2": copy_volume + nope_read + rope_read,
        "mte3": copy_volume + nope_write + rope_write,
    }


def query_inputs(
    b: _QueryBuilder, *, declaration: HeadPadding, tokens: int,
    query: str, rotary: str, plan: LayerPlan,
) -> tuple[str, ...]:
    """Native prolog slice -> required contiguous copy -> FIA F.pad."""
    logical, physical = declaration.logical_heads, declaration.physical_heads
    if logical == physical:
        return query, rotary
    spec = _padding_plan(
        plan=plan, parallel=None, tokens=tokens,
        input_dtype=b.model.activation_dtype,
        logical_heads=logical, physical_heads=physical)
    byte = dtype_bytes(b.model.activation_dtype)
    common = output_execution(declaration)
    # A [B,P,D] -> [:,:L] slice retains row stride P*D. It is contiguous
    # when B=1, otherwise the source's q_nope.contiguous() allocates/copies.
    if tokens > 1:
        volume = spec["copy_volume"]
        query = b.work("mla_query_contiguous", (query,),
                       (tokens, logical, plan.kv_lora_rank), read=volume, write=volume,
                       family="copy", dtype=b.model.activation_dtype)
        b.ops[-1] = b.ops[-1].with_execution(common)
    outputs = []
    for name, source, width, read, write in (
            ("nope", query, plan.kv_lora_rank, spec["nope_read"], spec["nope_write"]),
            ("rope", rotary, plan.qk_rope_head_dim,
             spec["rope_read"], spec["rope_write"])):
        outputs.append(b.work(
            "mla_query_pad_" + name, (source,), (tokens, physical, width),
            read=read, write=write, family="copy",
            dtype=b.model.activation_dtype,
        ))
        b.ops[-1] = b.ops[-1].with_execution(replace(
            common, memory=OpMemoryContract(zero_fill_bytes=Slot.of(tokens * (physical - logical) * width * byte)),
        ))
    return tuple(outputs)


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
