# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Analytic cache conversion producers with explicit packed output formats.

[Role] Make cache allocation, updates and attention consume the same row ABI,
  and bind declared store/load calls to one resolved logical/GM/on-chip/HBM
  access. External write-through calls declare byte-granular geometry.
[Invariants] BF16 input bytes are not relabelled as packed output bytes. A
  declared on-chip source read is not HBM traffic; an unresolved source is.
  Retained write lines defer exactly their dirty prefix. Written lines beyond
  the retained prefix materialize now. Dirty eviction writeback is included in
  both executable projections (program and LogicalOpNode), never dropped as metadata.
[Timeouts & Locks] Constant/row-order arithmetic, no I/O or locks.
[Side-Effect Policy] Adds immutable graph operators to a local builder and
  commits the caller-supplied CacheState in graph order.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import ceil
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack, runtime_checkable

from mindie_agent.sim.catalog.cache import cache_row_parts
from mindie_agent.sim.catalog.cache_format import (
    CacheFormat,
    _lookup_region_decl,
    cache_format,
)
from mindie_agent.sim.catalog.cache_index import index_row_parts
from mindie_agent.sim.catalog.cache_pools import exact_element_bytes
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import grouped_cache_conversion_work
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import CacheRepresentation
from mindie_agent.sim.ir.op_domain_contracts import MemoryAccessDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.cache_execution import (
    CacheAccessOperation,
    CacheAccessRequest,
    CacheExecution,
    CacheTypedView,
)
from mindie_agent.sim.prediction.cache_path import (
    CacheAccessGeometry,
    CacheGeometry,
    CachePolicy,
    CacheState,
)
from mindie_agent.sim.prediction.engine import Event
from mindie_agent.sim.prediction.fusion_regions import _ssa_role
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan

    from .cache_execution import CacheAccessBinding
    from .cache_path import CacheAccessResult
    from .engine import Allocation, Engine
    from .lowering import BuilderCoordinates

    _DependencyBinding = tuple[Literal["internal"], str, str] | tuple[Literal["external"], str, Event]

    class _CacheLaunch(TypedDict):
        name: str
        request: CacheAccessRequest
        internal: tuple[str, ...]
        external: tuple[Event, ...]
        ready: tuple[Event, ...]
        source: Event | None
        source_internal: str | None
        source_role: str | None
        dep_bindings: tuple[_DependencyBinding, ...]

    class _StateAccessOptions(TypedDict, total=False):
        request_id: str
        stage: int
        layer: int
        rank: int | None
        scope: str
        state_version: int | str | None
        source: Event | None
        reader: Event | str | None
        grant: Allocation | str | None
        decision: str | None
        last_use: Event | str | None
        binding: CacheAccessBinding | None

@runtime_checkable
class _LogicalCacheProducer(Protocol):
    @property
    def prefix(self) -> str: ...
    @property
    def model(self) -> ModelSpec: ...
    @property
    def common(self) -> BuilderCoordinates | Mapping[str, int | str | tuple[str, ...]]: ...
    def add_logical(self, node: LogicalOpNode, /) -> str | None: ...

@runtime_checkable
class _CacheStateOwner(Protocol):
    @property
    def cache_state(self) -> CacheState | None: ...


@runtime_checkable
class _LayerPlanOwner(Protocol):
    @property
    def plan(self) -> LayerPlan | None: ...


@runtime_checkable
class _PhaseOwner(Protocol):
    @property
    def phase(self) -> str | None: ...


SOURCE_RESIDENCY = frozenset({"unresolved", "on_chip"})
_EXECUTION_HISTORY_LIMIT = 64


def cache_identity(
    region: str,
    *,
    layer: PlainJsonValue = None,
    request: PlainJsonValue = None,
    block: PlainJsonValue = None,
    rank: PlainJsonValue = None,
    storage: PlainJsonValue = None,
) -> str:
    """Build an unambiguous data identity for a reusable cache object.

    Every supplied reuse axis is encoded with JSON, so requests ``a`` and ``b``
    never collide with one request named ``a,b``. Callers that cannot supply a
    storage/block/rank identity should omit ``identity`` and take the cold path.
    """
    if not isinstance(region, str) or not region:
        raise ModelingError("cache_identity_region_must_be_nonempty_string")
    fields: dict[str, PlainJsonValue] = {"region": region}
    for name, value in (("layer", layer), ("request", request), ("block", block),
                        ("rank", rank), ("storage", storage)):
        if value is not None:
            fields[name] = value
    if len(fields) == 1:
        raise ModelingError("cache_identity_requires_a_reuse_axis")
    try:
        return json.dumps(fields, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise ModelingError(f"cache_identity_is_not_json_serializable:{exc}") from exc


def _effective_geometry(
    geometry: CacheGeometry | None, state: CacheState | None
) -> CacheGeometry | None:
    if state is not None and not isinstance(state, CacheState):
        raise ModelingError("cache_state_must_be_cache_state")
    if geometry is not None:
        if not isinstance(geometry, CacheGeometry):
            raise ModelingError("cache_geometry_must_be_cache_geometry")
        if state is not None and state.geometry != geometry:
            raise ModelingError("cache_state_geometry_conflicts_with_declared_geometry")
        return geometry
    return None if state is None else state.geometry


def _attached_state(builder: _LogicalCacheProducer) -> CacheState | None:
    attached = builder.cache_state if isinstance(builder, _CacheStateOwner) else None
    if attached is not None and not isinstance(attached, CacheState):
        raise ModelingError("builder_cache_state_must_be_cache_state")
    return attached


def _resolve_state(
    builder: _LogicalCacheProducer, state: CacheState | None, geometry: CacheGeometry
) -> CacheState:
    if state is not None:
        return state
    attached = _attached_state(builder)
    return attached if attached is not None else CacheState(geometry)


def _identity(identity: str | None, region: str) -> tuple[str, bool]:
    if identity is None:
        return f"<cold:{region}>", True
    if not isinstance(identity, str) or not identity:
        raise ModelingError("cache_access_identity_must_be_nonempty_string")
    return identity, False


_CACHE_DTYPE_ALIASES = {
    "float16": DTypeCode.FP16, "bfloat16": DTypeCode.BF16, "float32": DTypeCode.FP32,
    "fp8": DTypeCode.FP8_E4M3, "e8m0": DTypeCode.FP8_E8M0, "fp4": DTypeCode.FP4_E2M1,
    "hif8": DTypeCode.HIFLOAT8, "w8a8": DTypeCode.INT8, "w4a8": DTypeCode.INT4,
    "mx_fp8": DTypeCode.MXFP8, "mxfp8_e4m3": DTypeCode.MXFP8,
    "mx_fp4": DTypeCode.MXFP4, "mxfp4_e2m1": DTypeCode.MXFP4,
}


def _cache_dtype(value: str) -> DTypeCode:
    normalized = value.strip().lower()
    return _CACHE_DTYPE_ALIASES.get(normalized) or DTypeCode(normalized)


_CACHE_KINDS: Mapping[str, op_enums.CacheKind] = MappingProxyType({
    "gqa_kv": "gqa", "gqa_kv_key": "gqa", "gqa_kv_value": "gqa",
    "mla_kv": "mla", "compressed_kv": "latent", "window": "swa",
    "conv_state": "recurrent", "ssm_state": "recurrent", "recurrent_state": "recurrent",
    "index_pool_tail": "index_pool_tail", "engram": "engram",
})


def _cache_kind(region: str, *, write: bool) -> op_enums.CacheKind:
    if region == "index_k":
        return "index_store" if write else "indexer"
    if region in {"index_scale", "index_scales"}:
        return "index_scale_store" if write else "indexer"
    if region in _CACHE_KINDS:
        return _CACHE_KINDS[region]
    return "cache"


def _cache_execution(
    cache_kind: op_enums.CacheKind, region: str, fmt: CacheFormat, row_bytes: int, *,
    implementation: str, work: ResourceWorkTerms,
    source_residency: str | None = None, logical_write_bytes: Slot[int] = EMPTY_SLOT,
) -> OpExecutionContract:
    representation = Slot.of(CacheRepresentation(
        region=region, dtype=_cache_dtype(fmt.dtype),
        scale_dtype=Slot.of(_cache_dtype(fmt.scale_dtype)) if fmt.group_size else EMPTY_SLOT,
        suffix_dtype=Slot.of(_cache_dtype(fmt.suffix_dtype)) if fmt.suffix_elements else EMPTY_SLOT,
        group_size=Slot.of(fmt.group_size), suffix_elements=Slot.of(fmt.suffix_elements),
        packed_elements=Slot.of(fmt.packed_elements), row_bytes=Slot.of(row_bytes),
    ))
    return OpExecutionContract(
        lowering=OpLoweringContract(implementation=Slot.of(implementation), resource_work=Slot.of(work)),
        attention=OpAttentionContract(
            cache_kind=Slot.of(cache_kind), cache_visible=Slot.of(True),
            cache_format=representation,
            cache_representation=representation if source_residency is not None else EMPTY_SLOT,
        ),
        memory=OpMemoryContract(
            cache_row_bytes=Slot.of(float(row_bytes)),
            cache_source_residency=Slot.of(op_enums.parse_memory_residency(source_residency)) if source_residency is not None else EMPTY_SLOT,
            memory_accesses=(MemoryAccessDeclaration(
                region, "write", float(logical_write_bytes.value), residency=Slot.of("cache"),
            ),) if logical_write_bytes.present else (),
        ),
        moe=OpMoeContract(shared_owner=Slot.of(False)),
    )


def _cache_placement(
    common: BuilderCoordinates | Mapping[str, int | str | tuple[str, ...]],
) -> tuple[str, int, int, tuple[str, ...]]:
    phase, stage, layer, requests = common["phase"], common["stage"], common["layer"], common["requests"]
    if not (isinstance(phase, str) and isinstance(stage, int)
            and isinstance(layer, int) and isinstance(requests, tuple)):
        raise ModelingError("cache_placement_requires_phase_stage_layer_and_requests")
    return phase, stage, layer, requests


def _builder_context(builder: _LogicalCacheProducer) -> tuple[LayerPlan | None, str | None]:
    """Resolve ``(plan, phase)`` from a Builder or minimal cache producer."""
    common = builder.common
    phase = builder.phase if isinstance(builder, _PhaseOwner) else None
    if not phase:
        common_phase = common.get("phase")
        phase = common_phase if isinstance(common_phase, str) else None
    plan = builder.plan if isinstance(builder, _LayerPlanOwner) else None
    if plan is None and "layer" in common:
        layer = common["layer"]
        for candidate in builder.model.layer_plans:
            if candidate.index == layer:
                plan = candidate
                break
    return plan, phase


def _region_format_and_parts(
    model: ModelSpec,
    region: str,
    width: int,
    *,
    plan: LayerPlan | None = None,
    phase: str | None = None,
) -> tuple[CacheFormat, tuple[int, int, int]]:
    """Resolve ``(CacheFormat, (payload, scale, padding))`` for one region."""
    owner = Slot.of(plan) if plan is not None else EMPTY_SLOT
    cache_phase = phase or ""
    if region == "index_k":
        if _lookup_region_decl(model, "index_k", plan=owner, phase=cache_phase).present:
            fmt = cache_format(model, "index_k", plan=owner, phase=cache_phase)
            return fmt, fmt.row_parts(int(width))
        quant = model.quant.value if model.quant.present else None
        declared_dtype = quant.index_dtype if quant is not None else None
        # Match index_row_parts for models whose index is unquantized.
        idx_dtype = str(declared_dtype).strip().lower() if declared_dtype else "bf16"
        idx_scale = str(
            (quant.index_scale_dtype if quant is not None else "") or "none"
        ).strip().lower()
        has_scale = bool(idx_scale and idx_scale != "none")
        if int(width) <= 0:
            return CacheFormat(idx_dtype), (0, 0, 0)
        fmt = (
            CacheFormat(idx_dtype, int(width), idx_scale)
            if has_scale else CacheFormat(idx_dtype)
        )
        return fmt, index_row_parts(model, int(width), plan=owner, phase=cache_phase)
    fmt = cache_format(model, region, plan=owner, phase=cache_phase)
    return fmt, cache_row_parts(model, region, int(width), plan=owner, phase=cache_phase)


def _grouped_conversion_ops(rows: int, width: int, fmt: CacheFormat) -> int:
    """Vector conversion ops for grouped quantization, excluding unquantized suffix."""
    quantized = width - fmt.suffix_elements
    if quantized < 0:
        raise ModelingError("cache_suffix_exceeds_row_width")
    return grouped_cache_conversion_work(rows, quantized, fmt.group_size)


def _commit_access(
    state: CacheState,
    identity: str,
    rows: int,
    row_bytes: int,
    *,
    write: bool,
    policy: CachePolicy,
    access_geometry: CacheAccessGeometry | None = None,
) -> CacheAccessResult:
    """Run one synchronous cache access through the exact declared geometry."""
    if access_geometry is None:
        if rows > 0 and row_bytes > 0:
            access_geometry = CacheAccessGeometry(
                rows=rows, row_bytes=row_bytes, stride_bytes=row_bytes,
            )
        else:
            access_geometry = CacheAccessGeometry(rows=0, row_bytes=0)
    reservation = state.prepare_access(
        identity, access_geometry, write=write, policy=policy,
    )
    reservation.mark_drained()
    reservation.publish()
    reservation.finish()
    return reservation.result


def _validate_dims(rows: int, width: int) -> None:
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
        raise ModelingError("cache_rows_must_be_nonnegative_integer")
    if not isinstance(width, int) or isinstance(width, bool) or width < 0:
        raise ModelingError("cache_row_width_must_be_nonnegative_integer")


def _validate_flags(bypass: bool, ready_ms: float) -> None:
    if type(bypass) is not bool:
        raise ModelingError("cache_bypass_must_be_boolean")
    if not isinstance(ready_ms, (int, float)) or isinstance(ready_ms, bool) or not ready_ms >= 0:
        raise ModelingError("cache_ready_ms_must_be_nonnegative")


def _build_cache_node(
    builder: _LogicalCacheProducer, *, name: str, deps: Iterable[str],
    family: Literal["cache_store", "cache_load"], shape: tuple[int, int],
    dtype_str: str, logical_bytes: int, execution: OpExecutionContract,
) -> LogicalOpNode:
    phase, stage, layer, requests = _cache_placement(builder.common)
    out_spec = TensorSpec("output", shape, _cache_dtype(dtype_str), max(0, int(logical_bytes)))
    return LogicalOpNode(
        op_id=builder.prefix + "." + name, semantic_kind=family, layer_idx=layer,
        role=_ssa_role(phase), logical_inputs=(), logical_outputs=(out_spec,),
        data_deps=tuple(deps), control_deps=(), quant_role=family,
        execution=execution, stage=stage, requests=requests,
    )


def _store_node_logical(
    builder: _LogicalCacheProducer, name: str, deps: Iterable[str], rows: int, width: int,
    region: str, fmt: CacheFormat, row_bytes: int, *,
    state: CacheState | None, geometry: CacheGeometry, identity: str | None,
    policy: CachePolicy, source_residency: str,
    access_geometry: CacheAccessGeometry | None = None,
) -> LogicalOpNode:
    source = rows * exact_element_bytes(width, builder.model.activation_dtype)
    resolved_state = _resolve_state(builder, state, geometry)
    access_identity, cold = _identity(identity, region)
    result = _commit_access(
        resolved_state, access_identity, rows, row_bytes, write=True,
        policy=replace(policy, cold=cold), access_geometry=access_geometry,
    )
    if fmt.group_size:
        shape = (rows, width)
        operations, dtype = _grouped_conversion_ops(rows, width, fmt), builder.model.activation_dtype
    else:
        shape = (max(1, rows), max(1, row_bytes))
        operations, dtype = 0, fmt.dtype
    rounded_source = 0.0
    if source_residency != "on_chip" and source > 0:
        line_bytes = resolved_state.geometry.line_bytes
        rounded_source = float(
            ((source + line_bytes - 1) // line_bytes) * line_bytes
            if type(source) is int else ceil(source / line_bytes) * line_bytes
        )
    impl_name = "kv_store" if name == "cache" else name
    work = ResourceWorkTerms(
        aiv_ops=float(operations),
        hbm_read_bytes=float(result.hbm_read_bytes) + rounded_source,
        hbm_write_bytes=float(result.hbm_write_bytes),
        mte2_aiv_bytes=float(source), mte3_bytes=float(result.gm_bytes),
    )
    execution = _cache_execution(
        _cache_kind(region, write=True), region, fmt, row_bytes,
        implementation=impl_name, work=work, source_residency=source_residency,
        logical_write_bytes=Slot.of(result.logical_bytes),
    )
    return _build_cache_node(
        builder, name=name, deps=deps, family="cache_store", shape=shape,
        dtype_str=dtype, logical_bytes=result.logical_bytes, execution=execution,
    )


def _load_node_logical(
    builder: _LogicalCacheProducer, name: str, deps: Iterable[str], rows: int, width: int,
    region: str, fmt: CacheFormat, row_bytes: int, *,
    state: CacheState | None, geometry: CacheGeometry, identity: str | None,
    policy: CachePolicy, access_geometry: CacheAccessGeometry | None = None,
) -> LogicalOpNode:
    resolved_state = _resolve_state(builder, state, geometry)
    access_identity, cold = _identity(identity, region)
    result = _commit_access(
        resolved_state, access_identity, rows, row_bytes, write=False,
        policy=replace(policy, cold=cold), access_geometry=access_geometry,
    )
    work = ResourceWorkTerms(
        hbm_read_bytes=float(result.hbm_read_bytes),
        hbm_write_bytes=float(result.hbm_write_bytes),
        mte2_aiv_bytes=float(result.gm_bytes),
    )
    execution = _cache_execution(
        _cache_kind(region, write=False), region, fmt, row_bytes,
        implementation=name, work=work,
    )
    return _build_cache_node(
        builder, name=name, deps=deps, family="cache_load", shape=(rows, width),
        dtype_str=fmt.dtype, logical_bytes=result.logical_bytes, execution=execution,
    )


def _parse_write_policy(write_policy: str) -> Literal["write_through", "write_back"]:
    if write_policy == "write_through":
        return "write_through"
    if write_policy == "write_back":
        return "write_back"
    raise ModelingError("cache_write_policy_must_be_write_through_or_write_back")


def store(
    b: _LogicalCacheProducer, name: str, deps: Iterable[str], rows: int, width: int, region: str, *,
    state: CacheState | None = None, geometry: CacheGeometry | None = None,
    identity: str | None = None, write_policy: str = "write_through",
    ready_ms: float = 0.0, bypass: bool = False, source_residency: str = "unresolved",
    access_geometry: CacheAccessGeometry | None = None,
) -> str:
    """Write ``rows`` packed cache rows."""
    _validate_dims(rows, width)
    if source_residency not in SOURCE_RESIDENCY:
        raise ModelingError("cache_source_residency_must_be_unresolved_or_on_chip")
    resolved_write_policy = _parse_write_policy(write_policy)
    _validate_flags(bypass, ready_ms)
    plan, phase = _builder_context(b)
    fmt, parts = _region_format_and_parts(b.model, region, width, plan=plan, phase=phase)
    resolved_state = state if state is not None else _attached_state(b)
    effective_geometry = _effective_geometry(geometry, resolved_state)
    if effective_geometry is None:
        if bypass or ready_ms:
            raise ModelingError("cache_geometry_required_for_direct_or_ready_path")
        if identity is not None:
            raise ModelingError("cache_identity_requires_declared_geometry")
        if resolved_write_policy == "write_back":
            raise ModelingError("cache_write_back_requires_persistent_state")
        if source_residency == "on_chip":
            raise ModelingError("cache_source_residency_requires_declared_geometry")
        effective_geometry = CacheGeometry(capacity_bytes=0, line_bytes=1, transfer_bytes=1)
    if resolved_write_policy == "write_back" and resolved_state is None:
        raise ModelingError("cache_write_back_requires_persistent_state")
    policy = CachePolicy(bypass=bypass, write_policy=resolved_write_policy, ready_ms=ready_ms)
    node = _store_node_logical(
        b, name, deps, rows, width, region, fmt, sum(parts), state=state,
        geometry=effective_geometry, identity=identity, policy=policy,
        source_residency=source_residency, access_geometry=access_geometry,
    )
    b.add_logical(node)
    return node.op_id


def load(
    b: _LogicalCacheProducer, name: str, deps: Iterable[str], rows: int, width: int, region: str, *,
    state: CacheState | None = None, geometry: CacheGeometry | None = None,
    identity: str | None = None, bypass: bool = False, ready_ms: float = 0.0,
    access_geometry: CacheAccessGeometry | None = None,
) -> str:
    """Read ``rows`` packed cache rows against a declared cache level."""
    _validate_dims(rows, width)
    _validate_flags(bypass, ready_ms)
    plan, phase = _builder_context(b)
    fmt, parts = _region_format_and_parts(b.model, region, width, plan=plan, phase=phase)
    resolved_state = state if state is not None else _attached_state(b)
    effective_geometry = _effective_geometry(geometry, resolved_state)
    if effective_geometry is None:
        raise ModelingError("cache_load_requires_declared_geometry")
    policy = CachePolicy(bypass=bypass, write_policy="write_through", ready_ms=ready_ms)
    node = _load_node_logical(
        b, name, deps, rows, width, region, fmt, sum(parts), state=state,
        geometry=effective_geometry, identity=identity, policy=policy,
        access_geometry=access_geometry,
    )
    b.add_logical(node)
    return node.op_id


def _typed_view(
    node: LogicalOpNode, fmt: CacheFormat, rows: int, width: int,
    parts: tuple[int, int, int], region: str, identity: str,
    deps: Iterable[str] = (), *, access_geometry: CacheAccessGeometry | None = None,
) -> CacheTypedView:
    """Actual producer/output/view of one declared cache row operation."""
    payload_bytes, scale_bytes, padding_bytes = (int(round(rows * amount)) for amount in parts)
    packed = fmt.packed_elements != 1 or bool(fmt.group_size)
    strided = access_geometry is not None and access_geometry.rows > 1 and access_geometry.stride != access_geometry.row_bytes
    layout = ("packed_strided" if strided else "packed_row") if packed else ("strided" if strided else "contiguous")
    outputs = node.ports.outputs
    registered = bool(outputs)
    return CacheTypedView(
        producer=node.op_id, output=outputs[0].value if outputs else node.op_id + ".output",
        dtype=fmt.dtype, layout=layout, shape=(rows, width), storage=region, owner=identity,
        inputs=tuple(deps), payload_bytes=payload_bytes, scale_bytes=scale_bytes,
        padding_bytes=padding_bytes, packed_elements=fmt.packed_elements,
        group_size=fmt.group_size, output_registered=registered,
    )


class CacheLowering:
    """Builder-facing cache program with event-time execution."""

    def __init__(
        self, builder: _LogicalCacheProducer, state: CacheState, *,
        hbm_resource: str = "hbm", onchip_resource: str = "mte2",
        pool: str = "ub", vector_resource: str = "vector", write_resource: str = "mte3",
    ) -> None:
        if not isinstance(state, CacheState):
            raise ModelingError("cache_lowering_requires_cache_state")
        self.builder, self.state = builder, state
        self.hbm_resource, self.onchip_resource, self.pool = hbm_resource, onchip_resource, pool
        self.vector_resource, self.write_resource = vector_resource, write_resource
        self.requests: list[tuple[str, CacheAccessRequest]] = []
        self._bindings: dict[str, CacheAccessRequest] = {}
        self._declared_outputs: dict[str, CacheAccessRequest] = {}
        self._executions: deque[CacheExecution] = deque(maxlen=_EXECUTION_HISTORY_LIMIT)
        self._name_by_request: dict[int, str] = {}

    def _register(self, name: str, node: LogicalOpNode, request: CacheAccessRequest) -> None:
        aliases = [name, node.op_id]
        view = request.view
        if view is not None and view.output_registered:
            aliases.append(view.output)
        aliases = list(dict.fromkeys(aliases, False))
        for alias in aliases:
            if not isinstance(alias, str) or not alias:
                raise ModelingError("cache_lowering_port_name_invalid")
            if alias in self._bindings or alias in self._declared_outputs:
                raise ModelingError(f"cache_lowering_port_duplicate:{alias}")
        declared = None
        if view is not None and not view.output_registered:
            declared = view.output
            if declared in self._bindings or declared in self._declared_outputs:
                raise ModelingError(f"cache_lowering_port_duplicate:{declared}")
        for alias in aliases:
            self._bindings[alias] = request
        if declared is not None:
            self._declared_outputs[declared] = request
        self._name_by_request[id(request)] = name

    def _access_geometry(
        self, region: str, rows: int, width: int, *, offset_bytes: int,
        stride_bytes: int | None, page_bytes: int, packing: int, partial_line: str,
    ) -> tuple[CacheFormat, tuple[int, int, int], CacheAccessGeometry]:
        _validate_dims(rows, width)
        plan, phase = _builder_context(self.builder)
        fmt, parts = _region_format_and_parts(self.builder.model, region, width, plan=plan, phase=phase)
        row_bytes = sum(parts)
        return fmt, parts, CacheAccessGeometry(
            offset_bytes=offset_bytes, rows=rows, row_bytes=row_bytes,
            stride_bytes=row_bytes if stride_bytes is None else stride_bytes,
            page_bytes=page_bytes, packing=packing, partial_line=partial_line,
        )

    def store(
        self, name: str, deps: Iterable[str], rows: int, width: int, region: str, *,
        identity: str, write_policy: str = "write_through", ready_ms: float = 0.0,
        bypass: bool = False, source_residency: str = "unresolved", outstanding: int = 0,
        response_ms: float = 0.0, offset_bytes: int = 0, stride_bytes: int | None = None,
        page_bytes: int = 0, packing: int = 1, partial_line: str = "masked", source_port: str = "",
    ) -> str:
        if source_residency not in SOURCE_RESIDENCY:
            raise ModelingError("cache_source_residency_must_be_unresolved_or_on_chip")
        resolved_write_policy = _parse_write_policy(write_policy)
        _validate_flags(bypass, ready_ms)
        fmt, parts, geometry = self._access_geometry(
            region, rows, width, offset_bytes=offset_bytes, stride_bytes=stride_bytes,
            page_bytes=page_bytes, packing=packing, partial_line=partial_line,
        )
        static = CacheState(self.state.geometry)
        static_policy = CachePolicy(bypass=bypass, write_policy="write_through", ready_ms=ready_ms)
        node = _store_node_logical(
            self.builder, name, deps, rows, width, region, fmt, sum(parts), state=static,
            geometry=self.state.geometry, identity=identity, policy=static_policy,
            source_residency=source_residency, access_geometry=geometry,
        )
        self.builder.add_logical(node)
        view = _typed_view(node, fmt, rows, width, parts, region, identity, deps=deps, access_geometry=geometry)
        terms = node.execution.lowering.resource_work.value_or(ResourceWorkTerms())
        request = CacheAccessRequest(
            identity, geometry, write=True,
            policy=CachePolicy(bypass=bypass, write_policy=resolved_write_policy, ready_ms=ready_ms),
            outstanding=outstanding, response_ms=response_ms,
            source_bytes=rows * exact_element_bytes(width, self.builder.model.activation_dtype),
            convert_ops=float(terms.aiv_ops), source_residency=source_residency,
            deps=tuple(deps), producer=node.op_id, output=view.output,
            output_dtype=fmt.dtype, output_layout=view.layout, view=view, source_port=source_port,
        )
        self._register(name, node, request)
        self.requests.append((name, request))
        return node.op_id

    def load(
        self, name: str, deps: Iterable[str], rows: int, width: int, region: str, *,
        identity: str, ready_ms: float = 0.0, bypass: bool = False, outstanding: int = 0,
        response_ms: float = 0.0, offset_bytes: int = 0, stride_bytes: int | None = None,
        page_bytes: int = 0, packing: int = 1, partial_line: str = "masked", source_port: str = "",
    ) -> str:
        _validate_flags(bypass, ready_ms)
        fmt, parts, geometry = self._access_geometry(
            region, rows, width, offset_bytes=offset_bytes, stride_bytes=stride_bytes,
            page_bytes=page_bytes, packing=packing, partial_line=partial_line,
        )
        static = CacheState(self.state.geometry)
        policy = CachePolicy(bypass=bypass, write_policy="write_through", ready_ms=ready_ms)
        node = _load_node_logical(
            self.builder, name, deps, rows, width, region, fmt, sum(parts), state=static,
            geometry=self.state.geometry, identity=identity, policy=policy, access_geometry=geometry,
        )
        self.builder.add_logical(node)
        view = _typed_view(node, fmt, rows, width, parts, region, identity, deps=deps, access_geometry=geometry)
        request = CacheAccessRequest(
            identity, geometry, write=False, policy=CachePolicy(bypass=bypass, ready_ms=ready_ms),
            outstanding=outstanding, response_ms=response_ms, deps=tuple(deps),
            producer=node.op_id, output=view.output, output_dtype=fmt.dtype,
            output_layout=view.layout, view=view, source_port=source_port,
        )
        self._register(name, node, request)
        self.requests.append((name, request))
        return node.op_id

    def execute(
        self, engine: Engine, *, ready: Event | None = None,
        ready_by_name: Mapping[str, Event] | None = None, owner: str = "",
    ) -> tuple[Event, ...]:
        """Preflight the complete declared port graph before any submission."""
        named = {} if ready_by_name is None else dict(ready_by_name)
        if ready is not None and not isinstance(ready, Event):
            raise ModelingError("cache_lowering_ready_event_invalid:generic")
        for key, value in named.items():
            if not isinstance(key, str) or not key:
                raise ModelingError("cache_lowering_ready_name_invalid")
            if not isinstance(value, Event):
                raise ModelingError(f"cache_lowering_ready_event_invalid:{key}")
        self._name_by_request = {id(req): name for name, req in self.requests}
        order = {id(req): idx for idx, (_name, req) in enumerate(self.requests)}
        plan: list[_CacheLaunch] = []
        for index, (name, request) in enumerate(self.requests):
            internal, external, dep_bindings = list[str](), list[Event](), list[_DependencyBinding]()
            for dep in request.deps:
                if (bound := self._bindings.get(dep)) is not None:
                    bound_name = self._name_by_request.get(id(bound))
                    if bound_name is None:
                        raise ModelingError(f"cache_lowering_port_unknown:{dep}->{name}")
                    if order[id(bound)] >= index:
                        raise ModelingError(f"cache_lowering_dependency_order:{dep}->{name}")
                    internal.append(bound_name)
                    dep_bindings.append(("internal", dep, bound_name))
                elif dep in self._declared_outputs:
                    if dep not in named:
                        raise ModelingError(f"cache_lowering_port_unregistered:{dep}->{name}")
                    external.append(named[dep])
                    dep_bindings.append(("external", dep, named[dep]))
                elif dep in named:
                    external.append(named[dep])
                    dep_bindings.append(("external", dep, named[dep]))
                else:
                    raise ModelingError(f"cache_lowering_port_unbound:{dep}->{name}")
            source_event, source_internal, source_role = None, None, None
            if request.source_port:
                port = request.source_port
                if self._bindings.get(port) is not None:
                    raise ModelingError(f"cache_lowering_port_ambiguous:{port}->{name}")
                if port in self._declared_outputs:
                    raise ModelingError(f"cache_lowering_port_unregistered:{port}->{name}")
                if port not in named:
                    raise ModelingError(f"cache_lowering_port_unbound:{port}->{name}")
                source_event, source_role = named[port], port
                external.append(source_event)
                dep_bindings.append(("external", port, source_event))
            elif len(request.deps) == 1:
                dep = request.deps[0]
                if (bound := self._bindings.get(dep)) is not None:
                    source_internal, source_role = self._name_by_request[id(bound)], dep
                elif dep in named:
                    source_event, source_role = named[dep], dep
            ready_events = [named[k] for k in dict.fromkeys((name, request.producer), False) if k and k in named]
            if ready is not None:
                ready_events.append(ready)
            plan.append({
                "name": name, "request": request, "internal": tuple(internal),
                "external": tuple(external), "ready": tuple(ready_events),
                "source": source_event, "source_internal": source_internal,
                "source_role": source_role, "dep_bindings": tuple(dep_bindings),
            })

        execution = CacheExecution(
            self.state, self.hbm_resource, self.onchip_resource, self.pool,
            self.vector_resource, self.write_resource,
        )
        for item in plan:
            CacheAccessOperation(
                self.state, item["request"], self.hbm_resource, self.onchip_resource,
                self.pool, self.write_resource, self.vector_resource,
            ).validate(engine)
        completed: dict[str, Event] = {}
        ordered: list[Event] = []
        for item in plan:
            name, request = item["name"], item["request"]
            predecessors = list({
                ev.sequence: ev
                for ev in (*(completed[d] for d in item["internal"]), *item["external"], *item["ready"])
            }.values())
            stage_ready = (
                predecessors[0] if len(predecessors) == 1 else
                engine.submit(name + ":deps", after=tuple(predecessors), owner=owner) if predecessors else
                engine.submit(name + ":start", release=0, owner=owner)
            )
            dep_events = {
                b[1]: (completed[b[2]] if b[0] == "internal" else b[2]) for b in item["dep_bindings"]
            }
            source_event = completed[item["source_internal"]] if item["source_internal"] is not None else item["source"]
            event = execution.access(
                request, engine, name, stage_ready, owner=owner,
                source=source_event, deps=dep_events, ports_verified=True,
            )
            completed[name] = completed[request.producer] = event
            ordered.append(event)
        self.execution = execution
        self._executions.append(execution)
        return tuple(ordered)

    def state_access(
        self, key: str, *, storage: str | None = None, occurrence: str | None = None,
        **kwargs: Unpack[_StateAccessOptions],
    ) -> dict[str, PlainJsonValue | Event | Allocation]:
        """Resolve one runtime occurrence receipt, including earlier launches."""
        request = self._bindings.get(key)
        if request is None:
            if key in self._declared_outputs:
                raise ModelingError(f"cache_lowering_declared_output_not_actual:{key}")
            raise ModelingError(f"cache_lowering_unknown_request:{key}")
        if not self._executions:
            raise ModelingError("cache_lowering_not_executed")
        occurrence = self._name_by_request[id(request)] if occurrence is None else occurrence
        last_error = None
        for execution in reversed(self._executions):
            try:
                return execution.state_access(request, occurrence=occurrence, storage=storage, **kwargs)
            except ModelingError as exc:
                if str(exc).startswith("cache_access_occurrence_unknown"):
                    last_error = exc
                    continue
                raise
        raise last_error or ModelingError(f"cache_lowering_occurrence_unknown:{occurrence}")

    def flush(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        return CacheExecution(
            self.state, self.hbm_resource, self.onchip_resource, self.pool,
            self.vector_resource, self.write_resource,
        ).flush(engine, name, ready, owner=owner)


__all__ = ("CacheLowering", "cache_identity", "load", "store")
