# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Packed input projections and low-rank gates from structural contracts.

[Role] Compose shared-input matrices while preserving typed output slices.
[Invariants] Packing removes repeated input reads and invocations, not weights
  or arithmetic. Different explicit operand representations remain separate
  unless they declare the same representation, in which case one shared matrix
  carries the grouped output with strided consumer views and no extra copies.
  Replicated low-rank outputs retain their full width under tensor parallelism.
[Timeouts & Locks] O(number of projection roles); no locks or device work.
[Side-Effect Policy] Appends operators to the caller's Builder only.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.catalog.ops import (
    precision_abi_for_gemm,
)
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import PackedProjectionSlice
from mindie_agent.sim.ir.op_domain_contracts import IntSpan, TensorLayoutDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.stack import StackPairs
from mindie_agent.sim.schema.tensors import TensorValue

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.prediction.tensors import TensorLowering
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan

_ProjectionRole = tuple[str, str, int, str]
_TaggedProjectionRole = tuple[str, str, int, str, bool]


_REPLICATED_SHARD = "replicated"
_REPLICATED_MEMO_LIMIT = 4096
def require_packed_slice(
    b: Builder,
    tensors: TensorLowering,
    producer: str,
    roles: Collection[str],
    consumer: str,
    argument: str,
    name: str,
) -> str:
    """Materialize only a declared consumer requirement on a known packed view."""
    op = next(op for op in b.ops if op.op_id == producer)
    columns = tuple(item.columns for item in op.ports.packed_projection_slices if item.port.value in roles)
    if not columns:
        return producer
    start = columns[0].start
    offset = start
    for span in columns:
        if span.start != offset:
            raise ValueError("packed_projection_slice_requires_adjacent_source_roles")
        offset = span.stop
    width = offset - start
    shape = op.local_shape[:2]
    value = tensors.result(producer, shape).narrow(1, start, width)
    result = tensors.require(value, consumer, argument, name=name)
    if result.producer != producer:
        index = next(i for i, candidate in enumerate(b.ops) if candidate.op_id == result.producer)
        materialized = b.ops[index]
        execution = materialized.execution
        b.ops[index] = replace(
            materialized,
            execution=replace(execution, lowering=replace(execution.lowering, native_kind=Slot.of(SymbolName("Slice")))),
            ports=replace(
                materialized.ports, input_shape=Slot.of(shape), output_shape=Slot.of((shape[0], width)),
                source_layout=Slot.of(TensorLayoutDeclaration(
                    shape=Slot.of(value.layout.shape), strides=value.layout.strides,
                    storage_shape=Slot.of(value.layout.storage_shape), offset=value.layout.offset,
                )),
            ),
        )
    return result.producer


def precision_abi_for(quant: QuantSpec, category: str, *, prequant: str = "") -> TensorPrecisionABI:
    """Build canonical TensorPrecisionABI for one matrix role."""
    return precision_abi_for_gemm(quant, category, prequant_dtype=prequant)


def _representation(quant: QuantSpec, category: str) -> tuple[str | int | float | tuple[int, ...], ...]:
    q = quant.for_category(category)
    abi = precision_abi_for_gemm(q, category)
    if abi.linear_method == "dense":
        return (
            abi.linear_method, abi.input_dtype, abi.weight_dtype,
            abi.output_dtype, abi.compute_dtype, abi.accum_dtype,
        )
    return (
        abi.linear_method,
        abi.input_dtype,
        abi.weight_dtype,
        abi.output_dtype,
        abi.compute_dtype,
        abi.accum_dtype,
        abi.weight_layout,
        abi.weight_block,
        tuple(q.weight_block),
        int(q.expert_block),
        abi.weight_scale_dtype,
        float(q.execution_weight_scale_bytes() or q.scale_bytes or 0.0),
        str(q.execution_int8_weight_metadata() or ""),
        abi.act_group_size,
        abi.act_scale_dtype,
        abi.act_scale_pack,
    )


def _attach_precision_abi(b: Builder, op_id: str, category: str) -> str:
    if not b.ops or b.ops[-1].op_id != op_id:
        return op_id
    op = b.ops[-1]
    abi = (
        op.precision_abi.value if op.precision_abi.present else
        precision_abi_for(b.quant, category, prequant=b.model.activation_dtype)
    )
    quant = op.quant
    if (op.precision_abi.present and op.precision_abi.value is abi
            and quant.linear_method.value_or("none") == abi.linear_method
            and quant.precision_abi_signature.value_or("") == abi.abi_signature):
        return op_id
    b.ops[-1] = replace(op, precision_abi=Slot.of(abi)).with_quant(replace(
        quant, linear_method=Slot.of(abi.linear_method),
        precision_abi_signature=Slot.of(abi.abi_signature),
    ))
    return op_id


def _spec(item: _ProjectionRole | _TaggedProjectionRole) -> _TaggedProjectionRole:
    """One declared role as ``(role, recipe, size, category, replicated)``."""
    if len(item) == 5:
        role, recipe, size, category, tagged = item
        replicated = bool(tagged)
    else:
        role, recipe, size, category = item
        replicated = False
    return role, recipe, int(size), category, replicated


def _compatible_groups(
    quant: QuantSpec,
    specs: Sequence[_TaggedProjectionRole],
) -> list[tuple[_TaggedProjectionRole, ...]]:
    """Group roles by identical operand representation, keeping role order."""
    order: list[tuple[str | int | float | tuple[int, ...], ...]] = []
    buckets: dict[tuple[str | int | float | tuple[int, ...], ...], list[_TaggedProjectionRole]] = {}
    for spec in specs:
        key = _representation(quant, spec[3])
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(spec)
    return [tuple(buckets[key]) for key in order]


def _packed_matrix(
    b: Builder,
    name: str,
    deps: str,
    tokens: int,
    hidden: int,
    group: Sequence[_TaggedProjectionRole],
) -> str:
    width = sum(spec[2] for spec in group)
    offset = 0
    typed_slices = []
    for role, _, size, _, _ in group:
        typed_slices.append(PackedProjectionSlice(PortName(role), IntSpan(0, tokens), IntSpan(offset, offset + size)))
        offset += size
    op_id = b.matrix(name, (deps,), tokens, width, hidden, category=group[0][3])
    op = b.ops[-1]
    b.ops[-1] = op.with_ports(replace(op.ports, packed_projection_slices=tuple(typed_slices)))
    return _attach_precision_abi(b, op_id, group[0][3])


def input_projections(
    b: Builder,
    *,
    name: str,
    deps: str,
    tokens: int,
    hidden: int,
    roles: Iterable[_ProjectionRole | _TaggedProjectionRole],
    packed: bool,
) -> dict[str, str]:
    """Return role->producer; ``roles`` are (role, recipe, width, category).

    A split is a strided view of the common output. Consumers retain their own
    payload reads; no copy is inferred simply because the row stride grows.
    When the declared operand representations differ, the roles are grouped by
    identical representation and every multi-role group shares one matrix.
    """
    specs = tuple(_spec(item) for item in roles)
    if not packed:
        return {
            spec[0]: _attach_precision_abi(
                b,
                b.matrix(spec[1], (deps,), tokens, spec[2], hidden, category=spec[3]),
                spec[3],
            )
            for spec in specs
        }
    groups = _compatible_groups(b.quant, specs)
    if len(groups) == 1:
        producer = _packed_matrix(b, name, deps, tokens, hidden, groups[0])
        return {spec[0]: producer for spec in specs}
    producers = {}
    for group in groups:
        if len(group) == 1:
            spec = group[0]
            op_id = b.matrix(
                spec[1], (deps,), tokens, spec[2], hidden, category=spec[3])
            producers[spec[0]] = _attach_precision_abi(b, op_id, spec[3])
            continue
        producer = _packed_matrix(
            b, name + "." + "".join(spec[0] for spec in group),
            deps, tokens, hidden, group)
        producers.update({spec[0]: producer for spec in group})
    return producers


@runtime_checkable
class _ProjectionCoordinates(Protocol):
    @property
    def model(self) -> ModelSpec | None: ...

    @property
    def plan(self) -> LayerPlan | None: ...


def _has_projection_coordinates(b: Builder) -> TypeGuard[_ProjectionCoordinates]:
    return isinstance(b, _ProjectionCoordinates)


def replicated_categories(b: Builder) -> frozenset[str]:
    """Catalog categories whose weight term is replicated under local TP."""
    if _has_projection_coordinates(b):
        model, plan = b.model, b.plan
        if model is not None and plan is not None:
            return _replicated_categories(IdentityKey(model), IdentityKey(plan))
    return frozenset()


@_bounded_lru_cache(maxsize=_REPLICATED_MEMO_LIMIT)
def _replicated_categories(model: IdentityKey[ModelSpec], plan: IdentityKey[LayerPlan]) -> frozenset[str]:
    from mindie_agent.sim.catalog.weights import layer_weight_terms

    return frozenset(
        str(term.category) for term in layer_weight_terms(plan.value, model.value)
        if term.shard == _REPLICATED_SHARD)


def kda_projections(
    b: Builder,
    *,
    plan: LayerPlan,
    tokens: int,
    hidden: int,
    key_width: int,
    value_width: int,
    heads: int,
    dk: int,
    deps: str,
) -> tuple[list[str], str, str, str]:
    """Return ``(qkv_producers, output_gate, raw_beta, decay)`` for KDA.

    Beta activation belongs to the selected recurrent caller, not this linear
    projection boundary. Decay is per state head/key channel, independent of
    value width; a low-rank output gate is per value channel.  The low-rank
    ``f_a``/``g_a`` factors are replicated on every owner rank, so their packed
    slices keep the declared width while Q/K/V/B split output features.
    """
    replicated = replicated_categories(b)
    gate_width = plan.gate_rank or value_width
    gate_role = "g_a" if plan.gate_rank else "g"
    roles = (
        ("q", "linear_q", key_width, "kda.q"),
        ("k", "linear_k", key_width, "kda.k"),
        ("v", "linear_v", value_width, "kda.v"),
        ("b", "linear_beta", heads, "kda.b"),
        ("f_a", "linear_decay_a", dk, "kda.f_a"),
        (gate_role, "linear_gate_a" if plan.gate_rank else "linear_gate",
         gate_width, "kda." + gate_role),
    )
    tagged = tuple((*role, str(role[3]) in replicated) for role in roles)
    projected = input_projections(
        b, name="linear_qkvbfg_a", deps=deps, tokens=tokens, hidden=hidden,
        roles=tagged, packed=plan.packed_input_projection)
    gate = projected[gate_role]
    if plan.gate_rank:
        gate = b.matrix("linear_gate_b", (gate,), tokens, value_width,
                        plan.gate_rank, category="kda.g_b")
    decay = b.matrix("linear_decay_b", (projected["f_a"],), tokens,
                     heads * dk, dk, category="kda.f_b")
    return [projected[key] for key in ("q", "k", "v")], gate, projected["b"], decay


def mla_input_projections(
    b: Builder,
    *,
    plan: LayerPlan,
    tokens: int,
    hidden: int,
    kv_width: int,
    deps: str,
    packed: bool = True,
) -> dict[str, str]:
    return input_projections(
        b, name="qkv_a", deps=deps, tokens=tokens, hidden=hidden,
        roles=(("q_a", "q_a", plan.q_lora_rank, "mla.q_a"),
               ("kv_a", "kv_a", kv_width, "mla.kv_a")),
        packed=packed and plan.packed_input_projection)


def gdn_input_projections(
    b: Builder,
    tensors: TensorLowering,
    *,
    deps: str,
    tokens: int,
    hidden: int,
    conv_width: int,
    value_width: int,
    heads: int,
    metadata: StackPairs = (),
) -> tuple[TensorValue, TensorValue, tuple[TensorValue, TensorValue]]:
    """Emit GDN QKV+Z and beta+alpha projections under homogeneous ABI packing.

    When QKV and Z (or beta and alpha) share identical effective representation,
    keep the single packed ``linear_qkvz`` / ``linear_beta_alpha`` GEMM and
    return strided slices.  When explicit role overrides separate precision
    (e.g. quantized QKV with BF16 Z), split into homogeneous matrices instead
    of mixing precisions in one GEMM.
    """
    explicit_keys = (
        {str(key) for key, _ in b.quant.category_overrides}
        | set(b.quant.exclusions)
    )
    qkvz_child_declared = bool({"gdn.qkv", "gdn.z"} & explicit_keys)
    qkvz_rep = _representation(b.quant, "gdn.qkvz")
    qkv_rep = _representation(b.quant, "gdn.qkv") if qkvz_child_declared else qkvz_rep
    z_rep = _representation(b.quant, "gdn.z") if qkvz_child_declared else qkvz_rep
    if not qkvz_child_declared or (qkv_rep == z_rep == qkvz_rep):
        qkvz = b.matrix(
            "linear_qkvz", (deps,), tokens, conv_width + value_width, hidden,
            category="gdn.qkvz",
        )
        _attach_precision_abi(b, qkvz, "gdn.qkvz")
        proj = tensors.result(qkvz, (tokens, conv_width + value_width))
        conv_view = proj.narrow(1, 0, conv_width)
        z_view = proj.narrow(1, conv_width, value_width)
    else:
        qkv = b.matrix(
            "linear_qkv", (deps,), tokens, conv_width, hidden,
            category="gdn.qkv",
        )
        _attach_precision_abi(b, qkv, "gdn.qkv")
        z = b.matrix(
            "linear_z", (deps,), tokens, value_width, hidden,
            category="gdn.z",
        )
        _attach_precision_abi(b, z, "gdn.z")
        conv_view = tensors.result(qkv, (tokens, conv_width))
        z_view = tensors.result(z, (tokens, value_width))

    ba_child_declared = bool({"gdn.b", "gdn.a"} & explicit_keys)
    ba_rep = _representation(b.quant, "gdn.beta_alpha")
    b_rep = _representation(b.quant, "gdn.b") if ba_child_declared else ba_rep
    a_rep = _representation(b.quant, "gdn.a") if ba_child_declared else ba_rep
    if not ba_child_declared or (b_rep == a_rep == ba_rep):
        gates = b.matrix(
            "linear_beta_alpha", (deps,), tokens, 2 * heads, hidden,
            category="gdn.beta_alpha",
        )
        _attach_precision_abi(b, gates, "gdn.beta_alpha")
        gate_proj = tensors.result(gates, (tokens, 2 * heads))
        beta_view = gate_proj.narrow(1, 0, heads)
        alpha_view = gate_proj.narrow(1, heads, heads)
    else:
        beta_op = b.matrix(
            "linear_beta", (deps,), tokens, heads, hidden,
            category="gdn.b",
        )
        _attach_precision_abi(b, beta_op, "gdn.b")
        alpha_op = b.matrix(
            "linear_alpha", (deps,), tokens, heads, hidden,
            category="gdn.a",
        )
        _attach_precision_abi(b, alpha_op, "gdn.a")
        beta_view = tensors.result(beta_op, (tokens, heads))
        alpha_view = tensors.result(alpha_op, (tokens, heads))
    return conv_view, z_view, (beta_view, alpha_view)
