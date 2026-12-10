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
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS, profiles
from mindie_agent.sim.catalog.ops import (
    precision_abi_for_gemm,
    vector_op,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.op_contracts import OpPortContract, PackedProjectionSlice
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.prediction.tensors import affine_index, affine_result
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json_pairs
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.prediction.tensors import TensorLowering
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import RuntimeQuantPlan

    class _OpsBuilder(Protocol):
        ops: list[OpSpec]

    class _AffineViewBuilder(_OpsBuilder, Protocol):
        def work(
            self, name: str, deps: Iterable[str], shape: tuple[int, ...], /, *,
            family: str = ..., dtype: str | None = ..., ports: OpPortContract = ...,
        ) -> str: ...

_ProjectionRole = tuple[str, str, int, str]
_TaggedProjectionRole = tuple[str, str, int, str, bool]


_REPLICATED_SHARD = "replicated"
_REPLICATED_MEMO_LIMIT = 4096
_ASCEND_ARCH_FAMILIES = frozenset({"A2", "A3", "A5"})


def _resolve_projection_arch(runtime: Software | None, machine: Hardware | None) -> str:
    if machine is not None:
        family = str(machine.arch_family or "").strip().upper()
        if family in _ASCEND_ARCH_FAMILIES:
            return family
        if machine.dies:
            die_family = str(machine.dies[0].arch_family or "").strip().upper()
            if die_family in _ASCEND_ARCH_FAMILIES:
                return die_family
            sku = str(machine.sku)
            if sku:
                derived = DERIVED_ASCEND_SKUS.get(sku)
                profile = profiles().get(derived["base"] if derived is not None else sku)
                if profile is not None and isinstance(profile["architecture"], str):
                    return profile["architecture"]
            compute_arch = machine.dies[0].compute_arch
            preset = compute_arch.preset.strip().lower() if compute_arch is not None else ""
            if "3510" in preset or preset == "a5":
                return "A5"
            if "910b" in preset or preset == "a2":
                return "A2"
            if preset == "a3":
                return "A3"
    if runtime is not None:
        for key in ("arch_family", "device_arch"):
            family = str(declared_field(runtime.metadata, key).value_or("") or "").strip().upper()
            if family in _ASCEND_ARCH_FAMILIES:
                return family
    return ""


def packed_slice_realization(
    b: _OpsBuilder,
    producer: str,
    roles: Collection[str],
    *,
    required_dtype: DTypeCode | Literal[""] = "",
    accepts_strided: bool = False,
    materialize_as_strided: bool = False,
) -> tuple[TensorLayout, DTypeCode, AffinePortRealization] | None:
    """Build a typed ``AffinePortRealization`` for adjacent packed projection columns."""
    op = next((item for item in reversed(b.ops) if item.op_id == producer), None)
    if op is None:
        return None
    columns = tuple(item.columns for item in op.ports.packed_projection_slices if item.port.value in roles)
    if not columns:
        return None
    start = columns[0].start
    offset = start
    for span in columns:
        if span.start != offset:
            raise ValueError("packed_projection_slice_requires_adjacent_source_roles")
        offset = span.stop
    width = offset - start
    rows, total_width = op.local_shape[:2]
    outputs = produced_values(op)
    if not outputs:
        return None
    port_name = str(outputs[0]["output"])
    source_dtype = parse_dtype_code(str(outputs[0]["dtype"]))
    layout = TensorLayout.contiguous((rows, total_width)).narrow(1, start, width)
    realization = AffinePortRealization(
        port_name,
        Slot.of(affine_index(layout, source_dtype.value)),
        required_dtype=required_dtype,
        accepts_strided=accepts_strided,
        materialize_as_strided=materialize_as_strided,
    )
    return layout, source_dtype, realization


def dense_affine_result(
    op: OpSpec,
    shape: tuple[int, ...],
    target_dtype: DTypeCode,
    realization: AffinePortRealization,
) -> OpSpec:
    """Wrap a view op with an affine realization and dense output geometry."""
    dense = TensorLayout.contiguous(shape)
    out = TensorGeometry(
        PortName("output"), dtype=Slot.of(target_dtype), shape=Slot.of(shape),
        layout=Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(shape), strides=dense.strides, storage_shape=Slot.of(shape),
        )),
    )
    return affine_result(
        op.with_ports(replace(op.ports, tensor_outputs=(out,), materialization=Slot.of("view"))),
        realization,
    )


def emit_affine_view(
    b: _AffineViewBuilder,
    name: str,
    producer: str,
    layout: TensorLayout,
    source_dtype: DTypeCode,
    realization: AffinePortRealization,
) -> str:
    """Publish one zero-kernel unary affine view that contracts to 0 kernels when dense."""
    target_dtype = realization.required_dtype if isinstance(realization.required_dtype, DTypeCode) else source_dtype
    view_id = b.work(name, (producer,), layout.shape, family="view", dtype=target_dtype.value)
    b.ops[-1] = dense_affine_result(b.ops[-1], layout.shape, target_dtype, realization)
    return view_id


def kda_nonmixed_affine_realizations(
    b: Builder,
    *,
    plan: LayerPlan,
    qkv: Sequence[str],
    gate: str,
    beta: str,
    tokens: int,
    heads: int,
    decode: bool,
    analytical_prefill: bool,
    use_beta_sigmoid: bool,
    recover: bool,
    beta_ops: int,
) -> tuple[tuple[str, ...], str, str]:
    """Attach source-grounded affine realizations on non-mixed KDA packed slices."""
    conv_deps = tuple({producer: None for producer in qkv})
    if len(conv_deps) == 1 and (
        qkv_slice := packed_slice_realization(b, conv_deps[0], ("q", "k", "v"), accepts_strided=False)
    ) is not None:
        conv_deps = (emit_affine_view(b, "kda_qkv_slice", conv_deps[0], *qkv_slice),)
    if analytical_prefill or (decode and not use_beta_sigmoid):
        beta_slice = packed_slice_realization(
            b, beta, ("b",), required_dtype=DTypeCode.FP32, accepts_strided=False,
        )
        if beta_slice is not None:
            beta_realization: tuple[AffinePortRealization, ...] = (beta_slice[2],)
        else:
            beta_op = next((item for item in reversed(b.ops) if item.op_id == beta), None)
            beta_out = produced_values(beta_op) if beta_op is not None else ()
            beta_realization = (
                (AffinePortRealization(str(beta_out[0]["output"]), required_dtype=DTypeCode.FP32, accepts_strided=False),)
                if beta_out else ()
            )
        fp32_bytes = tokens * heads * dtype_bytes("fp32")
        beta = b.add(vector_op(
            op_id=b.prefix + ".linear_beta_sigmoid", deps=(beta,), elements=tokens * heads,
            ops_per_element=beta_ops, recipe="linear_beta_sigmoid", family="sigmoid", dtype="fp32",
            shape=Slot.of((tokens, heads)),
            read_bytes_override=Slot.of(fp32_bytes), write_bytes_override=Slot.of(fp32_bytes),
            ports=OpPortContract(affine_realizations=beta_realization), **b.common,
        ))
    elif decode and use_beta_sigmoid and not recover and (
        beta_slice := packed_slice_realization(b, beta, ("b",), accepts_strided=False)
    ) is not None:
        beta = emit_affine_view(b, "kda_beta_slice", beta, *beta_slice)
    if plan.gate_rank == 0 and (
        gate_slice := packed_slice_realization(
            b, gate, ("g",), accepts_strided=False, materialize_as_strided=True,
        )
    ) is not None:
        gate = emit_affine_view(b, "kda_output_gate_slice", gate, *gate_slice)
    return conv_deps, gate, beta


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
    runtime: Software | None = None,
    machine: Hardware | None = None,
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
    accepts_strided_matmul = _resolve_projection_arch(runtime, machine) == "A5"
    gate = projected[gate_role]
    if plan.gate_rank:
        gate_dep = gate
        if (resolved := packed_slice_realization(
            b, gate_dep, (gate_role,), accepts_strided=accepts_strided_matmul,
        )) is not None:
            gate_dep = emit_affine_view(b, "kda_gate_a_slice", gate_dep, *resolved)
        gate = b.matrix("linear_gate_b", (gate_dep,), tokens, value_width,
                        plan.gate_rank, category="kda.g_b")
    decay_dep = projected["f_a"]
    if (resolved := packed_slice_realization(
        b, decay_dep, ("f_a",), accepts_strided=accepts_strided_matmul,
    )) is not None:
        decay_dep = emit_affine_view(b, "kda_decay_a_slice", decay_dep, *resolved)
    decay = b.matrix("linear_decay_b", (decay_dep,), tokens,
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


GDN_PROJECTION_ROLES = (
    ("in_proj_qkv", "gdn.qkv", "gdn.qkvz"),
    ("in_proj_z", "gdn.z", "gdn.qkvz"),
    ("in_proj_b", "gdn.b", "gdn.beta_alpha"),
    ("in_proj_a", "gdn.a", "gdn.beta_alpha"),
    ("out_proj", "gdn.o", "gdn.o"),
)


def bind_gdn_projection_quant(model: ModelSpec, quant_plan: RuntimeQuantPlan) -> ModelSpec:
    """Apply the stack's resolved target operand representations before building GEMMs."""
    if not model.quant.present or not any(layer.attention == "gdn" for layer in model.layer_plans):
        return model
    quant = model.quant.value
    by_role = dict(quant_plan.port_abis)
    overrides = quant.layer_quant_overrides_dict()
    layer_overrides = overrides.get("layers")
    logical = overrides if layer_overrides is None else layer_overrides
    if not isinstance(logical, dict):
        return model
    from mindie_agent.sim.catalog.quant import (
        lookup_layer_quant_override,
        merge_layer_quant_override,
    )

    for layer in model.layer_plans:
        if layer.attention != "gdn":
            continue
        native = layer.native_layer_id if layer.native_layer_id >= 0 else layer.index
        entry = lookup_layer_quant_override(overrides, layer)
        previous = entry.value if entry.found and isinstance(entry.value, dict) else {}
        prior_categories = previous.get("category_overrides")
        categories = prior_categories.copy() if isinstance(prior_categories, dict) else {}
        layer_quant = merge_layer_quant_override(quant, entry.value) if entry.found else quant
        for role, child, parent in GDN_PROJECTION_ROLES:
            abi = by_role.get(("target", native, f"linear_attn.{role}"))
            if abi is None:
                continue
            weight_scale = "fp8_e8m0" if abi.weight_scale_dtype == "e8m0" else abi.weight_scale_dtype
            act_scale = "fp8_e8m0" if abi.act_scale_dtype == "e8m0" else abi.act_scale_dtype
            runtime_scale = weight_scale
            runtime_scale_bytes: float = abi.weight_scale_bytes
            role_quant = layer_quant.for_category(child)
            if (abi.weight_dtype == "int8" and abi.weight_block in ((), (1, 1))
                    and role_quant.runtime_weight_scale_format):
                runtime_scale = role_quant.runtime_weight_scale_format
                runtime_scale_bytes = role_quant.runtime_weight_scale_bytes
            fields: JsonObject = {
                "weight_format": abi.weight_dtype, "activation_format": abi.input_dtype,
                "output_format": abi.output_dtype, "weight_block": list(abi.weight_block or (0, 0)),
                "scale_format": weight_scale, "runtime_weight_scale_format": runtime_scale,
                "scale_bytes": abi.weight_scale_bytes, "runtime_weight_scale_bytes": runtime_scale_bytes,
                "activation_scale_format": act_scale, "runtime_activation_scale_format": act_scale,
                "activation_group_size": abi.act_group_size,
                "activation_scale_pack": 2 if abi.act_scale_pack == "paired_e8m0" else 1,
            }
            categories[child] = fields
            if child != parent:
                categories[parent] = fields
        logical[str(layer.index)] = {**previous, "category_overrides": categories}
    return replace(model, quant=Slot.of(replace(
        quant, layer_quant_overrides=tuple((key, freeze_json_pairs(value)) for key, value in overrides.items()),
    )))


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
    qkvz_rep = _representation(b.quant, "gdn.qkvz")
    qkv_cat = "gdn.qkv" if "gdn.qkv" in explicit_keys else "gdn.qkvz"
    z_cat = "gdn.z" if "gdn.z" in explicit_keys else "gdn.qkvz"
    if _representation(b.quant, qkv_cat) == _representation(b.quant, z_cat) == qkvz_rep:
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
            category=qkv_cat,
        )
        _attach_precision_abi(b, qkv, qkv_cat)
        z = b.matrix(
            "linear_z", (deps,), tokens, value_width, hidden,
            category=z_cat,
        )
        _attach_precision_abi(b, z, z_cat)
        conv_view = tensors.result(qkv, (tokens, conv_width))
        z_view = tensors.result(z, (tokens, value_width))

    ba_rep = _representation(b.quant, "gdn.beta_alpha")
    beta_cat = "gdn.b" if "gdn.b" in explicit_keys else "gdn.beta_alpha"
    alpha_cat = "gdn.a" if "gdn.a" in explicit_keys else "gdn.beta_alpha"
    if _representation(b.quant, beta_cat) == _representation(b.quant, alpha_cat) == ba_rep:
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
            category=beta_cat,
        )
        _attach_precision_abi(b, beta_op, beta_cat)
        alpha_op = b.matrix(
            "linear_alpha", (deps,), tokens, heads, hidden,
            category=alpha_cat,
        )
        _attach_precision_abi(b, alpha_op, alpha_cat)
        beta_view = tensors.result(beta_op, (tokens, heads))
        alpha_view = tensors.result(alpha_op, (tokens, heads))
    return conv_view, z_view, (beta_view, alpha_view)
