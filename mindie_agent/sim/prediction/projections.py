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
from mindie_agent.sim.catalog.ops import precision_abi_for_gemm, weight_block_slot
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, PackedProjectionSlice
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    _ssa_role,
    node_primary_shape,
)
from mindie_agent.sim.prediction.tensors import affine_index, affine_result
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_codec import freeze_json_pairs
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder, BuilderCoordinates
    from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.runtime_contracts import Software
    from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan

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
        family = runtime.stack_context.target_arch.strip().upper()
        if family in _ASCEND_ARCH_FAMILIES:
            return family
    return ""


def _packed_slice_realization_logical(
    node: LogicalOpNode, roles: Collection[str], *,
    required_dtype: DTypeCode | Literal[""] = "", accepts_strided: bool = False, materialize_as_strided: bool = False,
) -> tuple[TensorLayout, DTypeCode, AffinePortRealization] | None:
    """Build a typed ``AffinePortRealization`` for adjacent packed projection columns on SSA."""
    columns = tuple(item.columns for item in node.ports.packed_projection_slices if item.port.value in roles)
    if not columns:
        return None
    start = offset = columns[0].start
    for span in columns:
        if span.start != offset:
            raise ValueError("packed_projection_slice_requires_adjacent_source_roles")
        offset = span.stop
    rows, total_width = node_primary_shape(node)[:2]
    outputs = produced_values_logical(node)
    if not outputs:
        return None
    source_dtype = parse_dtype_code(str(outputs[0]["dtype"]))
    layout = TensorLayout.contiguous((rows, total_width)).narrow(1, start, offset - start)
    realization = AffinePortRealization(
        str(outputs[0]["output"]), Slot.of(affine_index(layout, source_dtype.value)),
        required_dtype=required_dtype, accepts_strided=accepts_strided, materialize_as_strided=materialize_as_strided,
    )
    return layout, source_dtype, realization


def packed_slice_realization_logical(
    nodes: Sequence[LogicalOpNode], producer: str, roles: Collection[str], *,
    required_dtype: DTypeCode | Literal[""] = "", accepts_strided: bool = False, materialize_as_strided: bool = False,
) -> tuple[TensorLayout, DTypeCode, AffinePortRealization] | None:
    """Build a typed ``AffinePortRealization`` for adjacent packed projection columns on pure SSA nodes."""
    node = next((item for item in reversed(nodes) if item.op_id == producer), None)
    return None if node is None else _packed_slice_realization_logical(
        node, roles, required_dtype=required_dtype,
        accepts_strided=accepts_strided, materialize_as_strided=materialize_as_strided,
    )


def _dense_affine_result_logical(
    node: LogicalOpNode, shape: tuple[int, ...], target_dtype: DTypeCode, realization: AffinePortRealization,
) -> LogicalOpNode:
    dense = TensorLayout.contiguous(shape)
    out = TensorGeometry(
        PortName("output"), dtype=Slot.of(target_dtype), shape=Slot.of(shape),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape), strides=dense.strides, storage_shape=Slot.of(shape))),
    )
    return affine_result(replace(node, ports=replace(node.ports, tensor_outputs=(out,), materialization=Slot.of("view"))), realization)


def emit_affine_view_logical(
    nodes: list[LogicalOpNode], *, prefix: str, common: BuilderCoordinates,
    name: str, producer: str, layout: TensorLayout, source_dtype: DTypeCode,
    realization: AffinePortRealization,
) -> str:
    """Publish one zero-kernel unary affine view directly onto ``nodes`` (pure SSA)."""
    target_dtype = realization.required_dtype if isinstance(realization.required_dtype, DTypeCode) else source_dtype
    op_id = f"{prefix}.{name}"
    nbytes = round(layout.elements * dtype_bytes(target_dtype.value))
    base = LogicalOpNode(
        op_id=op_id, semantic_kind="view", layer_idx=common["layer"],
        role=_ssa_role(common["phase"]), logical_inputs=(),
        logical_outputs=(TensorSpec("output", layout.shape, target_dtype, nbytes),),
        data_deps=(producer,), control_deps=(), quant_role="view",
        execution=replace(EMPTY_OP_EXECUTION_CONTRACT, lowering=replace(
            EMPTY_OP_EXECUTION_CONTRACT.lowering, implementation=Slot.of(name),
        )),
        stage=common["stage"], requests=common["requests"],
    )
    nodes.append(_dense_affine_result_logical(base, layout.shape, target_dtype, realization))
    return op_id


def kda_nonmixed_affine_realizations_logical(
    b: Builder,
    nodes: list[LogicalOpNode],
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
    """Attach source-grounded affine realizations on non-mixed KDA packed slices (pure SSA)."""
    conv_deps = tuple({producer: None for producer in qkv})
    if len(conv_deps) == 1 and (
        qkv_slice := packed_slice_realization_logical(nodes, conv_deps[0], ("q", "k", "v"), accepts_strided=False)
    ) is not None:
        conv_deps = (emit_affine_view_logical(
            nodes, prefix=b.prefix, common=b.common, name="kda_qkv_slice", producer=conv_deps[0],
            layout=qkv_slice[0], source_dtype=qkv_slice[1], realization=qkv_slice[2],
        ),)
    if analytical_prefill or (decode and not use_beta_sigmoid):
        beta_slice = packed_slice_realization_logical(
            nodes, beta, ("b",), required_dtype=DTypeCode.FP32, accepts_strided=False,
        )
        if beta_slice is not None:
            beta_realization: tuple[AffinePortRealization, ...] = (beta_slice[2],)
        else:
            beta_node = next((item for item in reversed(nodes) if item.op_id == beta), None)
            beta_out = produced_values_logical(beta_node) if beta_node is not None else ()
            beta_realization = (
                (AffinePortRealization(str(beta_out[0]["output"]), required_dtype=DTypeCode.FP32, accepts_strided=False),)
                if beta_out else ()
            )
        fp32_bytes = tokens * heads * dtype_bytes("fp32")
        sig_node = b.vector_logical(
            "linear_beta_sigmoid", (beta,), tokens * heads, beta_ops,
            family="sigmoid", dtype="fp32", shape=Slot.of((tokens, heads)),
            read_bytes_override=Slot.of(fp32_bytes), write_bytes_override=Slot.of(fp32_bytes),
            ports=OpPortContract(affine_realizations=beta_realization),
        )
        nodes.append(sig_node)
        beta = sig_node.op_id
    elif decode and use_beta_sigmoid and not recover and (
        beta_slice := packed_slice_realization_logical(nodes, beta, ("b",), accepts_strided=False)
    ) is not None:
        beta = emit_affine_view_logical(
            nodes, prefix=b.prefix, common=b.common, name="kda_beta_slice", producer=beta,
            layout=beta_slice[0], source_dtype=beta_slice[1], realization=beta_slice[2],
        )
    if plan.gate_rank == 0 and (
        gate_slice := packed_slice_realization_logical(
            nodes, gate, ("g",), accepts_strided=False, materialize_as_strided=True,
        )
    ) is not None:
        gate = emit_affine_view_logical(
            nodes, prefix=b.prefix, common=b.common, name="kda_output_gate_slice", producer=gate,
            layout=gate_slice[0], source_dtype=gate_slice[1], realization=gate_slice[2],
        )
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


def _attach_quant_signature_logical(node: LogicalOpNode, abi: TensorPrecisionABI) -> LogicalOpNode:
    """Attach canonical linear method, precision ABI signature, and weight block onto SSA ``node.quant``."""
    wb = node.quant.weight_block if node.quant.weight_block.present else weight_block_slot(abi)
    if (node.quant.linear_method.value_or("none") == abi.linear_method
            and node.quant.precision_abi_signature.value_or("") == abi.abi_signature
            and node.quant.weight_block == wb):
        return node
    return replace(node, quant=replace(
        node.quant, linear_method=Slot.of(abi.linear_method), precision_abi_signature=Slot.of(abi.abi_signature),
        weight_block=wb,
    ))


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


def _emit_matrix_node_logical(
    b: Builder, nodes: list[LogicalOpNode], name: str, deps: str,
    tokens: int, width: int, hidden: int, category: str, *,
    slices: tuple[PackedProjectionSlice, ...] = (),
) -> str:
    node = b.matrix_logical(name, (deps,), tokens, width, hidden, category=category)
    if slices:
        node = replace(node, ports=replace(node.ports, packed_projection_slices=slices))
    if not node.quant.precision_abi_signature.present:
        abi = precision_abi_for(b.quant, category, prequant=b.model.activation_dtype)
        node = _attach_quant_signature_logical(node, abi)
    nodes.append(node)
    return node.op_id


def _packed_matrix_logical(
    b: Builder, nodes: list[LogicalOpNode], name: str, deps: str,
    tokens: int, hidden: int, group: Sequence[_TaggedProjectionRole],
) -> str:
    width = sum(spec[2] for spec in group)
    offset = 0
    typed_slices = []
    for role, _, size, _, _ in group:
        typed_slices.append(PackedProjectionSlice(PortName(role), IntSpan(0, tokens), IntSpan(offset, offset + size)))
        offset += size
    return _emit_matrix_node_logical(
        b, nodes, name, deps, tokens, width, hidden, group[0][3], slices=tuple(typed_slices),
    )


def input_projections_logical(
    b: Builder,
    nodes: list[LogicalOpNode],
    *,
    name: str,
    deps: str,
    tokens: int,
    hidden: int,
    roles: Iterable[_ProjectionRole | _TaggedProjectionRole],
    packed: bool,
) -> dict[str, str]:
    """Emit pure SSA role->producer projections directly onto ``nodes``."""
    specs = tuple(_spec(item) for item in roles)
    if not packed:
        return {
            spec[0]: _emit_matrix_node_logical(b, nodes, spec[1], deps, tokens, spec[2], hidden, spec[3])
            for spec in specs
        }
    groups = _compatible_groups(b.quant, specs)
    if len(groups) == 1:
        producer = _packed_matrix_logical(b, nodes, name, deps, tokens, hidden, groups[0])
        return {spec[0]: producer for spec in specs}
    producers: dict[str, str] = {}
    for group in groups:
        if len(group) == 1:
            spec = group[0]
            producers[spec[0]] = _emit_matrix_node_logical(b, nodes, spec[1], deps, tokens, spec[2], hidden, spec[3])
            continue
        producer = _packed_matrix_logical(
            b, nodes, name + "." + "".join(spec[0] for spec in group), deps, tokens, hidden, group,
        )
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


def kda_projections_logical(
    b: Builder,
    nodes: list[LogicalOpNode],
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
    """Emit pure SSA KDA input projections directly onto ``nodes``."""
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
    projected = input_projections_logical(
        b, nodes, name="linear_qkvbfg_a", deps=deps, tokens=tokens, hidden=hidden,
        roles=tagged, packed=plan.packed_input_projection,
    )
    accepts_strided_matmul = _resolve_projection_arch(runtime, machine) == "A5"
    gate = projected[gate_role]
    if plan.gate_rank:
        gate_dep = gate
        if (resolved := packed_slice_realization_logical(
            nodes, gate_dep, (gate_role,), accepts_strided=accepts_strided_matmul,
        )) is not None:
            gate_dep = emit_affine_view_logical(
                nodes, prefix=b.prefix, common=b.common, name="kda_gate_a_slice", producer=gate_dep,
                layout=resolved[0], source_dtype=resolved[1], realization=resolved[2],
            )
        gate_node = b.matrix_logical("linear_gate_b", (gate_dep,), tokens, value_width, plan.gate_rank, category="kda.g_b")
        nodes.append(gate_node)
        gate = gate_node.op_id
    decay_dep = projected["f_a"]
    if (resolved := packed_slice_realization_logical(
        nodes, decay_dep, ("f_a",), accepts_strided=accepts_strided_matmul,
    )) is not None:
        decay_dep = emit_affine_view_logical(
            nodes, prefix=b.prefix, common=b.common, name="kda_decay_a_slice", producer=decay_dep,
            layout=resolved[0], source_dtype=resolved[1], realization=resolved[2],
        )
    decay_node = b.matrix_logical("linear_decay_b", (decay_dep,), tokens, heads * dk, dk, category="kda.f_b")
    nodes.append(decay_node)
    return [projected[key] for key in ("q", "k", "v")], gate, projected["b"], decay_node.op_id


def mla_input_projections_logical(
    b: Builder,
    nodes: list[LogicalOpNode],
    *,
    plan: LayerPlan,
    tokens: int,
    hidden: int,
    kv_width: int,
    deps: str,
    packed: bool = True,
) -> dict[str, str]:
    """Emit pure SSA MLA input projections directly onto ``nodes``."""
    return input_projections_logical(
        b, nodes, name="qkv_a", deps=deps, tokens=tokens, hidden=hidden,
        roles=(("q_a", "q_a", plan.q_lora_rank, "mla.q_a"),
               ("kv_a", "kv_a", kv_width, "mla.kv_a")),
        packed=packed and plan.packed_input_projection,
    )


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


def gdn_input_projections_logical(
    b: Builder,
    nodes: list[LogicalOpNode],
    tensors: LogicalTensorLowering,
    *,
    deps: str,
    tokens: int,
    hidden: int,
    conv_width: int,
    value_width: int,
    heads: int,
) -> tuple[TensorValue, TensorValue, tuple[TensorValue, TensorValue]]:
    """Emit pure SSA GDN QKV+Z and beta+alpha projections directly onto ``nodes``."""
    explicit_keys = {str(key) for key, _ in b.quant.category_overrides} | set(b.quant.exclusions)

    def _emit_gdn(name: str, width: int, cat: str) -> str:
        return _emit_matrix_node_logical(b, nodes, name, deps, tokens, width, hidden, cat)

    qkv_cat = "gdn.qkv" if "gdn.qkv" in explicit_keys else "gdn.qkvz"
    z_cat = "gdn.z" if "gdn.z" in explicit_keys else "gdn.qkvz"
    if _representation(b.quant, qkv_cat) == _representation(b.quant, z_cat) == _representation(b.quant, "gdn.qkvz"):
        proj = tensors.result(_emit_gdn("linear_qkvz", conv_width + value_width, "gdn.qkvz"), (tokens, conv_width + value_width))
        conv_view, z_view = proj.narrow(1, 0, conv_width), proj.narrow(1, conv_width, value_width)
    else:
        conv_view = tensors.result(_emit_gdn("linear_qkv", conv_width, qkv_cat), (tokens, conv_width))
        z_view = tensors.result(_emit_gdn("linear_z", value_width, z_cat), (tokens, value_width))

    beta_cat = "gdn.b" if "gdn.b" in explicit_keys else "gdn.beta_alpha"
    alpha_cat = "gdn.a" if "gdn.a" in explicit_keys else "gdn.beta_alpha"
    if _representation(b.quant, beta_cat) == _representation(b.quant, alpha_cat) == _representation(b.quant, "gdn.beta_alpha"):
        gate_proj = tensors.result(_emit_gdn("linear_beta_alpha", 2 * heads, "gdn.beta_alpha"), (tokens, 2 * heads))
        beta_view, alpha_view = gate_proj.narrow(1, 0, heads), gate_proj.narrow(1, heads, heads)
    else:
        beta_view = tensors.result(_emit_gdn("linear_beta", heads, beta_cat), (tokens, heads))
        alpha_view = tensors.result(_emit_gdn("linear_alpha", heads, alpha_cat), (tokens, heads))
    return conv_view, z_view, (beta_view, alpha_view)
