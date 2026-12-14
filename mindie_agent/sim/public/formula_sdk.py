# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Two-Layer Operator SDK and Simulation-vs-Modeling honesty boundary.

[Role] Expose the canonical two-layer operator workflow and enforce the strict
  separation between Layer-2 Simulation Mode (``allow_unbound_formula=False``)
  and Layer-1 Formula-Driven Hardware Modeling Mode (``allow_unbound_formula=True``):
  - Layer 1 (Modeling Mode ONLY): ``FormulaTensorSpec``, ``FormulaKernelSpec``,
    ``FormulaKernelEvaluation``, ``evaluate_formula_kernel`` /
    ``simulate_formula_kernel``, and ``model_target_ceiling``;
  - Layer 2 (Simulation Mode Binding): ``bind_kernel_implementation`` promoting
    a formula specification or custom operator into a real ``Extension`` /
    ``Provider`` bound to a concrete implementation, recipe, or ``aclnn`` call.
[Invariants]
  * Simulation Mode (``simulate_operator``, ``simulate_native_call``,
    ``simulate_aclnn_call``, ``simulate_graph``, ``simulate_model``,
    ``simulate_service``) hard-locks ``allow_unbound_formula=False`` and fails
    fast with ``CapabilityGap(code="unbound_operator_implementation")`` whenever
    an unbound ``FormulaKernelSpec`` or unbound formula ``LogicalOpNode`` is passed
    without a bound Layer-2 provider.
  * Layer-1 formula projections ALWAYS stamp ``binding_state="unbound_formula_projection"``
    and ``has_unbound_formula_ops=True``, and expose the
    resource limit implied by declared work and per-die service rates.
  * ``bind_kernel_implementation`` rejects empty/placeholder bindings so Layer 2
    cannot be bypassed without an executable implementation, recipe, or ABI call.
[Timeouts & Locks] Pure bounded in-memory arithmetic; no I/O, locks, or device
  contexts.
[Side-Effect Policy] Pure functional builders and evaluations; zero global
  registry mutation.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Final,
    Generic,
    Literal,
    Never,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_KEY,
    CANN_CALL_NAMESPACE,
    CANN_ERROR_TENSOR_DTYPE_REQUIRED,
    CANN_QUALIFIED_ENTRY_PREFIX,
)
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    _DOMAIN_ID_PATTERN,
    PrimitiveTableBinding,
    SymbolName,
)
from mindie_agent.sim.ir.cache_abi import KvChannelQuantization
from mindie_agent.sim.ir.leaf_linkage import TokenRouteWitness
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.modeling.formula import (
    FormulaKernelEvaluation,
    FormulaKernelSpec,
    FormulaTensorSpec,
)
from mindie_agent.sim.modeling.formula import (
    evaluate_formula_kernel as _canonical_evaluate_formula_kernel,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms, RecipeBinding
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    normalize_json_object,
    plain_json_object,
    project_json,
)
from mindie_agent.sim.schema.step import HardwareInput, ModelInput

from .contracts import Extension, Provider
from .environment import ExecutionEnvironment
from .errors import CapabilityGap, ExtensionError
from .operator_replay import _is_fused_megamoe_node, _node_program_label

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.evaluation import ExecutionProgramSelection
    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.program.binding import Recipe, RecipeContext
    from mindie_agent.sim.prediction.program.stages import Program
    from mindie_agent.sim.public.reporting import _SolveOptions

BINDING_STATE_BOUND: Final = "bound_implementation"
BINDING_STATE_UNBOUND_FORMULA: Final = "unbound_formula_projection"

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FULL_HARDWARE_KEYS = ("device", "devices", "dies", "links")
_MATRIX_SHAPE_DIMS = 3
_GENERIC_MATRIX_PROGRAM = "matmul"
_GENERIC_GROUPED_RECIPES = frozenset({"balanced_grouped_gate_up", "balanced_grouped_down"})
_MATRIX_SHAPE_OVERRIDE_KEYS = frozenset({"m", "n", "k", "x_shape", "weight_shape", "tensors"})
_VECTOR_SHAPE_OVERRIDE_KEYS = frozenset({"rows", "columns", "cols", "hidden", "width", "elements", "x_shape", "shape", "tensors"})
_BUILDER_PROTOCOL_KEYS = frozenset({
    "include_submission", "input_ready_ms", "invocations", "max_operators",
    "mode", "recipes", "replica", "submission", "trace_limit",
    "profile", "service_id", "external_inputs", "execution", "extensions",
})


_HardwareTarget: TypeAlias = Case | Hardware | Device | DatapathCapabilitySpec
_HardwareValue: TypeAlias = (
    None | bool | int | float | str | Sequence["_HardwareValue"] | Mapping[str, "_HardwareValue"]
)
_FormulaHardware: TypeAlias = _HardwareTarget | ExecutionEnvironment | str | Mapping[str, _HardwareValue]
_PrimitiveSource: TypeAlias = PrimitiveTable | PrimitiveTableBinding
_ArgumentValue: TypeAlias = (
    JsonValue | None | KvChannelQuantization | TokenRouteWitness
    | Sequence["_ArgumentValue"] | Mapping[str, "_ArgumentValue"]
)
_OpGroup: TypeAlias = tuple["_BindingValue", ...]
_RankOps: TypeAlias = Mapping[int, "_BindingValue"]
_OpGroups: TypeAlias = _OpGroup | dict[int, _OpGroup]


@runtime_checkable
class _HasBindingState(Protocol):
    @property
    def binding_state(self) -> str: ...


@runtime_checkable
class _HasBoundFlag(Protocol):
    @property
    def bound(self) -> bool: ...


@runtime_checkable
class _LowersRecipe(Protocol):
    def lower(self, context: RecipeContext) -> Program: ...


@runtime_checkable
class _PreparesRecipe(Protocol):
    def prepare(self, op: LogicalOpNode, geometry: Geometry, /) -> tuple[LogicalOpNode, Recipe]: ...


@runtime_checkable
class _HasOpId(Protocol):
    @property
    def op_id(self) -> str: ...


@runtime_checkable
class _ReplayBook(Protocol):
    def select(self, op: Never, /) -> RecipeBinding: ...
    def expand(self, ops: tuple[Never, ...], /) -> tuple[_HasOpId, ...]: ...


@runtime_checkable
class _ReplayAttributes(Protocol):
    @property
    def recipes(self) -> Mapping[str, RecipeBinding]: ...

    @property
    def families(self) -> Mapping[str, RecipeBinding]: ...

    @property
    def programs(self) -> Mapping[str, RecipeBinding]: ...

    @property
    def default(self) -> RecipeBinding | None: ...

    @property
    def _explicit_recipes(self) -> Iterable[str]: ...

    @property
    def _caller_recipes(self) -> Iterable[str]: ...

    @property
    def _explicit_families(self) -> Iterable[str]: ...

    @property
    def _caller_programs(self) -> Iterable[str]: ...

    _family_kinds: dict[str, _ArgumentValue]


_Attributes = TypeVar("_Attributes")


@dataclass(frozen=True, slots=True)
class _RuntimeType(Generic[_Attributes]):
    """Anchor a class pattern to the caller's concrete type.

    Class patterns read the requested attributes through ordinary descriptors
    and dynamic attribute providers, including on Python versions where
    runtime protocol checks inspect only statically declared members.
    """

    cls: type[_Attributes]


_BINDING_STATES: TypeAlias = Literal[
    "bound_measured", "bound_implementation", "unbound_formula_projection", "unqualified_observation",
]
_DeclaredOp: TypeAlias = LogicalOpNode
_ReplayInput: TypeAlias = (
    _ReplayBook | _LowersRecipe | _PreparesRecipe | Mapping[str, "_ReplayInput"] | _ArgumentValue
)
_BindingValue: TypeAlias = (
    LogicalOpNode | FormulaKernelSpec | _ReplayInput | ExecutionEnvironment | Extension | Path
    | Sequence["_BindingValue"] | Mapping[str, "_BindingValue"] | _RankOps
)
_BindingPayload: TypeAlias = dict[str, _BindingValue]
_NativeBindings: TypeAlias = Mapping[str, _HasBoundFlag | _ArgumentValue]


class _Implementation(Protocol):
    def __call__(
        self, *, case: Case | ExecutionEnvironment, ops: _BindingValue, **kwargs: _BindingValue,
    ) -> _BindingValue: ...





@dataclass(frozen=True, slots=True)
class _ReplayFields:
    book: _ReplayAttributes
    shape: _RuntimeType[_ReplayAttributes]

    @classmethod
    def from_book(cls, book: _BindingValue | _ReplayAttributes) -> _ReplayFields:
        if TYPE_CHECKING:
            assert isinstance(book, _ReplayAttributes)
        return cls(book, _RuntimeType(type(book)))

    @property
    def recipes(self) -> Mapping[str, RecipeBinding]:
        return self.book.recipes

    @property
    def families(self) -> Mapping[str, RecipeBinding]:
        return self.book.families

    @property
    def programs(self) -> Mapping[str, RecipeBinding]:
        return self.book.programs

    @property
    def explicit_recipes(self) -> Iterable[str]:
        match self.book:
            case self.shape.cls(_explicit_recipes=names):
                return names
        return ()

    @property
    def caller_recipes(self) -> Iterable[str]:
        match self.book:
            case self.shape.cls(_caller_recipes=names):
                return names
        return ()

    @property
    def explicit_families(self) -> Iterable[str]:
        match self.book:
            case self.shape.cls(_explicit_families=names):
                return names
        return ()

    @property
    def caller_programs(self) -> Iterable[str]:
        match self.book:
            case self.shape.cls(_caller_programs=names):
                return names
        return ()

    @property
    def family_kinds(self) -> Mapping[str, _ArgumentValue]:
        match self.book:
            case self.shape.cls(_family_kinds=kinds):
                return kinds
        return {}

    @property
    def default(self) -> RecipeBinding | None:
        match self.book:
            case self.shape.cls(default=recipe):
                return recipe
        return None


def _is_declared_mapping(value: _BindingValue) -> TypeGuard[Mapping[str, _BindingValue]]:
    # Declarations are read by field name. Rank maps are handled before this path
    # when an operator group is traversed.
    return isinstance(value, Mapping)


def _resolve_hardware_target(
    hardware: _FormulaHardware,
) -> _HardwareTarget:
    """Resolve ``ExecutionEnvironment`` / SKU string / mapping into canonical hardware input."""
    if isinstance(hardware, (Case, Hardware, Device, DatapathCapabilitySpec)):
        return hardware
    return _resolve_machine_target(hardware)


def _resolve_machine_target(
    hardware: ExecutionEnvironment | str | Mapping[str, _HardwareValue],
) -> Hardware | Case:
    if isinstance(hardware, ExecutionEnvironment):
        return hardware.machine

    declaration: _HardwareValue = hardware
    if isinstance(hardware, Mapping):
        keys = hardware.keys()
        if {"machine", "model", "workload"} <= keys or {"hardware", "model"} <= keys:
            from mindie_agent.sim.prediction.structure import parse_case
            return parse_case(dict(hardware))
        declaration = hardware.get("hardware", hardware.get("machine", hardware))
        if isinstance(declaration, Mapping) and any(k in declaration for k in _FULL_HARDWARE_KEYS):
            return parse_hardware(normalize_json_object(dict(declaration)))
    if isinstance(declaration, (str, Mapping)):
        # SKU strings / shorthand mappings reuse compose's single machine materializer.
        from mindie_agent.sim.compose import _COMPOSE_OPTION_GROUPS, _materialize_machine
        options: dict[str, None] = dict.fromkeys(_COMPOSE_OPTION_GROUPS["machine_options"])
        _, _, machine = _materialize_machine(declaration, required_devices=1, **options)
        return parse_hardware(normalize_json_object(machine))
    raise ExtensionError("formula_kernel_hardware_invalid:" + type(declaration).__name__)


def evaluate_formula_kernel(
    spec: FormulaKernelSpec,
    hardware: _FormulaHardware,
    *,
    primitive_table: _PrimitiveSource | None = None,
    active_aic: int | None = None,
    active_aiv: int | None = None,
) -> FormulaKernelEvaluation:
    """Evaluate a Layer-1 ``FormulaKernelSpec`` against per-die compute and memory supply."""
    if not isinstance(spec, FormulaKernelSpec):
        raise ExtensionError("formula_kernel_requires_FormulaKernelSpec")
    target = _resolve_hardware_target(hardware)
    return _canonical_evaluate_formula_kernel(
        spec, target, primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT,
        active_aic=active_aic, active_aiv=active_aiv,
    )


def simulate_formula_kernel(
    spec_or_hardware: FormulaKernelSpec | _FormulaHardware,
    hardware_or_spec: _FormulaHardware | FormulaKernelSpec,
    *,
    primitive_table: _PrimitiveSource | None = None,
    active_aic: int | None = None,
    active_aiv: int | None = None,
) -> FormulaKernelEvaluation:
    """Layer-1 Modeling Mode entrypoint accepting ``(spec, hardware)`` or ``(hardware, spec)``."""
    if isinstance(spec_or_hardware, FormulaKernelSpec):
        spec, hardware = spec_or_hardware, hardware_or_spec
    elif isinstance(hardware_or_spec, FormulaKernelSpec):
        hardware, spec = spec_or_hardware, hardware_or_spec
    else:
        raise ExtensionError("simulate_formula_kernel_requires_FormulaKernelSpec")
    if isinstance(hardware, FormulaKernelSpec):
        raise ExtensionError("formula_kernel_hardware_invalid:" + type(hardware).__name__)
    return evaluate_formula_kernel(
        spec, hardware, primitive_table=primitive_table,
        active_aic=active_aic, active_aiv=active_aiv,
    )


def _is_rank_mapping(ops: _BindingValue) -> TypeGuard[_RankOps]:
    return (
        isinstance(ops, Mapping)
        and bool(ops)
        and all(isinstance(rank, int) and not isinstance(rank, bool) for rank in ops)
    )


def _is_valid_symbol_name(value: str) -> bool:
    return bool(value) and _DOMAIN_ID_PATTERN.fullmatch(value) is not None


def _is_generic_grouped_node(node: LogicalOpNode) -> bool:
    if _is_fused_megamoe_node(node):
        return False
    label = _node_program_label(node)
    return not label or label in _GENERIC_GROUPED_RECIPES


def _is_declared_op(value: _BindingValue) -> TypeGuard[_DeclaredOp]:
    return isinstance(value, LogicalOpNode)


def _iter_ops_items(ops: _BindingValue) -> _OpGroup:
    if ops is None:
        return ()
    if _is_rank_mapping(ops):
        # Rank-indexed graph sets (``{rank: ops}``) are inspected op by op.
        return tuple(op for group in ops.values() for op in _iter_ops_items(group))
    match ops:
        case FormulaKernelSpec() | LogicalOpNode() | Mapping():
            return (ops,)
        case str() | bytes() | bytearray():
            return (ops,)
        case Sequence():
            return tuple(ops)
        case _:
            return (ops,)


def _unbound_logical_node(node: LogicalOpNode) -> str | None:
    lowering = node.execution.lowering
    state = lowering.binding_state.value if lowering.binding_state.present else lowering.implementation.value_or("")
    return (node.op_id or node.semantic_kind) if state == BINDING_STATE_UNBOUND_FORMULA else None


def _is_unbound_op_item(item: _BindingValue) -> str | None:
    """Return offending kernel/op name if ``item`` represents an unbound Layer-1 formula op."""
    if isinstance(item, FormulaKernelSpec):
        return item.name or "formula_kernel"
    if isinstance(item, LogicalOpNode):
        return _unbound_logical_node(item)
    if _is_declared_mapping(item):
        execution = item.get("execution")
        lowering_row = execution.get("lowering") if _is_declared_mapping(execution) else None
        raw_binding = lowering_row.get("binding_state") if _is_declared_mapping(lowering_row) else None
        raw_state = (
            raw_binding if isinstance(raw_binding, str) and raw_binding
            else lowering_row.get("implementation") if _is_declared_mapping(lowering_row) else None
        )
        declared = item.get("metadata")
        fields = declared if _is_declared_mapping(declared) else {}
        if (
            str(raw_state or item.get("binding_state") or fields.get("binding_state") or "")
            == BINDING_STATE_UNBOUND_FORMULA
            or bool(item.get("unbound_formula_op") or fields.get("unbound_formula_op"))
        ):
            return str(item.get("op_id") or item.get("name") or "unbound_op")
    return None


def _recipe_is_concrete(rec: _BindingValue | RecipeBinding | _HasBindingState) -> bool:
    if rec is None:
        return False
    if TYPE_CHECKING:
        assert isinstance(rec, _HasBindingState)
    shape = _RuntimeType(type(rec))
    match rec:
        case shape.cls(binding_state=state):
            return state != BINDING_STATE_UNBOUND_FORMULA
    return True


def _native_binding_is_bound(binding: _HasBoundFlag | _ArgumentValue) -> bool:
    if binding is None:
        return False
    if TYPE_CHECKING:
        assert isinstance(binding, _HasBoundFlag)
    shape = _RuntimeType(type(binding))
    match binding:
        case shape.cls(bound=bound):
            return bool(bound)
    return True


def _book_selects_explicit_recipe(node: LogicalOpNode, bindings: _ReplayFields) -> bool:
    """Check whether replay selects an explicit concrete caller binding."""
    label = _node_program_label(node)
    if label and label in frozenset(bindings.caller_recipes):
        return _recipe_is_concrete(bindings.recipes.get(label))
    prog_kind = node.execution.lowering.program_kind.text_or("")
    if prog_kind in frozenset(bindings.caller_programs) and (
        prog_kind == node.semantic_kind or prog_kind != _GENERIC_MATRIX_PROGRAM
    ):
        return _recipe_is_concrete(bindings.programs.get(prog_kind))
    if node.semantic_kind in frozenset(bindings.explicit_families) and (
        node.semantic_kind != "grouped_gemm" or _is_generic_grouped_node(node)
    ):
        return _recipe_is_concrete(bindings.families.get(node.semantic_kind))
    return False


def _node_is_executable_bound(node: LogicalOpNode) -> bool:
    lowering = node.execution.lowering
    if lowering.binding_state.present and lowering.binding_state.value in {BINDING_STATE_BOUND, "bound_measured"}:
        return True
    return node.quant.precision_abi_signature.present and (
        lowering.kernel.present or lowering.aclnn_symbol.present or lowering.native_call.present
    )


def _item_has_verified_binding(
    item: _BindingValue, recipes: _BindingValue = None,
    native_bindings: _NativeBindings | None = None,
) -> bool:
    """Return True only when ``item`` carries a verified concrete binding or recipe."""
    node = item if _is_declared_op(item) else None
    if node is not None:
        op_id = node.op_id
    elif _is_declared_mapping(item):
        op_id = str(item.get("op_id") or item.get("name") or "")
    else:
        return False
    if op_id and isinstance(native_bindings, Mapping) and op_id in native_bindings:
        return _native_binding_is_bound(native_bindings[op_id])
    if op_id and _is_declared_mapping(recipes) and op_id in recipes and _recipe_is_concrete(recipes[op_id]):
        return True
    if node is not None:
        if (
            recipes is not None
            and not isinstance(recipes, Mapping)
            and _book_selects_explicit_recipe(node, _ReplayFields.from_book(recipes))
        ):
            return True
        if _node_is_executable_bound(node):
            return True
    return False


def enforce_simulation_binding_guard(
    ops: _BindingValue,
    *,
    capability: str,
    entry: str,
    allow_unbound_formula: bool = False,
    has_bound_provider: bool = False,
    recipes: _BindingValue = None,
    native_bindings: _NativeBindings | None = None,
) -> None:
    """Hard-lock Simulation Mode (``allow_unbound_formula=False``) against unbound Layer-1 ops.

    Never trusts ``has_bound_provider`` alone; every op must be genuinely bound or carry
    an explicit non-unbound ``NativeCallBinding`` / concrete recipe.
    """
    del has_bound_provider
    if allow_unbound_formula:
        raise ExtensionError(f"simulation_mode_forbids_unbound_formula_ops:{entry}")
    for item in _iter_ops_items(ops):
        offender = _is_unbound_op_item(item)
        if offender is not None and not _item_has_verified_binding(item, recipes=recipes, native_bindings=native_bindings):
            raise CapabilityGap(
                capability=capability,
                entry=entry,
                kind="unmodeled_capability",
                code="unbound_operator_implementation",
                message=(
                    f"unbound_operator_implementation:{offender}: Simulation Mode "
                    "(allow_unbound_formula=False) requires a Layer-2 bound implementation "
                    "registered via bind_kernel_implementation(); for Layer-1 formula-driven "
                    "ceiling projection use simulate_formula_kernel() or model_target_ceiling()."
                ),
                affected_results=("operator_sum_ms", "duration_ms", "timeline"),
                minimal_replay_input={"entry": entry, "unbound_op": offender},
                fallback="not_attempted",
            )


def _mark_formula_binding(
    node: LogicalOpNode,
    *,
    implementation: str,
    state: _BINDING_STATES,
    kernel: str = "",
) -> LogicalOpNode:
    lowering = node.execution.lowering
    kernel_slot = Slot.of(SymbolName(kernel)) if _is_valid_symbol_name(kernel) else lowering.kernel
    updated_lowering = replace(
        lowering, kernel=kernel_slot, implementation=Slot.of(implementation), binding_state=Slot.of(state),
    )
    return replace(node, execution=replace(node.execution, lowering=updated_lowering))


_RECIPE_DECLARATION_KEYS = ("recipes", "families", "programs", "lowerings")


def _is_recipe_declaration(value: Mapping[str, _BindingValue]) -> TypeGuard[Mapping[str, JsonValue]]:
    # The declaration format reserves section names for the downstream decoder.
    return any(key in value for key in _RECIPE_DECLARATION_KEYS)


def _is_recipe_override_map(value: Mapping[str, _BindingValue]) -> TypeGuard[Mapping[str, Recipe]]:
    # Unsectioned maps pass the caller's callbacks through to the replay book.
    return not _is_recipe_declaration(value)


def _is_prepared_replay_book(value: _BindingValue) -> TypeGuard[_ReplayBook]:
    if TYPE_CHECKING:
        assert isinstance(value, _ReplayBook)
    shape = _RuntimeType(type(value))
    match value:
        case shape.cls(select=select) if callable(select):
            match value:
                case shape.cls(expand=expand):
                    return callable(expand)
    return False


@runtime_checkable
class _RecipeCallbacks(_LowersRecipe, _PreparesRecipe, Protocol):
    pass


def _is_recipe_callback(value: _BindingValue) -> TypeGuard[Recipe]:
    # Replay also accepts callbacks that supply the lowering recipe via prepare().
    if TYPE_CHECKING:
        assert isinstance(value, _RecipeCallbacks)
    shape = _RuntimeType(type(value))
    match value:
        case shape.cls(lower=lower) if callable(lower):
            return True
        case shape.cls(prepare=prepare):
            return callable(prepare)
    return False


def _normalize_replay_recipes(recipe: _BindingValue, *, slug: str) -> _ReplayBook | None:
    """Normalize a concrete recipe, mapping, or prepared replay bindings."""
    if recipe is None:
        return None
    if _is_declared_mapping(recipe):
        if _is_recipe_declaration(recipe):
            return CanonicalOriginSpine.replay_recipes(Slot.of(recipe))
        if _is_recipe_override_map(recipe):
            return CanonicalOriginSpine.replay_recipes(overrides=recipe)
    if _is_prepared_replay_book(recipe):
        return recipe
    if _is_recipe_callback(recipe):
        return CanonicalOriginSpine.replay_recipes(overrides={slug: recipe})
    raise ExtensionError(f"bind_kernel_implementation_recipe_invalid:{slug}")


def _supports_family_kinds(book: ExecutionProgramSelection) -> TypeGuard[_ReplayAttributes]:
    # The merged concrete book has an instance dictionary for this legacy field.
    return isinstance(book, ExecutionPrograms)


def _set_family_kinds(
    book: ExecutionProgramSelection, kinds: dict[str, _ArgumentValue],
) -> None:
    if _supports_family_kinds(book):
        book._family_kinds = kinds
    else:
        raise TypeError("recipe overlays require an execution program book")


def _merge_replay_recipes(*books: _ReplayBook | None) -> _ReplayBook | None:
    """Combine replay bindings in lowest-to-highest precedence order."""
    active = [book for book in books if book is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    first = _ReplayFields.from_book(active[0])
    merged = CanonicalOriginSpine.replay_recipes()
    assert isinstance(merged, ExecutionPrograms)
    base_recipes = set(merged.recipes)
    base_families = set(merged.families)
    base_programs = set(merged.programs)
    recipes_map = dict(first.recipes)
    families_map = dict(first.families)
    programs_map = dict(first.programs)
    explicit_recipes = set(first.explicit_recipes)
    caller_recipes = set(first.caller_recipes)
    explicit_families = set(first.explicit_families)
    caller_programs = set(first.caller_programs)
    family_kinds = dict(first.family_kinds)
    default = first.default
    for book in active[1:]:
        fields = _ReplayFields.from_book(book)
        b_explicit_recipes = set(fields.explicit_recipes)
        b_caller_recipes = set(fields.caller_recipes)
        b_explicit_families = set(fields.explicit_families)
        b_caller_programs = set(fields.caller_programs)
        for key, val in fields.recipes.items():
            if key in b_caller_recipes or key not in caller_recipes and (
                key not in base_recipes
                or (key in b_explicit_recipes and key not in explicit_recipes)
                or key not in recipes_map
            ):
                recipes_map[key] = val
        for key, val in fields.families.items():
            if key in b_explicit_families or key not in explicit_families and (key not in base_families or key not in families_map):
                families_map[key] = val
        for key, val in fields.programs.items():
            if key in b_caller_programs or key not in caller_programs and (key not in base_programs or key not in programs_map):
                programs_map[key] = val
        explicit_recipes.update(b_explicit_recipes)
        caller_recipes.update(b_caller_recipes)
        explicit_families.update(b_explicit_families)
        caller_programs.update(b_caller_programs)
        family_kinds.update(fields.family_kinds)
        if fields.default is not None:
            default = fields.book.default
    merged.recipes = recipes_map
    merged.families = families_map
    merged.programs = programs_map
    merged._explicit_recipes = frozenset(explicit_recipes)
    merged._caller_recipes = frozenset(caller_recipes)
    merged._explicit_families = frozenset(explicit_families)
    merged._caller_programs = frozenset(caller_programs)
    _set_family_kinds(merged, family_kinds)
    merged.default = default
    return merged


def _canonical_native_entry(symbol: _BindingValue) -> str | None:
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    cleaned = symbol.strip()
    if cleaned.startswith(CANN_QUALIFIED_ENTRY_PREFIX):
        cleaned = cleaned.split(".", 1)[1]
    from mindie_agent.sim.prediction.call_builders import NATIVE_ABI_ALIASES, NATIVE_ABI_REGISTRY

    registry: Mapping[str, tuple[str, str, str, str]] = NATIVE_ABI_REGISTRY
    return NATIVE_ABI_ALIASES.get(cleaned, cleaned if cleaned in registry else None)


def _op_cann_symbols(node: LogicalOpNode) -> tuple[str, ...]:
    lower = node.execution.lowering
    native = lower.native_call
    candidates = (
        lower.aclnn_symbol.value.value if lower.aclnn_symbol.present else "",
        lower.api.value_or(""),
        native.value.abi_id.value_or("") if native.present else "",
        native.value.implementation.value_or("") if native.present else "",
        *tuple(kind.value for kind in lower.native_kinds),
        lower.kernel.value.value if lower.kernel.present else "",
    )
    return tuple(dict.fromkeys((symbol for symbol in candidates if symbol), False))


def _formula_matches_kernel(
    item: FormulaKernelSpec,
    *,
    kernel_name: str,
    abi_signature_id: str,
    resolved_entry: str | None = None,
) -> bool:
    if abi_signature_id:
        return item.resolved_abi_signature() == abi_signature_id
    if item.name == kernel_name:
        return True
    return resolved_entry is not None and _canonical_native_entry(item.name) == resolved_entry


def _op_matches_kernel_identity(
    node: LogicalOpNode, *, kernel_name: str, slug: str, abi_signature_id: str,
) -> bool:
    if abi_signature_id and node.quant.precision_abi_signature.value_or("") == abi_signature_id:
        return True
    label = _node_program_label(node)
    if node.op_id in {kernel_name, slug} or label in {kernel_name, slug}:
        return True
    target_entry = _canonical_native_entry(kernel_name)
    for value in (*_op_cann_symbols(node), node.execution.lowering.implementation.value_or(""), label):
        if value in {kernel_name, slug} or (target_entry is not None and _canonical_native_entry(value) == target_entry):
            return True
    return False


def _match_recipe_for_op(
    node: LogicalOpNode, book: _ReplayBook, *, kernel_name: str, slug: str, abi_signature_id: str,
    require_explicit: bool = False,
) -> str | None:
    """Return concrete binding ID (or current label for family/program match), else ``None``."""
    bindings = _ReplayFields.from_book(book)
    caller_recipes = frozenset(bindings.caller_recipes)
    label = _node_program_label(node)
    for candidate in (label, node.op_id):
        if candidate and candidate in caller_recipes and _recipe_is_concrete(bindings.recipes.get(candidate)):
            return candidate
    if _book_selects_explicit_recipe(node, bindings):
        return label
    if _op_matches_kernel_identity(node, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id):
        for candidate in (kernel_name, slug):
            if candidate and candidate in caller_recipes and _recipe_is_concrete(bindings.recipes.get(candidate)):
                return candidate
        if require_explicit:
            return None
        if len(caller_recipes) == 1 and _recipe_is_concrete(bindings.recipes.get(only := next(iter(caller_recipes)))):
            return only
        if not caller_recipes and _recipe_is_concrete(bindings.default):
            return label
    return None


def _bind_declared_item(
    node: _DeclaredOp, book: _ReplayBook | None, *, kernel_name: str, slug: str, abi_signature_id: str,
    require_explicit: bool = False, mark_unbound_on_miss: bool = False, mark_already_bound: bool = False,
) -> _DeclaredOp:
    if mark_already_bound and _is_unbound_op_item(node) is None:
        recipe_key = "" if node.execution.lowering.kernel.present else node.execution.lowering.implementation.value_or("")
        return _mark_formula_binding(
            node, implementation=kernel_name, state=BINDING_STATE_BOUND, kernel=recipe_key,
        )
    matched = (
        _match_recipe_for_op(
            node, book, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id, require_explicit=require_explicit,
        ) if book is not None else None
    )
    if matched is None:
        if mark_unbound_on_miss:
            return _mark_formula_binding(node, implementation=BINDING_STATE_UNBOUND_FORMULA, state=BINDING_STATE_UNBOUND_FORMULA)
        return node
    return _mark_formula_binding(node, implementation=kernel_name, state=BINDING_STATE_BOUND, kernel=matched)


def _bind_recipe_group(
    items: _OpGroup, book: _ReplayBook | None, *, kernel_name: str, slug: str, abi_signature_id: str,
) -> _OpGroup:
    converted: list[_BindingValue] = []
    for item in items:
        if (
            isinstance(item, FormulaKernelSpec) and book is not None and item.atomic_ops
            and _formula_matches_kernel(item, kernel_name=kernel_name, abi_signature_id=abi_signature_id)
        ):
            converted.extend(
                _bind_declared_item(
                    atomic, book, kernel_name=kernel_name, slug=slug,
                    abi_signature_id=abi_signature_id, require_explicit=True, mark_unbound_on_miss=True,
                ) for atomic in item.atomic_ops
            )
        elif isinstance(item, LogicalOpNode) and book is not None:
            converted.append(_bind_declared_item(
                item, book, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
            ))
        else:
            converted.append(item)
    return tuple(converted)


def _item_matches_cann(
    item: _BindingValue, *, target_symbol: str, resolved_entry: str, target_recipe: str,
    kernel_name: str, slug: str, abi_signature_id: str,
) -> bool:
    clean_target = target_symbol.removeprefix(CANN_QUALIFIED_ENTRY_PREFIX)
    if isinstance(item, LogicalOpNode):
        if symbols := _op_cann_symbols(item):
            return any(sym.removeprefix(CANN_QUALIFIED_ENTRY_PREFIX) == clean_target or _canonical_native_entry(sym) == resolved_entry for sym in symbols)
        return _node_program_label(item) == target_recipe or _op_matches_kernel_identity(
            item, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
        )
    if isinstance(item, FormulaKernelSpec):
        return _formula_matches_kernel(item, kernel_name=kernel_name, abi_signature_id=abi_signature_id, resolved_entry=resolved_entry)
    if _is_declared_mapping(item):
        raw_sym = item.get("api") or item.get("symbol") or item.get("aclnn_symbol") or item.get("entry")
        if isinstance(raw_sym, str) and raw_sym.strip():
            return raw_sym.strip().removeprefix(CANN_QUALIFIED_ENTRY_PREFIX) == clean_target or _canonical_native_entry(raw_sym) == resolved_entry
        name = str(item.get("op_id") or item.get("name") or "")
        return bool(name) and name in {kernel_name, slug}
    return False


def _is_exact_cann_op(node: LogicalOpNode, *, resolved_entry: str, target_recipe: str) -> bool:
    lw = node.execution.lowering
    return (lw.native_call.present or lw.aclnn_symbol.present) and _node_program_label(node) == target_recipe and any(
        _canonical_native_entry(symbol) == resolved_entry for symbol in _op_cann_symbols(node)
    )


def _populate_matrix_cann_args(
    node: LogicalOpNode, args: _BindingPayload, *, kind: str, override_keys: frozenset[str],
) -> None:
    lowering = node.execution.lowering
    if not override_keys & _MATRIX_SHAPE_OVERRIDE_KEYS and "tensors" not in args:
        shape = node_matrix_shape(node)
        if len(shape) == _MATRIX_SHAPE_DIMS:
            m, n, k = shape
            groups = lowering.matrix_groups.value_or(1)
            if kind == "matrix" and groups > 1 and m % groups == 0:
                args["x_shape"] = (groups, m // groups, k)
                args["weight_shape"] = (groups, k, n)
            else:
                args["m"], args["n"], args["k"] = m, n, k
                if kind == "grouped":
                    if lowering.matrix_group_rows:
                        args["expert_rows"] = list(lowering.matrix_group_rows)
                    elif lowering.matrix_groups.present:
                        args["groups"] = groups
    quant = node.quant
    primary_dt = node_primary_dtype(node).value
    act_dt = (
        quant.input_dtype.value.value if quant.input_dtype.present
        else quant.activation_format.value.value if quant.activation_format.present else primary_dt
    )
    wt_dt = quant.weight_dtype.value.value if quant.weight_dtype.present else quant.weight_format.text_or("")
    out_dt = quant.output_dtype.value.value if quant.output_dtype.present else quant.output_format.text_or("")
    for name, value in (("activation_dtype", act_dt), ("weight_dtype", wt_dt), ("output_dtype", out_dt)):
        if value:
            args[name] = value


def _cann_args_from_op(
    node: LogicalOpNode, *, symbol: str, kind: str,
    override_keys: frozenset[str] = frozenset(),
) -> _BindingPayload:
    """Project an SSA node's typed contracts into public CANN call arguments."""
    args: _BindingPayload = {"api": symbol}
    primary_dt = node_primary_dtype(node).value
    if node.role:
        args["phase"] = node.role
    if primary_dt:
        args["dtype"] = primary_dt
    lowering = node.execution.lowering
    source = lowering.native_call.value.source if lowering.native_call.present else EMPTY_SLOT
    if not source.present:
        source = lowering.source
    if source.present:
        args["source"] = source.value.canonical_fields(project_json)
    if kind in {"matrix", "grouped"}:
        _populate_matrix_cann_args(node, args, kind=kind, override_keys=override_keys)
    elif kind == "attention":
        attention = node.execution.attention
        if attention.attention_contract.present:
            geometry = attention.attention_contract.value.geometry
            args.update(
                batch_size=geometry.batch_size, query_tokens=geometry.query_tokens,
                num_heads=geometry.num_q_heads, num_kv_heads=geometry.num_kv_heads,
                head_dim=geometry.head_dim, output_dtype=geometry.output_dtype,
                attrs={"causal": geometry.causal},
            )
        if attention.attention_tensor_view.present:
            view = attention.attention_tensor_view.value
            tensors: _BindingPayload = {}
            for role, tensor in (("query", view.query), ("key", view.key), ("value", view.value)):
                if not tensor.present or not tensor.value.shape.present:
                    continue
                dtype = tensor.value.dtype.value.value if tensor.value.dtype.present else primary_dt
                if dtype:
                    tensors[role] = {"shape": list(tensor.value.shape.value), "dtype": dtype}
                elif not override_keys & {"dtype", "tensors"}:
                    raise ExtensionError(CANN_ERROR_TENSOR_DTYPE_REQUIRED.format(op_id=node.op_id, role=role))
            if tensors:
                args["tensors"] = tensors
            if view.output.present and view.output.value.dtype.present:
                args["output_dtype"] = view.output.value.dtype.value.value
    else:
        if node.quant.input_format.present:
            args["dtype"] = node.quant.input_format.value
        if node.quant.output_format.present:
            args["output_dtype"] = node.quant.output_format.value
        shape = node_primary_shape(node)
        if not override_keys & _VECTOR_SHAPE_OVERRIDE_KEYS and shape:
            if len(shape) == 1:
                args["elements"] = shape[0]
            else:
                rows, cols = math.prod(shape[:-1]), shape[-1]
                norm_dtype = node.quant.norm_parameter_dtype
                gamma_dtype = norm_dtype.value.value if norm_dtype.present else ""
                act_dtype = args.get("dtype") or primary_dt
                if gamma_dtype and act_dtype and gamma_dtype != act_dtype:
                    args["tensors"] = {
                        "x": {"shape": [rows, cols], "dtype": act_dtype},
                        "gamma": {"shape": [cols], "dtype": gamma_dtype},
                    }
                else:
                    args["rows"], args["columns"] = rows, cols
    return args


def _cann_args_from_item(
    item: _BindingValue, *, symbol: str, kind: str, call_kwargs: Mapping[str, _BindingValue],
) -> _BindingPayload:
    override_keys = frozenset(k for k in call_kwargs if k not in _BUILDER_PROTOCOL_KEYS)
    if isinstance(item, LogicalOpNode):
        args = _cann_args_from_op(item, symbol=symbol, kind=kind, override_keys=override_keys)
    elif isinstance(item, FormulaKernelSpec):
        args = {"api": symbol}
        tensors: _BindingPayload = {
            tensor.name: {"shape": list(tensor.shape), "dtype": tensor.dtype}
            for tensor in (*item.inputs, *item.weights, *item.outputs)
            if tensor.shape
        }
        if tensors:
            args["tensors"] = tensors
        if item.inputs and item.inputs[0].dtype:
            args["dtype"] = item.inputs[0].dtype
        if item.outputs and item.outputs[0].dtype:
            args["output_dtype"] = item.outputs[0].dtype
    elif _is_declared_mapping(item):
        args = {k: v for k, v in item.items() if k not in _BUILDER_PROTOCOL_KEYS}
        args["api"] = symbol
    else:
        args = {"api": symbol}
    for key, value in call_kwargs.items():
        if key in _BUILDER_PROTOCOL_KEYS:
            continue
        if (
            key in {"attrs", "tensors"}
            and _is_declared_mapping(value)
            and _is_declared_mapping(existing := args.get(key))
        ):
            merged_map = dict(existing)
            merged_map.update(value)
            args[key] = merged_map
        else:
            args[key] = value
    return args


def _map_ops_structure(
    ops: _BindingValue, transform_items: Callable[[_OpGroup], _OpGroup],
) -> _OpGroups:
    """Apply ``transform_items`` while preserving rank-indexed ``{replica: ops}`` maps."""
    if _is_rank_mapping(ops):
        return {rank: transform_items(_iter_ops_items(group)) for rank, group in ops.items()}
    return transform_items(_iter_ops_items(ops))


def _prepare_impl_sequence(
    raw_items: _OpGroup,
    merged_book: _ReplayBook | None,
    *,
    kernel_name: str,
    slug: str,
    abi_signature_id: str,
) -> _OpGroup:
    return tuple(
        _bind_declared_item(
            item, merged_book, kernel_name=kernel_name, slug=slug,
            abi_signature_id=abi_signature_id, mark_already_bound=True,
        )
        if isinstance(item, LogicalOpNode) else item
        for item in raw_items
    )


def _op_deps(item: _DeclaredOp) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*item.data_deps, *item.control_deps), True))


def _update_declared_deps(
    item: _DeclaredOp, *, op_id: str | None = None, data_deps: tuple[str, ...] | None = None,
    remap: Mapping[str, tuple[str, ...]] | None = None, skip_id: str | None = None,
) -> _DeclaredOp:
    new_id = op_id if op_id is not None else item.op_id
    if remap is None:
        return replace(item, op_id=new_id, data_deps=data_deps if data_deps is not None else item.data_deps)

    def _map_seq(seq: tuple[str, ...]) -> tuple[str, ...]:
        out = [target for dep in seq for target in (remap[dep] if dep in remap and dep != skip_id else (dep,))]
        return tuple(dict.fromkeys(out, True))

    new_prods = tuple(
        (idx, remap[prod][0] if (prod in remap and prod != skip_id and len(remap[prod]) == 1) else prod, port)
        for idx, prod, port in item.input_producers
    )
    return replace(item, op_id=new_id, data_deps=_map_seq(item.data_deps), control_deps=_map_seq(item.control_deps), input_producers=new_prods)


def _attach_entry_deps(replacement: _OpGroup, inherited_deps: tuple[str, ...]) -> _OpGroup:
    if not inherited_deps:
        return replacement
    internal_ids = {op.op_id for op in replacement if _is_declared_op(op) and op.op_id}
    patched: list[_BindingValue] = []
    for op in replacement:
        if _is_declared_op(op) and not (set(_op_deps(op)) & internal_ids):
            merged_deps = tuple(dict.fromkeys((*inherited_deps, *op.data_deps), True))
            patched.append(_update_declared_deps(op, data_deps=merged_deps))
        else:
            patched.append(op)
    return tuple(patched)


def _terminal_op_ids(replacement: _OpGroup) -> tuple[str, ...]:
    ops = [op for op in replacement if isinstance(op, LogicalOpNode) and op.op_id]
    if not ops:
        return ()
    internal_ids = {op.op_id for op in ops}
    consumed = {dep for op in ops for dep in _op_deps(op) if dep in internal_ids}
    terminals = tuple(op.op_id for op in ops if op.op_id not in consumed)
    return terminals or (ops[-1].op_id,)


def _namespace_replacement_ops(
    replacement: _OpGroup, prefix: str, used_ids: set[str],
) -> _OpGroup:
    rename: dict[str, tuple[str, ...]] = {}
    for op in replacement:
        if isinstance(op, LogicalOpNode) and op.op_id:
            base = f"{prefix}/{op.op_id}" if prefix else op.op_id
            cand, seq = base, 1
            taken = {vals[0] for vals in rename.values()}
            while cand in used_ids or cand in taken:
                cand = f"{base}#{seq}"
                seq += 1
            rename[op.op_id] = (cand,)
            used_ids.add(cand)
    if not rename:
        return replacement
    return tuple(
        _update_declared_deps(op, op_id=rename[op.op_id][0], remap=rename)
        if isinstance(op, LogicalOpNode) and op.op_id in rename else op
        for op in replacement
    )


def _replace_sequence_with_impl(
    items: _OpGroup,
    bound_impl_ops: _OpGroup,
    *,
    kernel_name: str,
    slug: str,
    abi_signature_id: str,
) -> _OpGroup:
    impl_by_id: dict[str, _DeclaredOp] = {
        op.op_id: op for op in bound_impl_ops
        if isinstance(op, LogicalOpNode) and op.op_id
    }
    declared_ops = tuple(item if isinstance(item, LogicalOpNode) else None for item in items)
    incoming_ids = {op.op_id for op in declared_ops if op is not None and op.op_id}
    use_per_id = len(bound_impl_ops) == 1 or len(set(impl_by_id) & incoming_ids) > 1
    matches: list[tuple[_BindingValue, _DeclaredOp | None, _DeclaredOp | None, bool]] = []
    for item, op in zip(items, declared_ops, strict=True):
        replacement = impl_by_id.get(op.op_id) if use_per_id and op is not None else None
        if op is not None:
            is_seq_match = replacement is None and (
                (not use_per_id and op.op_id in impl_by_id)
                or _op_matches_kernel_identity(
                    op, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
                )
            )
        else:
            is_seq_match = isinstance(item, FormulaKernelSpec) and _formula_matches_kernel(
                item, kernel_name=kernel_name, abi_signature_id=abi_signature_id,
            )
        matches.append((item, op, replacement, is_seq_match))
    seq_match_count = sum(1 for _, _, _, is_seq in matches if is_seq)
    used_ids = {op.op_id for _, op, _, is_seq in matches if op is not None and op.op_id and not is_seq}
    entries: list[tuple[_BindingValue, str | None]] = []
    id_remap: dict[str, tuple[str, ...]] = {}
    occ_idx = 0
    for item, op, rep_op, is_seq_match in matches:
        if rep_op is not None and op is not None:
            inherited = tuple(dep for dep in _op_deps(op) if dep != rep_op.op_id)
            if inherited:
                rep_op = _update_declared_deps(rep_op, data_deps=tuple(dict.fromkeys((*inherited, *rep_op.data_deps), True)))
            used_ids.add(rep_op.op_id)
            entries.append((rep_op, op.op_id))
            continue
        if is_seq_match:
            occ_idx += 1
            inherited = _op_deps(op) if op is not None else ()
            source_id = op.op_id if op is not None else None
            impl_ids = set(impl_by_id)
            if seq_match_count > 1 or bool(impl_ids & used_ids):
                scoped_ops = _namespace_replacement_ops(bound_impl_ops, source_id or f"call{occ_idx}", used_ids)
            else:
                used_ids.update(impl_ids)
                scoped_ops = bound_impl_ops
            seq = _attach_entry_deps(scoped_ops, inherited)
            entries.extend((elem, source_id) for elem in seq)
            if source_id:
                terminals = _terminal_op_ids(seq)
                if terminals and terminals != (source_id,):
                    id_remap[source_id] = terminals
        else:
            entries.append((item, None))
    if not id_remap:
        return tuple(elem for elem, _ in entries)
    return tuple(
        _update_declared_deps(elem, remap=id_remap, skip_id=source_id)
        if isinstance(elem, LogicalOpNode) and _op_deps(elem) else elem
        for elem, source_id in entries
    )


def _bind_implementation_mapping(
    ops: _BindingValue, implementation: Mapping[str, _BindingValue], *,
    recipe_book: _ReplayBook | None, caller_recipes: _BindingValue = None,
    kernel_name: str, slug: str, abi_signature_id: str,
) -> _BindingPayload:
    out = dict(implementation)
    caller_book = _normalize_replay_recipes(caller_recipes, slug=slug) if caller_recipes is not None else None
    impl_book = _normalize_replay_recipes(out.get("recipes"), slug=slug) if "recipes" in out else None
    merged_book = _merge_replay_recipes(caller_book, recipe_book, impl_book)
    if merged_book is not None:
        out["recipes"] = merged_book
    if "ops" not in out and "operators" not in out:
        out["ops"] = _map_ops_structure(ops, lambda g: _bind_recipe_group(
            g, merged_book, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
        ))
        return out
    raw_impl_ops = out.get("ops", out.get("operators"))
    out.pop("operators", None)
    if _is_rank_mapping(raw_impl_ops):
        impl_by_rank = {
            rank: _prepare_impl_sequence(
                _iter_ops_items(rank_ops), merged_book,
                kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
            ) for rank, rank_ops in raw_impl_ops.items()
        }
        if not _iter_ops_items(ops):
            out["ops"] = impl_by_rank
        elif _is_rank_mapping(ops):
            out["ops"] = {
                rank: (
                    _replace_sequence_with_impl(
                        _iter_ops_items(group), impl_by_rank[rank],
                        kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
                    ) if rank in impl_by_rank else _iter_ops_items(group)
                ) for rank, group in ops.items()
            }
        else:
            flat_impl = impl_by_rank.get(0, next(iter(impl_by_rank.values())))
            out["ops"] = _replace_sequence_with_impl(
                _iter_ops_items(ops), flat_impl, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
            )
        return out
    bound_impl_ops = _prepare_impl_sequence(
        _iter_ops_items(raw_impl_ops), merged_book, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
    )
    out["ops"] = (
        bound_impl_ops if not _iter_ops_items(ops) else _map_ops_structure(
            ops, lambda g: _replace_sequence_with_impl(
                g, bound_impl_ops, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
            ),
        )
    )
    return out


def _bind_cann_ops(
    ops: _BindingValue, *, target_symbol: str, recipe_book: _ReplayBook | None,
    kernel_name: str, slug: str, abi_signature_id: str, call_kwargs: Mapping[str, _BindingValue],
) -> _BindingPayload:
    from mindie_agent.sim.prediction.call_builders import (
        CallDefinition,
        _recipes,
        resolve_native_abi,
    )

    from .api_support import _build_call

    resolve_abi: Callable[[str], tuple[str, tuple[str, str, str, str]]] = resolve_native_abi
    default_recipes: Callable[[str, str], tuple[_ReplayBook, Recipe | None]] = _recipes
    clean_symbol = _canonical_native_entry(target_symbol) or target_symbol.strip().removeprefix(CANN_QUALIFIED_ENTRY_PREFIX)
    resolved_entry, (target_kind, target_recipe, _target_family, _mech) = resolve_abi(clean_symbol)
    override_keys = tuple(k for k in call_kwargs if k not in _BUILDER_PROTOCOL_KEYS)
    default_books: list[_ReplayBook] = []
    consumed_overrides = False

    def lower_call(args: _BindingPayload) -> tuple[LogicalOpNode, ...]:
        built = _build_call({"builder": CANN_CALL_NAMESPACE, "arguments": args})
        if not isinstance(built, CallDefinition) or not isinstance(built.recipes, _ReplayBook):
            raise TypeError("native call builder requires an execution program book")
        default_books.append(built.recipes)
        return built.nodes

    def _bind_built_op(node: LogicalOpNode, *, source: LogicalOpNode | None = None) -> LogicalOpNode:
        if source is not None:
            node = replace(
                node, op_id=source.op_id, data_deps=source.data_deps, control_deps=source.control_deps,
                input_producers=source.input_producers, stage=source.stage, layer_idx=source.layer_idx,
                requests=source.requests, stream=source.stream,
            )
        recipe_key = (
            "" if node.execution.lowering.kernel.present
            else node.execution.lowering.implementation.value_or(target_recipe)
        )
        return _mark_formula_binding(
            node, implementation=kernel_name, state=BINDING_STATE_BOUND, kernel=recipe_key,
        )

    def _lower_group(items: _OpGroup) -> _OpGroup:
        nonlocal consumed_overrides
        lowered: list[_BindingValue] = []
        for item in items:
            if not _item_matches_cann(
                item, target_symbol=clean_symbol, resolved_entry=resolved_entry, target_recipe=target_recipe,
                kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
            ):
                lowered.append(item)
                continue
            if (
                not override_keys
                and isinstance(item, LogicalOpNode)
                and _is_exact_cann_op(item, resolved_entry=resolved_entry, target_recipe=target_recipe)
            ):
                default_books.append(default_recipes(target_kind, target_recipe)[0])
                recipe_key = (
                    "" if item.execution.lowering.kernel.present
                    else item.execution.lowering.implementation.value_or(target_recipe)
                )
                lowered.append(_mark_formula_binding(
                    item, implementation=kernel_name, state=BINDING_STATE_BOUND, kernel=recipe_key,
                ))
                continue
            args = _cann_args_from_item(item, symbol=clean_symbol, kind=target_kind, call_kwargs=call_kwargs)
            consumed_overrides = consumed_overrides or bool(override_keys)
            built_ops = lower_call(args)
            if isinstance(item, LogicalOpNode) and len(built_ops) == 1:
                lowered.append(_bind_built_op(built_ops[0], source=item))
            else:
                lowered.extend(_bind_built_op(op) for op in built_ops)
        return tuple(lowered)

    if not _iter_ops_items(ops) and override_keys:
        consumed_overrides = True
        result_ops: _OpGroups = tuple(_bind_built_op(op) for op in lower_call(
            _cann_args_from_item({}, symbol=clean_symbol, kind=target_kind, call_kwargs=call_kwargs),
        ))
    else:
        result_ops = _map_ops_structure(ops, _lower_group)
    caller_book = _normalize_replay_recipes(call_kwargs["recipes"], slug=slug) if call_kwargs.get("recipes") is not None else None
    merged = _merge_replay_recipes(*default_books, caller_book, recipe_book)
    payload: _BindingPayload = {"ops": result_ops}
    if merged is not None:
        payload["recipes"] = merged
    if consumed_overrides:
        payload["consumed_kwargs"] = override_keys
    return payload


def _binding_details(
    spec_or_name: FormulaKernelSpec | str,
    kernel_name: str,
    abi_signature_id: str,
    cann_symbol: str | None,
    overrides: Mapping[str, _ArgumentValue] | None,
) -> dict[str, _ArgumentValue]:
    fields: dict[str, _ArgumentValue] = {
        "binding_state": BINDING_STATE_BOUND,
        "bound_kernel_name": kernel_name,
        "layer": "layer2_bound_implementation",
    }
    if isinstance(spec_or_name, FormulaKernelSpec):
        fields["equations"] = list(spec_or_name.equations)
        fields["abi_signature_id"] = abi_signature_id
    if cann_symbol:
        fields[CANN_API_KEY] = str(cann_symbol)
    if overrides:
        fields.update(dict(overrides))
    return fields


def bind_kernel_implementation(
    spec_or_name: FormulaKernelSpec | str,
    *,
    implementation: _Implementation | Mapping[str, _BindingValue] | None = None,
    extension_id: str | None = None,
    version: str = "1.0.0",
    provider_name: str | None = None,
    capability: str = "operator",
    recipe: _ReplayInput = None,
    cann_api: str | None = None,
    aclnn_symbol: str | None = None,
    metadata: Mapping[str, _ArgumentValue] | None = None,
    default: bool = True,
) -> Extension:
    """Layer-2 SDK: bind a formula kernel or custom op to a real ``Extension`` / ``Provider``.

    The returned immutable ``Extension`` can be loaded via ``load_extensions(extensions=[ext])``
    and passed to ``simulate_operator`` / ``simulate_native_call`` / ``simulate_graph`` in
    strict Simulation Mode (``allow_unbound_formula=False``).
    """
    kernel_name = spec_or_name.name if isinstance(spec_or_name, FormulaKernelSpec) else str(spec_or_name or "").strip()
    if not kernel_name:
        raise ExtensionError("bind_kernel_implementation_requires_kernel_name")
    if implementation is None and recipe is None and not (cann_api or aclnn_symbol):
        raise ExtensionError(f"bind_kernel_implementation_requires_real_binding:{kernel_name}")

    slug = _SLUG_RE.sub("_", kernel_name.lower()).strip("_") or "custom_kernel"
    ext_id = extension_id or f"bound_{slug}"
    prov_name = provider_name or f"bound_{slug}"
    abi_signature_id = (
        spec_or_name.resolved_abi_signature()
        if isinstance(spec_or_name, FormulaKernelSpec) else ""
    )
    binding_meta = plain_json_object(normalize_json_object(
        _binding_details(spec_or_name, kernel_name, abi_signature_id, cann_api or aclnn_symbol, metadata),
    ))
    if callable(implementation):
        purpose = "report" if capability in {"operator", "native", "graph"} and recipe is None and not (cann_api or aclnn_symbol) else "builder"

        def _callable_factory(*, case: Case | ExecutionEnvironment, ops: _BindingValue, **kwargs: _BindingValue) -> _BindingValue:
            return implementation(case=case, ops=ops, **kwargs)

        factory: _Implementation = _callable_factory
        description = f"Layer-2 bound implementation for {kernel_name}"
    else:
        purpose = "builder"
        normalized_recipe = _normalize_replay_recipes(recipe, slug=slug)
        target_cann = str(cann_api or aclnn_symbol or "").strip()

        def _builder_factory(
            *, case: Case | ExecutionEnvironment, ops: _BindingValue, **kwargs: _BindingValue,
        ) -> _BindingPayload:
            del case
            if isinstance(implementation, Mapping):
                return _bind_implementation_mapping(
                    ops, implementation, recipe_book=normalized_recipe, caller_recipes=kwargs.get("recipes"),
                    kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
                )
            if target_cann:
                return _bind_cann_ops(
                    ops, target_symbol=target_cann, recipe_book=normalized_recipe,
                    kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id, call_kwargs=kwargs,
                )
            caller_book = _normalize_replay_recipes(kwargs["recipes"], slug=slug) if kwargs.get("recipes") is not None else None
            return {
                "ops": _map_ops_structure(ops, lambda g: _bind_recipe_group(
                    g, normalized_recipe, kernel_name=kernel_name, slug=slug, abi_signature_id=abi_signature_id,
                )),
                "recipes": _merge_replay_recipes(caller_book, normalized_recipe),
            }

        factory = _builder_factory
        description = f"Layer-2 recipe/ABI binding for {kernel_name}"
    provider = Provider(
        capability=capability, name=prov_name, factory=factory, purpose=purpose,
        version=version, default=default, description=description, metadata=binding_meta,
    )
    return Extension(id=ext_id, version=version, providers=(provider,), metadata=binding_meta)


def model_target_ceiling(
    model: ModelInput,
    hardware: HardwareInput = "a5",
    /,
    **kwargs: Unpack[_SolveOptions],
) -> dict[str, JsonTree]:
    """First-class Modeling Mode entrypoint (``allow_unbound_formula=True``).

    Independently solves ``Before (Parallel0, B0)`` (current-stack simulation)
    vs ``After (Parallel1*, B1*)`` (target ceiling modeling with unimplemented
    algebraic kernel synthesis) under the declared SLA and HBM budget.
    """
    from mindie_agent.sim.public.sdk import model_target_ceiling as evaluate_ceiling

    return evaluate_ceiling(model, hardware, **kwargs)


__all__ = (
    "FormulaKernelEvaluation",
    "FormulaKernelSpec",
    "FormulaTensorSpec",
    "bind_kernel_implementation",
    "enforce_simulation_binding_guard",
    "evaluate_formula_kernel",
    "model_target_ceiling",
    "simulate_formula_kernel",
)
