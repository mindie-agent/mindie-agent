# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared provider dispatch, gap classification, and report checks for ``public.api``.

[Role] Hold the input normalization, extension provider selection, typed
  ``CapabilityGap`` wrapping, and legacy report schema validators used by
  ``mindie_sim/public/api.py``.
[Invariants] Selected providers never fall back to core on failure. Report
  validators preserve exact schema identifiers and finite non-negative metrics.
[Timeouts & Locks] Pure in-memory helpers; no I/O or locks.
[Side-Effect Policy] Never mutates caller mappings, profiles, or contexts.
"""
from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Literal,
    NotRequired,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    assert_type,
)

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_CALL_NAMESPACE,
    CANN_ERROR_CALL_REQUIRES_CANN_BUILDER,
)
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory, MemoryPolicy
from mindie_agent.sim.prediction.evaluation import (
    ACTIVE_DEADLINE_MONO,
    EvaluationContext,
    ExecutionProgramSelection,
    check_active_deadline,
)
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.program.binding import Recipe
from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding
from mindie_agent.sim.prediction.runtime.host_submission import SubmissionPolicy
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonMapping,
    freeze_json,
)
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    PlainJsonValue,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.operators import (
    OpSpec,
)
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.step import (
    CaseInput,
    FusedPipelineDescriptor,
    LoweringRequest,
    RankOps,
    ReplayOptions,
    StepRequest,
    StructureExport,
    StructureRequest,
    Tier,
)
from mindie_agent.sim.templates.contracts import FormulaKernelSpec

from .contracts import CORE_PROVIDER, ExtensionContext, Provider
from .environment import ExecutionEnvironment
from .errors import CapabilityGap, ExtensionError

if TYPE_CHECKING:
    from mindie_agent.sim.hub.evaluator import RankExecutables
    from mindie_agent.sim.hub.spine import (
        CanonicalOriginSpine,
        ResolvedStepEnvironment,
    )
    from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.prediction.body_defaults import BodySelection
    from mindie_agent.sim.prediction.call_builders import CallDefinition
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import GroupedCallback
    from mindie_agent.sim.prediction.structure_graph import _StructureOptions
    from mindie_agent.sim.public.origin import OriginStepEvaluation

_US_PER_MS = 1000.0

_GAP_UNMODELED = (
    "unsupported", "unmodeled", "not_modeled", "not_implemented",
    "native_compute_mode", "unknown_compute", "unknown_quant",
    "quantization_not", "abi_not", "abi_spec_not_declared",
    "representation_not",
)
_GAP_INFEASIBLE = (
    "exceeds", "exceeded", "capacity", "infeasible", "cannot_fit",
    "does_not_fit", "insufficient_capacity", "over_budget",
)
_GAP_FIELDS = (
    "missing", "requires", "require_", "ambiguous", "unknown_field",
    "not_declared", "undeclared", "invalid",
)
_CANN_DECLARATION_KEYS = (
    "api", "symbol", "aclnn_symbol", "entry", "arguments", "tensors", "attrs",
)
_CANN_PROTOCOL_KEYS = frozenset({
    "include_submission", "input_ready_ms", "invocations", "max_operators",
    "mode", "recipes", "replica", "submission", "trace_limit",
})


_ReportValue: TypeAlias = (
    JsonValue | PlainJsonValue | FrozenJsonMapping
    | tuple["_ReportValue", ...] | list["_ReportValue"]
    | Mapping[str, "_ReportValue"] | dict[int, "_ReportValue"] | Sequence["_ReportValue"]
)
SimulationReport: TypeAlias = dict[str, _ReportValue]
SimulationCase: TypeAlias = Case | Hardware | ExecutionEnvironment | Mapping[str, JsonValue | PlainJsonValue]
_DeclaredOperator: TypeAlias = OpSpec | FormulaKernelSpec | Mapping[str, JsonValue | PlainJsonValue]
SimulationOps: TypeAlias = (
    _DeclaredOperator | Iterable[_DeclaredOperator]
    | Mapping[int, _DeclaredOperator | Iterable[_DeclaredOperator]]
)
SimulationOption: TypeAlias = (
    JsonValue | PlainJsonValue | FrozenJsonMapping | Case | Hardware | ExecutionEnvironment
    | ExecutionProgramSelection | Recipe | StreamPlan | PrimitiveStore | PrimitiveTable
    | DeclaredGraphReplay | EvaluationContext | Memory | MemoryPolicy | SubmissionPolicy
    | Mapping[str, "SimulationOption"] | Mapping[int, "SimulationOption"] | Sequence["SimulationOption"]
)
_ReportT = TypeVar("_ReportT")


def _is_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


def _is_replica_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_report_dict(value: object) -> TypeGuard[SimulationReport]:
    return isinstance(value, dict)


def _is_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence)


def _call_boundary(factory: object, /, *args: object, **kwargs: object) -> object:
    """Forward open keyword arguments to a legacy simulator entry or extension."""
    if not callable(factory):
        raise TypeError(f"'{type(factory).__name__}' object is not callable")
    result: object = factory(*args, **kwargs)
    return result


def _call_report(factory: object, /, *args: object, **kwargs: object) -> SimulationReport:
    result = _call_boundary(factory, *args, **kwargs)
    if not _is_report_dict(result):
        raise TypeError("simulation_core_report_requires_dict")
    return result


def _standalone_operator_report(
    env: ExecutionEnvironment, ops: object, /, **options: object,
) -> SimulationReport:
    report: object = env.operator_report
    return _call_report(report, _ops(ops), **options)


def _standalone_native_report(
    env: ExecutionEnvironment, ops: object, /, **options: object,
) -> SimulationReport:
    report: object = env.call_report
    return _call_report(report, _ops(ops), **options)


def _case_native_report(case: object, ops: object, /, **options: object) -> SimulationReport:
    from mindie_agent.sim.prediction.call_builders import call_costs

    report: object = call_costs
    return _call_report(report, case, ops, **options)


def _declared_graph_report(
    case: SimulationCase, environment: ExecutionEnvironment | None,
    ops: object, options: Mapping[str, object],
) -> SimulationReport:
    if environment is None:
        unsupported = {"execution", "replica"}.intersection(options)
        if unsupported:
            raise ExtensionError("case_graph_unsupported_keywords:" + ",".join(sorted(unsupported)))
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        return _call_report(CanonicalOriginSpine.evaluate_graph_costs, case, ops, **options)
    supported = {"input_ready_ms", "external_inputs", "execution", "replica", "recipes"}
    unsupported = set(options) - supported
    if unsupported:
        raise ExtensionError("standalone_graph_unsupported_keywords:" + ",".join(sorted(unsupported)))
    if isinstance(ops, Mapping) and "replica" in options:
        raise ExtensionError("standalone_graph_replica_ambiguous_with_mapping")
    report: object = environment.graph_report
    return _call_report(report, _ops(ops), **options)


def _body_report(case: object, /, **options: object) -> SimulationReport:
    from mindie_agent.sim.prediction.api import predict

    report: object = predict
    return _call_report(report, case, scope="body", **options)


def _service_case(case: CaseInput) -> CaseInput:
    from mindie_agent.sim.prediction.structure import parse_case

    if isinstance(case, Case):
        return case
    copied = deepcopy(dict(case))
    return copied if "pools" in copied else parse_case(copied)


def _replay_service_report(case: object, options: Mapping[str, object]) -> SimulationReport:
    from mindie_agent.sim.prediction.api import DEFAULT_EVENT_LIMIT, run_service_replay

    service_case = _call_boundary(_service_case, case)
    replay_options = dict(options)
    event_limit = replay_options.pop("event_limit", DEFAULT_EVENT_LIMIT)
    replay = _call_boundary(ReplayOptions, event_limit=event_limit)
    report: object = run_service_replay
    return _call_report(report, service_case, replay, **replay_options)


def _environment(value: object) -> ExecutionEnvironment | None:
    if isinstance(value, ExecutionEnvironment):
        return value
    if isinstance(value, Hardware):
        return ExecutionEnvironment.from_hardware(value)
    if _is_mapping(value) and (
            ("model" not in value and "workload" not in value)
            or (value.get("model") is None and value.get("workload") is None)):
        machine = value.get("machine") or value.get("hardware")
        if machine is None and "device" in value:
            machine = value
        if machine is not None:
            from_hardware: object = ExecutionEnvironment.from_hardware
            environment = _call_boundary(
                from_hardware, machine, runtime=value.get("runtime"),
                parallel=value.get("parallel"),
            )
            assert isinstance(environment, ExecutionEnvironment)
            return environment
    return None


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _op_sequence(value: object) -> tuple[object, ...]:
    if isinstance(value, OpSpec):
        return (value,)
    if isinstance(value, (str, bytes, bytearray)):
        raise ExtensionError("operator_requires_op_spec_or_sequence")
    try:
        result = _call_boundary(tuple, value)
    except TypeError as exc:
        raise ExtensionError("operator_requires_op_spec_or_sequence") from exc
    assert _is_tuple(result)
    return result


def _ops(value: object) -> tuple[object, ...] | dict[int, tuple[object, ...]]:
    if isinstance(value, OpSpec):
        return (value,)
    if _is_replica_mapping(value):
        mapped: dict[int, tuple[object, ...]] = {}
        for rank, rank_ops in value.items():
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                raise ExtensionError("operator_replica_key_invalid:" + str(rank))
            mapped[rank] = _op_sequence(rank_ops)
        return mapped
    return _op_sequence(value)


def _gap_kind(reason: str) -> str:
    """Classify a concrete modeling failure without hiding its raw reason."""
    lowered = reason.lower()
    if any(token in lowered for token in _GAP_UNMODELED):
        return "unmodeled_capability"
    if any(token in lowered for token in _GAP_INFEASIBLE):
        return "infeasible"
    if any(token in lowered for token in _GAP_FIELDS):
        return "insufficient_fields"
    return "invalid_input"


def _machine_reference(environment: ExecutionEnvironment | None) -> dict[str, object] | None:
    if environment is None:
        return None
    machine = environment.machine
    sku: object = ""
    backend: object = ""
    count: object = None
    match machine:
        case object(sku=value):
            sku = value
    match machine:
        case object(backend=value):
            backend = value
    match machine:
        case object(num_devices=value):
            count = value
    return {"sku": sku, "backend": backend, "num_devices": count}


def _replay_record(value: object) -> object:
    record: object = {"type": type(value).__name__}
    match value:
        case object(to_dict=method):
            encode: object = method
            record = _call_boundary(encode)
    return record


def _ops_replay(ops: object) -> object:
    try:
        if _is_replica_mapping(ops):
            return {
                str(rank): [_replay_record(item) for item in _op_sequence(rank_ops)]
                for rank, rank_ops in ops.items()
            }
        return [_replay_record(value) for value in _op_sequence(ops)]
    except TimeoutError:
        raise
    except Exception as exc:
        message = re.sub(r"""/(?:Users|home)/[^/\s"']+""", "<redacted-home>", str(exc))
        return {"type": type(ops).__name__, "replay_error": f"{type(exc).__name__}: {message}"}


def _case_replay(case: object) -> dict[str, object]:
    if _is_mapping(case):
        raw_model, raw_workload = case.get("model"), case.get("workload")
        model = raw_model if _is_mapping(raw_model) else {}
        workload = raw_workload if _is_mapping(raw_workload) else {}
        raw_requests = workload.get("requests")
        requests = raw_requests if _is_sequence(raw_requests) else ()
        return {
            "name": case.get("name"),
            "model_catalog_key": model.get("catalog_key"),
            "model_quantization": model.get("quantization"),
            "requests": len(requests),
            "request_geometry": [
                {"prompt_tokens": row.get("prompt_tokens"),
                 "output_tokens": row.get("output_tokens")}
                for row in requests[:8] if _is_mapping(row)],
            "geometry": {key: case.get(key) for key in
                         ("phase", "tokens", "context", "sequences") if key in case},
        }
    name: object = None
    catalog_key: object = None
    match case:
        case object(name=value):
            name = value
    match case:
        case object(model=model_value):
            model_record: object = model_value
            match model_record:
                case object(catalog_key=value):
                    catalog_key = value
    return {"name": name, "model_catalog_key": catalog_key, "type": type(case).__name__}


def _core(capability: str, entry: str, call: Callable[[], _ReportT], *,
          affected_results: Sequence[str],
          minimal_replay_input: Mapping[str, object]) -> _ReportT:
    """Run one existing core entry; a concrete failure becomes a typed gap."""
    try:
        return call()
    except CapabilityGap:
        raise
    except ExtensionError:
        raise
    except ModelingError as exc:
        reason_value: object = exc
        match exc:
            case ModelingError(reason=message):
                reason_value = message
        reason = str(reason_value)
        # The legacy exception preserves the original replay payload, including Python nulls.
        error = _call_boundary(
            CapabilityGap, capability=capability, entry=entry, kind=_gap_kind(reason),
            code=reason.split(":", 1)[0] or "modeling_error",
            message=reason, affected_results=affected_results,
            minimal_replay_input=minimal_replay_input,
            fallback="not_attempted",
        )
        assert isinstance(error, CapabilityGap)
        raise error from exc


def _context(value: object) -> ExtensionContext | None:
    if value is None:
        return None
    if not isinstance(value, ExtensionContext):
        raise ExtensionError("extension_context_requires_load_extensions_result")
    return value


def _provider(
    capability: str, provider: str | None, extensions: ExtensionContext | None,
) -> Provider | None:
    if provider == CORE_PROVIDER:
        return None
    if extensions is None:
        if provider is not None:
            raise ExtensionError("extension_provider_requires_loaded_context:"
                                 + capability + ":" + str(provider))
        return None
    if provider is not None:
        return extensions.provider(capability, provider)
    return extensions.select(capability)


def _handler(
    capability: str, provider: str | None, extensions: ExtensionContext | None,
) -> object:
    selected = _provider(capability, provider, extensions)
    return _factory(selected) if selected is not None else None


def _factory(selected: Provider) -> object:
    factory: object = selected.factory
    return factory


def _invoke(factory: object, extension_context: ExtensionContext | None, /,
            **kwargs: object) -> object:
    if extension_context is not None:
        try:
            if not callable(factory):
                raise TypeError(f"'{type(factory).__name__}' object is not callable")
            parameters = inspect.signature(factory).parameters
        except (TypeError, ValueError) as exc:
            raise ExtensionError("extension_factory_signature_unavailable") from exc
        if "extensions" in parameters:
            kwargs["extensions"] = extension_context
    return _call_boundary(factory, **kwargs)


def _build_case(
    factory: object, context: ExtensionContext | None, case: SimulationCase, capability: str, /,
    **options: object,
) -> tuple[object, Mapping[str, object]]:
    built = _invoke(factory, context, case=case, **options)
    if _is_mapping(built) and "case" in built:
        if "recipes" in built:
            options["recipes"] = built["recipes"]
        return built["case"], options
    if built is None:
        raise ExtensionError(f"extension_{capability}_builder_missing_case")
    return built, options


def _is_builder_pair(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, (tuple, list)) and len(value) == 2


def _build_value(value: object) -> tuple[object, dict[str, object]]:
    """Parse a builder result into ops plus only the fields it actually gave."""
    if isinstance(value, OpSpec):
        return value, {}
    if _is_builder_pair(value):
        return value[0], {"recipes": value[1]}
    if not _is_mapping(value):
        raise ExtensionError("extension_builder_result_requires_ops_or_mapping")
    ops = value.get("ops", value.get("operators"))
    if ops is None:
        raise ExtensionError("extension_builder_result_missing_ops")
    options: dict[str, object] = {}
    if "recipes" in value:
        recipes = value["recipes"]
        if _is_mapping(recipes):
            from mindie_agent.sim.hub.spine import CanonicalOriginSpine

            replay_recipes: object = CanonicalOriginSpine.replay_recipes
            recipes = _call_boundary(replay_recipes, Slot.of(recipes))
        options["recipes"] = recipes
    for key in ("external_inputs", "execution", "input_ready_ms"):
        if key in value:
            options[key] = value[key]
    if "replica" in value:
        replica = value["replica"]
        if not isinstance(replica, int) or isinstance(replica, bool) or replica < 0:
            raise ExtensionError("extension_builder_replica_invalid")
        options["replica"] = replica
    return ops, options


def _is_consumed_keys(value: object) -> TypeGuard[Iterable[str]]:
    return (isinstance(value, (Sequence, set, frozenset))
            and not isinstance(value, (str, bytes, bytearray)))


def _merge_builder(value: object, kwargs: Mapping[str, object]
                   ) -> tuple[object, dict[str, object]]:
    ops, builder = _build_value(value)
    merged = dict(kwargs)
    if _is_mapping(value) and "consumed_kwargs" in value:
        consumed = value["consumed_kwargs"]
        if _is_consumed_keys(consumed):
            for key in consumed:
                merged.pop(key, None)
    merged.update(builder)
    return ops, merged


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) >= 0)


def _is_provider_report(value: object) -> TypeGuard[Mapping[str, _ReportValue]]:
    return isinstance(value, Mapping)


def _report(value: object, capability: str) -> Mapping[str, _ReportValue]:
    if not _is_provider_report(value):
        raise ExtensionError("extension_result_not_mapping:" + capability)
    return value


def _require_schema(report: Mapping[str, object], capability: str, schema: str) -> None:
    if report.get("schema") != schema:
        raise ExtensionError("extension_result_schema_invalid:" + capability
                             + ":requires:" + schema)


def _check_operator(report: object) -> Mapping[str, _ReportValue]:
    report = _report(report, "operator")
    _require_schema(report, "operator", "mindie-sim.operators/1")
    if not _number(report.get("operator_sum_ms")):
        raise ExtensionError("extension_result_missing_metric:operator:operator_sum_ms")
    return report


def _check_graph(report: object, capability: str = "graph",
                 schema: str = "mindie-sim.graph/1") -> Mapping[str, _ReportValue]:
    report = _report(report, capability)
    _require_schema(report, capability, schema)
    if not _number(report.get("duration_ms")):
        raise ExtensionError("extension_result_missing_metric:"
                             + capability + ":duration_ms")
    return report


def _check_model(report: object) -> Mapping[str, _ReportValue]:
    report = _report(report, "model")
    _require_schema(report, "model", "mindie-sim.body-forward/1")
    if not isinstance(report.get("status"), str) or not report["status"]:
        raise ExtensionError("extension_result_missing_status:model")
    value = report.get("body_forward_ms")
    if _is_mapping(value):
        if not value or not all(_number(item) for item in value.values()):
            raise ExtensionError("extension_result_missing_metric:model:body_forward_ms")
    elif not _number(value):
        raise ExtensionError("extension_result_missing_metric:model:body_forward_ms")
    return report


def _check_service(report: object) -> Mapping[str, _ReportValue]:
    report = _report(report, "service")
    _require_schema(report, "service", "mindie-sim.predict/2")
    if not isinstance(report.get("status"), str) or not report["status"]:
        raise ExtensionError("extension_result_missing_status:service")
    if not isinstance(report.get("metrics"), Mapping):
        raise ExtensionError("extension_result_missing_metric:service:metrics")
    return report


def _build_call(declaration: Mapping[str, object]) -> CallDefinition | GroupedCallback:
    from mindie_agent.sim.prediction.call_builders import CallDefinition, build_call
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import GroupedCallback

    result = _call_boundary(build_call, declaration)
    if not isinstance(result, (CallDefinition, GroupedCallback)):
        raise TypeError("simulation_call_builder_invalid_result")
    return result


def _cann_definition(value: object) -> CallDefinition | GroupedCallback | None:
    """Return a built aclnn ``CallDefinition``, or ``None`` for OpSpec input."""
    from mindie_agent.sim.prediction.call_builders import CallDefinition

    definition_type: type[CallDefinition] = CallDefinition
    if isinstance(value, definition_type):
        return value
    if not _is_mapping(value):
        return None
    if "builder" in value:
        if value.get("builder") != CANN_CALL_NAMESPACE:
            raise ExtensionError(CANN_ERROR_CALL_REQUIRES_CANN_BUILDER)
        return _build_call(value)
    if any(key in value for key in _CANN_DECLARATION_KEYS):
        return _build_call({"builder": CANN_CALL_NAMESPACE, "arguments": dict(value)})
    return None


def _request_admission(
    request: StepRequest, admission_mode: SimulationAdmissionMode | str | None,
) -> StepRequest:
    from mindie_agent.sim.hub.evaluator import _reject_diagnostic_input

    _reject_diagnostic_input(request)
    if admission_mode is None:
        return request
    try:
        mode = SimulationAdmissionMode(admission_mode)
    except ValueError as exc:
        raise ModelingError(f"five_tuple_invalid_admission_mode:{admission_mode!r}") from exc
    return replace(request, admission_mode=mode)


def compile_origin_step(
    case: Case, request: StepRequest, /, *, primitives: PrimitiveStore | None = None,
    primitive_table: PrimitiveTable | Literal[False] | None = None, resource_fusion: bool = True,
    admission_mode: SimulationAdmissionMode | str | None = None,
) -> tuple[CanonicalOriginSpine, ResolvedStepEnvironment, LogicalModelGraph, PhysicalKernelPlan]:
    from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    if primitive_table is False:
        raise ModelingError("canonical_step_disable_primitive_table_unavailable")
    request = _request_admission(request, admission_mode)
    # Existing SDK callers can still pass primitives. Canonical compilation uses the sealed primitive table.
    spine = CanonicalOriginSpine(
        case, primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT,
        resource_fusion=resource_fusion, leaf_registry=Slot.of(DefaultLeafFamilyRegistry()),
    )
    environment = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=environment)
    physical = spine.compile_physical_plan(
        invocation.program, invocation, Slot.of(DefaultAbiCapabilityResolver(leaf_registry=spine.leaf_registry)),
    )
    return spine, environment, invocation.logical_graph, physical


def evaluate_origin_step(
    spine: CanonicalOriginSpine, plan: PhysicalKernelPlan, request: StepRequest, replay: ReplayOptions, /, *,
    admission_mode: SimulationAdmissionMode | str | None = None,
) -> EvaluatedOriginReceipt:
    from mindie_agent.sim.hub.evaluator import _validate_receipt_plan
    from mindie_agent.sim.hub.spine import _validate_case_plan

    request = _request_admission(request, admission_mode)
    _validate_case_plan(spine.case, request, plan)
    if replay.isolated:
        raise ModelingError("canonical_step_isolated_replay_unavailable")
    token = ACTIVE_DEADLINE_MONO.set(replay.deadline_mono if replay.deadline_mono.present else ACTIVE_DEADLINE_MONO.get())
    try:
        check_active_deadline()
        receipt = spine.evaluate(plan, request.scope)
        _validate_receipt_plan(receipt, plan, request.scope)
        return receipt
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _structure_wire_op(op: OpSpec) -> OpSpec:
    if op.phase == "denoise_step" and op.family == "mul":
        # The legacy vocabulary represents pointwise Mul as elementwise.
        op = replace(op, family="elementwise")
    return op


def origin_executables(
    case: Case, request: StepRequest, environment: ResolvedStepEnvironment | None = None,
) -> tuple[Case, tuple[RankOps, ...], tuple[RankOps, ...], BodySelection]:
    """Prepare explicit source declarations for annotations on physical rows."""
    from mindie_agent.sim.hub.graph_rewrite import expand_source_calls
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.prediction.rewrite import RewrittenStep
    from mindie_agent.sim.rewrite.step_compiler import compile_step

    lowering = LoweringRequest(step=Slot.of(request))
    if environment is None:
        prepared = compile_step(case, lowering)
    else:
        from mindie_agent.sim.compose.runtime import resolve_step_contracts

        scenario, quant_plan, stack_plan = resolve_step_contracts(case, request)
        prepared = CanonicalOriginSpine(case).lower(
            case, lowering, scenario_contract=scenario,
            runtime_quant_plan=quant_plan, stack_lowering_plan=stack_plan,
        )
    graph = prepared.graph
    executable = tuple(replace(entry, ops=expand_source_calls(entry.ops, prepared.case.runtime.kernels))
                       for entry in graph.executable)
    selection = (graph.target_graphs.default_selection
                 if isinstance(graph, RewrittenStep) and graph.target_graphs is not None else {})
    logical = graph.logical if isinstance(graph, RewrittenStep) else graph.executable
    return prepared.case, logical, executable, selection


def case_for_sealed_plan(model_id: str, plan: PhysicalKernelPlan) -> Case:
    """Resolve catalog display metadata for a sealed plan supplied without a case."""
    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.prediction.structure import parse_case

    parallel = plan.replay_context.value.parallel
    envelope = plan.execution_envelope.value
    return parse_case(compose_case(
        model_id, plan.hardware_env.canonical_sku, tp=parallel.tp, dp=parallel.dp,
        ep=parallel.ep, pp=parallel.pp, dcp=parallel.dcp, pcp=parallel.pcp,
        num_devices=max(len(plan.kernels_by_rank), parallel.world_size * parallel.external_dp), layers=sum(parallel.pp_layer_partition) or None,
        runtime_stack=plan.stack_id, admission_mode=envelope.admission_mode,
    ))


def model_structure_inputs(
    case: Case, physical: PhysicalKernelPlan, request: StructureRequest, /,
) -> tuple[Mapping[int, Sequence[OpSpec]], _StructureOptions]:
    """Adapt the compiled cohort to the model-structure/1 wire renderer."""
    from mindie_agent.sim.hub.evaluator import physical_request_views
    from mindie_agent.sim.prediction.body_defaults import TargetGraphSet
    from mindie_agent.sim.prediction.structure_graph import structure_inputs_from_graphs
    from mindie_agent.sim.structure.export import project_structure

    step = request.step
    case, logical, executable, selection = origin_executables(case, step)
    physical_graphs = {entry.replica: entry.ops for entry in executable}
    graphs = TargetGraphSet(
        {entry.replica: tuple(map(_structure_wire_op, entry.ops)) for entry in logical},
        kernels=case.runtime.kernels, selection=selection, scope=step.scope,
    )
    graphs.request_views = physical_request_views(physical)
    source = (project_structure(wire_mapping(project_json(request.source.value), "structure_source_must_be_mapping"))
              if request.source.present else None)
    return structure_inputs_from_graphs(
        case, graphs, physical_graphs=physical_graphs,
        phase=step.phase, tokens=step.tokens, context=step.context, sequences=step.sequences,
        scope=step.scope, source=source, expand_calls=request.expand_calls,
        replicas=request.replicas.value if request.replicas.present else None, draft_prepare=step.draft_prepare,
        media_tokens_per_sequence=step.media_tokens_per_sequence.value if step.media_tokens_per_sequence.present else None,
    )


class _PhysicalStructureNode(TypedDict):
    node_id: str
    op_id: str
    replica: int
    stage: int
    rank: int
    family: str
    kernel_sha256: str
    source_logical_ids: tuple[str, ...]
    predecessors: tuple[str, ...]
    kernel_binding: dict[str, JsonValue] | None
    binding_state: Literal["bound", "unresolved"]

    native_call: NotRequired[dict[str, PlainJsonValue]]


class _LogicalStructureNode(TypedDict):
    node_id: str
    op_id: str
    replica: int
    layer: int
    family: str
    predecessors: tuple[str, ...]


def project_origin_structure(
    logical: LogicalModelGraph, physical: PhysicalKernelPlan, request: StructureRequest, /,
) -> StructureExport:
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.structure.native_projection import project_native_call_receipt

    available = {replica for replica, _ in logical.nodes_by_rank}
    selected = set(request.replicas.value) if request.replicas.present else available
    if selected - available:
        raise ModelingError(f"structure_replica_unknown:{sorted(selected - available)}")
    physical_nodes: list[_PhysicalStructureNode] = []
    logical_rows: list[_LogicalStructureNode] = []
    physical_sha: Slot[str] = EMPTY_SLOT
    logical_sha: Slot[str] = EMPTY_SLOT
    if request.expand_calls:
        for rank, kernels in physical.kernels_by_rank:
            for op in kernels:
                replica, stage, _, op_id = op.occurrence_key
                if replica not in selected:
                    continue
                binding = resolve_operator_kernel_binding(
                    None, family=op.family, implementation=op.abi_binding.implementation_id,
                    arch_family=physical.hardware_env.soc_arch, abi=op.abi_binding,
                )
                row: _PhysicalStructureNode = {
                    "node_id": f"rank:{replica}/{op_id}", "op_id": op_id,
                    "replica": replica, "stage": stage, "rank": rank, "family": op.family,
                    "kernel_sha256": op.kernel_sha256, "source_logical_ids": op.source_logical_ids,
                    "predecessors": (*op.data_deps, *op.control_deps),
                    "kernel_binding": binding.to_dict() if binding is not None else None,
                    "binding_state": "bound" if binding is not None else "unresolved",
                }
                if request.native_evidence:
                    row["native_call"] = project_native_call_receipt(op)
                physical_nodes.append(row)
        plan_sha = physical.physical_plan_sha256
        physical_sha = Slot.of(plan_sha)
        boundary_hash = plan_sha
    else:
        for replica, logical_nodes in logical.nodes_by_rank:
            if replica not in selected:
                continue
            logical_rows.extend({
                "node_id": f"rank:{replica}/{node.op_id}", "op_id": node.op_id,
                "replica": replica, "layer": node.layer_idx, "family": node.semantic_kind,
                "predecessors": (*node.data_deps, *node.control_deps),
            } for node in logical_nodes)
        graph_sha = logical.logical_graph_sha256
        logical_sha = Slot.of(graph_sha)
        boundary_hash = graph_sha
    graph_id = boundary_hash if selected == available else canonical_sha256((boundary_hash, tuple(sorted(selected))))
    subgraphs = []
    if request.expand_calls:
        for region in physical.semantic_regions:
            members = set(region.op_ids)
            ids = [node["node_id"] for node in physical_nodes if node["stage"] == region.stage and (
                node["op_id"] in members or members.intersection(node["source_logical_ids"])
            )]
            if ids:
                subgraphs.append({"subgraph_id": region.region_id, "role": region.kind,
                                  "scope": region.scope, "layer": region.layer, "node_ids": ids})
    payload: dict[str, object] = {
        "schema": "mindie-sim.canonical-structure/1", "graph_id": graph_id,
        "logical_graph_sha256": logical_sha.value if logical_sha.present else logical.logical_graph_sha256,
        "physical_plan_sha256": physical_sha.value if physical_sha.present else None,
        "nodes": physical_nodes if request.expand_calls else logical_rows, "subgraphs": subgraphs,
    }
    if request.source.present:
        payload["source"] = request.source.value
    frozen = _call_boundary(freeze_json, payload)
    assert isinstance(frozen, FrozenJsonMapping)
    return StructureExport(graph_id, frozen)


def project_origin_step(
    case: Case, request: StepRequest, environment: ResolvedStepEnvironment | None,
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, /, *,
    rewritten: RankExecutables | PhysicalKernelPlan | tuple[RankOps, ...], primitive_table: PrimitiveTable | None,
    scenario_digest: str | None = None, tier: Tier = "mainline", rewrite_digest: str = "",
    pipelines: tuple[FusedPipelineDescriptor, ...] = (),
) -> OriginStepEvaluation:
    """Project the evaluated occurrences against the same plan used for structure."""
    from mindie_agent.sim.export.xlsx_summary import verify_surface_projection
    from mindie_agent.sim.hub.evaluator import RankExecutables, _reject_diagnostic_input
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan

    _reject_diagnostic_input(receipt, plan, request, case)
    if isinstance(rewritten, PhysicalKernelPlan):
        _, _, executable, _ = origin_executables(case, request, environment)
    elif isinstance(rewritten, tuple):
        executable = rewritten
    else:
        executable = assert_type(rewritten, RankExecutables).executable
    projected = CanonicalOriginSpine.project_origin_step(
        case, request, environment, plan, receipt, executable=executable, primitive_table=primitive_table,
        scenario_digest=scenario_digest, tier=tier, rewrite_digest=rewrite_digest, pipelines=pipelines,
    )
    verify_surface_projection((receipt,), {"physical_plan_sha256": projected.physical_plan.physical_plan_sha256})
    return projected
