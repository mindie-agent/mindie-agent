# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Thin public calls for independent simulation levels plus canonical typed SDK.

[Role]
  Forward operator, native-call, graph, body-model and service requests to the
  existing business modules while re-exporting the seven canonical typed SDK
  functions from ``mindie_sim.api`` as identical function objects.
[Invariants]
  * No fallback after a selected provider fails: an error is returned as the
    provider's error, never replaced by a cheaper envelope or the core path.
  * ``provider="core"`` is the explicit bypass.  An unqualified request uses
    a declared default or the only provider; several unnamed providers are an
    ambiguity error.  With no provider for the capability the core module runs.
  * Model/service calls own their scope; a provider cannot silently reinterpret
    a body request as serving or vice versa.
  * Provider reports retain the existing schema and requested metric.
[Timeouts & Locks]
  Delegates the complete bounded work to the selected existing implementation.
[Side-Effect Policy]
  No I/O, device context or registry mutation; inputs are not modified here.
"""
from __future__ import annotations

from collections.abc import Mapping

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_ERROR_CALL_API_AND_SYMBOL_AMBIGUOUS,
    CANN_ERROR_CALL_ARGUMENT_SOURCE_AMBIGUOUS,
    CANN_ERROR_CALL_ARGUMENTS_REQUIRES_MAPPING,
    CANN_ERROR_CALL_DECLARATION_AND_CALL_AMBIGUOUS,
    CANN_ERROR_CALL_OPS_AND_CALL_AMBIGUOUS,
    CANN_ERROR_CALL_REQUIRES_API_OR_DECLARATION,
    CANN_ERROR_UNBOUND_FORMULA_CALL,
)
from mindie_agent.sim.prediction.call_builders import CallDefinition
from mindie_agent.sim.prediction.operator_analysis import operator_costs
from mindie_agent.sim.public.sdk import (
    compare_modeling,
    compose_case,
    evaluate_modeling,
    evaluate_service,
    evaluate_step,
    evaluate_three_tiers,
    export_structure,
    reconcile_four_layer,
    solve_sla,
    sweep_topology,
)
from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue

from .api_support import (
    _CANN_PROTOCOL_KEYS,
    SimulationCase,
    SimulationOps,
    SimulationOption,
    SimulationReport,
    _body_report,
    _build_call,
    _build_case,
    _call_boundary,
    _call_report,
    _cann_definition,
    _case_native_report,
    _case_replay,
    _check_graph,
    _check_model,
    _check_operator,
    _check_service,
    _context,
    _core,
    _declared_graph_report,
    _environment,
    _factory,
    _invoke,
    _is_mapping,
    _machine_reference,
    _merge_builder,
    _ops_replay,
    _provider,
    _replay_service_report,
    _standalone_native_report,
    _standalone_operator_report,
)
from .contracts import CORE_PROVIDER, ExtensionContext
from .errors import ExtensionError
from .formula_sdk import (
    FormulaKernelEvaluation,
    FormulaKernelSpec,
    FormulaTensorSpec,
    bind_kernel_implementation,
    enforce_simulation_binding_guard,
    evaluate_formula_kernel,
    model_target_ceiling,
    simulate_formula_kernel,
)


def simulate_operator(case: SimulationCase, ops: SimulationOps, *, extensions: ExtensionContext | None = None,
                      provider: str | None = None,
                      **kwargs: SimulationOption) -> SimulationReport:
    """Price isolated operators from a Case or declared hardware environment."""
    allow_unbound = bool(kwargs.pop("allow_unbound_formula", False))
    if allow_unbound:
        raise ExtensionError("simulation_mode_forbids_unbound_formula_ops:simulate_operator")
    context = _context(extensions)
    selected = _provider("operator", provider, context)
    environment = _environment(case)
    replay = {"entry": "simulate_operator", "ops": _ops_replay(ops),
              "environment": _machine_reference(environment)}
    affected = ("operator_sum_ms", "timeline", "operators")
    if selected is not None and selected.purpose == "builder":
        built = _invoke(
            _factory(selected), context, case=environment or case, ops=ops,
            **kwargs)
        built_ops, merged = _merge_builder(built, kwargs)
        _call_boundary(
            enforce_simulation_binding_guard,
            built_ops, capability="operator", entry="simulate_operator",
            allow_unbound_formula=allow_unbound, has_bound_provider=False,
            recipes=merged.get("recipes"),
        )
        if (builder_env := environment) is not None:
            if isinstance(built_ops, Mapping) and "replica" in merged:
                raise ExtensionError("standalone_operator_replica_ambiguous_with_mapping")
            return _core(
                "operator", "simulate_operator", lambda: _standalone_operator_report(
                    builder_env, built_ops,
                    input_ready_ms=merged.get("input_ready_ms", 0),
                    recipes=merged.get("recipes"),
                    replica=merged.get("replica", 0)),
                affected_results=affected, minimal_replay_input=replay)
        recipes = merged.get("recipes")
        call_kwargs = dict(merged)
        call_kwargs.pop("recipes", None)
        call_kwargs.pop("execution", None)
        return _core(
            "operator", "simulate_operator", lambda: _call_report(operator_costs,
                case, built_ops,
                **({"recipes": recipes} if recipes is not None else {}),
                **call_kwargs),
            affected_results=affected, minimal_replay_input=replay)
    _call_boundary(
        enforce_simulation_binding_guard, ops, capability="operator", entry="simulate_operator",
        allow_unbound_formula=allow_unbound, has_bound_provider=(selected is not None),
        recipes=kwargs.get("recipes"),
    )
    handler = _factory(selected) if selected is not None else None
    if handler is not None:
        return dict(_check_operator(_invoke(
            handler, context, case=environment or case, ops=ops,
            **kwargs)))
    active_env = environment
    if active_env is not None:
        input_ready_ms = kwargs.pop("input_ready_ms", 0)
        recipes = kwargs.pop("recipes", None)
        has_replica = "replica" in kwargs
        replica = kwargs.pop("replica", 0)
        if kwargs:
            raise ExtensionError(
                "standalone_operator_unsupported_keywords:"
                + ",".join(sorted(kwargs)))
        if isinstance(ops, Mapping) and has_replica:
            raise ExtensionError("standalone_operator_replica_ambiguous_with_mapping")
        return _core(
            "operator", "simulate_operator", lambda: _standalone_operator_report(
                active_env, ops,
                input_ready_ms=input_ready_ms, recipes=recipes, replica=replica),
            affected_results=affected, minimal_replay_input=replay)
    return _core(
        "operator", "simulate_operator", lambda: _call_report(operator_costs, case, ops, **kwargs),
        affected_results=affected, minimal_replay_input=replay)


def simulate_native_call(case: SimulationCase, ops: SimulationOps, *, extensions: ExtensionContext | None = None,
                         provider: str | None = None, cann_api: str | None = None,
                         **kwargs: SimulationOption) -> SimulationReport:
    """Compose an already-declared native call through the ordinary engine."""
    allow_unbound = bool(kwargs.pop("allow_unbound_formula", False))
    if allow_unbound:
        raise ExtensionError("simulation_mode_forbids_unbound_formula_ops:simulate_native_call")
    context = _context(extensions)
    selected = (
        context.select_native_call(cann_api, provider)
        if context is not None and cann_api is not None and provider != CORE_PROVIDER
        else _provider("native", provider, context)
    )
    environment = _environment(case)
    replay = {"entry": "simulate_native_call", "ops": _ops_replay(ops),
              "environment": _machine_reference(environment)}
    affected = ("duration_ms", "timeline", "physical_operators")
    if selected is not None and selected.purpose == "builder":
        built = _invoke(
            _factory(selected), context, case=environment or case, ops=ops,
            **kwargs)
        built_ops, merged = _merge_builder(built, kwargs)
        _call_boundary(
            enforce_simulation_binding_guard,
            built_ops, capability="native", entry="simulate_native_call",
            allow_unbound_formula=allow_unbound, has_bound_provider=False,
            recipes=merged.get("recipes"),
        )
        if (builder_env := environment) is not None:
            options = dict(merged)
            input_ready_ms = options.pop("input_ready_ms", 0)
            recipes = options.pop("recipes", None)
            replica = options.pop("replica", 0)
            options.pop("execution", None)
            outside = set(options) - {"invocations", "mode", "max_operators"}
            if outside:
                raise ExtensionError(
                    "standalone_native_unsupported_keywords:"
                    + ",".join(sorted(outside)))
            return _core(
                "native", "simulate_native_call",
                lambda: _standalone_native_report(
                    builder_env, built_ops,
                    input_ready_ms=input_ready_ms,
                    recipes=recipes, replica=replica, **options),
                affected_results=affected, minimal_replay_input=replay)
        recipes = merged.get("recipes")
        call_kwargs = dict(merged)
        call_kwargs.pop("recipes", None)
        call_kwargs.pop("execution", None)
        return _core(
            "native", "simulate_native_call", lambda: _case_native_report(
                case, built_ops,
                **({"recipes": recipes} if recipes is not None else {}),
                **call_kwargs),
            affected_results=affected, minimal_replay_input=replay)
    _call_boundary(
        enforce_simulation_binding_guard, ops, capability="native", entry="simulate_native_call",
        allow_unbound_formula=allow_unbound, has_bound_provider=(selected is not None),
        recipes=kwargs.get("recipes"),
    )
    handler = _factory(selected) if selected is not None else None
    if handler is not None:
        return dict(_check_graph(_invoke(
            handler, context, case=environment or case, ops=ops,
            **kwargs),
            capability="native", schema="mindie-sim.call-costs/1"))
    active_env = environment
    if active_env is not None:
        input_ready_ms = kwargs.pop("input_ready_ms", 0)
        recipes = kwargs.pop("recipes", None)
        replica = kwargs.pop("replica", 0)
        outside = set(kwargs) - {"invocations", "mode", "max_operators"}
        if outside:
            raise ExtensionError(
                "standalone_native_unsupported_keywords:"
                + ",".join(sorted(outside)))
        return _core(
            "native", "simulate_native_call", lambda: _standalone_native_report(
                active_env, ops,
                input_ready_ms=input_ready_ms, recipes=recipes,
                replica=replica, **kwargs),
            affected_results=affected, minimal_replay_input=replay)
    return _core(
        "native", "simulate_native_call", lambda: _case_native_report(case, ops, **kwargs),
        affected_results=affected, minimal_replay_input=replay)


def simulate_cann_call(case: SimulationCase, call: str | CallDefinition | SimulationOps | None = None, *, ops: SimulationOps | None = None,
                        declaration: Mapping[str, JsonValue | PlainJsonValue] | CallDefinition | None = None, api: str | None = None,
                        arguments: Mapping[str, SimulationOption] | None = None, tensors: SimulationOption = None,
                        attrs: SimulationOption = None, extensions: ExtensionContext | None = None,
                        provider: str | None = None,
                        **kwargs: SimulationOption) -> SimulationReport:
    """Price one standalone aclnn ABI invocation on the canonical call path."""
    if kwargs.pop("allow_unbound_formula", False):
        raise ExtensionError(CANN_ERROR_UNBOUND_FORMULA_CALL)
    if isinstance(call, str):
        if api is not None:
            raise ExtensionError(CANN_ERROR_CALL_API_AND_SYMBOL_AMBIGUOUS)
        api, call = call, None
    if ops is not None:
        if call is not None:
            raise ExtensionError(CANN_ERROR_CALL_OPS_AND_CALL_AMBIGUOUS)
        call = ops
    if declaration is not None:
        if call is not None:
            raise ExtensionError(CANN_ERROR_CALL_DECLARATION_AND_CALL_AMBIGUOUS)
        call = declaration
    if call is None:
        if api is None:
            raise ExtensionError(CANN_ERROR_CALL_REQUIRES_API_OR_DECLARATION)
        if arguments is not None and not _is_mapping(arguments):
            raise ExtensionError(CANN_ERROR_CALL_ARGUMENTS_REQUIRES_MAPPING)
        payload = dict(arguments or {})
        payload.update({key: kwargs.pop(key) for key in list(kwargs)
                        if key not in _CANN_PROTOCOL_KEYS})
        payload["api"] = api
        if tensors is not None:
            payload["tensors"] = tensors
        if attrs is not None:
            payload["attrs"] = attrs
        definition = _cann_definition(payload)
    else:
        if api is not None or arguments is not None or tensors is not None \
                or attrs is not None:
            raise ExtensionError(CANN_ERROR_CALL_ARGUMENT_SOURCE_AMBIGUOUS)
        definition = _cann_definition(call)
    if definition is not None:
        resolved_ops: tuple[SimulationOps, ...] = definition.ops
        kwargs.setdefault("recipes", definition.recipes)
        kwargs.setdefault("cann_api", definition.ledger.get("api"))
        return _call_report(
            simulate_native_call, case, resolved_ops, extensions=extensions, provider=provider, **kwargs,
        )
    return _call_report(
        simulate_native_call, case, call, extensions=extensions, provider=provider, **kwargs,
    )


def predict_call(
    case: SimulationCase, declaration: Mapping[str, SimulationOption], /, *,
    include_submission: bool = False, extensions: ExtensionContext | None = None,
    provider: str | None = None,
) -> SimulationReport:
    """Evaluate the native-call JSON envelope with the public native provider."""
    call = _build_call(declaration) if "builder" in declaration else _cann_definition(declaration)
    if call is None:
        raise ExtensionError(CANN_ERROR_CALL_REQUIRES_API_OR_DECLARATION)
    ledger = call.ledger
    limitations: tuple[str, ...] = call.limitations
    limitation_rows: list[PlainJsonValue] = list(limitations)
    ops: tuple[SimulationOps, ...] = call.ops
    protocol = declaration.get("protocol", {})
    if not _is_mapping(protocol):
        raise TypeError(f"argument after ** must be a mapping, not {type(protocol).__name__}")
    return {
        **_call_report(
            simulate_native_call, case, ops, recipes=call.recipes,
            include_submission=include_submission, extensions=extensions,
            provider=provider, cann_api=ledger.get("api"), **protocol,
        ),
        "call": ledger,
        "limitations": limitation_rows,
    }


def simulate_graph(case: SimulationCase, ops: SimulationOps, *, extensions: ExtensionContext | None = None,
                   provider: str | None = None,
                   **kwargs: SimulationOption) -> SimulationReport:
    """Compose a declared dependency graph on shared device resources."""
    allow_unbound = bool(kwargs.pop("allow_unbound_formula", False))
    if allow_unbound:
        raise ExtensionError("simulation_mode_forbids_unbound_formula_ops:simulate_graph")
    context = _context(extensions)
    selected = _provider("graph", provider, context)
    environment = _environment(case)
    replay = {"entry": "simulate_graph", "ops": _ops_replay(ops),
              "environment": _machine_reference(environment)}
    affected = ("duration_ms", "timeline", "operator_occurrences")
    if selected is not None and selected.purpose == "builder":
        built = _invoke(
            _factory(selected), context, case=environment or case, ops=ops,
            **kwargs)
        built_ops, merged = _merge_builder(built, kwargs)
        _call_boundary(
            enforce_simulation_binding_guard,
            built_ops, capability="graph", entry="simulate_graph",
            allow_unbound_formula=allow_unbound, has_bound_provider=False,
            recipes=merged.get("recipes"),
        )
        return _core(
            "graph", "simulate_graph", lambda: _declared_graph_report(case, environment, built_ops, merged),
            affected_results=affected, minimal_replay_input=replay)
    _call_boundary(
        enforce_simulation_binding_guard, ops, capability="graph", entry="simulate_graph",
        allow_unbound_formula=allow_unbound, has_bound_provider=(selected is not None),
        recipes=kwargs.get("recipes"),
    )
    handler = _factory(selected) if selected is not None else None
    if handler is not None:
        return dict(_check_graph(_invoke(
            handler, context, case=environment or case, ops=ops,
            **kwargs)))
    return _core(
        "graph", "simulate_graph", lambda: _declared_graph_report(case, environment, ops, kwargs),
        affected_results=affected, minimal_replay_input=replay)


def simulate_model(case: SimulationCase, *, extensions: ExtensionContext | None = None,
                   provider: str | None = None, **kwargs: SimulationOption) -> SimulationReport:
    """Evaluate the independent target-body forward program."""
    if kwargs.pop("allow_unbound_formula", False):
        raise ExtensionError("simulation_mode_forbids_unbound_formula_ops:simulate_model")
    if "scope" in kwargs:
        raise ExtensionError("simulate_model_owns_scope")
    context = _context(extensions)
    selected = _provider("model", provider, context)
    replay = {"entry": "simulate_model", "case": _case_replay(case),
              "geometry": {key: kwargs[key] for key in
                           ("phase", "tokens", "context", "sequences",
                            "event_limit") if key in kwargs}}
    affected = ("body_forward_ms", "timeline", "execution")
    handler = _factory(selected) if selected is not None else None
    if selected is not None and selected.purpose == "builder":
        active_case, options = _build_case(handler, context, case, "model", **kwargs)
        handler = None
    else:
        active_case, options = case, kwargs
    if handler is None:
        if _is_mapping(active_case) and "model" in active_case and "workload" not in active_case:
            from mindie_agent.sim.prediction.structure import parse_model

            active_case = _call_boundary(parse_model, active_case)
        return _core(
            "model", "simulate_model",
            lambda: _body_report(active_case, **options),
            affected_results=affected, minimal_replay_input=replay)
    return dict(_check_model(_invoke(
        handler, context, case=active_case, scope="body", **kwargs)))


def simulate_service(case: SimulationCase, *, extensions: ExtensionContext | None = None,
                     provider: str | None = None, **kwargs: SimulationOption) -> SimulationReport:
    """Evaluate the independent serving request and capacity path."""
    if kwargs.pop("allow_unbound_formula", False):
        raise ExtensionError("simulation_mode_forbids_unbound_formula_ops:simulate_service")
    if "scope" in kwargs:
        raise ExtensionError("simulate_service_owns_scope")
    geometry = {"phase", "tokens", "context", "sequences"}.intersection(kwargs)
    if geometry:
        raise ExtensionError("simulate_service_body_geometry:" + ",".join(sorted(geometry)))
    context = _context(extensions)
    selected = _provider("service", provider, context)
    replay = {"entry": "simulate_service", "case": _case_replay(case),
              "geometry": {key: kwargs[key] for key in
                           ("event_limit", "max_model_steps", "trace_limit")
                           if key in kwargs}}
    affected = ("metrics", "requests", "execution")
    handler = _factory(selected) if selected is not None else None
    if selected is not None and selected.purpose == "builder":
        active_case, options = _build_case(handler, context, case, "service", **kwargs)
        handler = None
    else:
        active_case, options = case, kwargs
    if handler is None:
        result = _core(
            "service", "simulate_service", lambda: _replay_service_report(active_case, options),
            affected_results=affected, minimal_replay_input=replay)
        result["production_entry"] = "simulate_service"
        return result
    result = dict(_check_service(_invoke(
        handler, context, case=active_case, scope="serving", **kwargs)))
    result["production_entry"] = "simulate_service"
    return result


__all__ = [
    "compare_modeling", "compose_case", "evaluate_modeling", "evaluate_step", "evaluate_three_tiers",
    "evaluate_service", "solve_sla", "sweep_topology", "export_structure", "reconcile_four_layer",
    "predict_call", "simulate_operator", "simulate_native_call", 'simulate_cann_call',
    "simulate_graph", "simulate_model", "simulate_service",
    "FormulaTensorSpec", "FormulaKernelSpec", "FormulaKernelEvaluation",
    "evaluate_formula_kernel", "simulate_formula_kernel",
    "bind_kernel_implementation", "model_target_ceiling",
]


simulate_aclnn_call = simulate_cann_call
