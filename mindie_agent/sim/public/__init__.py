# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public SDK: independent entries, one-shot extension loading and user profiles.

[Role]
  Publish the stable Python boundary for existing simulation levels plus the
  thin provider/profile loader.  Business modules remain authoritative.

[Invariants]
  * Importing this package performs no discovery, I/O, device work or registry
    mutation.  Sources load only through an explicit ``load_extensions`` call.
  * One context is immutable for a request; cache users include its fingerprint.
  * No second engine or IR is introduced by this facade.

[Timeouts & Locks]
  Import-time declarations only.  Bounded reads occur in explicit load calls.

[Side-Effect Policy]
  Pure declarations at import; explicit loading imports selected sources.
"""
from __future__ import annotations

from importlib import import_module

from mindie_agent.sim.schema.subgraph_math import (
    SubgraphEfficiencyReport,
    SubgraphMathSummary,
    compute_subgraph_math_summaries,
    evaluate_subgraph_efficiency,
)

from .contracts import (
    CAPABILITIES,
    CORE_PROVIDER,
    ENTRY_POINT_GROUP,
    INTERFACE_VERSION,
    WORKSPACE_MODULE,
    Extension,
    ExtensionContext,
    Provider,
    load_extensions,
)
from .errors import GAP_SCHEMA, CapabilityGap, ExtensionError, UnmodeledCapabilityError

__all__ = [
    'compose_case',
    'export_structure',
    'export_structure_index',
    'compare_cohorts',
    'analyze_efficiency_4d',
    'compare_skus_public',
    'export_one_layer_probe_plan',
    'formulate_rsi_targets',
    'list_ascend_profiles',
    'list_catalog_models',
    'list_hardware_skus',
    'list_model_catalog',
    'load_calibration_bundle',
    'normalize_hardware_probe',
    'probe_public_capabilities',
    'reconcile_calibration_bundle',
    'reconcile_four_layer',
    'reconcile_service_observation',
    'render_stack_launch_config',
    'resolve_model_catalog_key',
    'screen_candidate_public',
    'solve_deployment_public',
    'simulate_aclnn_call',
    'simulate_graph',
    'simulate_model',
    'simulate_native_call',
    'simulate_operator',
    'simulate_service',
    'ExecutionEnvironment',
    'FormulaKernelEvaluation',
    'FormulaKernelSpec',
    'FormulaTensorSpec',
    'bind_kernel_implementation',
    'evaluate_formula_kernel',
    'model_target_ceiling',
    'simulate_formula_kernel',
    'CAPABILITIES',
    'CORE_PROVIDER',
    'ENTRY_POINT_GROUP',
    'INTERFACE_VERSION',
    'WORKSPACE_MODULE',
    'GAP_SCHEMA',
    'Extension',
    'ExtensionContext',
    'Provider',
    'ExtensionError',
    'CapabilityGap',
    'UnmodeledCapabilityError',
    'load_extensions',
    'SubgraphEfficiencyReport',
    'SubgraphMathSummary',
    'compute_subgraph_math_summaries',
    'evaluate_subgraph_efficiency',
]

_EXPORT_LOADERS = {
    'compose_case': lambda: import_module('.sdk', __name__).compose_case,
    'export_structure': lambda: import_module('.structure', __name__).export_structure,
    'export_structure_index': lambda: import_module('.structure', __name__).export_structure_index,
    'compare_cohorts': lambda: import_module('..cohort_accuracy', __name__).compare_cohorts,
    'analyze_efficiency_4d': lambda: import_module('.workflow_facade', __name__).analyze_efficiency_4d,
    'compare_skus_public': lambda: import_module('.workflow_facade', __name__).compare_skus_public,
    'export_one_layer_probe_plan': lambda: import_module('.workflow_facade', __name__).export_one_layer_probe_plan,
    'formulate_rsi_targets': lambda: import_module('.workflow_facade', __name__).formulate_rsi_targets,
    'list_ascend_profiles': lambda: import_module('.workflow_facade', __name__).list_ascend_profiles,
    'list_catalog_models': lambda: import_module('.workflow_facade', __name__).list_catalog_models,
    'list_hardware_skus': lambda: import_module('.workflow_facade', __name__).list_hardware_skus,
    'list_model_catalog': lambda: import_module('.workflow_facade', __name__).list_model_catalog,
    'load_calibration_bundle': lambda: import_module('.workflow_facade', __name__).load_calibration_bundle,
    'normalize_hardware_probe': lambda: import_module('.workflow_facade', __name__).normalize_hardware_probe,
    'probe_public_capabilities': lambda: import_module('.workflow_facade', __name__).probe_public_capabilities,
    'reconcile_calibration_bundle': lambda: import_module('.workflow_facade', __name__).reconcile_calibration_bundle,
    'reconcile_four_layer': lambda: import_module('..reconciliation', __name__).reconcile_four_layer,
    'reconcile_service_observation': lambda: import_module('.workflow_facade', __name__).reconcile_service_observation,
    'render_stack_launch_config': lambda: import_module('.workflow_facade', __name__).render_stack_launch_config,
    'resolve_model_catalog_key': lambda: import_module('.workflow_facade', __name__).resolve_model_catalog_key,
    'screen_candidate_public': lambda: import_module('.workflow_facade', __name__).screen_candidate_public,
    'solve_deployment_public': lambda: import_module('.workflow_facade', __name__).solve_deployment_public,
    'simulate_aclnn_call': lambda: import_module('.api', __name__).simulate_aclnn_call,
    'simulate_graph': lambda: import_module('.api', __name__).simulate_graph,
    'simulate_model': lambda: import_module('.api', __name__).simulate_model,
    'simulate_native_call': lambda: import_module('.api', __name__).simulate_native_call,
    'simulate_operator': lambda: import_module('.api', __name__).simulate_operator,
    'simulate_service': lambda: import_module('.api', __name__).simulate_service,
    'ExecutionEnvironment': lambda: import_module('.environment', __name__).ExecutionEnvironment,
    'FormulaKernelEvaluation': lambda: import_module('.formula_sdk', __name__).FormulaKernelEvaluation,
    'FormulaKernelSpec': lambda: import_module('.formula_sdk', __name__).FormulaKernelSpec,
    'FormulaTensorSpec': lambda: import_module('.formula_sdk', __name__).FormulaTensorSpec,
    'bind_kernel_implementation': lambda: import_module('.formula_sdk', __name__).bind_kernel_implementation,
    'evaluate_formula_kernel': lambda: import_module('.formula_sdk', __name__).evaluate_formula_kernel,
    'model_target_ceiling': lambda: import_module('.formula_sdk', __name__).model_target_ceiling,
    'simulate_formula_kernel': lambda: import_module('.formula_sdk', __name__).simulate_formula_kernel,
}


def __getattr__(name: str):
    try:
        load = _EXPORT_LOADERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = load()
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
