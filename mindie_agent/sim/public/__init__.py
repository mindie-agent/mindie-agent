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

from collections.abc import Iterable as _Iterable
from functools import cache
from typing import Protocol as _Protocol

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
    'PrefixCacheModel',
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


class _NamedExport(_Protocol):
    @property
    def __name__(self) -> str: ...


def _load_export(name: str) -> _NamedExport:
    match name:
        case 'compose_case':
            from .sdk import compose_case

            return compose_case
        case 'reconcile_four_layer':
            from .sdk import reconcile_four_layer

            return reconcile_four_layer
        case 'export_structure':
            from .structure import export_structure

            exported_export_structure: _NamedExport = export_structure
            return exported_export_structure
        case 'export_structure_index':
            from .structure import export_structure_index

            exported_export_structure_index: _NamedExport = export_structure_index
            return exported_export_structure_index
        case 'compare_cohorts':
            from ..cohort_accuracy import compare_cohorts

            return compare_cohorts
        case 'analyze_efficiency_4d':
            from .workflow_facade import analyze_efficiency_4d

            exported_analyze_efficiency_4d: _NamedExport = analyze_efficiency_4d
            return exported_analyze_efficiency_4d
        case 'compare_skus_public':
            from .workflow_facade import compare_skus_public

            exported_compare_skus_public: _NamedExport = compare_skus_public
            return exported_compare_skus_public
        case 'export_one_layer_probe_plan':
            from .workflow_facade import export_one_layer_probe_plan

            exported_export_one_layer_probe_plan: _NamedExport = export_one_layer_probe_plan
            return exported_export_one_layer_probe_plan
        case 'formulate_rsi_targets':
            from .workflow_facade import formulate_rsi_targets

            exported_formulate_rsi_targets: _NamedExport = formulate_rsi_targets
            return exported_formulate_rsi_targets
        case 'list_ascend_profiles':
            from .workflow_facade import list_ascend_profiles

            exported_list_ascend_profiles: _NamedExport = list_ascend_profiles
            return exported_list_ascend_profiles
        case 'list_catalog_models':
            from .workflow_facade import list_catalog_models

            exported_list_catalog_models: _NamedExport = list_catalog_models
            return exported_list_catalog_models
        case 'list_hardware_skus':
            from .workflow_facade import list_hardware_skus

            exported_list_hardware_skus: _NamedExport = list_hardware_skus
            return exported_list_hardware_skus
        case 'list_model_catalog':
            from .workflow_facade import list_model_catalog

            exported_list_model_catalog: _NamedExport = list_model_catalog
            return exported_list_model_catalog
        case 'load_calibration_bundle':
            from .workflow_facade import load_calibration_bundle

            return load_calibration_bundle
        case 'normalize_hardware_probe':
            from .workflow_facade import normalize_hardware_probe

            exported_normalize_hardware_probe: _NamedExport = normalize_hardware_probe
            return exported_normalize_hardware_probe
        case 'probe_public_capabilities':
            from .workflow_facade import probe_public_capabilities

            exported_probe_public_capabilities: _NamedExport = probe_public_capabilities
            return exported_probe_public_capabilities
        case 'reconcile_calibration_bundle':
            from .workflow_facade import reconcile_calibration_bundle

            exported_reconcile_calibration_bundle: _NamedExport = reconcile_calibration_bundle
            return exported_reconcile_calibration_bundle
        case 'reconcile_service_observation':
            from .workflow_facade import reconcile_service_observation

            exported_reconcile_service_observation: _NamedExport = reconcile_service_observation
            return exported_reconcile_service_observation
        case 'render_stack_launch_config':
            from .workflow_facade import render_stack_launch_config

            exported_render_stack_launch_config: _NamedExport = render_stack_launch_config
            return exported_render_stack_launch_config
        case 'resolve_model_catalog_key':
            from .workflow_facade import resolve_model_catalog_key

            return resolve_model_catalog_key
        case 'screen_candidate_public':
            from .workflow_facade import screen_candidate_public

            exported_screen_candidate_public: _NamedExport = screen_candidate_public
            return exported_screen_candidate_public
        case 'solve_deployment_public':
            from .workflow_facade import solve_deployment_public

            exported_solve_deployment_public: _NamedExport = solve_deployment_public
            return exported_solve_deployment_public
        case 'PrefixCacheModel':
            from .workflow_catalog import PrefixCacheModel

            return PrefixCacheModel
        case 'simulate_aclnn_call':
            from .api import simulate_aclnn_call

            return simulate_aclnn_call
        case 'simulate_graph':
            from .api import simulate_graph

            return simulate_graph
        case 'simulate_model':
            from .api import simulate_model

            return simulate_model
        case 'simulate_native_call':
            from .api import simulate_native_call

            return simulate_native_call
        case 'simulate_operator':
            from .api import simulate_operator

            return simulate_operator
        case 'simulate_service':
            from .api import simulate_service

            return simulate_service
        case 'ExecutionEnvironment':
            from .environment import ExecutionEnvironment

            return ExecutionEnvironment
        case 'FormulaKernelEvaluation':
            from .formula_sdk import FormulaKernelEvaluation

            return FormulaKernelEvaluation
        case 'FormulaKernelSpec':
            from .formula_sdk import FormulaKernelSpec

            return FormulaKernelSpec
        case 'FormulaTensorSpec':
            from .formula_sdk import FormulaTensorSpec

            return FormulaTensorSpec
        case 'bind_kernel_implementation':
            from .formula_sdk import bind_kernel_implementation

            exported_bind_kernel_implementation: _NamedExport = bind_kernel_implementation
            return exported_bind_kernel_implementation
        case 'evaluate_formula_kernel':
            from .formula_sdk import evaluate_formula_kernel

            exported_evaluate_formula_kernel: _NamedExport = evaluate_formula_kernel
            return exported_evaluate_formula_kernel
        case 'model_target_ceiling':
            from .formula_sdk import model_target_ceiling

            exported_model_target_ceiling: _NamedExport = model_target_ceiling
            return exported_model_target_ceiling
        case 'simulate_formula_kernel':
            from .formula_sdk import simulate_formula_kernel

            exported_simulate_formula_kernel: _NamedExport = simulate_formula_kernel
            return exported_simulate_formula_kernel
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Install the module hook without importing the implementation modules.
__getattr__ = cache(_load_export)


def __dir__() -> list[str]:
    from sys import _getframe

    # Include child modules and any other attributes added since import.
    namespace: _Iterable[str] = _getframe().f_globals
    return sorted(set(namespace) | set(__all__))
