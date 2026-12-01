# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project raw-eager execution options for the case-based compiler."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from mindie_agent.sim.compose.bindings import (
    AUTOMATIC_LOWERINGS_KEY,
    RECIPE_BINDING_ORIGINS_KEY,
    binding_origin,
)
from mindie_agent.sim.compose.runtime import (
    _rehydrate_checkpoint_from_metadata,
    resolve_case_contracts,
    summarize_single_spine_metadata,
)
from mindie_agent.sim.schema.case import Case, Software

_RAW_EAGER_STRIPPED_META_KEYS = frozenset({
    "captured_execution_mode",
    "enable_torch_compile",
    "va_recommended",
    "va_profile",
    "va_env",
    "shipping_collective_policy",
    "operator_selection_summary",
    "va_recommended_mtp_proposal_tokens",
    "multistream_overlap_shared_expert",
    "csa2_epilogue_engram_overlap",
    "latent_moe_dspark_c8_mla",
    "tp_mc2_overlap",
    "moe_mega_moe_supported",
})
_RAW_EAGER_STRIPPED_ADDITIONAL_KEYS = frozenset({
    "enable_mega_moe",
    "enable_fused_mc2",
    "enable_flashcomm1",
    "enable_prefill_mc2",
    "enable_weight_nz_layout",
})
_RAW_EAGER_TRACKED_KERNEL_SECTIONS = ("families", "recipes", "lowerings", "programs")
_SHIPPING_MOE_GATING_BINDING = {"implementation": "vllm_ascend_cann_gating"}


def _strip_non_caller_lowerings(
    rt: Software, kernels: dict[str, Any], meta: dict[str, Any],
) -> None:
    """Retain caller-owned kernel bindings (including unstamped explicit pins) under ``raw-eager``."""
    origins = meta.get(RECIPE_BINDING_ORIGINS_KEY)
    for section in _RAW_EAGER_TRACKED_KERNEL_SECTIONS:
        sec_map = kernels.get(section)
        if not isinstance(sec_map, Mapping):
            continue
        section_origins = origins.get(section) if isinstance(origins, Mapping) else None
        nested = section_origins if isinstance(section_origins, Mapping) else {}
        kept = {
            key: value for key, value in sec_map.items()
            if binding_origin(rt, section, key) == "caller"
            and nested.get(key) not in {"stack_profile", "body_default"}
        }
        if kept:
            kernels[section] = kept
        else:
            kernels.pop(section, None)
    meta.pop(AUTOMATIC_LOWERINGS_KEY, None)
    meta[RECIPE_BINDING_ORIGINS_KEY] = {
        f"{section}.{key}": "caller"
        for section in _RAW_EAGER_TRACKED_KERNEL_SECTIONS
        for key in kernels.get(section, {})
    }


def _refresh_raw_eager_single_spine(
    eager_case: Case, single_spine: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute ``single_spine`` receipt from the resolved ``raw-eager`` contracts."""
    inputs = dict(single_spine["contract_inputs"])
    inputs["canonical_track"] = "eager"
    req_opts = dict(inputs.get("requested_options") or {})
    req_opts["sp"] = False
    req_opts["cudagraph_mode"] = "NONE"
    req_opts["enforce_eager"] = True
    req_opts["optimization_mode"] = "simulation"
    inputs["requested_options"] = req_opts
    provisional_ss = {
        **dict(single_spine),
        "stack_id": "raw-eager",
        "stack_track": "eager",
        "contract_inputs": inputs,
    }
    prov_meta = {**dict(eager_case.runtime.metadata), "single_spine": provisional_ss}
    prov_case = replace(eager_case, runtime=replace(eager_case.runtime, metadata=tuple(prov_meta.items())))
    scenario_contract, quant_plan, lowering_plan = resolve_case_contracts(prov_case)
    checkpoint_map = _rehydrate_checkpoint_from_metadata(inputs["checkpoint"])
    return summarize_single_spine_metadata(
        stack_id="raw-eager",
        stack_track="eager",
        workload_domain=str(single_spine.get("workload_domain") or "llm"),
        work_unit_kind=str(single_spine.get("work_unit_kind") or "prefill_decode_step"),
        deployment_mode=str(single_spine.get("deployment_mode") or "colocated"),
        deployment_mode_origin=str(single_spine.get("deployment_mode_origin") or "api_argument"),
        checkpoint_map=checkpoint_map,
        quant_plan=quant_plan,
        lowering_plan=lowering_plan,
        scenario_contract=scenario_contract,
        contract_inputs=inputs,
    )


def raw_eager_case(case: Case) -> Case:
    """Project the eager execution policy onto a legacy case declaration."""
    rt = case.runtime
    kernels = dict(rt.kernels)
    meta = dict(rt.metadata)
    prev_stack = str(meta.get("stack_id") or "").strip().lower()
    prev_policy = meta.get("execution_policy") if isinstance(meta.get("execution_policy"), Mapping) else {}
    sp_source = str(prev_policy.get("sp_source") or "").strip().lower()
    strip_stack_sp = (
        prev_stack not in {"", "raw-eager"}
        or bool(meta.get("va_recommended"))
        or bool(prev_policy.get("production"))
        or sp_source in {"production", "profile", "structural", "default"}
    )
    _strip_non_caller_lowerings(rt, kernels, meta)
    if strip_stack_sp:
        kernels.pop("sequence_parallel", None)
        if kernels.get("moe_gating") == _SHIPPING_MOE_GATING_BINDING:
            kernels.pop("moe_gating", None)
        kernels.pop("fusion_domains", None)
        meta["sp"] = False
    for key in _RAW_EAGER_STRIPPED_META_KEYS:
        meta.pop(key, None)
    additional = meta.get("additional_config")
    if isinstance(additional, Mapping):
        cleaned_add = {
            k: v for k, v in additional.items() if k not in _RAW_EAGER_STRIPPED_ADDITIONAL_KEYS
        }
        if cleaned_add:
            meta["additional_config"] = cleaned_add
        else:
            meta.pop("additional_config", None)
    meta["raw_eager"] = True
    meta["stack_id"] = "raw-eager"
    policy = dict(meta.get("execution_policy") or {})
    policy.update({
        "raw_eager": True,
        "production": False,
        "automatic_optional_fusions": False,
        "graph_capture_mode": "none",
        "captured_execution_mode": "NONE",
        "enable_torch_compile": False,
        "enable_npugraph_ex": False,
        "mlapo": False,
        "multistream_overlap_shared_expert": False,
    })
    if strip_stack_sp:
        policy["sp"] = False
        policy["sp_source"] = "raw_eager"
    meta["execution_policy"] = policy
    report = meta.get("feature_track_report")
    if isinstance(report, Mapping):
        meta["feature_track_report"] = {
            **dict(report),
            "stack": "raw-eager",
            "feature_track": "eager",
            "active_mechanisms": [],
        }
    single_spine = meta.get("single_spine")
    eager_rt = replace(
        rt,
        graph_mode="none",
        graph_capture_mode="none",
        graph_capture_keys=(),
        piecewise_capture_keys=(),
        enable_torch_compile=False,
        enable_npugraph_ex=False,
        multistream_overlap_shared_expert=False,
        enable_dbo=False,
        lowering_passes=("activation_quantization",),
        kernels=kernels,
        metadata=tuple(meta.items()),
    )
    eager_case = replace(case, runtime=eager_rt)
    if isinstance(single_spine, Mapping):
        meta["single_spine"] = _refresh_raw_eager_single_spine(eager_case, single_spine)
        eager_case = replace(eager_case, runtime=replace(eager_rt, metadata=tuple(meta.items())))
    return eager_case
