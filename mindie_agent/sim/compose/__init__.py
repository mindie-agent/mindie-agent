# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic Case synthesizer for catalog, preset, and custom models.

[Role]
  Resolve hardware SKU aliases and synthesize complete, closed-world simulation
  ``Case`` dictionaries from catalog models, local config paths, or inline
  mappings alongside explicit parallelism, workload, runtime, and SLO inputs.

[Invariants]
  * Hardware SKUs resolve against registered Ascend and custom profiles;
    topology aliases only add an explicit multi-tier preset.
  * Parallelism dimensions, structural overrides, and orthogonal compilation
    flags (``graph_capture_mode`` vs ``enable_torch_compile``/``enable_npugraph_ex``)
    are validated explicitly without silent fallback.
  * Every synthesized dictionary is verified via ``parse_case`` before return.

[Timeouts & Locks]
  Bounded local JSON config reads (< 50 MiB); no network, NPU, subprocess, or
  file locks.

[Side-Effect Policy]
  Pure in-memory case synthesis; no filesystem writes.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeGuard, TypeVar

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.stage_e_admission import (
    SimulationAdmissionMode,
    StackReleasePin,
    is_supported_effective_quant_class,
)
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
    DERIVED_ASCEND_SKUS,
)
from mindie_agent.sim.backends.ascend import (
    materialize as materialize_ascend,
)
from mindie_agent.sim.backends.ascend_channels import default_ranks_per_node
from mindie_agent.sim.catalog.draft_spec import (
    normalize_speculative_method,
    validate_fia_speculative_tokens,
)
from mindie_agent.sim.catalog.loading import normalize_model
from mindie_agent.sim.catalog.quant import resolve_auto_va_quant
from mindie_agent.sim.compose import bindings as _bindings
from mindie_agent.sim.compose import inputs as _inputs
from mindie_agent.sim.compose import operator_defaults as _operator_defaults
from mindie_agent.sim.compose import runtime as _runtime
from mindie_agent.sim.compose.bindings import (
    _arch_key,
    _ensure_registered_profiles,
    operator_selection_summary,
)
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.compose.inputs import (
    DEFAULT_CONTEXT_TOKENS_FOR_QUANT,
    HARDWARE_ALIASES,
    HARDWARE_TOPOLOGY_ALIASES,
    _apply_quant_override,
    _apply_structural_overrides,
    _resolve_hardware,
    _resolve_max_position_embeddings,
    _resolve_model_spec,
    _tier4_router_spec,
    _to_jsonable,
    curated_quant_compatible_with_profile,
    default_work_unit_for_domain,
    ensure_native_mla_draft,
    infer_workload_domain,
    prepare_speculation,
    resolve_checkpoint_quant_map,
    resolve_hardware_sku,
    scope_composed_text_model,
    synthetic_checkpoint_quant_map,
    validate_plane1_executable_model,
)
from mindie_agent.sim.compose.runtime import (
    PIECEWISE_CAPTURE_BASE_KEYS,
    _bind_case_contracts,
    _effective_stack_sp,
    _resolve_stack_plans,
    _sequence_parallel_topology,
    _supports_sequence_parallel,
    apply_arch_weight_nz_policy,
    bind_sku_host_dma_rates,
    capture_keys,
    filter_fp4_norm_quant_domain,
    finalize_compilation_spine,
    needs_activation_quantization,
    register_composed_contracts,
    resolve_case_contracts,
    resolve_moe_route_policy,
    snapshot_kernel_keys,
    stamp_stack_profile_origins,
    summarize_single_spine_metadata,
    sync_case_lowerings_from_plan,
    sync_moe_route_on_runtime,
    va_recommended_config,
)
from mindie_agent.sim.hub.abi_resolver import mqsmla_heads_supported, resolve_abi_registry
from mindie_agent.sim.ir.linear_sharding import EMPTY_LINEAR_SHARDING, LinearShardingPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.case import (
    PROVIDER_DECLARATION_FIELDS,
    SpeculativeAcceptanceSource,
    validate_speculative_acceptance,
)
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    validate_expert_partition,
)
from mindie_agent.sim.schema.hardware import Hardware as Hardware
from mindie_agent.sim.schema.hardware_links import _collective_protocols
from mindie_agent.sim.schema.json_wire import (
    normalize_json_object,
    project_json,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    CacheRegionFormatSpec,
    LayerCacheRegionEntry,
    cache_region_spec_to_legacy_dict,
)
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import (
    ParallelSpec,
    right_padded_sequence_parallel,
)
from mindie_agent.sim.schema.scenario import validate_deployment_mode
from mindie_agent.sim.schema.stack import (
    CAPTURE_MODE_TO_RUNTIME,
    CAPTURE_MODES,
    STACK_HOOKS,
    STACK_TRACKS,
    SpeculativeCompanionPolicy,
    StackRuntimePolicy,
    StackTrack,
    StackValue,
    compute_model_checkpoint_fingerprint,
    stack_runtime_policy,
)

if TYPE_CHECKING:
    from mindie_agent.sim.feature_mechanisms import MechanismContext
    from mindie_agent.sim.hardware_derivation import EfficiencyCurve
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.stack import (
        ResolvedStackOptions,
        RuntimeQuantPlan,
        RuntimeStackAdapter,
        StackLoweringPlan,
        WorkloadDomain,
        WorkUnitKind,
        _AttachCompanion,
        _RecommendConfig,
    )

# Link the compose services at the package boundary so their leaf modules
# have no imports back into composition.
_operator_defaults._peers.bindings = _bindings
_runtime._peers.bindings = _bindings
_runtime._peers.inputs = _inputs
_runtime._peers.decode_case = decode_case


# Compose still hands Python dictionaries to the legacy lowering hooks. Their
# values may contain tuples and either spelling of wire null until publication.
_CaseValue: TypeAlias = "None | JsonNull | bool | int | float | str | Sequence[_CaseValue] | Mapping[str, _CaseValue]"
_CaseRecord: TypeAlias = dict[str, _CaseValue]
_ModelInput: TypeAlias = str | Path | Mapping[str, _CaseValue]
_HardwareInput: TypeAlias = str | Mapping[str, _CaseValue]
_StackInput: TypeAlias = str | Path | Mapping[str, _CaseValue]
_QuantInput: TypeAlias = str | Mapping[str, _CaseValue]
_QuantOverride: TypeAlias = "_QuantInput | QuantSpec"
_Efficiency: TypeAlias = "float | EfficiencyCurve"

_T = TypeVar("_T")


class _Derivation(TypedDict):
    hardware_derivation: Mapping[str, _CaseValue | EfficiencyCurve] | None
    aic_count: int | None
    aiv_count: int | None
    memory_bytes: int | None
    hbm_peak_bytes_per_s: float | None
    hbm_efficiency: _Efficiency | None
    mte2_ceiling_bytes_per_s: float | None
    mte2_efficiency: _Efficiency | None


class _MachineOptions(TypedDict):
    num_devices: int | None
    ranks_per_node: int | None
    topology_preset: str | None
    inter_node_bw_gbps: float | None
    intra_node_bw_gbps: float | None
    intra_package_bw_gbps: float | None
    inter_node_bw_util: float | None
    intra_node_bw_util: float | None
    intra_package_bw_util: float | None
    inter_node_latency_us: float | None
    intra_node_latency_us: float | None
    intra_package_latency_us: float | None
    superpod_size: int | None
    superpod_bw_gbps: float | None
    inter_pod_bw_gbps: float | None
    intra_bw_4p_gbps: float | None
    intra_bw_8p_gbps: float | None


class _ModelOptions(TypedDict):
    quant: _QuantInput | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    max_position_embeddings: int | None
    layers: int | None
    n_routed_experts: int | None
    num_experts_per_tok: int | None
    promote_dense_to_moe: bool
    language_model_only: bool


class _MtpOptions(TypedDict):
    mtp_proposal_tokens: int | None
    mtp_acceptance_length: float | None
    observed_acceptance_length: float | None
    spec_method: str | None
    draft_model: str | None


class _AttachSelectedCompanion(Protocol):
    def __call__(
        self, model: ModelSpec, method: str, *, hw_family: str, tp: int, proposals: int, draft_model: Slot[str],
    ) -> ModelSpec: ...


def _accepts_draft_model(attach: _AttachCompanion) -> TypeGuard[_AttachSelectedCompanion]:
    return "draft_model" in signature(attach).parameters


class _ScenarioOptions(TypedDict):
    prompt_tokens: int | None
    output_tokens: int | None
    concurrency: int | None
    prefix_tokens: int
    arrival_gap_ms: float
    ttft_slo_ms: float | None
    tpot_slo_ms: float | None
    require_scenario: bool
    max_model_len: int | None
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    prefix_cache_key: str


class _PolicyOptions(TypedDict):
    sp: bool | None
    enable_torch_compile: bool | None
    multistream_overlap_shared_expert: Override[bool]
    engram_cpu_offload: bool | None
    enable_shared_expert_dp: bool | None
    enable_flashcomm1: bool | None
    enable_fused_mc2: int | None
    enable_prefill_mc2: bool | None
    enable_force_eplb: bool | None
    enable_mlapo: bool | None
    mix_placement: bool | None


class _RuntimeOptions(TypedDict):
    linear_sharding: LinearShardingPlan
    redundant_experts_per_rank: int
    collective_startup_mode: str | None
    matrix_compute_policy: str
    recover_ssm: bool | None
    prefix_cache_mode: str
    prefix_read_mode: str
    homogeneous_graph_reuse: str
    enable_chunked_prefill: bool
    async_scheduling: bool
    enable_npugraph_ex: bool | None
    pp_layer_partition: Sequence[int] | None
    draft_max_model_len: int | None
    draft_enforce_eager: bool | None
    submission: Mapping[str, bool | float | None] | None


class _CpOptions(TypedDict):
    enable_pcp_o_proj_weight_sharding: bool
    enable_sfa_dcp_sharded_indexer: bool | None
    dcp_q_replicate: bool


class _StackOptions(TypedDict):
    runtime_stack: _StackInput | None
    stack_version: str | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    _stack_phase: str | None
    diffusion_options: Mapping[str, _CaseValue] | None
    sparse_kv_offload: bool | Mapping[str, _CaseValue] | None
    pd_kv_transfer: Mapping[str, _CaseValue] | None
    scoped_tp_config: Mapping[str, _CaseValue] | None
    installed_providers: Sequence[str] | None
    config_package_evidence: Mapping[str, bool] | None


class _ComposeOptions(
    _Derivation, _MachineOptions, _ModelOptions, _MtpOptions, _ScenarioOptions,
    _PolicyOptions, _RuntimeOptions, _CpOptions, _StackOptions,
):
    model: _ModelInput
    hardware: _HardwareInput
    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    pcp: int | None
    dcp: int | None
    allow_synthetic_gqa_draft: bool | None
    block_size: int | None
    graph_capture_mode: str | None
    va_recommended: bool | None
    raw_eager: bool
    moe_comm_mode: str | None
    feature_track: str
    parallel: str | Mapping[str, _CaseValue] | None
    deployment: str | None
    deployment_mode: str | None
    role: str | None
    admission_mode: SimulationAdmissionMode


class FeatureTrackComposeOptions(TypedDict, total=False):
    """Composition options shared by feature track comparisons."""

    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    pcp: int | None
    dcp: int | None
    num_devices: int | None
    ranks_per_node: int | None
    layers: int | None
    quant: _QuantInput | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    topology_preset: str | None
    mtp_proposal_tokens: int | None
    mtp_acceptance_length: float | None
    spec_method: str | None
    parallel: str | Mapping[str, _CaseValue] | None
    prompt_tokens: int | None
    output_tokens: int | None
    ttft_slo_ms: float | None
    tpot_slo_ms: float | None
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    role: str | None
    homogeneous_graph_reuse: str
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    installed_providers: Sequence[str] | None
    config_package_evidence: Mapping[str, bool] | None


class _Domain2Policy(TypedDict):
    mso: Override[bool]
    engram_offload: bool
    enable_shared_expert_dp: bool
    enable_flashcomm1: bool | None
    enable_fused_mc2: int | None
    enable_prefill_mc2: bool | None
    moe_route: JsonObject
    shipping_collective_policy: _CaseValue
    sp: bool
    explicit_sp: bool
    graph_capture_mode: str
    enable_torch_compile: bool
    execution_policy: _CaseRecord


class _StackRuntimeOptions(_RuntimeOptions, _CpOptions):
    spec_method: str | None
    moe_comm_mode: str | None
    max_num_batched_tokens: int


class _StackPolicyOptions(_PolicyOptions):
    graph_capture_mode: str


class _StackPlanResolver(Protocol):
    def __call__(
        self, adapter: RuntimeStackAdapter, model: ModelSpec, hardware: Hardware,
        parallel: ParallelSpec, checkpoint: CheckpointQuantMap, options: ResolvedStackOptions,
        *, role: str, phase: str,
    ) -> tuple[RuntimeQuantPlan, StackLoweringPlan]: ...


class _ApplyOperatorDefaults(Protocol):
    def __call__(
        self, *, model_dict: _CaseRecord, lowerings: _CaseRecord, backend: str, arch: str,
        layer_plans: Sequence[LayerPlan], activation_dtype: str, tp: int, cp: int,
        runtime_metadata: _CaseRecord, structural_v41: bool,
    ) -> list[_CaseRecord]: ...


def _mechanism_context(
    *, model: ModelSpec, sku: str, arch: str, parallel: _CaseRecord,
    caller_explicit: frozenset[str], options: _CaseRecord,
) -> MechanismContext:
    # The legacy constructor accepts the full parallel wire record, including
    # rank tables and linear sharding. Its annotation covers only the axes.
    if TYPE_CHECKING:
        constructor: _MechanismContextConstructor
    else:
        from mindie_agent.sim.feature_mechanisms import MechanismContext as constructor
    return constructor(
        model=model, sku=sku, arch=arch, parallel=parallel, caller_explicit=caller_explicit, options=options,
    )


class _MechanismContextConstructor(Protocol):
    def __call__(
        self, *, model: ModelSpec, sku: str, arch: str, parallel: _CaseRecord,
        caller_explicit: frozenset[str], options: _CaseRecord,
    ) -> MechanismContext: ...


def _record(value: _CaseValue, field: str) -> _CaseRecord:
    if _is_record(value):
        return value
    raise TypeError(f"expected mapping for {field}, got {type(value).__name__}")


def _is_record(value: _CaseValue) -> TypeGuard[_CaseRecord]:
    return isinstance(value, dict)


def _mapping(value: _CaseValue, field: str) -> Mapping[str, _CaseValue]:
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"expected mapping for {field}, got {type(value).__name__}")


def _optional_record(value: _CaseValue, field: str) -> _CaseRecord:
    return dict(_mapping(value, field)) if value else {}


def _integer(value: _CaseValue) -> int:
    if isinstance(value, (str, int, float)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _array(value: _CaseValue, field: str) -> Sequence[_CaseValue]:
    if isinstance(value, Sequence):
        return value
    raise TypeError(f"expected sequence for {field}, got {type(value).__name__}")


def _present_value(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def _json_fields(pairs: tuple[tuple[str, JsonValue], ...]) -> JsonObject:
    return dict(pairs)


def _plain_case_object(value: Mapping[str, _CaseValue]) -> _CaseRecord:
    return {key: _plain_case_value(item) for key, item in value.items()}


def _plain_case_value(value: _CaseValue) -> _CaseValue:
    if value is JsonNull.NULL:
        return None
    if _is_record(value):
        return _plain_case_object(value)
    if _is_list(value):
        return [_plain_case_value(item) for item in value]
    return value


def _is_list(value: _CaseValue) -> TypeGuard[list[_CaseValue]]:
    return isinstance(value, list)


def _json_object(value: JsonValue | None, field: str) -> JsonObject:
    if isinstance(value, dict):
        return value
    raise TypeError(f"expected mapping for {field}, got {type(value).__name__}")


def _text_field(value: _CaseValue, field: str) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"expected string for {field}, got {type(value).__name__}")


def _optional_text(value: _CaseValue, field: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"expected string for {field}, got {type(value).__name__}")


BYTES_PER_GB = 1_000_000_000.0
DEFAULT_RANKS_PER_NODE = 8
DEFAULT_MAX_MODEL_LEN = 32768
MIN_DEFAULT_MAX_SEQS = 16
PD_DECODE_DEFAULT_MAX_SEQS = 256
MIN_DEFAULT_MAX_BATCHED_TOKENS = 8192
PD_DECODE_MIN_BATCHED_TOKENS = 768
DEFAULT_PARALLEL = 1
DEFAULT_PREFIX_TOKENS = 0
DEFAULT_CONCURRENCY = 1
DEFAULT_BLOCK_SIZE = 128
DEFAULT_ARRIVAL_GAP_MS = 0.0
DEFAULT_MTP_TOKENS = 0
DEFAULT_SPECULATIVE_COMPANION_POLICY = SpeculativeCompanionPolicy()
DEFAULT_REDUNDANT_EXPERTS = 0
_PARALLEL_AXES = ("tp", "dp", "ep", "pp", "pcp", "dcp")
_VALID_DEPLOYMENT_ROLES = frozenset({"colocated", "pd_prefill", "pd_decode"})
_CACHE_DTYPE_ALIASES = {"fp8": "fp8_e4m3", "c8": "int8"}
_TOPOLOGY_PRESET_ARCH_PREFIXES = {"a2": "a2_", "a3": "a3_", "a5": "a5_"}


def _resolve_machine_topology_preset(
    sku: str,
    backend: str,
    alias_preset: str,
    hw_raw: Mapping[str, _CaseValue],
    topology_preset: str | None,
    superpod_size: int | None,
) -> str:
    preset = str(topology_preset or alias_preset or hw_raw.get("topology_preset") or "")
    if preset and backend != "ascend":
        raise ModelingError(f"hardware_topology_preset_unsupported:{backend}:{preset}")
    if preset and preset not in ASCEND_TOPOLOGY_PRESETS:
        raise ModelingError(f"ascend_topology_preset_unknown:{preset}")
    arch = _arch_key(sku) if backend == "ascend" else ""
    if preset and arch in _TOPOLOGY_PRESET_ARCH_PREFIXES:
        expected_prefix = _TOPOLOGY_PRESET_ARCH_PREFIXES[arch]
        if not preset.startswith(expected_prefix):
            raise ModelingError(f"ascend_topology_preset_incompatible:{sku}:{preset}")
    resolved_superpod = superpod_size if superpod_size is not None else hw_raw.get("superpod_size")
    if arch == "a2" and resolved_superpod is not None:
        raise ModelingError(f"a2_superpod_unsupported:{sku}:superpod_size={resolved_superpod}")
    return preset


def _materialize_machine(
    hardware: _HardwareInput, *, required_devices: int,
    num_devices: int | None, ranks_per_node: int | None,
    topology_preset: str | None, inter_node_bw_gbps: float | None,
    intra_node_bw_gbps: float | None, intra_package_bw_gbps: float | None,
    inter_node_bw_util: float | None, intra_node_bw_util: float | None,
    intra_package_bw_util: float | None, inter_node_latency_us: float | None,
    intra_node_latency_us: float | None, intra_package_latency_us: float | None,
    superpod_size: int | None, superpod_bw_gbps: float | None,
    inter_pod_bw_gbps: float | None, intra_bw_4p_gbps: float | None,
    intra_bw_8p_gbps: float | None,
) -> tuple[str, str, _CaseRecord]:
    """[Cohesive-Pipeline] Resolve the hardware preset, network, and physical topology."""
    hw_raw = dict(hardware) if not isinstance(hardware, str) else {}
    sku, backend, alias_preset = _resolve_hardware(hardware if isinstance(hardware, str) else normalize_json_object(hardware))
    preset = _resolve_machine_topology_preset(
        sku, backend, alias_preset, hw_raw, topology_preset, superpod_size,
    )
    preset_defaults = ASCEND_TOPOLOGY_PRESETS.get(preset, {})
    resolved_devices = _integer(
        num_devices if num_devices is not None else hw_raw.get("num_devices", required_devices)
    )
    if resolved_devices < required_devices:
        raise ModelingError(f"insufficient_num_devices:{resolved_devices}:required:{required_devices}")
    prof_rpn: _CaseValue = None
    if backend == "ascend":
        profiles: dict[str, _CaseRecord] = _ensure_registered_profiles()
        prof_entry = profiles.get(sku)
        if prof_entry is not None:
            prof_rpn = prof_entry.get("physical_ranks_per_node") or prof_entry.get("ranks_per_node")
    base_rpn = (_integer(prof_rpn) if prof_rpn else default_ranks_per_node(sku)) if backend == "ascend" else DEFAULT_RANKS_PER_NODE
    phys_rpn = _integer(preset_defaults.get("ranks_per_node", base_rpn))
    default_rpn = min(resolved_devices, base_rpn)
    if preset_defaults:
        default_rpn = _integer(preset_defaults.get("ranks_per_node", default_rpn))
    resolved_rpn = _integer(
        ranks_per_node if ranks_per_node is not None else hw_raw.get("ranks_per_node", default_rpn)
    )
    phys_rpn = max(phys_rpn, resolved_rpn)
    network: dict[str, int | float] = {}
    for kind, value in (
        ("inter_node", inter_node_bw_gbps),
        ("intra_node", intra_node_bw_gbps),
        ("intra_package", intra_package_bw_gbps),
    ):
        if value is not None:
            network[f"{kind}_bw_bytes_per_s"] = float(value) * BYTES_PER_GB
    for name, value in (
        ("inter_node_bw_util", inter_node_bw_util), ("intra_node_bw_util", intra_node_bw_util),
        ("intra_package_bw_util", intra_package_bw_util), ("inter_node_latency_us", inter_node_latency_us),
        ("intra_node_latency_us", intra_node_latency_us), ("intra_package_latency_us", intra_package_latency_us),
        ("superpod_size", superpod_size), ("superpod_bw_gbps", superpod_bw_gbps),
        ("inter_pod_bw_gbps", inter_pod_bw_gbps), ("intra_bw_4p_gbps", intra_bw_4p_gbps),
        ("intra_bw_8p_gbps", intra_bw_8p_gbps),
    ):
        if value is not None:
            network[name] = value
    machine_input: _CaseRecord = {
        **hw_raw, **network, "sku": sku,
        "num_devices": resolved_devices,
        "ranks_per_node": resolved_rpn,
        "physical_ranks_per_node": phys_rpn,
        "ranks_per_node_explicit": (
            True if ranks_per_node is not None
            else bool(hw_raw.get("ranks_per_node_explicit", "ranks_per_node" in hw_raw))
        ),
    }
    if preset:
        machine_input["topology_preset"] = preset
    machine: _CaseRecord
    if "device" in machine_input and "links" in machine_input:
        from mindie_agent.sim.schema.hardware_links import Link, apply_network_overrides
        parsed_links = tuple(
            Link.from_mapping(normalize_json_object(link), default_members=range(resolved_devices))
            for link in _array(machine_input["links"], "links")
        )
        parsed_links = apply_network_overrides(parsed_links, network)
        machine = {**machine_input, "links": [link.to_dict() for link in parsed_links]}
    elif backend == "custom":
        from mindie_agent.sim.custom_hardware import (
            build_custom_hardware_machine,
            resolve_custom_hardware_sku,
        )
        custom_sku: Mapping[str, _CaseValue] | None = resolve_custom_hardware_sku(sku)
        custom_spec = custom_sku or {}
        custom_overrides = {
            k: v for k, v in (
                ("ranks_per_node", ranks_per_node), ("inter_node_bw_gbps", inter_node_bw_gbps),
                ("intra_node_bw_gbps", intra_node_bw_gbps), ("intra_package_bw_gbps", intra_package_bw_gbps),
                ("inter_node_bw_util", inter_node_bw_util), ("intra_node_bw_util", intra_node_bw_util),
                ("intra_package_bw_util", intra_package_bw_util), ("inter_node_latency_us", inter_node_latency_us),
                ("intra_node_latency_us", intra_node_latency_us), ("intra_package_latency_us", intra_package_latency_us),
                ("superpod_size", superpod_size), ("superpod_bw_gbps", superpod_bw_gbps),
                ("inter_pod_bw_gbps", inter_pod_bw_gbps), ("intra_bw_4p_gbps", intra_bw_4p_gbps),
                ("intra_bw_8p_gbps", intra_bw_8p_gbps),
            ) if v is not None
        }
        merged_spec = {**custom_spec, **hw_raw, "sku": sku}
        merged_spec.pop("num_devices", None)
        custom_machine: _CaseRecord = build_custom_hardware_machine(
            merged_spec, num_devices=resolved_devices, archetype=None, **custom_overrides,
        )
        machine = custom_machine
    elif sku in DERIVED_ASCEND_SKUS:
        from mindie_agent.sim.hardware_derivation import derive_hardware_sku
        spec = DERIVED_ASCEND_SKUS[sku]
        base_machine = materialize_ascend(normalize_json_object({**machine_input, "sku": spec["base"]}))
        derived_dict = derive_hardware_sku(
            base_machine,
            sku=sku,
            aic_count=spec["aic_count"],
            memory_bytes=spec["memory_bytes"],
        ).to_dict()
        machine = {
            **base_machine,
            **derived_dict,
            "sku": sku,
            "device": deepcopy(_array(derived_dict["devices"], "devices")[0]),
        }
    else:
        machine = dict(materialize_ascend(normalize_json_object(machine_input)))
    if preset:
        machine = {**machine, "topology_preset": preset}
    return sku, backend, machine


_KPOOL_ALLOWED_INDEXER_KV_DTYPES = frozenset({
    "auto", "bf16", "fp8", "fp8_e4m3", "int8",
})


def _canonicalize_cache_dtype(dtype: str | None) -> str | None:
    if dtype is None:
        return None
    norm = str(dtype).strip().lower()
    return _CACHE_DTYPE_ALIASES.get(norm, norm)


def _apply_cache_dtype_overrides(
    model_spec: ModelSpec,
    *,
    kv_cache_dtype: str | None,
    indexer_kv_dtype: str | None,
) -> ModelSpec:
    """Apply and validate KV & indexer cache dtype/scale overrides onto ModelSpec."""
    from dataclasses import replace as _replace

    from mindie_agent.sim.schema.common import dtype_bytes
    from mindie_agent.sim.schema.model_types import QuantSpec

    has_kpool = any(
        int(lp.index_kpool or 1) > 1
        for lp in model_spec.layer_plans
    )
    if kv_cache_dtype is None and indexer_kv_dtype is None:
        if not model_spec.quant.present:
            return model_spec
        cur_kv = _canonicalize_cache_dtype(model_spec.quant.value.kv_dtype) or model_spec.quant.value.kv_dtype
        cur_idx = _canonicalize_cache_dtype(model_spec.quant.value.index_dtype) or model_spec.quant.value.index_dtype
        if has_kpool and cur_idx not in {"bf16", "fp8", "fp8_e4m3", "int8"}:
            raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{cur_idx}")
        cur_scale = model_spec.quant.value.index_scale_dtype
        if has_kpool and cur_idx in {"fp8", "fp8_e4m3"} and str(cur_scale or "") in {"", "none"}:
            cur_scale = "fp32"
        elif has_kpool and cur_idx == "int8" and str(cur_scale or "") in {"", "none"}:
            cur_scale = "fp16"
        if (cur_kv != model_spec.quant.value.kv_dtype
                or cur_idx != model_spec.quant.value.index_dtype
                or cur_scale != model_spec.quant.value.index_scale_dtype
                or str(model_spec.kv_dtype) != str(cur_kv)):
            return _replace(
                model_spec,
                kv_dtype=str(cur_kv),
                quant=Slot.of(_replace(
                    model_spec.quant.value, kv_dtype=cur_kv,
                    index_dtype=cur_idx, index_scale_dtype=cur_scale,
                )),
            )
        return model_spec

    kv_raw = _canonicalize_cache_dtype(kv_cache_dtype)
    idx_raw = _canonicalize_cache_dtype(indexer_kv_dtype)
    if has_kpool and idx_raw is not None and idx_raw not in _KPOOL_ALLOWED_INDEXER_KV_DTYPES:
        raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{idx_raw}")

    quant = _present_value(model_spec.quant)
    act = model_spec.activation_dtype
    if not act:
        raise ModelingError("cache_dtype_requires_model_activation_dtype")
    if quant is None:
        quant = QuantSpec(
            name=act, weight_format=act, activation_format=act,
            expert_weight_format=act, kv_dtype=act, index_dtype=act,
            index_scale_dtype="none", native_format=act,
        )

    resolved_kv = (_canonicalize_cache_dtype(quant.kv_dtype) or act) if not kv_raw or kv_raw == "auto" else kv_raw
    if idx_raw == "auto" and has_kpool:
        # Upstream ``glm5next/attention.py:115``: ``auto`` selects BF16 (no scales).
        resolved_idx = "bf16"
    elif not idx_raw or idx_raw == "auto":
        resolved_idx = _canonicalize_cache_dtype(quant.index_dtype) or act
    else:
        resolved_idx = idx_raw
    if has_kpool and str(resolved_idx).strip().lower() not in {"bf16", "fp8", "fp8_e4m3", "int8"}:
        raise ModelingError(f"kpool_indexer_kv_dtype_unsupported:{resolved_idx}")
    if kv_raw not in {None, "", "auto", "turboquant_4bit_nc"}:
        dtype_bytes(resolved_kv)
    if idx_raw not in {None, "", "auto"}:
        dtype_bytes(resolved_idx)

    resolved_scale = quant.index_scale_dtype
    if idx_raw in {"fp8", "fp8_e4m3"} and (
        _canonicalize_cache_dtype(quant.index_dtype) not in {"fp8", "fp8_e4m3"}
        or resolved_scale in {"", "none"}
    ):
        # vLLM Ascend's C8 FP8 index cache stores DynamicQuant's FP32 scales.
        resolved_scale = "fp32"
    if has_kpool:
        idx_norm = str(resolved_idx).strip().lower()
        if idx_norm in {"fp8", "fp8_e4m3"}:
            # Upstream ``glm5next/kv_cache.py:117`` & ``indexer_kpool.py:1039``:
            # GLM KPool FP8 cache requires one FP32 per-pool scale.
            resolved_scale = "fp32"
        elif idx_norm == "int8":
            # Upstream ``indexer_kpool.py`` & silicon ``PoolKeyIndexer`` INT8 mode:
            # per-vector FP16 descale plane alongside INT8 pooled keys.
            resolved_scale = "fp16"
        elif idx_norm == "bf16":
            resolved_scale = "none"

    updated = _replace(
        quant,
        kv_dtype=resolved_kv,
        index_dtype=resolved_idx,
        index_scale_dtype=resolved_scale,
    )
    if resolved_kv != "turboquant_4bit_nc":
        return _replace(model_spec, quant=Slot.of(updated), kv_dtype=str(updated.kv_dtype))
    by_layer: dict[int, dict[str, CacheRegionFormatSpec]] = {
        entry.layer_index: {reg.region_key: reg for reg in entry.regions}
        for entry in model_spec.cache_policy.layer_cache_representations
    }
    for plan in model_spec.layer_plans:
        if plan.attention != "mla":
            continue
        layer_map = by_layer.setdefault(plan.index, {})
        suffix_elems = 0 if plan.mla_variant == "latent_mqa" else plan.qk_rope_head_dim
        for key in ("mla_kv", "window", "compressed_kv"):
            layer_map[key] = CacheRegionFormatSpec(
                region_key=key,
                dtype="uint8",
                packed_elements=2,
                group_size=plan.kv_lora_rank,
                scale_dtype="fp16",
                suffix_elements=suffix_elems,
            )
    updated_entries = tuple(
        LayerCacheRegionEntry(
            layer_index=idx,
            regions=tuple(by_layer[idx][key] for key in sorted(by_layer[idx])),
        )
        for idx in sorted(by_layer)
    )
    updated_policy = _replace(model_spec.cache_policy, layer_cache_representations=updated_entries)
    return _replace(
        model_spec,
        quant=Slot.of(updated),
        kv_dtype=str(updated.kv_dtype),
        cache_policy=updated_policy,
    )


def _apply_cp_flags(
    runtime_meta: _CaseRecord,
    *,
    model_spec: ModelSpec,
    parallel_dict: Mapping[str, _CaseValue],
    enable_pcp_o_proj_weight_sharding: bool,
    enable_sfa_dcp_sharded_indexer: bool | None,
    dcp_q_replicate: bool,
) -> None:
    """Attach context-parallel flags and non-blocking KV-replication metadata."""
    from mindie_agent.sim.catalog.context_parallel import kv_cache_replication_info

    if enable_pcp_o_proj_weight_sharding:
        runtime_meta["enable_pcp_o_proj_weight_sharding"] = True
    if enable_sfa_dcp_sharded_indexer is not None:
        runtime_meta["enable_sfa_dcp_sharded_indexer"] = bool(enable_sfa_dcp_sharded_indexer)
    if dcp_q_replicate:
        runtime_meta["dcp_q_replicate"] = True
    p_spec = ParallelSpec.from_mapping(normalize_json_object(parallel_dict))
    kv_rep = kv_cache_replication_info(model_spec, p_spec)
    runtime_meta["kv_cache_replicated_tp"] = bool(kv_rep["kv_cache_replicated_tp"])
    runtime_meta["kv_cache_replication_factor"] = _integer(kv_rep["kv_cache_replication_factor"])
    runtime_meta["canonical_kv_sharding"] = str(kv_rep["canonical_kv_sharding"])


def _missing_scenario_error(fields: Sequence[str]) -> ModelingError:
    return ModelingError(
        "missing_required_scenario_fields:" + ",".join(fields) + " — specify explicitly or ask the user"
    )


def _resolve_parallel_axes(
    *,
    tp: int | None,
    dp: int | None,
    ep: int | None,
    pp: int | None,
    pcp: int | None,
    dcp: int | None,
    parallel: str | Mapping[str, _CaseValue] | None,
    deployment: str | None,
    role: str | None = None,
    num_devices: int | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
) -> tuple[dict[str, int], bool]:
    """Resolve explicit parallel axes or detect Domain-3 auto-optimal search."""
    if deployment is not None:
        validate_deployment_mode(deployment)
    eff_dep_raw = deployment if deployment is not None else role
    is_pd_prefill = bool(
        eff_dep_raw is not None and str(eff_dep_raw).strip().lower() == "pd_prefill"
    )
    raw_axes: dict[str, int | None] = {
        "tp": tp, "dp": dp, "ep": ep, "pp": pp, "pcp": pcp, "dcp": dcp,
    }
    parallel_mode: str | None = None
    if isinstance(parallel, Mapping):
        allowed_keys = set(_PARALLEL_AXES) | {"cp"}
        unknown_keys = sorted(str(k) for k in parallel if str(k) not in allowed_keys)
        if unknown_keys:
            raise ModelingError(f"unknown_parallel_axis:{','.join(unknown_keys)}")
        for axis in _PARALLEL_AXES:
            if axis in parallel and raw_axes[axis] is None:
                raw_axes[axis] = _integer(parallel[axis])
        if "cp" in parallel and raw_axes["dcp"] is None:
            raw_axes["dcp"] = _integer(parallel["cp"])
    elif parallel is not None:
        parallel_mode = str(parallel).strip().lower()
        if parallel_mode not in {"auto", "fixed"}:
            raise ModelingError(f"invalid_parallel_mode:{parallel}")

    for name, val in raw_axes.items():
        if val is not None and int(val) <= 0:
            raise ModelingError(f"invalid_parallel_dimension:{name}={val}")

    any_pinned = any(v is not None for v in raw_axes.values())
    has_sla_budget = (ttft_slo_ms is not None) if is_pd_prefill else (tpot_slo_ms is not None)
    has_full_serving_budget = (
        num_devices is not None
        and prompt_tokens is not None
        and output_tokens is not None
        and has_sla_budget
    )
    auto_mode = (
        parallel_mode == "auto"
        or (parallel_mode is None and not any_pinned and has_full_serving_budget)
    )
    if auto_mode:
        sla_field = ("ttft_slo_ms", ttft_slo_ms) if is_pd_prefill else ("tpot_slo_ms", tpot_slo_ms)
        missing = [
            name for name, val in (
                ("num_devices", num_devices),
                ("prompt_tokens", prompt_tokens),
                ("output_tokens", output_tokens),
                sla_field,
            ) if val is None
        ]
        if missing:
            raise _missing_scenario_error(missing)
        pinned = {k: int(v) for k, v in raw_axes.items() if v is not None}
        return pinned, True

    resolved = {k: int(v if v is not None else DEFAULT_PARALLEL) for k, v in raw_axes.items()}
    ep_v, dp_v, tp_v, pcp_v = resolved["ep"], resolved["dp"], resolved["tp"], resolved["pcp"]
    if not (ep_v == 1 or (dp_v * tp_v * pcp_v) % ep_v == 0 or ep_v == dp_v * tp_v):
        raise ModelingError(f"invalid_ep_partition:ep={ep_v},dp={dp_v},tp={tp_v}")
    return resolved, False


def _resolve_scenario_and_slo(
    *,
    prompt_tokens: int | None,
    output_tokens: int | None,
    concurrency: int | None,
    prefix_tokens: int,
    arrival_gap_ms: float,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    require_scenario: bool,
    model_limit: int,
    max_model_len: int | None,
    mtp_tokens: int,
    max_num_seqs: int | None,
    max_num_batched_tokens: int | None,
    prefix_cache_key: str,
    role: str | None = None,
) -> tuple[list[_CaseRecord], dict[str, float], int, int, int, bool]:
    """Validate Domain-1 scenario & SLO inputs without guessing prompt/output/SLA."""
    if ttft_slo_ms is not None and float(ttft_slo_ms) <= 0.0:
        raise ModelingError(f"invalid_ttft_slo_ms:{ttft_slo_ms}")
    if tpot_slo_ms is not None and float(tpot_slo_ms) <= 0.0:
        raise ModelingError(f"invalid_tpot_slo_ms:{tpot_slo_ms}")
    if require_scenario:
        missing = [
            name for name, val in (
                ("prompt_tokens", prompt_tokens),
                ("output_tokens", output_tokens),
            ) if val is None
        ]
        if missing:
            raise _missing_scenario_error(missing)
    if (prompt_tokens is None) != (output_tokens is None):
        raise _missing_scenario_error(
            ("prompt_tokens",) if prompt_tokens is None else ("output_tokens",)
        )
    if prompt_tokens is None and int(prefix_tokens) > 0:
        raise _missing_scenario_error(("prompt_tokens", "output_tokens"))

    scenario_declared = prompt_tokens is not None and output_tokens is not None
    eff_conc = int(concurrency) if concurrency is not None else DEFAULT_CONCURRENCY
    if eff_conc <= 0:
        raise ModelingError("invalid_workload_dimensions")
    if prompt_tokens is not None and output_tokens is not None:
        eff_prompt, eff_output = int(prompt_tokens), int(output_tokens)
        if eff_prompt <= 0 or eff_output <= 0:
            raise ModelingError("invalid_workload_dimensions")
        if int(prefix_tokens) < 0 or int(prefix_tokens) > eff_prompt:
            raise ModelingError("invalid_prefix_tokens")
    else:
        eff_prompt, eff_output = 1, 1

    required_len = eff_prompt + eff_output
    if model_limit > 0 and required_len > model_limit and (
        max_model_len is None or int(max_model_len) <= model_limit
    ):
        raise ModelingError(
            f"workload_exceeds_model_max_position_embeddings:{required_len}>{model_limit}"
        )
    if max_model_len is not None:
        if int(max_model_len) < required_len:
            raise ModelingError(
                f"max_model_len_smaller_than_workload:{max_model_len}<{required_len}"
            )
        resolved_max_model_len = int(max_model_len)
    else:
        resolved_max_model_len = max(DEFAULT_MAX_MODEL_LEN, required_len)

    verify_width = 1 + max(0, mtp_tokens)
    default_max_seqs = (
        PD_DECODE_DEFAULT_MAX_SEQS if role == "pd_decode" else MIN_DEFAULT_MAX_SEQS
    )
    resolved_max_seqs = (
        int(max_num_seqs) if max_num_seqs is not None else max(eff_conc, default_max_seqs)
    )
    if max_num_batched_tokens is not None:
        resolved_max_batched = int(max_num_batched_tokens)
    elif role == "pd_decode":
        # Decode instances never batch full prompt_tokens * concurrency; size by
        # decode verification rows so 128K-context PD decode does not OOM HBM.
        resolved_max_batched = max(
            resolved_max_seqs * verify_width,
            PD_DECODE_MIN_BATCHED_TOKENS,
        )
    else:
        resolved_max_batched = max(eff_prompt * eff_conc, MIN_DEFAULT_MAX_BATCHED_TOKENS)
    requests: list[_CaseRecord] = [
        {
            "id": ("__structure_probe__" if not scenario_declared and concurrency is None
                   else f"req-{idx}"),
            "arrival_ms": float(idx * float(arrival_gap_ms)),
            "prompt_tokens": eff_prompt,
            "output_tokens": eff_output,
            "prefix_tokens": int(prefix_tokens) if scenario_declared else 0,
            "prefix_cache_key": str(prefix_cache_key),
        }
        for idx in range(eff_conc)
    ]
    slo_dict: dict[str, float] = {}
    if ttft_slo_ms is not None:
        slo_dict["ttft_ms"] = float(ttft_slo_ms)
    if tpot_slo_ms is not None:
        slo_dict["tpot_ms"] = float(tpot_slo_ms)
    return (
        requests, slo_dict, resolved_max_model_len,
        resolved_max_seqs, resolved_max_batched, scenario_declared,
    )


def _resolve_bool_feature(
    *,
    raw_eager: bool,
    explicit: bool | None,
    excluded: bool = False,
    profile_on: bool = False,
    structural_on: bool = False,
    profile_source: str = "profile",
) -> tuple[bool, str]:
    """Resolve one opt-out Domain-2 boolean feature with explicit provenance."""
    if raw_eager:
        return False, "raw_eager"
    if explicit is not None:
        return bool(explicit), "explicit"
    if excluded:
        return False, "excluded"
    if profile_on:
        return True, profile_source
    if structural_on:
        return True, "structural"
    return False, "default"


def _model_mla_prolog_eligible(
    model_spec: ModelSpec,
    *,
    arch: str,
    pcp: int,
    enable_mlapo: bool = False,
    role: str | None = None,
    is_strided_kv_cache: bool | None = None,
    runtime_policy: StackRuntimePolicy | None = None,
) -> bool:
    """Use the stack's sealed-ABI MLA caller selection for shipping policy."""
    preprocess_mode = (runtime_policy or stack_runtime_policy()).mla_preprocess_mode
    if not arch or not preprocess_mode.present:
        return False
    layers = tuple(
        plan for plan in model_spec.layer_plans
        if plan.attention == "mla" and plan.q_lora_rank > 0 and plan.mla_variant != "latent_mqa"
    )
    if not layers:
        return False
    act_dtype = model_spec.activation_dtype.lower()
    quant = _present_value(model_spec.quant)
    weight_quant = (quant.weight_format if quant is not None else model_spec.weight_dtype).lower() or act_dtype
    int8_kv = quant is not None and quant.kv_dtype.lower() == "int8"
    kv_tag = model_spec.cache_policy.kv_cache_tag.strip().lower()
    fa_quant = int8_kv and ("faquant" in kv_tag or "fakquant" in kv_tag)
    options: JsonObject = {"mlapo": enable_mlapo, "role": str(role or "").strip().lower()}
    registry = resolve_abi_registry()
    arch = arch.strip().upper()
    for plan in layers:
        strided = (is_strided_kv_cache if is_strided_kv_cache is not None
                   else plan.cache_kind == "dense" and not fa_quant)
        mode = preprocess_mode.value(
            plan, hw=arch, phase="decode", num_tokens=1, pcp=pcp,
            eff_opts=options, sparse=bool(plan.indexer), strided=strided,
            act_dtype=act_dtype, weight_quant=weight_quant, is_w4a8=(weight_quant == "int4"),
            is_int8_kv=int8_kv, has_kv_scale=(int8_kv if plan.indexer else fa_quant),
            input_size=model_spec.hidden_size, registry=registry,
        )
        if mode not in {"prolog_v3", "prolog_v3_learned_rope_tail", "mlapo"}:
            return False
    return True


def _resolve_shipping_mlapo_and_collective(
    *,
    production: bool,
    arch: str,
    model_spec: ModelSpec,
    prof: Mapping[str, _CaseValue],
    exclude_set: frozenset[str],
    norm_role: str | None,
    pcp: int,
    runtime_policy: StackRuntimePolicy,
    enable_mlapo: bool | None = None,
) -> tuple[bool, _CaseValue]:
    """Resolve shipping MLAPO eligibility via canonical M1 predicate & structural collective policy."""
    collective = runtime_policy.collective_policy
    mlapo_active = bool(
        production
        and arch
        and "mla_prolog_fusion" not in exclude_set
        and norm_role != "pd_prefill"
        and int(pcp) == 1
        and (enable_mlapo if enable_mlapo is not None else prof.get("mla_prolog_enabled") is not False)
        and _model_mla_prolog_eligible(
            model_spec, arch=arch, pcp=int(pcp),
            enable_mlapo=True if enable_mlapo is None else bool(enable_mlapo),
            role=norm_role, runtime_policy=runtime_policy,
        )
    )
    collective_policy = (
        deepcopy(prof["shipping_collective_policy"])
        if prof.get("shipping_collective_policy")
        else _present_value(collective.value(
            arch, role=Slot.of(norm_role) if norm_role is not None else Slot(), model=Slot.of(model_spec),
        ))
        if production and arch and collective.present
        else None
    )
    return mlapo_active, collective_policy


def _resolve_domain2_moe_route(
    model_spec: ModelSpec, axes: Mapping[str, int], *, arch: str, production: bool,
    raw_eager: bool, allow_shipping_workarounds: bool, excluded: bool, enable_fused_mc2: int | None,
    prof_fused_mc2: _CaseValue, resolved_mso: bool, mso_src: str, resolved_se_dp: bool,
) -> tuple[int | None, bool, str, dict[str, JsonValue]]:
    use_prof_fused_mc2 = (
        production and prof_fused_mc2 is not None
        and (allow_shipping_workarounds or _integer(prof_fused_mc2) != 0)
    )
    resolved_fused_mc2 = (
        None if raw_eager else
        int(enable_fused_mc2) if enable_fused_mc2 is not None else
        None if excluded else
        _integer(prof_fused_mc2) if use_prof_fused_mc2 else None
    )
    # Hardware eligibility is shared by A3 and A5. The catalog still owns
    # model-specific shared-expert and multi-stream constraints.
    route_arch = "" if arch in {"a3", "a5"} else arch
    eligible_mc2 = axes["ep"] > 1 and (
        model_spec.num_experts > 0 or any(layer.ffn == "moe" for layer in model_spec.layer_plans)
    )
    moe_route = resolve_moe_route_policy(
        arch=route_arch,
        model=model_spec,
        requested_fused_mc2=Slot.of(resolved_fused_mc2) if resolved_fused_mc2 is not None else EMPTY_SLOT,
        requested_mso=resolved_mso,
        tp=axes["tp"],
        enable_shared_expert_dp=resolved_se_dp,
        strict_level3=(not raw_eager and enable_fused_mc2 == 3),
    )
    if resolved_fused_mc2 and resolved_fused_mc2 > 0 and not eligible_mc2:
        moe_route["effective_enable_fused_mc2"] = 0
        moe_route["megamoe_shared_expert_fusion"] = False
        moe_route["shared_fusion_disabled_reason"] = "fused_mc2_requires_moe_and_ep_gt_1"
    effective_fused_mc2 = moe_route["effective_enable_fused_mc2"]
    resolved_fused_mc2 = effective_fused_mc2 if isinstance(effective_fused_mc2, int) else None
    if moe_route["mutex_disabled_mso"]:
        resolved_mso, mso_src = False, "disabled_by_fused_mc2_mutex"
    else:
        resolved_mso = bool(moe_route["effective_multistream_overlap_shared_expert"])
    return resolved_fused_mc2, resolved_mso, mso_src, moe_route


def _resolve_structural_sp_override(
    model_spec: ModelSpec,
    axes: Mapping[str, int],
    *,
    raw_eager: bool,
    sp: bool | None,
    enable_flashcomm1: bool | None,
    exclude_set: frozenset[str],
) -> bool | None:
    """Resolve effective explicit SP flag including FlashComm1 dense/PP and standalone Gemma MoE overrides."""
    eff_sp = enable_flashcomm1 if sp is None else sp
    if axes["tp"] == 1 and enable_flashcomm1:
        return False
    if raw_eager or axes["tp"] <= 1:
        return eff_sp
    has_moe = any(plan.ffn == "moe" for plan in model_spec.layer_plans)
    has_gdn = any(plan.attention == "gdn" for plan in model_spec.layer_plans)
    if enable_flashcomm1 is True:
        if axes["ep"] == 1 and not has_moe and axes["pp"] == 1 and has_gdn:
            return True
        if axes["ep"] > 1 and axes["pp"] > 1 and has_moe:
            from mindie_agent.sim.catalog.expert_slots import flashcomm1_pipeline_supported
            kda_hc = any(plan.attention == "kda" and plan.hc_mult > 1 for plan in model_spec.layer_plans)
            if flashcomm1_pipeline_supported(axes["pp"], True, kda_with_hyper_connections=kda_hc):
                return True
    raw_norm = _json_fields(model_spec.catalog_facts).get("normalization")
    norm_facts = _json_object(raw_norm, "normalization") if isinstance(raw_norm, dict) else {}
    if (
        axes["ep"] > 1
        and axes["pp"] == 1
        and has_moe
        and bool(norm_facts.get("standalone_gemma_rmsnorm"))
        and "sequence_parallel" not in exclude_set
    ):
        return True
    if (
        axes["ep"] > 1
        and axes["pp"] == 1
        and any(plan.residual_block_size > 0 and plan.attention == "kda" for plan in model_spec.layer_plans)
        and not any(plan.indexer for plan in model_spec.layer_plans)
        and "sequence_parallel" not in exclude_set
    ):
        return True
    return eff_sp


def _resolve_domain2_policy(
    *,
    sku: str,
    hardware_backend: str,
    production: bool,
    va_recommended: bool | None,
    raw_eager: bool,
    va_profile: Mapping[str, _CaseValue] | None,
    model_spec: ModelSpec,
    axes: Mapping[str, int],
    sp: bool | None,
    graph_capture_mode: str | None,
    enable_torch_compile: bool | None,
    multistream_overlap_shared_expert: Override[bool],
    engram_cpu_offload: bool | None,
    enable_shared_expert_dp: bool | None,
    enable_flashcomm1: bool | None,
    enable_fused_mc2: int | None, enable_prefill_mc2: bool | None,
    enable_mlapo: bool | None = None, mix_placement: bool | None = None,
    mtp_tokens: int, mtp_source: str, exclude_set: frozenset[str], notes: list[_CaseRecord],
    runtime_policy: StackRuntimePolicy | None = None, canonical_track: str = "shipping",
    norm_role: str | None = None,
) -> _Domain2Policy:
    """Resolve Domain-2 model-intrinsic offload & production stack features (opt-out only)."""
    runtime_policy = runtime_policy or stack_runtime_policy()
    prof = va_profile or {}
    prof_flags = _optional_record(prof.get("tutorial_flags"), "tutorial_flags")
    arch = _arch_key(sku) if hardware_backend == "ascend" else ""
    explicit_sp_flag = (sp is not None) or (enable_flashcomm1 is not None)
    eff_sp = _resolve_structural_sp_override(
        model_spec, axes, raw_eager=raw_eager, sp=sp,
        enable_flashcomm1=enable_flashcomm1, exclude_set=exclude_set,
    )
    architectural_sp = (
        raw_eager and axes["pcp"] > 1 and axes["tp"] > 1
        and any(plan.attention == "kda" for plan in model_spec.layer_plans)
    )

    resolved_mso, mso_src = _resolve_bool_feature(
        raw_eager=raw_eager,
        explicit=multistream_overlap_shared_expert.value if multistream_overlap_shared_expert.specified else None,
        excluded="shared_expert_multistream_overlap" in exclude_set,
        profile_on=bool(production and axes["ep"] > 1 and prof.get("multistream_overlap_shared_expert", False) and not mix_placement),
    )
    resolved_engram, engram_src = _resolve_bool_feature(
        raw_eager=raw_eager, explicit=engram_cpu_offload,
        profile_on=bool(production and prof.get("engram_cpu_offload", False)),
        structural_on=bool(production and model_spec.engram.present),
    )
    resolved_se_dp, se_dp_src = _resolve_bool_feature(
        raw_eager=raw_eager, explicit=enable_shared_expert_dp,
        profile_on=bool(production and prof_flags.get("enable_shared_expert_dp")),
    )
    resolved_flashcomm1 = (
        None if raw_eager else
        bool(enable_flashcomm1) if enable_flashcomm1 is not None else
        None if "sequence_parallel" in exclude_set else
        bool(prof_flags["enable_flashcomm1"]) if (production and "enable_flashcomm1" in prof_flags) else None
    )
    resolved_fused_mc2, resolved_mso, mso_src, moe_route = _resolve_domain2_moe_route(
        model_spec, axes, arch=arch, production=production, raw_eager=raw_eager,
        allow_shipping_workarounds=canonical_track in {"shipping", "proposed"},
        excluded="cann_megamoe_fusion" in exclude_set, enable_fused_mc2=enable_fused_mc2,
        prof_fused_mc2=prof_flags.get("enable_fused_mc2"), resolved_mso=resolved_mso,
        mso_src=mso_src, resolved_se_dp=resolved_se_dp,
    )
    resolved_prefill_mc2 = (
        None if raw_eager else
        bool(enable_prefill_mc2) if enable_prefill_mc2 is not None else
        bool(prof_flags["enable_prefill_mc2"]) if (production and "enable_prefill_mc2" in prof_flags) else None
    )
    sp_profile_on = (
        bool(_supports_sequence_parallel(
            model_spec, va_profile,
            tp=axes["tp"], ep=axes["ep"], pp=axes["pp"], pcp=axes["pcp"], notes=notes,
        ))
        if (not raw_eager and eff_sp is None and "sequence_parallel" not in exclude_set
            and production and va_profile is not None)
        else False
    )
    resolved_sp, sp_src = _resolve_bool_feature(
        raw_eager=raw_eager and eff_sp is None and not architectural_sp, explicit=eff_sp,
        excluded="sequence_parallel" in exclude_set,
        profile_on=sp_profile_on, profile_source="production", structural_on=architectural_sp,
    )
    documented_capture = prof.get("graph_capture_mode")
    resolved_capture, cap_src = (
        ("none", "raw_eager") if raw_eager else
        (str(graph_capture_mode), "explicit") if graph_capture_mode is not None else
        ("none", "excluded") if "aclgraph_decode_capture" in exclude_set else
        (str(documented_capture), "profile") if (production and documented_capture in {"full", "piecewise", "none"}) else
        ("full", "production_default") if production else
        ("none", "none")
    )

    supports_compile = bool(_json_fields(model_spec.catalog_facts).get("supports_torch_compile", True))
    initial_compile = (
        False if raw_eager else
        bool(enable_torch_compile) if enable_torch_compile is not None else supports_compile
    )
    tutorial_applied = {
        k: v for k, v in (
            ("enable_shared_expert_dp", resolved_se_dp or None),
            ("enable_flashcomm1", resolved_flashcomm1),
            ("enable_fused_mc2", resolved_fused_mc2),
            ("enable_prefill_mc2", resolved_prefill_mc2),
        ) if v is not None
    }
    mlapo_active, collective_policy = _resolve_shipping_mlapo_and_collective(
        production=production, arch=arch, model_spec=model_spec, prof=prof,
        exclude_set=exclude_set, norm_role=norm_role,
        pcp=int(axes.get("pcp", 1)), runtime_policy=runtime_policy,
        enable_mlapo=enable_mlapo,
    )
    policy: _CaseRecord = {
        "backend": hardware_backend, "production": bool(production),
        "va_recommended": va_recommended, "raw_eager": bool(raw_eager),
        "automatic_optional_fusions": bool(not raw_eager and va_recommended is not False),
        "sp": bool(resolved_sp), "sp_source": sp_src,
        "graph_capture_mode": str(resolved_capture), "capture_source": cap_src,
        "enable_torch_compile": initial_compile,
        "engram_cpu_offload": bool(resolved_engram), "engram_cpu_offload_source": engram_src,
        "multistream_overlap_shared_expert": bool(resolved_mso), "mso_source": mso_src,
        "enable_shared_expert_dp": bool(resolved_se_dp), "enable_shared_expert_dp_source": se_dp_src,
        "mlapo": mlapo_active,
        "moe_route": moe_route,
        **({"shipping_collective_policy": collective_policy} if collective_policy else {}),
        "tutorial_flags_applied": tutorial_applied,
        "mtp_proposal_tokens": int(mtp_tokens), "mtp_source": str(mtp_source),
        "recommended_mtp_proposal_tokens": _integer(prof.get("mtp_proposal_tokens", 0) or 0),
        "profile": str(prof.get("model", "")) if va_profile else "",
        "priority": "raw_eager > explicit caller > exclude_optimizations > documented profile > structural defaults",
    }
    publish_mso = (
        resolved_mso or multistream_overlap_shared_expert == Override.of(False)
        or "shared_expert_multistream_overlap" in exclude_set or bool(mix_placement)
    )
    return {
        "mso": Override.of(resolved_mso) if publish_mso else Override(), "engram_offload": resolved_engram,
        "enable_shared_expert_dp": resolved_se_dp,
        "enable_flashcomm1": resolved_flashcomm1, "enable_fused_mc2": resolved_fused_mc2,
        "enable_prefill_mc2": resolved_prefill_mc2,
        "moe_route": moe_route, "shipping_collective_policy": collective_policy,
        "sp": resolved_sp, "explicit_sp": explicit_sp_flag,
        "graph_capture_mode": resolved_capture, "enable_torch_compile": initial_compile,
        "execution_policy": policy,
    }


def _apply_va_profile_lowerings(
    runtime_dict: _CaseRecord,
    runtime_meta: _CaseRecord,
    *,
    model_spec: ModelSpec,
    va_profile: Mapping[str, _CaseValue],
    sku: str,
    excluded_selectors: frozenset[str],
    excluded_passes: frozenset[str],
    notes: list[_CaseRecord],
    machine: Mapping[str, _CaseValue] | None = None,
) -> None:
    """Attach documented vLLM-Ascend profile compilation config, env, and lowerings."""
    runtime_meta["va_recommended"] = True
    runtime_meta["va_profile"] = deepcopy(dict(va_profile))
    compilation = va_profile.get("compilation_config")
    if (isinstance(compilation, dict)
            and any(mode == "full" and label == compilation.get("cudagraph_mode")
                    for mode, label in CAPTURE_MODE_TO_RUNTIME.values())
            and str(runtime_dict.get("graph_capture_mode")) == "full"):
        runtime_dict["compilation_config"] = deepcopy(compilation)
    all2all = va_profile.get("all2all_backend")
    if isinstance(all2all, str) and all2all:
        runtime_dict["all2all_backend"] = all2all
    runtime_meta["va_env"] = dict(_mapping(va_profile["env"], "env"))
    if va_profile.get("shipping_collective_policy"):
        runtime_meta["shipping_collective_policy"] = deepcopy(va_profile["shipping_collective_policy"])
    runtime_meta["va_recommended_mtp_proposal_tokens"] = _integer(va_profile["mtp_proposal_tokens"])
    raw_norm = _json_fields(model_spec.catalog_facts).get("normalization")
    norm_facts = _json_object(raw_norm, "normalization") if isinstance(raw_norm, dict) else {}
    has_unit_offset = ("norm_weight_offset" in norm_facts and bool(norm_facts["norm_weight_offset"])) or any(
        bool(plan.norm_unit_offset) for plan in model_spec.layer_plans
    )
    passes: tuple[str, ...] = ()
    if needs_activation_quantization(model_spec):
        passes = (
            ("activation_quantization",) if has_unit_offset
            else ("activation_quantization", "norm_quant")
        )
        runtime_dict["lowering_passes"] = list(passes)
    if excluded_passes:
        passes = tuple(name for name in passes if name not in excluded_passes)
        if passes:
            runtime_dict["lowering_passes"] = list(passes)
        else:
            runtime_dict.pop("lowering_passes", None)
    if (
        model_spec.activation_dtype == "bf16"
        and not has_unit_offset
        and "add_rmsnorm" not in excluded_selectors
        and "residual_norm" not in excluded_passes
        and "residual_norm" not in passes
    ):
        passes = (*passes, "residual_norm")
        runtime_dict["lowering_passes"] = list(passes)
    del sku, notes, machine
    # JSON wire input for Software.from_mapping.
    runtime_dict["metadata"] = runtime_meta


def _finalize_stack_runtime_policy(
    runtime_dict: _CaseRecord,
    *,
    ascend_backend: bool,
    raw_eager: bool,
    va_recommended: bool | None,
    mechanism_track_active: bool,
    tutorial_flags: dict[str, bool | int],
    sku: str,
    model_spec: ModelSpec,
    axes: Mapping[str, int],
    norm_role: str | None,
    prior_kernels: Mapping[str, set[str]],
    stack_id: str,
    shipping_collective_policy: Mapping[str, _CaseValue] | None = None,
    enable_mlapo: bool | None = None,
) -> None:
    """Enforce MoE/weight-NZ/collective invariants, finalize compilation spine, and sync policy."""
    resolved_collective: _CaseValue | None = (
        deepcopy(dict(shipping_collective_policy)) if shipping_collective_policy else None
    )
    synced_route: JsonObject = {}
    if ascend_backend and not raw_eager:
        arch = _arch_key(sku)
        # JSON wire input for Software.from_mapping (shared with compose/runtime.py and feature_mechanisms.py).
        runtime_meta = _optional_record(runtime_dict.get("metadata"), "metadata")
        if va_recommended is not False or mechanism_track_active:
            apply_arch_weight_nz_policy(tutorial_flags, arch=arch, model_spec=model_spec, stack_id=stack_id)
            if tutorial_flags:
                runtime_meta["stack_extra_config"] = tutorial_flags
            collective = stack_runtime_policy(stack_id).collective_policy
            if collective.present and resolved_collective is None:
                resolved_collective = _present_value(collective.value(
                    arch, role=Slot.of(norm_role) if norm_role is not None else Slot(),
                ))
                runtime_meta["shipping_collective_policy"] = resolved_collective
            runtime_dict["metadata"] = runtime_meta
        synced_route = sync_moe_route_on_runtime(
            runtime_dict, arch=arch, model_spec=model_spec, tp=axes["tp"], stack_id=stack_id,
        )

    finalize_compilation_spine(runtime_dict, raw_eager=raw_eager)
    stamp_stack_profile_origins(runtime_dict, prior_keys=prior_kernels)
    # JSON wire input for Software.from_mapping: update finalized execution_policy wire record.
    runtime_meta = _optional_record(runtime_dict.get("metadata"), "metadata")
    policy = _optional_record(runtime_meta.get("execution_policy"), "execution_policy")
    policy["multistream_overlap_shared_expert"] = bool(
        runtime_dict.get("multistream_overlap_shared_expert", False)
    )
    policy["engram_cpu_offload"] = bool(runtime_dict.get("engram_cpu_offload", False))
    policy["sp"] = bool(runtime_meta.get("sp", False))
    moe_route_record = synced_route if synced_route else runtime_meta.get("moe_route")
    if moe_route_record:
        policy["moe_route"] = moe_route_record
        eff_mc2 = _mapping(moe_route_record, "moe_route").get("effective_enable_fused_mc2")
        if eff_mc2 is not None and eff_mc2 is not JsonNull.NULL:
            t_flags = _optional_record(policy.get("tutorial_flags_applied"), "tutorial_flags_applied")
            t_flags["enable_fused_mc2"] = _integer(eff_mc2)
            policy["tutorial_flags_applied"] = t_flags
    if resolved_collective is not None:
        policy["shipping_collective_policy"] = resolved_collective
    kernels = _optional_record(runtime_dict.get("kernels"), "kernels")
    lowerings_final = _optional_record(kernels.get("lowerings"), "lowerings")
    policy["mlapo"] = bool(
        not raw_eager
        and norm_role != "pd_prefill"
        and int(axes.get("pcp", 1)) == 1
        and enable_mlapo is not False
        and "mla_prolog" in lowerings_final
    )
    runtime_meta["execution_policy"] = policy
    runtime_dict["metadata"] = runtime_meta


def _is_stack_track(value: str) -> TypeGuard[StackTrack]:
    return value in STACK_TRACKS


def _adapter_track_for(
    canonical_track: str, *, raw_eager: bool, stack_id: str, supported_tracks: Sequence[str],
) -> StackTrack:
    """Enforce canonical ``StackTrack`` strictly; fail closed on unsupported tracks."""
    del stack_id
    requested = "eager" if raw_eager else str(canonical_track or "").strip().lower()
    if not _is_stack_track(requested):
        raise ModelingError(f"unsupported_stack_track:{requested}:{tuple(supported_tracks)}")
    if requested not in set(supported_tracks):
        raise ModelingError(f"unsupported_stack_track:{requested}:{tuple(supported_tracks)}")
    return requested


def _effective_stack_profile_key(
    runtime_stack: _StackInput | None,
    stack_id: str,
) -> _StackInput:
    if isinstance(runtime_stack, (Path, Mapping)):
        return runtime_stack
    if isinstance(runtime_stack, str):
        stripped = runtime_stack.strip()
        if stripped.endswith(".json") or Path(stripped).is_file():
            return stripped
    if stack_id == "raw-eager":
        return "raw_eager"
    return stack_id


def _apply_language_stack_runtime_options(
    requested_options: _CaseRecord,
    runtime_options: _StackRuntimeOptions,
    policy_options: _StackPolicyOptions,
    scenario_options: _ScenarioOptions,
) -> None:
    if runtime_options.get("enable_chunked_prefill") is not None:
        cp_flag = bool(runtime_options["enable_chunked_prefill"])
        requested_options["enable_chunked_prefill"] = cp_flag
        requested_options["chunked_prefill"] = cp_flag
    if runtime_options.get("async_scheduling") is not None:
        requested_options["async_scheduling"] = bool(runtime_options["async_scheduling"])
    if runtime_options.get("draft_enforce_eager") is not None:
        eager_draft = bool(runtime_options["draft_enforce_eager"])
        requested_options["draft_enforce_eager"] = eager_draft
        requested_options["enforce_eager_draft"] = eager_draft
    if runtime_options.get("recover_ssm") is not None:
        requested_options["use_replayssm"] = bool(runtime_options["recover_ssm"])
        requested_options["recover_ssm"] = bool(runtime_options["recover_ssm"])
    requested_options["max_num_batched_tokens"] = int(runtime_options["max_num_batched_tokens"])
    prompt_tokens = scenario_options["prompt_tokens"]
    if prompt_tokens is not None:
        requested_options["prompt_tokens"] = int(prompt_tokens)
    pp_layer_partition = runtime_options["pp_layer_partition"]
    if pp_layer_partition is not None:
        requested_options["pp_layer_partition"] = tuple(int(x) for x in pp_layer_partition)
    draft_max_model_len = runtime_options["draft_max_model_len"]
    if draft_max_model_len is not None:
        requested_options["draft_max_model_len"] = int(draft_max_model_len)
    if policy_options.get("sp") is not None:
        requested_options["sp"] = bool(policy_options["sp"])
    raw_cg = policy_options.get("graph_capture_mode")
    if raw_cg is not None:
        requested_options["cudagraph_mode"] = raw_cg.upper()
    for flag, value in (
        ("enable_torch_compile", policy_options["enable_torch_compile"]),
        ("enable_flashcomm1", policy_options["enable_flashcomm1"]),
        ("enable_prefill_mc2", policy_options["enable_prefill_mc2"]),
        ("enable_shared_expert_dp", policy_options["enable_shared_expert_dp"]),
        ("enable_npugraph_ex", runtime_options["enable_npugraph_ex"]),
        ("enable_force_eplb", policy_options["enable_force_eplb"]),
        ("enable_mlapo", policy_options["enable_mlapo"]),
        ("mix_placement", policy_options["mix_placement"]),
        ("enable_pcp_o_proj_weight_sharding", runtime_options["enable_pcp_o_proj_weight_sharding"]),
        ("enable_sfa_dcp_sharded_indexer", runtime_options["enable_sfa_dcp_sharded_indexer"]),
        ("dcp_q_replicate", runtime_options["dcp_q_replicate"]),
    ):
        if value is not None:
            if flag in {"enable_force_eplb", "enable_mlapo", "mix_placement"} and not isinstance(value, bool):
                raise ModelingError(f"{flag}_requires_bool:{value!r}")
            requested_options[flag] = bool(value)
    if runtime_options["moe_comm_mode"] is not None:
        requested_options["moe_comm_mode"] = runtime_options["moe_comm_mode"]
    requested_options["enable_prefix_caching"] = runtime_options.get("prefix_cache_mode") == "shared"
    enable_fused_mc2 = policy_options["enable_fused_mc2"]
    if enable_fused_mc2 is not None:
        requested_options["enable_fused_mc2"] = int(enable_fused_mc2)
    mso = policy_options["multistream_overlap_shared_expert"]
    if mso.specified:
        requested_options["multistream_overlap_shared_expert"] = mso.value
    elif policy_options["mix_placement"] is True:
        requested_options["multistream_overlap_shared_expert"] = False
    if policy_options.get("engram_cpu_offload") is not None:
        requested_options["engram_cpu_offload"] = bool(policy_options["engram_cpu_offload"])


def _prepare_stack_binding(
    *,
    adapter: RuntimeStackAdapter,
    model_spec: ModelSpec,
    checkpoint_map: CheckpointQuantMap,
    target_quant_projection: str,
    machine: Mapping[str, _CaseValue],
    axes: Mapping[str, int],
    workload_domain: str,
    work_unit_kind: str,
    canonical_track: str,
    raw_eager: bool,
    norm_role: str | None,
    mtp_tokens: int,
    mtp_acceptance_length: float | None = None,
    resolved_max_seqs: int,
    resolved_block_size: int,
    model_options: _ModelOptions,
    policy_options: _StackPolicyOptions,
    runtime_options: _StackRuntimeOptions,
    scenario_options: _ScenarioOptions,
    stack_options: _StackOptions,
) -> tuple[ResolvedStackOptions, int, _CaseRecord]:
    cap = adapter.capabilities()
    machine_input = normalize_json_object(machine)
    hw_obj = parse_hardware(machine_input)
    parallel_obj = ParallelSpec(
        dp=int(axes["dp"]), tp=int(axes["tp"]), pp=int(axes["pp"]),
        ep=int(axes["ep"]), cp=Slot.of(int(axes["dcp"])), pcp=int(axes["pcp"]),
        linear_sharding=runtime_options["linear_sharding"],
    )
    eff_role = norm_role or "colocated"
    adapter_track = _adapter_track_for(
        canonical_track, raw_eager=raw_eager, stack_id=cap.stack_id,
        supported_tracks=cap.supported_tracks,
    )
    stack_phase = stack_options.get("_stack_phase")
    eff_phase = (
        "denoise_step" if workload_domain == "diffusion"
        else (str(stack_phase).strip().lower() if stack_phase else ("prefill" if eff_role == "pd_prefill" else "decode"))
    )
    req_opts: _CaseRecord = {}
    if stack_options["stack_version"] is not None:
        req_opts["stack_version"] = stack_options["stack_version"]
    if stack_options["installed_providers"] is not None:
        req_opts["installed_providers"] = list(stack_options["installed_providers"])
    if stack_options["config_package_evidence"] is not None:
        req_opts["config_package_evidence"] = dict(stack_options["config_package_evidence"])
    if workload_domain == "diffusion":
        diffusion = stack_options["diffusion_options"]
        if diffusion is not None:
            req_opts["diffusion_options"] = dict(diffusion)
        if target_quant_projection:
            req_opts["target_quant_projection"] = target_quant_projection
    else:
        req_opts.update({
            "max_num_seqs": int(resolved_max_seqs),
            "kv_block_size": int(resolved_block_size),
            "num_speculative_tokens": int(mtp_tokens),
            "speculative_k": int(mtp_tokens),
            "optimization_mode": "modeling" if canonical_track == "target" else "simulation",
            "phase": eff_phase,
        })
        excl_opts = tuple(sorted(
            str(x).strip() for x in (stack_options.get("exclude_optimizations") or ()) if str(x).strip()
        ))
        if excl_opts:
            req_opts["exclude_optimizations"] = excl_opts
        kv_dtype = model_options.get("kv_cache_dtype") or model_spec.kv_dtype
        if kv_dtype:
            req_opts["kv_cache_dtype"] = (
                "float" if kv_dtype == checkpoint_map.native_float_dtype == "fp32" else str(kv_dtype)
            )
        explicit_kv = model_options.get("kv_cache_dtype")
        if explicit_kv and str(explicit_kv).strip().lower() not in {"", "auto"}:
            req_opts["kv_cache_dtype_explicit"] = True
        idx_dtype = model_options.get("indexer_kv_dtype") or (
            model_spec.quant.value.index_dtype if model_spec.quant.present else None
        )
        if idx_dtype:
            req_opts["indexer_kv_dtype"] = (
                "float" if idx_dtype == checkpoint_map.native_float_dtype == "fp32" else str(idx_dtype)
            )
        explicit_idx = model_options.get("indexer_kv_dtype")
        if explicit_idx and str(explicit_idx).strip().lower() not in {"", "auto"}:
            req_opts["indexer_kv_dtype_explicit"] = True
        if mtp_tokens > 0 and mtp_acceptance_length is not None:
            req_opts["mtp_acceptance_length"] = float(mtp_acceptance_length)
        _apply_language_stack_runtime_options(req_opts, runtime_options, policy_options, scenario_options)
        if (sparse_opt := stack_options["sparse_kv_offload"]) is not None:
            req_opts["sparse_kv_offload"] = sparse_opt
        if (pd_opt := stack_options["pd_kv_transfer"]) is not None:
            req_opts["pd_kv_transfer"] = pd_opt
        scoped_tp = stack_options["scoped_tp_config"]
        if scoped_tp is not None:
            req_opts["scoped_tp_config"] = dict(scoped_tp)
        if req_opts.get("enable_force_eplb"):
            req_opts["optimizations"] = tuple(sorted({*(stack_options.get("optimizations") or ()), "force_eplb"}))
        if target_quant_projection:
            req_opts["target_quant_projection"] = target_quant_projection
        if runtime_options.get("spec_method"):
            req_opts["spec_method"] = str(runtime_options["spec_method"]).strip().lower()

    requested = wire_mapping(project_json(req_opts), "stack_requested_options")
    resolved_opts = adapter.resolve_options(
        model_spec, hw_obj, parallel_obj, role=eff_role, track=adapter_track,
        requested_options=requested, field_origins={},
    )
    resolved_opts = _effective_stack_sp(resolved_opts, parallel_obj, requested)
    effective = dict(resolved_opts.effective_mechanisms)
    for key in PROVIDER_DECLARATION_FIELDS:
        if key in effective:
            req_opts[key] = (
                _project_stack_record(effective[key], key) if key == "config_package_evidence"
                else project_json(effective[key])
            )
    proposal_count = mtp_tokens
    if mtp_tokens > 0:
        resolve_plans: _StackPlanResolver = _resolve_stack_plans
        plans = resolve_plans(
            adapter, model_spec, hw_obj, parallel_obj, checkpoint_map,
            resolved_opts, role=eff_role, phase=eff_phase,
        )
        proposal_count = plans[1].scheduling.speculative_proposal_count or mtp_tokens
    # Case assembly uses the effective options and proposal count. The frozen
    # scenario is bound after parsing, when all physical inputs are final.
    binding: _CaseRecord = {
        "stack_id": cap.stack_id,
        "stack_track": adapter_track,
        "workload_domain": workload_domain,
        "work_unit_kind": work_unit_kind,
        "deployment_mode": eff_role,
        "contract_inputs": {
            "eff_role": eff_role,
            "eff_phase": eff_phase,
            "norm_role": norm_role,
            "requested_options": req_opts,
            "field_origins": {},
            "prompt_tokens": scenario_options.get("prompt_tokens"),
            "concurrency": scenario_options.get("concurrency"),
            "canonical_track": canonical_track,
            "mtp_tokens": int(mtp_tokens),
            "require_scenario": bool(scenario_options.get("require_scenario", False)),
        },
    }
    return resolved_opts, proposal_count, binding


def _apply_stack_operator_defaults(
    runtime_dict: _CaseRecord,
    *,
    model_dict: _CaseRecord,
    model_spec: ModelSpec,
    sku: str,
    hardware_backend: str,
    norm_role: str | None,
    axes: Mapping[str, int],
    notes: list[_CaseRecord],
    v41_structural: bool,
    excluded_selectors: frozenset[str],
) -> None:
    from mindie_agent.sim.compose.operator_defaults import (
        DECLARATION_PHASE,
        V41_A5_CACHE_FORMATS,
        apply_compose_v41_a5_defaults,
        is_a5_v41_packed_cache_stack,
        normalize_regions,
    )
    # JSON wire input for Software.from_mapping (passed to compose/operator_defaults.py).
    runtime_meta = _optional_record(runtime_dict.get("metadata"), "metadata")
    kernels = _optional_record(runtime_dict.get("kernels"), "kernels")
    lowerings = _optional_record(kernels.get("lowerings"), "lowerings")
    arch = _arch_key(sku)
    if (norm_role != "pd_prefill"
            and "mqsmla_attention" not in excluded_selectors
            and is_a5_v41_packed_cache_stack(
                backend=hardware_backend, arch=arch, layer_plans=model_spec.layer_plans,
                activation_dtype=model_spec.activation_dtype, structural_override=v41_structural,
            )):
        typed_regions = model_spec.cache_policy.cache_representations
        cache_regions = (
            normalize_regions({spec.region_key: cache_region_spec_to_legacy_dict(spec) for spec in typed_regions})
            if typed_regions else None
        )
        if cache_regions is None or cache_regions == normalize_regions(V41_A5_CACHE_FORMATS):
            tp = axes["tp"]
            for layer in model_spec.layer_plans:
                heads = layer.num_heads // tp
                if not mqsmla_heads_supported(heads):
                    reason = f"mqsmla_local_q_heads={heads}:requires_n1_ge_64_aligned_16"
                    raise UnmodeledCapabilityError(
                        capability="mqsmla_attention", entry="compose_case", code="mqsmla_head_geometry_unsupported",
                        message=reason, blockers=({"reason": reason},),
                        minimal_replay_input={"soc_arch": "A5", "num_heads": layer.num_heads, "tp": tp},
                    )
    apply_defaults: _ApplyOperatorDefaults = apply_compose_v41_a5_defaults
    stack_notes = apply_defaults(
        model_dict=model_dict, lowerings=lowerings, backend=hardware_backend,
        arch=arch, layer_plans=model_spec.layer_plans,
        activation_dtype=model_spec.activation_dtype, tp=axes["tp"], cp=axes["dcp"],
        runtime_metadata=runtime_meta, structural_v41=v41_structural,
    )
    notes.extend(stack_notes)
    if excluded_selectors:
        lowerings = {k: v for k, v in lowerings.items() if k not in excluded_selectors}
    if lowerings:
        kernels["lowerings"] = lowerings
        runtime_dict["kernels"] = kernels
    selection_summary = operator_selection_summary(
        arch_family=_arch_key(sku), phase=DECLARATION_PHASE, notes=notes,
    )
    runtime_meta["operator_selection_summary"] = selection_summary
    # JSON wire input for Software.from_mapping.
    runtime_dict["metadata"] = runtime_meta


def _apply_stack_and_lowerings(
    runtime_dict: _CaseRecord,
    *,
    model_spec: ModelSpec,
    model_dict: _CaseRecord,
    machine: Mapping[str, _CaseValue],
    sku: str,
    hardware_backend: str,
    workload_domain: str,
    stack_id: str,
    norm_role: str | None,
    va_profile: Mapping[str, _CaseValue] | None,
    va_recommended: bool | None,
    raw_eager: bool,
    track_raw_eager: bool,
    canonical_track: str,
    runtime_stack: _StackInput | None,
    diffusion_options: Mapping[str, _CaseValue] | None,
    optimizations: Sequence[str],
    exclude_optimizations: Sequence[str],
    caller_explicit: frozenset[str],
    tutorial_flags: dict[str, bool | int],
    v41_structural: bool,
    axes: Mapping[str, int],
    notes: list[_CaseRecord],
    _stack_phase: str | None,
    mtp_tokens: int,
    sp_enabled: bool,
    enable_pcp_o_proj_weight_sharding: bool,
    single_spine_meta: Mapping[str, _CaseValue],
    shipping_collective_policy: Mapping[str, _CaseValue] | None = None,
    enable_mlapo: bool | None = None,
) -> None:
    """[Cohesive-Pipeline] Apply documented profile lowerings, stack mechanisms, and compilation."""
    if diffusion_options is not None and workload_domain != "diffusion":
        raise ModelingError("diffusion_options_require_diffusion_domain")
    ascend_backend = hardware_backend == "ascend"
    raw_kernels = runtime_dict.get("kernels")
    prior_kernels = snapshot_kernel_keys(_mapping(raw_kernels, "kernels") if raw_kernels is not None else None)
    # JSON wire input for Software.from_mapping: profile lowerings populate runtime wire metadata.
    runtime_meta = _optional_record(runtime_dict.get("metadata"), "metadata")
    if workload_domain == "diffusion":
        finalize_compilation_spine(runtime_dict, raw_eager=raw_eager)
        return
    excluded_selectors: frozenset[str] = frozenset()
    excluded_passes: frozenset[str] = frozenset()
    if ascend_backend and not raw_eager:
        from mindie_agent.sim.feature_mechanisms import excluded_lowering_bindings
        excluded_selectors, excluded_passes = excluded_lowering_bindings(exclude_optimizations)

    eff_collective: Mapping[str, _CaseValue] | None = shipping_collective_policy
    if va_profile is not None:
        _apply_va_profile_lowerings(
            runtime_dict, runtime_meta, model_spec=model_spec, va_profile=va_profile,
            sku=sku, excluded_selectors=excluded_selectors, excluded_passes=excluded_passes,
            notes=notes, machine=machine,
        )
        if isinstance(va_coll := va_profile.get("shipping_collective_policy"), Mapping) and va_coll:
            eff_collective = va_coll

    mechanism_track_active = False
    if (ascend_backend and (not raw_eager or track_raw_eager)
            and (stack_id != "ideal-target" or optimizations or isinstance(runtime_stack, (Path, Mapping)))):
        from mindie_agent.sim.feature_mechanisms import (
            apply_resolved_mechanisms,
            resolve_runtime_stack,
            resolve_stack_track,
        )
        if (track_raw_eager or va_recommended is not False
                or bool(optimizations) or canonical_track != "shipping"):
            mechanism_track_active = not raw_eager
            stack_key = _effective_stack_profile_key(runtime_stack, stack_id)
            stack_profile = resolve_runtime_stack(stack_key)
            speculative_k = int(mtp_tokens)
            ctx_opts: _CaseRecord = {
                "ranks_per_node": _integer(machine.get("ranks_per_node", 0) or 0),
                "sp": sp_enabled,
                "speculative_k": speculative_k,
                "role": norm_role or "colocated",
            }
            if "enable_fused_mc2" in tutorial_flags:
                ctx_opts["enable_fused_mc2"] = tutorial_flags["enable_fused_mc2"]
            if enable_pcp_o_proj_weight_sharding:
                ctx_opts["enable_pcp_o_proj_weight_sharding"] = True
            if _stack_phase:
                ctx_opts["phase"] = _stack_phase
            contract_in = _optional_record(single_spine_meta.get("contract_inputs"), "contract_inputs")
            req_in = _optional_record(contract_in.get("requested_options"), "requested_options")
            stack_ver = req_in.get("stack_version") or runtime_dict.get("stack_version")
            if isinstance(stack_ver, str) and stack_ver:
                ctx_opts["stack_version"] = stack_ver
            runtime_parallel = dict(_mapping(runtime_dict["parallel"], "parallel"))
            mechanism_ctx = _mechanism_context(
                model=model_spec, sku=sku, arch=_arch_key(sku), parallel=runtime_parallel,
                caller_explicit=caller_explicit, options=ctx_opts,
            )
            from mindie_agent.sim.feature_mechanisms import extract_model_capabilities

            capabilities = extract_model_capabilities(
                model_spec, arch=mechanism_ctx.arch,
                parallel=ParallelSpec.from_mapping(normalize_json_object(runtime_parallel)),
                speculative_k=speculative_k, sp_enabled=sp_enabled,
            )
            if axes["pp"] != 1 and not sp_enabled:
                exclude_optimizations = (*exclude_optimizations, "sequence_parallel")
            if mechanism_ctx.arch == "a5" and any(plan.ffn == "moe" for plan in model_spec.layer_plans):
                act_dt = str(model_spec.activation_dtype or "").strip().lower()
                o_cats = {
                    "gdn.o" if attn == "gdn" else "mla.o" if attn == "mla" else "kda.o" if attn == "kda" else "attn.o"
                    for p in model_spec.layer_plans for attn in (str(p.attention or "").lower(),)
                }
                if not model_spec.quant.present or not any(
                    str(model_spec.quant.value.for_category(cat).activation_format or "").strip().lower() not in {"", act_dt}
                    for cat in o_cats
                ):
                    exclude_optimizations = (*exclude_optimizations, "tp_mc2_overlap")
            resolved_track = resolve_stack_track(
                stack_profile, capabilities=capabilities,
                track=canonical_track,
                model_key=str(model_spec.name or ""),
                ctx=mechanism_ctx,
                optimizations=optimizations,
                exclude_optimizations=exclude_optimizations,
            )
            if not raw_eager or optimizations:
                apply_resolved_mechanisms(runtime_dict, resolved_track, mechanism_ctx)
            # JSON wire input for Software.from_mapping.
            runtime_meta = _optional_record(runtime_dict.get("metadata"), "metadata")
            runtime_meta["feature_track_report"] = normalize_json_object(resolved_track)
            runtime_dict["metadata"] = runtime_meta

    if ascend_backend and not raw_eager:
        _apply_stack_operator_defaults(
            runtime_dict, model_dict=model_dict, model_spec=model_spec, sku=sku,
            hardware_backend=hardware_backend, norm_role=norm_role, axes=axes, notes=notes,
            v41_structural=v41_structural, excluded_selectors=excluded_selectors,
        )

    if ascend_backend and not raw_eager and (va_recommended is not False or mechanism_track_active):
        from mindie_agent.sim.feature_mechanisms import ensure_norm_quant_domain
        kernels = _optional_record(runtime_dict.get("kernels"), "kernels")
        if any(plan.ffn == "moe" for plan in model_spec.layer_plans):
            kernels.setdefault("moe_gating", {"implementation": "ascend_cann_gating"})
        pool_capacity = max((plan.index_kpool for plan in model_spec.layer_plans), default=1)
        if pool_capacity > 1:
            cache_policy_dict = _record(model_dict.setdefault("cache_policy", {}), "cache_policy")
            cache_policy_dict["native_keypool_caller"] = {"tail_capacity": pool_capacity, "enabled": True}
        if "norm_quant" in _array(runtime_dict.get("lowering_passes") or (), "lowering_passes"):
            norm_quant_kernels: _CaseRecord = ensure_norm_quant_domain(kernels)
            quant = _present_value(model_spec.quant)
            filtered_kernels: _CaseRecord = filter_fp4_norm_quant_domain(norm_quant_kernels, quant)
            kernels = filtered_kernels
        if kernels:
            runtime_dict["kernels"] = kernels

    _finalize_stack_runtime_policy(
        runtime_dict,
        ascend_backend=ascend_backend, raw_eager=raw_eager,
        va_recommended=va_recommended, mechanism_track_active=mechanism_track_active,
        sku=sku, model_spec=model_spec, axes=axes, norm_role=norm_role,
        prior_kernels=prior_kernels, tutorial_flags=tutorial_flags, stack_id=stack_id,
        shipping_collective_policy=eff_collective, enable_mlapo=enable_mlapo,
    )


def _finalize_composed_case(
    case_dict: _CaseRecord,
    adapter: RuntimeStackAdapter,
    checkpoint: CheckpointQuantMap,
    spine: Mapping[str, _CaseValue],
    *,
    hardware_derivation: Mapping[str, _CaseValue | EfficiencyCurve] | None,
    aic_count: int | None,
    aiv_count: int | None,
    memory_bytes: int | None,
    hbm_peak_bytes_per_s: float | None,
    hbm_efficiency: _Efficiency | None,
    mte2_ceiling_bytes_per_s: float | None,
    mte2_efficiency: _Efficiency | None,
) -> _CaseRecord:
    derivation: dict[str, _CaseValue | EfficiencyCurve] = dict(hardware_derivation or {})
    for key, value in (
        ("aic_count", aic_count), ("aiv_count", aiv_count),
        ("memory_bytes", memory_bytes), ("hbm_peak_bytes_per_s", hbm_peak_bytes_per_s),
        ("hbm_efficiency", hbm_efficiency),
        ("mte2_ceiling_bytes_per_s", mte2_ceiling_bytes_per_s),
        ("mte2_efficiency", mte2_efficiency),
    ):
        if value is None:
            continue
        if key in derivation and derivation[key] != value:
            raise ModelingError(f"hardware_derivation_conflict:{key}")
        derivation[key] = value
    if derivation:
        from mindie_agent.sim.hardware_derivation import derived_machine
        parsed = decode_case(case_dict)
        derived: Hardware = derived_machine(parsed.machine, derivation)
        derived_wire = _to_jsonable(derived.to_dict())
        case_dict["machine"] = derived_wire
    rt = _record(case_dict["runtime"], "runtime")
    bound_case = decode_case(case_dict)
    # This declaration contains all model overrides. Use the same canonical
    # layer schedule that prediction will use to seal the checkpoint identity.
    final_model = normalize_model(bound_case.model)
    scenario, quant, lowering = _bind_case_contracts(bound_case, spine, adapter, checkpoint)
    if scenario is None:
        raise ModelingError("single_spine_scenario_contract_required")
    sync_case_lowerings_from_plan(case_dict, lowering)
    if quant.index_cache_abi:
        from mindie_agent.sim.schema.stack import validate_index_cache_page_geometry

        policy = stack_runtime_policy(scenario.stack_id)
        require_v1 = policy.validate_index_block_size.present and not bound_case.runtime.stack_context.raw_eager
        layer_geom: dict[str, dict[str, int]] = {}
        for idx_abi in quant.index_cache_abi:
            kern_blk = idx_abi.effective_kernel_block_size
            mgr_blk = idx_abi.kv_block_size
            pages = validate_index_cache_page_geometry(
                mgr_blk,
                kern_blk,
                require_v1_bounds=(require_v1 and int(idx_abi.pooling_ratio or 1) == 1),
            )
            layer_geom[f"{idx_abi.scope}:{idx_abi.native_layer}"] = {
                "manager_block_size": mgr_blk,
                "kernel_block_size": kern_blk,
                "pages_per_manager_block": pages,
            }
        first_abi = quant.index_cache_abi[0]
        # JSON wire input for Software.from_mapping.
        rt_meta = _record(rt.setdefault("metadata", {}), "metadata")
        rt_meta["index_cache_page_geometry"] = {
            "manager_block_size": first_abi.kv_block_size,
            "default_kernel_block_size": first_abi.effective_kernel_block_size,
            "pages_per_manager_block": first_abi.pages_per_manager_block,
            "layers": layer_geom,
        }
    register_composed_contracts(quant_plan=quant, lowering_plan=lowering, scenario_contract=scenario)
    summary: _CaseRecord = summarize_single_spine_metadata(
        stack_id=_text_field(spine["stack_id"], "stack_id"),
        stack_track=_text_field(spine["stack_track"], "stack_track"),
        workload_domain=_text_field(spine["workload_domain"], "workload_domain"),
        work_unit_kind=_text_field(spine["work_unit_kind"], "work_unit_kind"),
        deployment_mode=_text_field(spine["deployment_mode"], "deployment_mode"),
        deployment_mode_origin="api_argument", checkpoint_map=checkpoint,
        quant_plan=quant, lowering_plan=lowering, scenario_contract=scenario,
        contract_inputs=_mapping(spine["contract_inputs"], "contract_inputs"),
    )
    # JSON wire input for Software.from_mapping.
    _record(rt["metadata"], "metadata").update({
        "single_spine": summary,
        "model_checkpoint_fingerprint": compute_model_checkpoint_fingerprint(final_model),
        "effective_quant_class": _stage_e_quant_class(final_model),
    })
    return case_dict


def _runtime_rank_table(
    machine: Mapping[str, _CaseValue], *, dp: int, tp: int, pp: int, pcp: int, ep: int,
) -> list[list[int]]:
    """Build stage-major EP groups from replica-major rank placement."""
    rank_table: list[list[int]] = []
    for stage in range(pp):
        stage_ranks = []
        for replica in range(dp):
            for context_copy in range(pcp):
                start = ((replica * pp + stage) * pcp + context_copy) * tp
                for index in range(start, start + tp):
                    dies = machine.get("dies")
                    rank = (
                        _integer(_mapping(_array(dies, "dies")[index], "die")["rank"]) if dies else index
                    )
                    stage_ranks.append(rank)
        rank_table.extend(stage_ranks[offset:offset + ep] for offset in range(0, len(stage_ranks), ep))
    return rank_table


def _build_runtime_dict(
    *,
    axes: Mapping[str, int],
    machine: Mapping[str, _CaseValue],
    model_spec: ModelSpec,
    policy_out: _Domain2Policy,
    runtime_meta: _CaseRecord,
    linear_sharding: LinearShardingPlan,
    redundant_experts_per_rank: int,
    collective_startup_mode: str | None,
    matrix_compute_policy: str,
    recover_ssm: bool | None,
    prefix_cache_mode: str,
    prefix_read_mode: str,
    homogeneous_graph_reuse: str,
    resolved_max_seqs: int,
    resolved_max_batched: int,
    resolved_max_model_len: int,
    resolved_block_size: Slot[int],
    enable_chunked_prefill: bool,
    async_scheduling: bool,
    mtp_tokens: int,
    mtp_acceptance_length: float | None,
    acceptance_source: SpeculativeAcceptanceSource | None,
    enable_npugraph_ex: bool | None,
    pp_layer_partition: Sequence[int] | None,
    submission: Mapping[str, bool | float | None] | None,
    draft_max_model_len: int | None = None,
    draft_enforce_eager: bool | None = None,
) -> _CaseRecord:
    """[Cohesive-Pipeline] Bind topology, scheduler, graph capture, and kernel declarations."""
    del draft_max_model_len, draft_enforce_eager
    tp, dp, ep, pp, pcp, dcp = (
        axes["tp"], axes["dp"], axes["ep"], axes["pp"], axes["pcp"], axes["dcp"],
    )
    declared_protocols = machine.get("collective_protocols")
    if declared_protocols is None or declared_protocols is JsonNull.NULL or declared_protocols == ():
        protocols: dict[str, str] = {}
    elif _is_record(declared_protocols):
        protocols = dict(_collective_protocols(normalize_json_object(declared_protocols)))
    else:
        raise ModelingError("collective_protocols_mapping_required")
    startup_mode = collective_startup_mode
    if startup_mode is None:
        startup_mode = "topology" if protocols else "legacy"
    if (startup_mode == "topology" and ep > 1 and any(layer.ffn == "moe" for layer in model_spec.layer_plans)
            and "alltoall" not in protocols and "alltoallv" not in protocols):
        raise ModelingError(
            f"collective_startup_protocol_unresolved:{machine['sku']}:alltoall:ep={ep}:"
            "collective_startup_protocol_undeclared:alltoall"
        )
    graph_capture_mode = str(policy_out["graph_capture_mode"])
    runtime_dict: _CaseRecord = {
        "parallel": {
            "dp": dp, "tp": tp, "pp": pp, "ep": ep, "cp": dcp, "dcp": dcp, "pcp": pcp,
            **({"rank_table": _runtime_rank_table(machine, dp=dp, tp=tp, pp=pp, pcp=pcp, ep=ep)}
               if pcp > 1 and ep > dp * tp and (dp * tp * pcp) % ep == 0 else {}),
            "redundant_experts_per_rank": int(redundant_experts_per_rank),
            **({"linear_sharding": linear_sharding.to_dict()} if linear_sharding.placements else {}),
        },
        "collective_startup_mode": startup_mode,
        # Run exports per-op parameters and enqueues them (torch_npu/csrc/framework/OpCommand.cpp:153-165).
        # The P15 host submission probe prices that combined path.
        "submission": {"device_only": False, "framework_dispatch_ms": 0.0, **(submission or {})},
        "matrix_compute_policy": str(matrix_compute_policy),
        "recover_ssm": bool(recover_ssm) if recover_ssm is not None else False,
        "prefix_cache_mode": str(prefix_cache_mode),
        "prefix_read_mode": str(prefix_read_mode),
        "homogeneous_graph_reuse": str(homogeneous_graph_reuse),
        "max_num_seqs": resolved_max_seqs,
        "max_num_batched_tokens": resolved_max_batched,
        "max_model_len": resolved_max_model_len,
        **({"kv_block_size": resolved_block_size.value} if resolved_block_size.present else {}),
        "enable_chunked_prefill": bool(enable_chunked_prefill),
        "async_scheduling": bool(async_scheduling),
        "graph_mode": graph_capture_mode,
        "graph_capture_mode": graph_capture_mode,
        "enable_torch_compile": bool(policy_out["enable_torch_compile"]),
        "mtp_acceptance_length": mtp_acceptance_length,
        "acceptance_source": acceptance_source,
        # JSON wire input for Software.from_mapping.
        "metadata": runtime_meta,
    }
    for flag_name, flag_val in (
        ("enable_npugraph_ex", enable_npugraph_ex),
    ):
        if flag_val is not None:
            runtime_dict[flag_name] = bool(flag_val)
    if policy_out["mso"].specified:
        runtime_dict["multistream_overlap_shared_expert"] = policy_out["mso"].value
    if policy_out["engram_offload"]:
        runtime_dict["engram_cpu_offload"] = True
    if graph_capture_mode == "full":
        runtime_dict["graph_capture_keys"] = capture_keys(resolved_max_seqs, mtp_tokens)
    elif graph_capture_mode == "piecewise":
        runtime_dict["piecewise_capture_keys"] = sorted(
            {*PIECEWISE_CAPTURE_BASE_KEYS, resolved_max_batched}
        )
    if pp_layer_partition is not None:
        runtime_dict["pp_layer_partition"] = [int(x) for x in pp_layer_partition]
    elif pp > 1 and model_spec.layers % pp != 0:
        hi = (model_spec.layers + pp - 1) // pp
        if hi * (pp - 1) < model_spec.layers:
            runtime_dict["pp_layer_partition"] = [hi] * (pp - 1) + [model_spec.layers - hi * (pp - 1)]
        else:
            runtime_dict["pp_layer_partition"] = [
                model_spec.layers // pp + (1 if i < model_spec.layers % pp else 0)
                for i in range(pp)
            ]
    if policy_out["sp"]:
        from mindie_agent.sim.feature_mechanisms import is_moe_only_sp_model
        _sequence_parallel_topology(model_spec, tp=tp, ep=ep, pp=pp, pcp=pcp)
        has_moe = any(layer.ffn == "moe" for layer in model_spec.layer_plans)
        sp_decl: _CaseRecord = dict(right_padded_sequence_parallel(enable_expert_parallel=has_moe))
        if is_moe_only_sp_model(model_spec):
            sp_decl["sp_scope"] = "moe_flashcomm1_only"
        runtime_dict["kernels"] = {"sequence_parallel": sp_decl}
    return runtime_dict


def _resolve_mtp_policy(
    *,
    mtp_proposal_tokens: int | None,
    spec_method: str | None,
    raw_eager: bool,
    production: bool,
    va_profile: Mapping[str, _CaseValue] | None,
    model_spec: ModelSpec,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    require_scenario: bool,
    model_limit: int,
    max_model_len: int | None,
    speculation: SpeculativeCompanionPolicy = DEFAULT_SPECULATIVE_COMPANION_POLICY,
) -> tuple[int, str]:
    """Resolve scheduled proposal width independently of token acceptance."""
    method = _present_value(normalize_speculative_method("" if spec_method is None else spec_method))
    if method is None and spec_method is not None:
        if mtp_proposal_tokens not in {None, 0}:
            raise ModelingError("speculative_method_disabled_with_positive_tokens")
        return DEFAULT_MTP_TOKENS, "explicit"
    if mtp_proposal_tokens is None and method == "mtp":
        mtp_proposal_tokens = speculation.default_proposals
    if mtp_proposal_tokens is not None:
        return validate_fia_speculative_tokens(mtp_proposal_tokens), "explicit"
    if raw_eager:
        return DEFAULT_MTP_TOKENS, "raw_eager"
    if not (production and va_profile is not None and prompt_tokens is not None and output_tokens is not None):
        return DEFAULT_MTP_TOKENS, "structure_probe"
    out_toks = int(output_tokens)
    if out_toks <= 1:
        return DEFAULT_MTP_TOKENS, "prefill_only"
    prof_mtp = _integer(va_profile.get("mtp_proposal_tokens", 0) or 0)
    if prof_mtp <= 0:
        return DEFAULT_MTP_TOKENS, "profile_none"
    has_slo = ttft_slo_ms is not None or tpot_slo_ms is not None or require_scenario
    if not has_slo and out_toks <= prof_mtp:
        return DEFAULT_MTP_TOKENS, "short_output"
    aux = _present_value(model_spec.auxiliary)
    if aux is not None and aux.standalone_draft:
        return DEFAULT_MTP_TOKENS, "no_structural_draft"
    probe_spec = ensure_native_mla_draft(model_spec, prof_mtp)
    probe_aux = _present_value(probe_spec.auxiliary)
    has_draft = bool(
        probe_aux is not None
        and ((probe_aux is not None and probe_aux.mtp.present)
             or (probe_aux is not None and probe_aux.dspark.present))
    )
    if not has_draft:
        return DEFAULT_MTP_TOKENS, "no_structural_draft"
    needed = int(prompt_tokens) + out_toks
    if (model_limit > 0 and needed > model_limit) or (max_model_len is not None and needed > int(max_model_len)):
        return DEFAULT_MTP_TOKENS, "max_len_bounded"
    return prof_mtp, "profile"


def _curated_ckpt_safe_for_auto_profile(
    ckpt_qspec: QuantSpec | None, hw_family: str, model_spec: ModelSpec,
) -> bool:
    """Return True when a curated checkpoint matches the hardware generation's native ISA."""
    if ckpt_qspec is None:
        return False
    from dataclasses import replace as _replace_q

    from mindie_agent.sim.compose.inputs import _collect_quant_formats, _qspec_weight_formats

    probe_spec = _replace_q(model_spec, quant=Slot.of(ckpt_qspec), kv_dtype=str(ckpt_qspec.kv_dtype))
    all_fmts = set(_collect_quant_formats(probe_spec))
    weight_fmts = _qspec_weight_formats(ckpt_qspec)
    has_fp8_or_fp4 = any(("fp8" in f or "fp4" in f or "mxfp" in f) for f in all_fmts)
    has_int_weight = bool(weight_fmts & {"int8", "int4"})
    if hw_family == "a5":
        return has_fp8_or_fp4 and not has_int_weight
    if hw_family in {"a2", "a3"}:
        primary_wf = str(ckpt_qspec.weight_format or "").strip().lower()
        return (not has_fp8_or_fp4) and primary_wf != "int4"
    return False


def _resolve_production_profile_quant(
    *,
    model_spec: ModelSpec,
    sku: str,
    hw_family: str,
    role: str | None,
    ckpt_qspec: QuantSpec | None,
    target_proj: str,
    is_auto_va: bool,
    explicit_quant: bool,
    checkpoint_quant_declared: bool,
    eff_quant: _QuantOverride | None,
    used_curated_ckpt: bool,
    recommend: _RecommendConfig,
) -> tuple[_CaseRecord, _QuantOverride | None, bool]:
    """Compute structural production profile and decide whether curated checkpoint applies."""
    va_profile = _plain_case_object(recommend(
        model_spec, sku, hw_family, role=Slot.of(role) if role is not None else Slot(), model=Slot.of(model_spec),
    ))
    profile_quant = va_profile.get("quant")
    model_is_unquantized = (
        not model_spec.quant.present
        or (
            str(model_spec.quant.value.weight_format or "").strip().lower() in {"", "bf16", "fp16", "fp32", "float"}
            and str(model_spec.quant.value.expert_weight_format or "").strip().lower() in {"", "bf16", "fp16", "fp32", "float"}
        )
    )
    ckpt_safe_auto = _curated_ckpt_safe_for_auto_profile(ckpt_qspec, hw_family, model_spec)
    use_curated_for_profile = (
        ckpt_qspec is not None
        and (
            (va_profile.get("quant") is None and model_is_unquantized and ckpt_safe_auto)
            or curated_quant_compatible_with_profile(
                ckpt_qspec, str(profile_quant) if profile_quant else None,
                model_spec=model_spec, mlapo=bool(va_profile.get("mlapo")),
            )
        )
    )
    can_apply_profile = (
        not explicit_quant and not is_auto_va
        and not (checkpoint_quant_declared and model_spec.quant.present)
    )
    va_profile["quantization_action"] = (
        "curated_checkpoint_applied" if (is_auto_va and used_curated_ckpt) else
        "curated_checkpoint_applied" if (can_apply_profile and use_curated_for_profile) else
        "stack_default_quant_projection" if (is_auto_va and target_proj) else
        "explicit_quant_preserved" if explicit_quant else
        "checkpoint_quant_preserved" if (checkpoint_quant_declared and model_spec.quant.present) else
        "documented_alternative_applied" if va_profile.get("quant") is not None else
        "no_profile_override"
    )
    va_profile.setdefault("graph_capture_mode", None)
    if can_apply_profile:
        if use_curated_for_profile:
            return va_profile, ckpt_qspec, True
        if isinstance(profile_quant, Mapping):
            return va_profile, profile_quant, used_curated_ckpt
        return va_profile, _optional_text(profile_quant, "quant"), used_curated_ckpt
    return va_profile, eff_quant, used_curated_ckpt


def _stage_e_quant_class(model: ModelSpec) -> str:
    quant = model.quant.value if model.quant.present else None
    declared = model.quantization.strip().casefold()
    if declared.startswith("w4a16") or declared.endswith("_proxy") or declared in {"auto", "auto_va"}:
        return declared
    if "+" in declared and is_supported_effective_quant_class(declared):
        return declared
    if preset := _inputs.canonical_quant_preset_key(quant):
        return declared if is_supported_effective_quant_class(declared) else preset
    weight = quant.weight_format if quant is not None else model.weight_dtype
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(weight) or weight


def _match_curated_mixed_w8a8(
    model_keys: tuple[str, ...],
    *,
    hw_family: str,
) -> Slot[CheckpointQuantMap]:
    """Match a cache-free mixed static/dynamic W8A8 curated checkpoint by requested or canonical key."""
    from mindie_agent.sim.catalog.checkpoint_reader import (
        curated_default_rows,
        lookup_curated_checkpoint,
    )

    hw_low = hw_family.strip().lower()
    all_rows = curated_default_rows()
    for key in model_keys:
        rows = [(hw.strip().lower(), repo, opts) for m, hw, repo, _, opts in all_rows if m.strip().lower() == key]
        seen: set[str] = set()
        for _, repo, opts in [r for r in rows if r[0] == hw_low] + [r for r in rows if r[0] != hw_low]:
            cands = [repo]
            if isinstance(opts.get("w8a8_repo_id"), str) and opts["w8a8_repo_id"]:
                cands.append(str(opts["w8a8_repo_id"]))
            raw_alts = opts.get("alternatives")
            if isinstance(raw_alts, (list, tuple)):
                cands.extend(str(a) for a in raw_alts if isinstance(a, str) and a)
            for cand in cands:
                if cand in seen:
                    continue
                seen.add(cand)
                found = lookup_curated_checkpoint(cand)
                if not found.present:
                    continue
                qmap = found.value
                if qmap.source_format != "modelslim_description" or qmap.cache_rule.kv_tag or qmap.cache_rule.index_tag:
                    continue
                tags = frozenset(r.raw_tag.strip().lower() for r in qmap.rules if r.raw_tag.strip().lower() not in {"", "float"})
                if qmap.model_quant_type.strip().lower() == "w8a8_dynamic" and "w8a8" in tags and tags <= {"w8a8", "w8a8_dynamic"}:
                    return Slot.of(qmap)
    return Slot()


def _prepare_composed_model(
    *,
    model: _ModelInput,
    sku: str,
    hardware_backend: str,
    machine: Mapping[str, _CaseValue],
    production: bool,
    runtime_stack: _StackInput | None,
    quant: _QuantInput | None,
    kv_cache_dtype: str | None,
    indexer_kv_dtype: str | None,
    max_position_embeddings: int | None,
    layers: int | None,
    n_routed_experts: int | None,
    num_experts_per_tok: int | None,
    promote_dense_to_moe: bool,
    language_model_only: bool,
    has_declared_workload: bool,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS_FOR_QUANT,
    role: str | None = None,
    prefer_mtp_checkpoint: bool = False,
) -> tuple[ModelSpec, int, _CaseRecord | None, bool, WorkloadDomain, WorkUnitKind, RuntimeStackAdapter, CheckpointQuantMap, str]:
    """[Cohesive-Pipeline] Resolve the model, stack, and checkpoint before applying model overrides."""
    hw_family = _arch_key(sku)
    model_input = normalize_json_object(model) if isinstance(model, Mapping) else model
    quant_input = normalize_json_object(quant) if isinstance(quant, Mapping) else quant
    requested_stack = normalize_json_object(runtime_stack) if isinstance(runtime_stack, Mapping) else runtime_stack
    stack_identity = (requested_stack.get("stack_id") or requested_stack.get("name")
                      if isinstance(requested_stack, dict) else requested_stack)
    requested_stack_id = stack_identity.strip().lower().replace("_", "-") if isinstance(stack_identity, str) else None
    model_spec = _resolve_model_spec(
        model_input, hw_family=hw_family, language_model_only=language_model_only, runtime_stack=requested_stack_id,
    )
    model_spec = scope_composed_text_model(model_spec, has_declared_workload=has_declared_workload)
    model_limit = _resolve_max_position_embeddings(model_input, model_spec)
    if max_position_embeddings is not None:
        if type(max_position_embeddings) is not int or max_position_embeddings <= 0:
            raise ModelingError(f"max_position_embeddings_invalid:{max_position_embeddings!r}")
        model_limit = max_position_embeddings
        facts = {**_json_fields(model_spec.catalog_facts), "max_position_embeddings": model_limit}
        model_spec = replace(
            model_spec,
            catalog_facts=tuple(sorted(facts.items())),
            max_position_embeddings=model_limit,
        )
    workload_domain = infer_workload_domain(model_spec)
    work_unit_kind = default_work_unit_for_domain(workload_domain)
    hw_selector = (
        str(machine.get("architecture") or _arch_key(sku) or sku)
        if hardware_backend == "ascend" else hardware_backend
    )
    adapter = STACK_HOOKS.get().resolve_adapter(
        requested_stack=Slot.of(requested_stack) if requested_stack is not None else Slot(),
        workload_domain=workload_domain,
        work_unit=Slot.of(work_unit_kind) if work_unit_kind is not None else Slot(),
        hardware_family=Slot.of(hw_selector) if hw_selector is not None else Slot(),
    )
    machine_input = normalize_json_object(machine)
    hw_obj = parse_hardware(machine_input)
    checkpoint_map, ckpt_qspec, target_proj, auto_kv, auto_idx = resolve_checkpoint_quant_map(
        model_input,
        model_spec,
        sku=sku,
        hardware_obj=hw_obj,
        adapter=adapter,
        quant=quant_input,
        context_tokens=int(context_tokens),
    )
    quant_text = quant_input.strip().lower() if isinstance(quant_input, str) else ""
    quant_fields = _plain_case_object(quant_input) if isinstance(quant_input, dict) else {}
    curated_ckpt_swapped = False
    model_req = model_input.strip().lower() if isinstance(model_input, str) else ""
    model_canon = str(model_spec.name or "").strip().lower()
    if (
        hw_family in {"a2", "a3"}
        and quant_text in {"w8a8_dynamic", "w8a8c8"}
        and (checkpoint_map.provenance.origin == "explicit_synthetic_preset" or (model_req and model_req != model_canon))
    ):
        matched_mixed = _match_curated_mixed_w8a8(
            tuple(dict.fromkeys((k for k in (model_req, model_canon) if k), True)), hw_family=hw_family,
        )
        if matched_mixed.present:
            from mindie_agent.sim.catalog.checkpoint_reader import quant_spec_from_checkpoint_map

            mixed_map = matched_mixed.value
            if checkpoint_map.cache_rule.kv_tag or checkpoint_map.cache_rule.index_tag:
                mixed_map = replace(mixed_map, cache_rule=checkpoint_map.cache_rule)
            checkpoint_map = mixed_map
            ckpt_qspec = quant_spec_from_checkpoint_map(checkpoint_map)
            curated_ckpt_swapped = True
    if (
        prefer_mtp_checkpoint and quant_text
        and checkpoint_map.provenance.origin == "verified_checkpoint_descriptor"
        and not checkpoint_map.provenance.checkpoint_id.endswith("-mtp")
    ):
        from mindie_agent.sim.catalog.checkpoint_reader import (
            lookup_curated_checkpoint,
            quant_spec_from_checkpoint_map,
        )

        mtp_match = lookup_curated_checkpoint(f"{checkpoint_map.provenance.checkpoint_id}-mtp")
        if (mtp_match.present and mtp_match.value.model_quant_type == checkpoint_map.model_quant_type
                and not mtp_match.value.cache_rule.kv_tag):
            checkpoint_map = mtp_match.value
            ckpt_qspec = quant_spec_from_checkpoint_map(checkpoint_map)
            curated_ckpt_swapped = True

    is_auto_va = quant_text in {"auto_va", "auto"}
    explicit_quant = quant is not None and not is_auto_va
    checkpoint_quant_declared = model_spec.checkpoint_quant_declared
    va_profile: _CaseRecord | None = None
    eff_quant: _QuantOverride | None = ckpt_qspec if curated_ckpt_swapped else quant_input
    used_curated_ckpt = curated_ckpt_swapped
    if is_auto_va:
        eff_quant = ckpt_qspec if ckpt_qspec is not None else (target_proj or None)
        used_curated_ckpt = ckpt_qspec is not None
    recommend = stack_runtime_policy(adapter.capabilities().stack_id).recommend_config
    if production and workload_domain != "diffusion" and recommend.present:
        va_profile, eff_quant, used_curated_ckpt = _resolve_production_profile_quant(
            model_spec=model_spec, sku=sku, hw_family=hw_family, role=role,
            ckpt_qspec=ckpt_qspec, target_proj=target_proj,
            is_auto_va=is_auto_va, explicit_quant=explicit_quant,
            checkpoint_quant_declared=checkpoint_quant_declared,
            eff_quant=eff_quant, used_curated_ckpt=used_curated_ckpt, recommend=recommend.value,
        )
    if (
        hw_family in {"a2", "a3"}
        and eff_quant is not None
        and not isinstance(eff_quant, (str, Mapping))
        and model_spec.quant.present
        and "fp8" in str(model_spec.quant.value.index_dtype or "").lower()
    ):
        from dataclasses import replace as _replace_q
        model_spec = _replace_q(
            model_spec,
            quant=Slot.of(_replace_q(model_spec.quant.value, index_dtype="bf16", index_scale_dtype="none")),
        )
    quant_override = normalize_json_object(eff_quant) if isinstance(eff_quant, Mapping) else eff_quant
    if isinstance(quant_override, dict):
        raw_excl = quant_override.get("exclusions")
        excl_items = [str(item) for item in raw_excl] if isinstance(raw_excl, list) else []
        excl_set = set(excl_items)
        exp_fmt = str(quant_override.get("expert_weight_format") or "").strip().lower()
        if {"gdn", "attention", "mla", "gqa"} <= excl_set and exp_fmt in {"int4", "w4a8"}:
            extra_excl = [
                key for key in ("attn", "indexer", "shared_expert", "engram", "ple", "dense_mlp")
                if key not in excl_set
            ]
            if extra_excl:
                quant_override = {**quant_override, "exclusions": [*excl_items, *extra_excl]}
    model_spec = _apply_quant_override(model_spec, quant_override, machine_input)
    if target_proj in {"w4a8", "w4a8_dynamic"}:
        # The stack's W4A8 projection quantizes routed experts to INT4 and
        # keeps the other eligible matrices W8A8.
        projection_quant = _present_value(model_spec.quant)
        if projection_quant is None:
            raise TypeError("replace() should be called on dataclass instances")
        mixed = replace(projection_quant, weight_format="int8", weight_block=(0, 0))
        model_spec = _apply_quant_override(model_spec, mixed, machine_input)
    if (
        quant is None
        and not is_auto_va
        and not used_curated_ckpt
        and not checkpoint_quant_declared
        and (
            eff_quant is not None
            or (
                ckpt_qspec is not None
                and checkpoint_map.provenance.origin == "verified_checkpoint_descriptor"
                and not isinstance(model, Path)
            )
        )
    ):
        checkpoint_map = synthetic_checkpoint_quant_map(
            model_spec,
            canon=str(model_spec.name),
            native_dtype=checkpoint_map.native_float_dtype,
        )
    resolved_kv_dtype, resolved_idx_dtype = kv_cache_dtype, indexer_kv_dtype
    if is_auto_va:
        if resolved_kv_dtype is None and auto_kv:
            resolved_kv_dtype = str(auto_kv)
        if resolved_idx_dtype is None and auto_idx:
            resolved_idx_dtype = str(auto_idx)
    explicit_kv_in_quant = (
        checkpoint_map.cache_rule.provenance == "cli_override" and bool(checkpoint_map.cache_rule.kv_tag)
    ) or bool(quant_fields.get("kv_dtype"))
    explicit_idx_in_quant = bool(quant_fields.get("index_dtype"))
    unquantized_override = quant_text in {"bf16", "bfloat16", "fp16", "float16", "fp32"}
    if (production and va_profile is not None
            and not unquantized_override
            and not is_auto_va
            and not (checkpoint_quant_declared and not explicit_quant)):
        prof_flags = _optional_record(va_profile.get("tutorial_flags"), "tutorial_flags")
        if resolved_kv_dtype is None and not explicit_kv_in_quant and prof_flags.get("kv_cache_dtype"):
            resolved_kv_dtype = str(prof_flags["kv_cache_dtype"])
        if resolved_idx_dtype is None and not explicit_idx_in_quant and prof_flags.get("indexer_kv_dtype"):
            resolved_idx_dtype = str(prof_flags["indexer_kv_dtype"])
    from mindie_agent.sim.compose.operator_defaults import structural_v41_latent_mqa
    v41_structural = structural_v41_latent_mqa(model_spec.layer_plans)
    if (
        hw_family == "a5"
        and v41_structural
        and not explicit_kv_in_quant
        and not unquantized_override
        and (resolved_kv_dtype is None or str(resolved_kv_dtype).strip().lower() == "auto")
    ):
        inferred_auto_kv = auto_kv or resolve_auto_va_quant(model_spec, hw_family)[1]
        if inferred_auto_kv == "fp8_e4m3":
            resolved_kv_dtype = str(inferred_auto_kv)
    model_spec = _apply_cache_dtype_overrides(
        model_spec, kv_cache_dtype=resolved_kv_dtype, indexer_kv_dtype=resolved_idx_dtype,
    )
    if layers is not None:
        model_spec = ensure_native_mla_draft(model_spec, 1)
    model_spec = _apply_structural_overrides(
        model_spec, layers=layers, n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok, promote_dense_to_moe=promote_dense_to_moe,
    )
    if adapter.capabilities().stack_id != StackReleasePin.IDEAL_TARGET.value:
        validate_plane1_executable_model(
            model_spec, language_model_only=language_model_only, effective_quant_class=_stage_e_quant_class(model_spec),
        )
    return (
        model_spec, model_limit, va_profile, v41_structural,
        workload_domain, work_unit_kind, adapter, checkpoint_map, target_proj,
    )


_AutoValue: TypeAlias = "_CaseValue | Path | EfficiencyCurve | Mapping[str, _AutoValue]"


class _AutoDeploymentSolver(Protocol):
    def __call__(self, **options: _AutoValue) -> _CaseRecord: ...


_AUTO_DEPLOYMENT_SOLVER: _AutoDeploymentSolver | None = None


def register_auto_deployment_solver(solver: _AutoDeploymentSolver) -> None:
    """Register the L5b deployment solver invoked by auto-mode ``compose_case``."""
    global _AUTO_DEPLOYMENT_SOLVER
    _AUTO_DEPLOYMENT_SOLVER = solver


def _compose_auto_deployment(
    model: _ModelInput, hardware: _HardwareInput, axes: Mapping[str, int], *,
    num_devices: int | None, prompt_tokens: int | None, output_tokens: int | None,
    ttft_slo_ms: float | None, tpot_slo_ms: float | None, deployment: str | None,
    role: str | None = None, **options: _AutoValue,
) -> _CaseRecord:
    solver = _AUTO_DEPLOYMENT_SOLVER
    if solver is None:
        raise ModelingError("auto_deployment_solver_unregistered")

    eff_dep = deployment if deployment is not None else role
    validated_dep = validate_deployment_mode(eff_dep if eff_dep is not None else JsonNull.NULL)
    direct_keys = set(_COMPOSE_OPTION_GROUPS["auto"])
    direct_opts = {k: v for k, v in options.items() if k in direct_keys and k != "admission_mode"}
    extra_opts = {k: v for k, v in options.items() if k not in direct_keys and v is not None}
    solved = solver(
        model=model, admission_mode=options["admission_mode"], hardware=hardware, num_devices=_integer(num_devices),
        prompt_tokens=_integer(prompt_tokens), output_tokens=_integer(output_tokens),
        ttft_sla_ms=(None if ttft_slo_ms is None else float(ttft_slo_ms)),
        tpot_sla_ms=(None if tpot_slo_ms is None else float(tpot_slo_ms)),
        allow_unconstrained_ttft=(ttft_slo_ms is None),
        deployment_mode=validated_dep, pinned_parallel=axes,
        compose_overrides=extra_opts or None,
        **direct_opts,
    )
    if not solved.get("feasible") or solved.get("recommended_case") is None:
        raise ModelingError(
            f"auto_deployment_infeasible:{model}:{hardware}:devices={num_devices}:tpot={tpot_slo_ms}"
        )
    return deepcopy(_record(solved["recommended_case"], "recommended_case"))


def _prepare_spec_and_block_size(
    model_spec: ModelSpec, *, canonical_track: str, mtp_tokens: int,
    allow_synthetic_gqa_draft: bool | None, spec_method_norm: str | None,
    block_size: int | None, va_profile: Mapping[str, _CaseValue] | None, tp: int,
    stack_id: str = "", hw_family: str = "",
    runtime_policy: StackRuntimePolicy | None = None,
    draft_model: str | None = None,
) -> tuple[ModelSpec, Slot[int]]:
    from mindie_agent.sim.schema.stack import align_manager_block_size
    runtime_policy = runtime_policy or stack_runtime_policy(stack_id)
    speculation = runtime_policy.speculation

    optimization_mode = "modeling" if canonical_track == "target" else "simulation"
    allow_gqa_draft = bool(allow_synthetic_gqa_draft)
    if allow_gqa_draft and optimization_mode != "modeling":
        raise ModelingError(
            "simulation_mode_forbids_synthetic_gqa_draft:"
            "actual_deployment_requires_real_speculative_checkpoint"
        )
    attach = speculation.attach_companion
    if draft_model is not None:
        if (mtp_tokens <= 0 or not attach.present or spec_method_norm is None
                or spec_method_norm in speculation.zero_neural_methods
                or not isinstance(draft_model, str) or not draft_model.strip()):
            raise ModelingError("draft_model_requires_eligible_speculative_method_and_checkpoint")
        select_companion = attach.value
        if not _accepts_draft_model(select_companion):
            raise ModelingError("stack_speculative_checkpoint_selection_unsupported")
        model_spec = select_companion(
            model_spec, spec_method_norm, hw_family=hw_family, tp=tp, proposals=mtp_tokens,
            draft_model=Slot.of(draft_model),
        )
    elif mtp_tokens > 0 and attach.present and spec_method_norm in speculation.companion_methods:
        model_spec = attach.value(model_spec, spec_method_norm, hw_family=hw_family, tp=tp, proposals=mtp_tokens)
    method = "dflash" if "dflash2" in speculation.companion_methods and spec_method_norm == "dflash2" else spec_method_norm
    if mtp_tokens > 0 or method:
        model_spec = prepare_speculation(
            model_spec, mtp_tokens,
            allow_synthetic_gqa=allow_gqa_draft or mtp_tokens == 0,
            spec_method=method,
        )
    is_paired_sfa = model_spec.cache_policy.cache_allocator == "paired_sfa"
    if block_size is not None:
        explicit_blk = int(block_size)
        if runtime_policy.validate_index_block_size.present:
            runtime_policy.validate_index_block_size.value(
                model_spec, kv_block_size=explicit_blk, require_v1_bounds=True,
            )
        return model_spec, Slot.of(explicit_blk)
    profile_block_size = (va_profile or {}).get("kv_block_size")
    resolved_block_size = Slot.of(_integer(profile_block_size)) if profile_block_size else Slot.empty()
    if is_paired_sfa and runtime_policy.index_kernel_block_size.present:
        from mindie_agent.sim.catalog.paired_sfa import minimum_block_size

        idx_kblock = runtime_policy.index_kernel_block_size.value
        base_block_size = resolved_block_size.value_or(DEFAULT_BLOCK_SIZE)
        aligned_min = minimum_block_size(
            model_spec,
            tp=tp,
            proposals=mtp_tokens,
            kernel_block_size=Slot.of(idx_kblock),
            base_block_size=base_block_size,
        )
        resolved_block_size = Slot.of(
            aligned_min
            if aligned_min > 0
            else align_manager_block_size(0, idx_kblock, base_block_size=base_block_size)
        )
    return model_spec, resolved_block_size


def _project_stack_record(value: StackValue, key: str) -> _CaseRecord:
    """Decode a record stored as pairs in ResolvedStackOptions."""
    wire = project_json(value)
    if not isinstance(wire, list):
        raise ModelingError(f"{key}_invalid_stack_projection")
    record: _CaseRecord = {}
    for entry in wire:
        if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
            raise ModelingError(f"{key}_invalid_stack_projection")
        record[entry[0]] = entry[1]
    return record


def _compose_explicit_case(
    model: _ModelInput, hardware: _HardwareInput, axes: Mapping[str, int], norm_role: str | None,
    *, graph_capture_mode: str | None, raw_eager: bool, feature_track: str,
    va_recommended: bool | None, machine_options: _MachineOptions, model_options: _ModelOptions,
    mtp_options: _MtpOptions, scenario_options: _ScenarioOptions, policy_options: _PolicyOptions,
    runtime_options: _RuntimeOptions, cp_options: _CpOptions, stack_options: _StackOptions,
    moe_comm_mode: str | None, block_size: int | None, allow_synthetic_gqa_draft: bool | None,
) -> tuple[_CaseRecord, RuntimeStackAdapter, CheckpointQuantMap, _CaseRecord]:
    """[Cohesive-Pipeline] Resolve explicit case options and assemble the resulting case wire."""
    resolved_axes = {k: int(v) for k, v in axes.items() if v is not None}
    if graph_capture_mode is not None and graph_capture_mode not in CAPTURE_MODES:
        raise ModelingError(f"invalid_graph_capture_mode:{graph_capture_mode}")

    sku, hardware_backend, machine = _materialize_machine(
        hardware,
        required_devices=resolved_axes["dp"] * resolved_axes["tp"] * resolved_axes["pp"] * resolved_axes["pcp"],
        **machine_options,
    )
    ascend_backend = hardware_backend == "ascend"
    from mindie_agent.sim.feature_mechanisms import normalize_feature_track
    canonical_track = normalize_feature_track(feature_track) if ascend_backend else "shipping"
    explicit_eplb = policy_options.get("enable_force_eplb") or "force_eplb" in (stack_options["optimizations"] or ())
    track_raw_eager = canonical_track == "eager" or bool(raw_eager and explicit_eplb)
    if track_raw_eager:
        raw_eager = True
        canonical_track = "eager"
    if raw_eager and va_recommended:
        raise ModelingError("raw_eager_conflicts_with_explicit_fusion")
    production = ascend_backend and va_recommended is not False and not raw_eager

    raw_spec_method = mtp_options["spec_method"]
    spec_method_norm = _present_value(normalize_speculative_method("" if raw_spec_method is None else raw_spec_method))
    prefer_mtp_checkpoint = bool(
        (spec_method_norm == "mtp" or (spec_method_norm is None and bool(mtp_options["mtp_proposal_tokens"])))
        and (mtp_options["mtp_proposal_tokens"] is None or int(mtp_options["mtp_proposal_tokens"]) > 0)
    )
    (
        model_spec, model_limit, va_profile, v41_structural,
        workload_domain, work_unit_kind, adapter, checkpoint_map, target_proj,
    ) = _prepare_composed_model(
        model=model, sku=sku, hardware_backend=hardware_backend, machine=machine,
        production=production, runtime_stack=stack_options["runtime_stack"],
        context_tokens=int(scenario_options.get("prompt_tokens") or DEFAULT_CONTEXT_TOKENS_FOR_QUANT),
        has_declared_workload=scenario_options["prompt_tokens"] is not None
        and scenario_options["output_tokens"] is not None,
        role=norm_role, prefer_mtp_checkpoint=prefer_mtp_checkpoint, **model_options,
    )
    validate_expert_partition(model_spec, resolved_axes["ep"])
    stack_id = adapter.capabilities().stack_id
    runtime_policy = stack_runtime_policy(stack_id)
    speculation = runtime_policy.speculation
    if stack_id == "raw-eager" and not raw_eager:
        raw_eager = True
        canonical_track = "eager"
        track_raw_eager = True
        production = False
    if workload_domain == "diffusion":
        production = False
    mtp_tokens, mtp_source = _resolve_mtp_policy(
        raw_eager=raw_eager, production=production, va_profile=va_profile,
        model_spec=model_spec, model_limit=model_limit,
        prompt_tokens=scenario_options["prompt_tokens"],
        output_tokens=scenario_options["output_tokens"],
        ttft_slo_ms=scenario_options["ttft_slo_ms"],
        tpot_slo_ms=scenario_options["tpot_slo_ms"],
        require_scenario=scenario_options["require_scenario"],
        max_model_len=scenario_options["max_model_len"],
        mtp_proposal_tokens=mtp_options["mtp_proposal_tokens"], spec_method=raw_spec_method,
        speculation=speculation,
    )
    model_spec, resolved_block_size = _prepare_spec_and_block_size(
        model_spec, canonical_track=canonical_track, mtp_tokens=mtp_tokens,
        allow_synthetic_gqa_draft=allow_synthetic_gqa_draft,
        spec_method_norm=spec_method_norm, block_size=block_size,
        va_profile=va_profile, tp=resolved_axes["tp"], stack_id=stack_id, hw_family=_arch_key(sku), runtime_policy=runtime_policy,
        draft_model=mtp_options["draft_model"],
    )
    if spec_method_norm == "dflash2":
        spec_method_norm = "dflash"

    notes: list[_CaseRecord] = []
    exclude_set = frozenset(
        str(x).strip() for x in stack_options["exclude_optimizations"] if str(x).strip()
    )
    if policy_options["enable_mlapo"] is not None and not isinstance(policy_options["enable_mlapo"], bool):
        raise ModelingError(f"enable_mlapo_requires_bool:{policy_options['enable_mlapo']!r}")
    if policy_options["mix_placement"] is not None and not isinstance(policy_options["mix_placement"], bool):
        raise ModelingError(f"mix_placement_requires_bool:{policy_options['mix_placement']!r}")
    policy_out = _resolve_domain2_policy(
        sku=sku, hardware_backend=hardware_backend, production=production,
        va_recommended=va_recommended, raw_eager=raw_eager,
        va_profile=va_profile, model_spec=model_spec, axes=resolved_axes,
        graph_capture_mode=graph_capture_mode,
        mtp_tokens=mtp_tokens, mtp_source=mtp_source,
        exclude_set=exclude_set, notes=notes, canonical_track=canonical_track,
        norm_role=norm_role, runtime_policy=runtime_policy,
        sp=policy_options["sp"],
        enable_torch_compile=policy_options["enable_torch_compile"],
        multistream_overlap_shared_expert=policy_options["multistream_overlap_shared_expert"],
        engram_cpu_offload=policy_options["engram_cpu_offload"],
        enable_shared_expert_dp=policy_options["enable_shared_expert_dp"],
        enable_flashcomm1=policy_options["enable_flashcomm1"],
        enable_fused_mc2=policy_options["enable_fused_mc2"],
        enable_prefill_mc2=policy_options["enable_prefill_mc2"],
        enable_mlapo=policy_options["enable_mlapo"],
        mix_placement=policy_options["mix_placement"],
    )

    is_zero_neural_spec = bool(spec_method_norm and spec_method_norm in speculation.zero_neural_methods)
    if not is_zero_neural_spec:
        model_spec = ensure_native_mla_draft(model_spec, mtp_tokens)
    if mtp_tokens > 0 and not is_zero_neural_spec:
        aux = model_spec.auxiliary
        if not aux.present or (not aux.value.mtp.present and not aux.value.dspark.present):
            raise ModelingError("draft_structure_required_for_mtp_proposal_tokens")
    acceptance_source: SpeculativeAcceptanceSource | None = None
    resolved_mtp_accept = mtp_options["observed_acceptance_length"]
    if resolved_mtp_accept is not None:
        acceptance_source = "measured"
    elif mtp_options["mtp_acceptance_length"] is not None:
        resolved_mtp_accept = mtp_options["mtp_acceptance_length"]
        acceptance_source = "explicit"
    if resolved_mtp_accept is not None:
        validate_speculative_acceptance(mtp_tokens, resolved_mtp_accept)

    (requests, slo_dict, resolved_max_model_len,
     resolved_max_seqs, resolved_max_batched, scenario_declared) = _resolve_scenario_and_slo(
        model_limit=model_limit, mtp_tokens=mtp_tokens, role=norm_role, **scenario_options,
    )

    single_spine_rt_opts = _StackRuntimeOptions(
        **runtime_options, **cp_options, max_num_batched_tokens=int(resolved_max_batched),
        spec_method=spec_method_norm, moe_comm_mode=moe_comm_mode,
    )
    single_spine_policy_opts: _StackPolicyOptions = {
        **policy_options,
        "sp": None if resolved_axes["tp"] == 1 and policy_out["enable_flashcomm1"] is True else bool(policy_out["sp"]),
        "enable_flashcomm1": policy_out["enable_flashcomm1"],
        "graph_capture_mode": str(policy_out["graph_capture_mode"]),
    }
    resolved_opts, eff_mtp_tokens, single_spine_meta = (
        _prepare_stack_binding(
            adapter=adapter, model_spec=model_spec, checkpoint_map=checkpoint_map,
            target_quant_projection=target_proj, machine=machine, axes=resolved_axes,
            workload_domain=workload_domain, work_unit_kind=work_unit_kind,
            canonical_track=canonical_track, raw_eager=raw_eager, norm_role=norm_role,
            mtp_tokens=mtp_tokens,
            mtp_acceptance_length=resolved_mtp_accept,
            resolved_max_seqs=resolved_max_seqs,
            resolved_block_size=resolved_block_size.value_or(DEFAULT_BLOCK_SIZE), model_options=model_options,
            policy_options=single_spine_policy_opts, runtime_options=single_spine_rt_opts,
            scenario_options=scenario_options, stack_options=stack_options,
        )
    )
    eff_stack_opts = dict(resolved_opts.effective_mechanisms)
    effective_runtime_options = runtime_options.copy()
    if norm_role == "pd_decode" and "scoped_linear_sharding" in eff_stack_opts:
        placements = _project_stack_record(eff_stack_opts["scoped_linear_sharding"], "scoped_linear_sharding")
        plan = effective_runtime_options["linear_sharding"]
        for role, width in placements.items():
            plan = plan.with_width(LinearShardingRole(role), wire_integer(project_json(width), role))
        effective_runtime_options["linear_sharding"] = plan
    force_eplb_mode = str(eff_stack_opts.get("force_eplb_mode", "off"))
    if policy_options.get("enable_force_eplb") and force_eplb_mode == "off":
        raise ModelingError(f"force_eplb_stack_unsupported:{stack_id}")
    if (
        effective_runtime_options.get("recover_ssm") is None
        and workload_domain != "diffusion"
        and not raw_eager
        and bool(eff_stack_opts.get("recoverssm_enabled", False))
    ):
        effective_runtime_options["recover_ssm"] = True

    model_spec = _tier4_router_spec(model_spec, sku, raw_eager=raw_eager)
    if ascend_backend and _arch_key(sku) == "a5" and workload_domain != "diffusion":
        from mindie_agent.sim.compose.operator_defaults import resolve_packed_indexed_mla_cache
        resolve_packed_cache: Callable[[ModelSpec], ModelSpec] = resolve_packed_indexed_mla_cache
        model_spec = resolve_packed_cache(model_spec)
    model_dict = _record(_to_jsonable(model_spec.to_dict()), "model")
    model_dict["n_routed_experts"] = int(model_spec.num_experts)
    model_dict["num_experts_per_tok"] = int(model_spec.top_k)

    eff_mtp_accept = resolved_mtp_accept
    if not eff_mtp_tokens:
        eff_mtp_accept = 1.0
    elif resolved_mtp_accept is not None and eff_mtp_tokens != mtp_tokens:
        # A mean for the original width does not determine the mean for a truncated block.
        eff_mtp_accept, acceptance_source = None, None
    return _assemble_composed_case(
        model_spec, model_dict, machine, requests, slo_dict,
        resolved_axes=resolved_axes, sku=sku, hardware_backend=hardware_backend,
        ascend_backend=ascend_backend, workload_domain=workload_domain,
        stack_id=stack_id, single_spine_meta=single_spine_meta,
        norm_role=norm_role, scenario_declared=scenario_declared,
        policy_out=policy_out, raw_eager=raw_eager, moe_comm_mode=moe_comm_mode,
        mtp_tokens=eff_mtp_tokens, resolved_mtp_accept=eff_mtp_accept, acceptance_source=acceptance_source,
        resolved_max_seqs=resolved_max_seqs, resolved_max_batched=resolved_max_batched,
        resolved_max_model_len=resolved_max_model_len, resolved_block_size=resolved_block_size,
        graph_capture_mode=graph_capture_mode, canonical_track=canonical_track,
        track_raw_eager=track_raw_eager, va_profile=va_profile, va_recommended=va_recommended,
        v41_structural=v41_structural, notes=notes, policy_options=policy_options,
        runtime_options=effective_runtime_options, force_eplb_mode=force_eplb_mode,
        eff_stack_opts=eff_stack_opts,
        recover_ssm_explicit=(runtime_options["recover_ssm"] is not None),
        cp_options=cp_options, stack_options=stack_options,
    ), adapter, checkpoint_map, single_spine_meta


def _assemble_composed_case(
    model_spec: ModelSpec, model_dict: _CaseRecord, machine: _CaseRecord,
    requests: list[_CaseRecord], slo_dict: dict[str, float], *,
    resolved_axes: Mapping[str, int], sku: str, hardware_backend: str,
    ascend_backend: bool, workload_domain: str, stack_id: str, single_spine_meta: _CaseRecord,
    norm_role: str | None, scenario_declared: bool, policy_out: _Domain2Policy,
    raw_eager: bool, moe_comm_mode: str | None, mtp_tokens: int,
    resolved_mtp_accept: float | None, acceptance_source: SpeculativeAcceptanceSource | None,
    resolved_max_seqs: int, resolved_max_batched: int, resolved_max_model_len: int,
    resolved_block_size: Slot[int], graph_capture_mode: str | None, canonical_track: str,
    track_raw_eager: bool, va_profile: Mapping[str, _CaseValue] | None, va_recommended: bool | None,
    v41_structural: bool, notes: list[_CaseRecord], policy_options: _PolicyOptions,
    runtime_options: _RuntimeOptions, recover_ssm_explicit: bool, force_eplb_mode: str,
    eff_stack_opts: Mapping[str, StackValue],
    cp_options: _CpOptions, stack_options: _StackOptions,
) -> _CaseRecord:
    """[Cohesive-Pipeline] Assemble runtime, model, machine, and scenario declarations for the case."""
    execution_policy = dict(policy_out["execution_policy"])
    runtime_meta: _CaseRecord = {
        "sp": bool(policy_out["sp"]),
        "moe_dispatch_quantization": "routed_expert",
        "scenario_declared": bool(scenario_declared),
        "stack_id": stack_id,
        "workload_domain": workload_domain,
        "single_spine": single_spine_meta,
        **({"deployment_role": norm_role} if norm_role else {}),
        **({"raw_eager": True} if raw_eager else {}),
        "execution_policy": execution_policy,
    }
    contract_inputs = _mapping(single_spine_meta["contract_inputs"], "contract_inputs")
    requested_options = _mapping(contract_inputs["requested_options"], "requested_options")
    runtime_meta.update({key: requested_options[key] for key in PROVIDER_DECLARATION_FIELDS if key in requested_options})
    if ascend_backend:
        runtime_meta.setdefault("arch_family", _arch_key(sku).upper())
    for key in ("moe_dynamic_comm_enabled", "moe_dynamic_default_max_seqs"):
        if key in eff_stack_opts:
            runtime_meta[key] = project_json(eff_stack_opts[key])
    for key in ("scoped_tp_config", "qwen4_exp_length_sync"):
        if key in eff_stack_opts:
            runtime_meta[key] = _project_stack_record(eff_stack_opts[key], key)
    if policy_out["engram_offload"]:
        host_binding: tuple[_CaseRecord, _CaseRecord] = bind_sku_host_dma_rates(machine)
        machine, host_rates = host_binding
        execution_policy["host_dma_sources"] = {
            "h2d": host_rates["h2d_source"],
            "host_memory": host_rates["host_memory_source"],
        }
    if policy_out.get("moe_route"):
        runtime_meta["moe_route"] = deepcopy(policy_out["moe_route"])
    if policy_out.get("shipping_collective_policy"):
        runtime_meta["shipping_collective_policy"] = deepcopy(policy_out["shipping_collective_policy"])
    if policy_out["mso"].specified:
        runtime_meta["multistream_overlap_shared_expert"] = policy_out["mso"].value
    if moe_comm_mode is not None:
        runtime_meta["moe_comm_mode"] = str(moe_comm_mode)
    has_draft_mode = False
    if mtp_tokens > 0:
        mtp_draft = (_present_value(model_spec.auxiliary.value.mtp) if model_spec.auxiliary.present else None)
        dspark_draft = (_present_value(model_spec.auxiliary.value.dspark) if model_spec.auxiliary.present else None)
        eff_spec_method = str(requested_options.get("spec_method") or "").strip().lower()
        if eff_spec_method:
            runtime_meta["spec_method"] = eff_spec_method
        if mtp_draft is not None or dspark_draft is not None:
            use_block = dspark_draft is not None and (
                eff_spec_method in {"dspark", "dflash"} or mtp_draft is None
            )
            runtime_meta["draft_mode"] = "dspark" if use_block else "mtp"
            has_draft_mode = True
        elif eff_spec_method in stack_runtime_policy(stack_id).speculation.zero_neural_methods:
            runtime_meta["draft_mode"] = eff_spec_method
            has_draft_mode = True
        if bool(mtp_draft is not None and mtp_draft.is_synthetic):
            runtime_meta["allow_synthetic_gqa_draft"] = True
        runtime_meta["draft_proposal_tokens"] = mtp_tokens
    if runtime_options.get("draft_max_model_len") is not None:
        raw_dml = runtime_options["draft_max_model_len"]
        if isinstance(raw_dml, bool) or not isinstance(raw_dml, int) or raw_dml < 1:
            raise ModelingError(f"invalid_draft_max_model_len:{raw_dml!r}")
        # Explicit draft modes refer to slot declarations; only the implicit
        # selection historically reads the draft's position limit.
        draft_dml = 0
        if not has_draft_mode and model_spec.auxiliary.present:
            draft_aux = model_spec.auxiliary.value
            draft_spec = _present_value(draft_aux.mtp) or _present_value(draft_aux.dspark)
            if draft_spec is not None:
                draft_dml = draft_spec.max_position_embeddings
        draft_limit = int(draft_dml or 0)
        if draft_limit > 0 and raw_dml > draft_limit:
            raise ModelingError(
                f"draft_max_model_len_exceeds_draft_max_position_embeddings:{raw_dml}>{draft_limit}"
            )
        runtime_meta["draft_max_model_len"] = int(raw_dml)
    if runtime_options.get("draft_enforce_eager") is not None:
        runtime_meta["draft_enforce_eager"] = bool(runtime_options["draft_enforce_eager"])
    if policy_out["enable_shared_expert_dp"]:
        runtime_meta["enable_shared_expert_dp"] = True

    _apply_cp_flags(
        runtime_meta,
        model_spec=model_spec,
        parallel_dict={
            "dp": resolved_axes["dp"], "tp": resolved_axes["tp"], "pp": resolved_axes["pp"],
            "ep": resolved_axes["ep"], "cp": resolved_axes["dcp"], "dcp": resolved_axes["dcp"],
            "pcp": resolved_axes["pcp"],
            "redundant_experts_per_rank": int(runtime_options["redundant_experts_per_rank"]),
        },
        **cp_options,
    )
    tutorial_flags = {
        name: value for name, value in (
            ("enable_flashcomm1", policy_out["enable_flashcomm1"]),
            ("enable_fused_mc2", policy_out["enable_fused_mc2"]),
            ("enable_prefill_mc2", policy_out["enable_prefill_mc2"]),
        ) if value is not None
    }
    if tutorial_flags:
        runtime_meta["stack_extra_config"] = tutorial_flags

    runtime_dict = _build_runtime_dict(
        axes=resolved_axes, machine=machine, model_spec=model_spec,
        policy_out=policy_out, runtime_meta=runtime_meta,
        resolved_max_seqs=resolved_max_seqs, resolved_max_batched=resolved_max_batched,
        resolved_max_model_len=resolved_max_model_len, resolved_block_size=resolved_block_size,
        mtp_tokens=mtp_tokens, mtp_acceptance_length=resolved_mtp_accept, acceptance_source=acceptance_source,
        **runtime_options,
    )
    caller_explicit = frozenset(
        name for name, explicit in (
            ("graph_capture_mode", graph_capture_mode is not None),
            ("sp", bool(policy_out["explicit_sp"])),
            ("enable_torch_compile", policy_options["enable_torch_compile"] is not None),
            ("enable_npugraph_ex", runtime_options["enable_npugraph_ex"] is not None),
            ("multistream_overlap_shared_expert", (
                policy_options["multistream_overlap_shared_expert"].specified
                or policy_options["mix_placement"] is True
            )),
            ("moe_comm_mode", moe_comm_mode is not None),
            ("enable_fused_mc2", policy_options["enable_fused_mc2"] is not None or (
                canonical_track in {"shipping", "proposed"} and (
                    policy_out["enable_fused_mc2"] == 0
                    or (policy_out["mso"].value_or(False) and policy_out["execution_policy"].get("mso_source") == "caller")
                )
            )),
            ("enable_flashcomm1", policy_options["enable_flashcomm1"] is not None),
            ("recover_ssm", recover_ssm_explicit),
        ) if explicit
    )
    raw_shipping_collective = policy_out.get("shipping_collective_policy")
    shipping_collective: Mapping[str, _CaseValue] | None = (
        raw_shipping_collective if isinstance(raw_shipping_collective, Mapping) else None
    )
    _apply_stack_and_lowerings(
        runtime_dict,
        model_spec=model_spec, model_dict=model_dict, machine=machine,
        sku=sku, hardware_backend=hardware_backend, workload_domain=workload_domain,
        stack_id=stack_id, norm_role=norm_role,
        va_profile=va_profile, va_recommended=va_recommended, raw_eager=raw_eager,
        track_raw_eager=track_raw_eager, canonical_track=canonical_track,
        caller_explicit=caller_explicit, tutorial_flags=tutorial_flags, v41_structural=v41_structural,
        axes=resolved_axes, notes=notes,
        runtime_stack=stack_options["runtime_stack"], optimizations=stack_options["optimizations"],
        exclude_optimizations=stack_options["exclude_optimizations"], _stack_phase=stack_options["_stack_phase"],
        diffusion_options=stack_options["diffusion_options"],
        mtp_tokens=mtp_tokens,
        sp_enabled=bool(policy_out["sp"]),
        enable_pcp_o_proj_weight_sharding=cp_options["enable_pcp_o_proj_weight_sharding"],
        single_spine_meta=single_spine_meta,
        shipping_collective_policy=shipping_collective,
        enable_mlapo=policy_options["enable_mlapo"],
    )
    if eff_stack_opts.get("dense_sp_model_gated") is True and all(layer.ffn != "moe" for layer in model_spec.layer_plans):
        kernels = _optional_record(runtime_dict.get("kernels"), "kernels")
        if "sequence_parallel" in kernels:
            _record(kernels["sequence_parallel"], "sequence_parallel")["dense_sp_model_gated"] = True

    if force_eplb_mode != "off":
        transport = str(eff_stack_opts.get("force_eplb_transport") or "")
        if transport not in {"alltoall", "mc2", "allgather"}:
            raise ModelingError("force_eplb_stack_requires_realized_transport")
        runtime_dict["routing"] = {**_mapping(runtime_dict.get("routing", {}), "routing"), "policy": "balanced"}
        _record(runtime_dict["metadata"], "metadata").update(
            force_eplb_mode=force_eplb_mode, force_eplb_transport=transport,
            moe_comm_mode=transport,
        )
        runtime_dict["moe_recipe"] = "alltoall"
        kernels = _record(runtime_dict.setdefault("kernels", {}), "kernels")
        if transport != "mc2":
            kernels.pop("native_moe_protocol", None)
            kernels["force_eplb_source"] = {"kind": f"ascend_{transport}_force_eplb", "global_bs": 0}
        else:
            kernels["force_eplb_source"] = {"kind": f"ascend_{force_eplb_mode}", "global_bs": 0}
            protocol = "arch35_fullmesh" if _arch_key(sku) == "a5" else "arch22_v2_caller"
            kernels["native_moe_protocol"] = {"kind": protocol, "global_bs": 0}
            if force_eplb_mode == "mc2_tp":
                kernels["moe_token_partition"] = {
                    "kind": "ascend_mc2_tp_slice", "padding": "right_to_tp", "layer_scopes": ("body",),
                }
    mtp_lm_head_allgather_passes = eff_stack_opts.get("mtp_lm_head_allgather_passes")
    if type(mtp_lm_head_allgather_passes) is int:
        _record(runtime_dict["metadata"], "metadata")["mtp_lm_head_allgather_passes"] = mtp_lm_head_allgather_passes
    machine_wire = _to_jsonable(machine)
    case_dict: _CaseRecord = {
        "model": model_dict,
        "machine": machine_wire,
        "runtime": runtime_dict,
        "workload": {"requests": requests},
        "slo": slo_dict,
    }
    return case_dict


_COMPOSE_OPTION_GROUPS: dict[str, tuple[str, ...]] = {
    "derivation": (
        "hardware_derivation", "aic_count", "aiv_count", "memory_bytes", "hbm_peak_bytes_per_s",
        "hbm_efficiency", "mte2_ceiling_bytes_per_s", "mte2_efficiency",
    ),
    "auto": (
        "quant", "layers", "ranks_per_node", "topology_preset", "va_recommended",
        "raw_eager", "feature_track", "runtime_stack", "optimizations",
        "exclude_optimizations", "engram_cpu_offload", "multistream_overlap_shared_expert",
        "enable_shared_expert_dp", "sp", "graph_capture_mode", "mtp_proposal_tokens",
        "mtp_acceptance_length", "observed_acceptance_length", "kv_cache_dtype", "indexer_kv_dtype",
        "diffusion_options",
    ),
    "auto_extra": (
        "submission", "language_model_only", "admission_mode", "stack_version",
        "enable_fused_mc2", "enable_prefill_mc2", "enable_flashcomm1",
        "enable_torch_compile", "recover_ssm", "block_size",
        "allow_synthetic_gqa_draft", "max_position_embeddings", "enable_force_eplb",
        "enable_mlapo", "mix_placement", "sparse_kv_offload",
        "scoped_tp_config", "installed_providers", "config_package_evidence", "pd_kv_transfer",
        "spec_method", "draft_model",
        "inter_node_bw_gbps", "intra_node_bw_gbps", "intra_package_bw_gbps",
        "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
        "inter_node_latency_us", "intra_node_latency_us", "intra_package_latency_us",
        "superpod_size", "superpod_bw_gbps", "inter_pod_bw_gbps",
        "intra_bw_4p_gbps", "intra_bw_8p_gbps",
    ),
    "machine_options": (
        "num_devices", "ranks_per_node", "topology_preset",
        "inter_node_bw_gbps", "intra_node_bw_gbps", "intra_package_bw_gbps",
        "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
        "inter_node_latency_us", "intra_node_latency_us", "intra_package_latency_us",
        "superpod_size", "superpod_bw_gbps", "inter_pod_bw_gbps",
        "intra_bw_4p_gbps", "intra_bw_8p_gbps",
    ),
    "model_options": (
        "quant", "kv_cache_dtype", "indexer_kv_dtype", "max_position_embeddings", "layers",
        "n_routed_experts", "num_experts_per_tok", "promote_dense_to_moe",
    ),
    "mtp_options": ("mtp_proposal_tokens", "mtp_acceptance_length", "observed_acceptance_length", "spec_method", "draft_model"),
    "scenario_options": (
        "prompt_tokens", "output_tokens", "concurrency", "prefix_tokens",
        "arrival_gap_ms", "ttft_slo_ms", "tpot_slo_ms", "require_scenario",
        "max_model_len", "max_num_seqs", "max_num_batched_tokens", "prefix_cache_key",
    ),
    "policy_options": (
        "sp", "enable_torch_compile", "multistream_overlap_shared_expert",
        "engram_cpu_offload", "enable_shared_expert_dp", "enable_flashcomm1",
        "enable_fused_mc2", "enable_prefill_mc2", "enable_force_eplb",
        "enable_mlapo", "mix_placement",
    ),
    "runtime_options": (
        "linear_sharding", "redundant_experts_per_rank",
        "collective_startup_mode", "matrix_compute_policy", "recover_ssm",
        "prefix_cache_mode", "prefix_read_mode", "homogeneous_graph_reuse",
        "enable_chunked_prefill", "async_scheduling", "enable_npugraph_ex",
        "pp_layer_partition", "draft_max_model_len", "draft_enforce_eager", "submission",
    ),
    "cp_options": (
        "enable_pcp_o_proj_weight_sharding", "enable_sfa_dcp_sharded_indexer",
        "dcp_q_replicate",
    ),
    "stack_options": (
        "runtime_stack", "stack_version", "optimizations", "exclude_optimizations", "_stack_phase", "diffusion_options", "sparse_kv_offload",
        "scoped_tp_config", "installed_providers", "config_package_evidence", "pd_kv_transfer",
    ),
}


def _select_group(scope: Mapping[str, _T], group: str) -> dict[str, _T]:
    return {key: scope[key] for key in _COMPOSE_OPTION_GROUPS[group]}


def compose_case(
    model: _ModelInput,
    hardware: _HardwareInput = "a3",
    tp: int | None = None,
    dp: int | None = None,
    ep: int | None = None,
    pp: int | None = None,
    pcp: int | None = None,
    dcp: int | None = None,
    sp: bool | None = None,
    num_devices: int | None = None,
    ranks_per_node: int | None = None,
    quant: _QuantInput | None = None,
    layers: int | None = None,
    n_routed_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    promote_dense_to_moe: bool = False,
    allow_synthetic_gqa_draft: bool | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    concurrency: int | None = None,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    arrival_gap_ms: float = DEFAULT_ARRIVAL_GAP_MS,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_model_len: int | None = None,
    max_position_embeddings: int | None = None,
    block_size: int | None = None,
    enable_chunked_prefill: bool = True,
    async_scheduling: bool = False,
    graph_capture_mode: str | None = None,
    mtp_proposal_tokens: int | None = None,
    mtp_acceptance_length: float | None = None,
    spec_method: str | None = None,
    draft_max_model_len: int | None = None,
    draft_enforce_eager: bool | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    inter_node_bw_gbps: float | None = None,
    intra_node_bw_gbps: float | None = None,
    intra_package_bw_gbps: float | None = None,
    inter_node_bw_util: float | None = None,
    intra_node_bw_util: float | None = None,
    intra_package_bw_util: float | None = None,
    inter_node_latency_us: float | None = None,
    intra_node_latency_us: float | None = None,
    intra_package_latency_us: float | None = None,
    topology_preset: str | None = None,
    superpod_size: int | None = None,
    superpod_bw_gbps: float | None = None,
    inter_pod_bw_gbps: float | None = None,
    intra_bw_4p_gbps: float | None = None,
    intra_bw_8p_gbps: float | None = None,
    va_recommended: bool | None = None,
    raw_eager: bool = False,
    pp_layer_partition: Sequence[int] | None = None,
    enable_shared_expert_dp: bool | None = None,
    *,
    observed_acceptance_length: float | None = None,
    enable_torch_compile: bool | None = None,
    enable_npugraph_ex: bool | None = None,
    multistream_overlap_shared_expert: bool | None = None,
    engram_cpu_offload: bool | None = None,
    moe_comm_mode: str | None = None,
    linear_sharding: LinearShardingPlan = EMPTY_LINEAR_SHARDING,
    enable_flashcomm1: bool | None = None,
    enable_fused_mc2: int | None = None,
    enable_prefill_mc2: bool | None = None,
    enable_force_eplb: bool | None = None,
    enable_mlapo: bool | None = None,
    mix_placement: bool | None = None,
    sparse_kv_offload: bool | Mapping[str, _CaseValue] | None = None,
    pd_kv_transfer: Mapping[str, _CaseValue] | None = None,
    draft_model: str | None = None,
    scoped_tp_config: Mapping[str, _CaseValue] | None = None,
    enable_pcp_o_proj_weight_sharding: bool = False,
    enable_sfa_dcp_sharded_indexer: bool | None = None,
    dcp_q_replicate: bool = False,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    redundant_experts_per_rank: int = DEFAULT_REDUNDANT_EXPERTS,
    collective_startup_mode: str | None = None,
    matrix_compute_policy: str = "auto",
    recover_ssm: bool | None = None,
    prefix_cache_mode: str = "private",
    prefix_read_mode: str = "auto",
    homogeneous_graph_reuse: str = "off",
    prefix_cache_key: str = "",
    hardware_derivation: Mapping[str, _CaseValue | EfficiencyCurve] | None = None,
    aic_count: int | None = None,
    aiv_count: int | None = None,
    memory_bytes: int | None = None,
    hbm_peak_bytes_per_s: float | None = None,
    hbm_efficiency: _Efficiency | None = None,
    mte2_ceiling_bytes_per_s: float | None = None,
    mte2_efficiency: _Efficiency | None = None,
    runtime_stack: _StackInput | None = None,
    stack_version: str | None = None,
    diffusion_options: Mapping[str, _CaseValue] | None = None,
    feature_track: str = "shipping",
    optimizations: Sequence[str] = (),
    exclude_optimizations: Sequence[str] = (),
    parallel: str | Mapping[str, _CaseValue] | None = None,
    deployment: str | None = None,
    deployment_mode: str | None = None,
    role: str | None = None,
    require_scenario: bool = False,
    submission: Mapping[str, bool | float | None] | None = None,
    _stack_phase: str | None = None,
    language_model_only: bool = False,
    admission_mode: SimulationAdmissionMode | str = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    installed_providers: Sequence[str] | None = None,
    config_package_evidence: Mapping[str, bool] | None = None,
) -> _CaseRecord:
    """[Cohesive-Pipeline] Synthesize and validate a complete simulation Case dictionary."""
    try:
        mode = SimulationAdmissionMode(admission_mode)
    except ValueError as exc:
        raise ModelingError(f"five_tuple_invalid_admission_mode:{admission_mode!r}") from exc
    args = _ComposeOptions(
        model=model, hardware=hardware, tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp, sp=sp,
        num_devices=num_devices, ranks_per_node=ranks_per_node, quant=quant, layers=layers,
        n_routed_experts=n_routed_experts, num_experts_per_tok=num_experts_per_tok,
        promote_dense_to_moe=promote_dense_to_moe, allow_synthetic_gqa_draft=allow_synthetic_gqa_draft,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens, concurrency=concurrency,
        prefix_tokens=prefix_tokens, arrival_gap_ms=arrival_gap_ms, max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens, max_model_len=max_model_len,
        max_position_embeddings=max_position_embeddings, block_size=block_size,
        enable_chunked_prefill=enable_chunked_prefill, async_scheduling=async_scheduling,
        graph_capture_mode=graph_capture_mode, mtp_proposal_tokens=mtp_proposal_tokens,
        mtp_acceptance_length=mtp_acceptance_length, spec_method=spec_method, draft_model=draft_model,
        draft_max_model_len=draft_max_model_len, draft_enforce_eager=draft_enforce_eager,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms, inter_node_bw_gbps=inter_node_bw_gbps,
        intra_node_bw_gbps=intra_node_bw_gbps, intra_package_bw_gbps=intra_package_bw_gbps,
        inter_node_bw_util=inter_node_bw_util, intra_node_bw_util=intra_node_bw_util,
        intra_package_bw_util=intra_package_bw_util, inter_node_latency_us=inter_node_latency_us,
        intra_node_latency_us=intra_node_latency_us, intra_package_latency_us=intra_package_latency_us,
        topology_preset=topology_preset, superpod_size=superpod_size, superpod_bw_gbps=superpod_bw_gbps,
        inter_pod_bw_gbps=inter_pod_bw_gbps, intra_bw_4p_gbps=intra_bw_4p_gbps,
        intra_bw_8p_gbps=intra_bw_8p_gbps, va_recommended=va_recommended, raw_eager=raw_eager,
        pp_layer_partition=pp_layer_partition, enable_shared_expert_dp=enable_shared_expert_dp,
        observed_acceptance_length=observed_acceptance_length,
        enable_torch_compile=enable_torch_compile, enable_npugraph_ex=enable_npugraph_ex,
        multistream_overlap_shared_expert=Override.of(multistream_overlap_shared_expert)
        if multistream_overlap_shared_expert is not None else Override(),
        engram_cpu_offload=engram_cpu_offload, moe_comm_mode=moe_comm_mode,
        linear_sharding=linear_sharding, enable_flashcomm1=enable_flashcomm1,
        enable_fused_mc2=enable_fused_mc2, enable_prefill_mc2=enable_prefill_mc2,
        enable_force_eplb=enable_force_eplb, enable_mlapo=enable_mlapo, mix_placement=mix_placement,
        sparse_kv_offload=sparse_kv_offload, pd_kv_transfer=pd_kv_transfer,
        scoped_tp_config=scoped_tp_config,
        enable_pcp_o_proj_weight_sharding=enable_pcp_o_proj_weight_sharding,
        enable_sfa_dcp_sharded_indexer=enable_sfa_dcp_sharded_indexer, dcp_q_replicate=dcp_q_replicate,
        kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        redundant_experts_per_rank=redundant_experts_per_rank,
        collective_startup_mode=collective_startup_mode, matrix_compute_policy=matrix_compute_policy,
        recover_ssm=recover_ssm, prefix_cache_mode=prefix_cache_mode, prefix_read_mode=prefix_read_mode,
        homogeneous_graph_reuse=homogeneous_graph_reuse, prefix_cache_key=prefix_cache_key,
        hardware_derivation=hardware_derivation, aic_count=aic_count, aiv_count=aiv_count,
        memory_bytes=memory_bytes, hbm_peak_bytes_per_s=hbm_peak_bytes_per_s,
        hbm_efficiency=hbm_efficiency, mte2_ceiling_bytes_per_s=mte2_ceiling_bytes_per_s,
        mte2_efficiency=mte2_efficiency, runtime_stack=runtime_stack, stack_version=stack_version,
        diffusion_options=diffusion_options, feature_track=feature_track, optimizations=optimizations,
        installed_providers=installed_providers, config_package_evidence=config_package_evidence,
        exclude_optimizations=exclude_optimizations, parallel=parallel, deployment=deployment,
        deployment_mode=deployment_mode, role=role, require_scenario=require_scenario,
        submission=submission, _stack_phase=_stack_phase, language_model_only=language_model_only,
        admission_mode=mode,
    )
    return _plain_case_object(_compose_case_from_options(args))


def _compose_case_from_options(args: _ComposeOptions) -> _CaseRecord:
    """[Cohesive-Pipeline] Route normalized options through deployment selection and case finalization."""
    graph_capture_mode = args["graph_capture_mode"]
    if graph_capture_mode is not None:
        capture = STACK_HOOKS.get().normalize_wire({"graph_capture_mode": graph_capture_mode})
        args = args.copy()
        args["graph_capture_mode"] = _optional_text(capture["graph_capture_mode"], "graph_capture_mode")
    model, hardware = args["model"], args["hardware"]
    deployment, deployment_mode, role = args["deployment"], args["deployment_mode"], args["role"]
    pcp, parallel, diffusion_options = args["pcp"], args["parallel"], args["diffusion_options"]
    num_devices = args["num_devices"]
    prompt_tokens, output_tokens = args["prompt_tokens"], args["output_tokens"]
    ttft_slo_ms, tpot_slo_ms = args["ttft_slo_ms"], args["tpot_slo_ms"]
    if (
        deployment is not None and deployment_mode is not None
        and str(deployment).strip().lower() != str(deployment_mode).strip().lower()
    ):
        raise ModelingError(f"conflicting_deployment_mode:{deployment_mode!r}!={deployment!r}")
    eff_deployment = deployment_mode if deployment_mode is not None else deployment
    norm_role = str(role).strip().lower() if role is not None else None
    if norm_role is not None and norm_role not in _VALID_DEPLOYMENT_ROLES:
        raise ModelingError(f"invalid_deployment_role:{role}")
    if diffusion_options and pcp is None and parallel is None:
        pcp = 1
        for axis in ("ulysses_degree", "ring_degree", "cfg_parallel"):
            degree = diffusion_options.get(axis, 1)
            if type(degree) is not int or degree < 1:
                raise ModelingError(f"dit_parallel_degree_invalid:{axis}={degree!r}")
            pcp *= degree
    axes, auto_mode = _resolve_parallel_axes(
        tp=args["tp"], dp=args["dp"], ep=args["ep"], pp=args["pp"], pcp=pcp, dcp=args["dcp"],
        parallel=parallel, deployment=eff_deployment, role=norm_role, num_devices=num_devices,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
    )
    if auto_mode:
        auto_scope: dict[str, _AutoValue] = {
            "language_model_only": args["language_model_only"],
            "admission_mode": args["admission_mode"].value,
            "quant": args["quant"],
            "layers": args["layers"],
            "ranks_per_node": args["ranks_per_node"],
            "topology_preset": args["topology_preset"],
            "va_recommended": args["va_recommended"],
            "raw_eager": args["raw_eager"],
            "feature_track": args["feature_track"],
            "runtime_stack": args["runtime_stack"],
            "stack_version": args["stack_version"],
            "optimizations": args["optimizations"],
            "exclude_optimizations": args["exclude_optimizations"],
            "engram_cpu_offload": args["engram_cpu_offload"],
            "multistream_overlap_shared_expert": args["multistream_overlap_shared_expert"].value
            if args["multistream_overlap_shared_expert"].specified else None,
            "enable_shared_expert_dp": args["enable_shared_expert_dp"],
            "sp": args["sp"],
            "graph_capture_mode": args["graph_capture_mode"],
            "mtp_proposal_tokens": args["mtp_proposal_tokens"],
            "mtp_acceptance_length": args["mtp_acceptance_length"],
            "observed_acceptance_length": args["observed_acceptance_length"],
            "kv_cache_dtype": args["kv_cache_dtype"],
            "indexer_kv_dtype": args["indexer_kv_dtype"],
            "diffusion_options": args["diffusion_options"],
            "submission": args["submission"],
            "enable_fused_mc2": args["enable_fused_mc2"],
            "enable_prefill_mc2": args["enable_prefill_mc2"],
            "enable_flashcomm1": args["enable_flashcomm1"],
            "enable_torch_compile": args["enable_torch_compile"],
            "recover_ssm": args["recover_ssm"],
            "block_size": args["block_size"],
            "allow_synthetic_gqa_draft": args["allow_synthetic_gqa_draft"],
            "max_position_embeddings": args["max_position_embeddings"],
            "enable_force_eplb": args["enable_force_eplb"],
            "enable_mlapo": args["enable_mlapo"],
            "mix_placement": args["mix_placement"],
            "sparse_kv_offload": args["sparse_kv_offload"],
            "pd_kv_transfer": args["pd_kv_transfer"],
            "spec_method": args["spec_method"],
            "draft_model": args["draft_model"],
            "scoped_tp_config": args["scoped_tp_config"],
            "installed_providers": args["installed_providers"],
            "config_package_evidence": args["config_package_evidence"],
            "inter_node_bw_gbps": args["inter_node_bw_gbps"],
            "intra_node_bw_gbps": args["intra_node_bw_gbps"],
            "intra_package_bw_gbps": args["intra_package_bw_gbps"],
            "inter_node_bw_util": args["inter_node_bw_util"],
            "intra_node_bw_util": args["intra_node_bw_util"],
            "intra_package_bw_util": args["intra_package_bw_util"],
            "inter_node_latency_us": args["inter_node_latency_us"],
            "intra_node_latency_us": args["intra_node_latency_us"],
            "intra_package_latency_us": args["intra_package_latency_us"],
            "superpod_size": args["superpod_size"],
            "superpod_bw_gbps": args["superpod_bw_gbps"],
            "inter_pod_bw_gbps": args["inter_pod_bw_gbps"],
            "intra_bw_4p_gbps": args["intra_bw_4p_gbps"],
            "intra_bw_8p_gbps": args["intra_bw_8p_gbps"],
            "hardware_derivation": args["hardware_derivation"],
            "aic_count": args["aic_count"],
            "aiv_count": args["aiv_count"],
            "memory_bytes": args["memory_bytes"],
            "hbm_peak_bytes_per_s": args["hbm_peak_bytes_per_s"],
            "hbm_efficiency": args["hbm_efficiency"],
            "mte2_ceiling_bytes_per_s": args["mte2_ceiling_bytes_per_s"],
            "mte2_efficiency": args["mte2_efficiency"],
        }
        auto_opts = {
            **_select_group(auto_scope, "auto"),
            **_select_group(auto_scope, "auto_extra"),
            **_select_group(auto_scope, "derivation"),
        }
        return _compose_auto_deployment(
            model, hardware, axes, num_devices=num_devices, prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
            deployment=eff_deployment, role=norm_role, **auto_opts,
        )
    if eff_deployment is not None:
        mode = validate_deployment_mode(eff_deployment)
        if norm_role is not None and norm_role != mode:
            raise ModelingError(f"conflicting_deployment_role:{mode}!={norm_role}")
        norm_role = mode
    case_dict, adapter, checkpoint, single_spine_meta = _compose_explicit_case(
        model, hardware, axes, norm_role, graph_capture_mode=args["graph_capture_mode"],
        raw_eager=args["raw_eager"], feature_track=args["feature_track"], va_recommended=args["va_recommended"],
        block_size=args["block_size"], allow_synthetic_gqa_draft=args["allow_synthetic_gqa_draft"],
        moe_comm_mode=args["moe_comm_mode"],
        machine_options=_MachineOptions(
            num_devices=args["num_devices"],
            ranks_per_node=args["ranks_per_node"],
            topology_preset=args["topology_preset"],
            inter_node_bw_gbps=args["inter_node_bw_gbps"],
            intra_node_bw_gbps=args["intra_node_bw_gbps"],
            intra_package_bw_gbps=args["intra_package_bw_gbps"],
            inter_node_bw_util=args["inter_node_bw_util"],
            intra_node_bw_util=args["intra_node_bw_util"],
            intra_package_bw_util=args["intra_package_bw_util"],
            inter_node_latency_us=args["inter_node_latency_us"],
            intra_node_latency_us=args["intra_node_latency_us"],
            intra_package_latency_us=args["intra_package_latency_us"],
            superpod_size=args["superpod_size"],
            superpod_bw_gbps=args["superpod_bw_gbps"],
            inter_pod_bw_gbps=args["inter_pod_bw_gbps"],
            intra_bw_4p_gbps=args["intra_bw_4p_gbps"],
            intra_bw_8p_gbps=args["intra_bw_8p_gbps"],
        ),
        model_options=_ModelOptions(
            language_model_only=args["language_model_only"],
            quant=args["quant"],
            kv_cache_dtype=args["kv_cache_dtype"],
            indexer_kv_dtype=args["indexer_kv_dtype"],
            max_position_embeddings=args["max_position_embeddings"],
            layers=args["layers"],
            n_routed_experts=args["n_routed_experts"],
            num_experts_per_tok=args["num_experts_per_tok"],
            promote_dense_to_moe=args["promote_dense_to_moe"],
        ),
        mtp_options=_MtpOptions(
            mtp_proposal_tokens=args["mtp_proposal_tokens"],
            mtp_acceptance_length=args["mtp_acceptance_length"],
            observed_acceptance_length=args["observed_acceptance_length"],
            spec_method=args["spec_method"],
            draft_model=args["draft_model"],
        ),
        scenario_options=_ScenarioOptions(
            prompt_tokens=args["prompt_tokens"],
            output_tokens=args["output_tokens"],
            concurrency=args["concurrency"],
            prefix_tokens=args["prefix_tokens"],
            arrival_gap_ms=args["arrival_gap_ms"],
            ttft_slo_ms=args["ttft_slo_ms"],
            tpot_slo_ms=args["tpot_slo_ms"],
            require_scenario=args["require_scenario"],
            max_model_len=args["max_model_len"],
            max_num_seqs=args["max_num_seqs"],
            max_num_batched_tokens=args["max_num_batched_tokens"],
            prefix_cache_key=args["prefix_cache_key"],
        ),
        policy_options=_PolicyOptions(
            sp=args["sp"],
            enable_torch_compile=args["enable_torch_compile"],
            multistream_overlap_shared_expert=args["multistream_overlap_shared_expert"],
            engram_cpu_offload=args["engram_cpu_offload"],
            enable_shared_expert_dp=args["enable_shared_expert_dp"],
            enable_flashcomm1=args["enable_flashcomm1"],
            enable_fused_mc2=args["enable_fused_mc2"],
            enable_prefill_mc2=args["enable_prefill_mc2"],
            enable_force_eplb=args["enable_force_eplb"],
            enable_mlapo=args["enable_mlapo"],
            mix_placement=args["mix_placement"],
        ),
        runtime_options=_RuntimeOptions(
            linear_sharding=args["linear_sharding"],
            redundant_experts_per_rank=args["redundant_experts_per_rank"],
            collective_startup_mode=args["collective_startup_mode"],
            matrix_compute_policy=args["matrix_compute_policy"],
            recover_ssm=args["recover_ssm"],
            prefix_cache_mode=args["prefix_cache_mode"],
            prefix_read_mode=args["prefix_read_mode"],
            homogeneous_graph_reuse=args["homogeneous_graph_reuse"],
            enable_chunked_prefill=args["enable_chunked_prefill"],
            async_scheduling=args["async_scheduling"],
            enable_npugraph_ex=args["enable_npugraph_ex"],
            pp_layer_partition=args["pp_layer_partition"],
            draft_max_model_len=args["draft_max_model_len"],
            draft_enforce_eager=args["draft_enforce_eager"],
            submission=args["submission"],
        ),
        cp_options=_CpOptions(
            enable_pcp_o_proj_weight_sharding=args["enable_pcp_o_proj_weight_sharding"],
            enable_sfa_dcp_sharded_indexer=args["enable_sfa_dcp_sharded_indexer"],
            dcp_q_replicate=args["dcp_q_replicate"],
        ),
        stack_options=_StackOptions(
            runtime_stack=args["runtime_stack"],
            stack_version=args["stack_version"],
            optimizations=args["optimizations"],
            exclude_optimizations=args["exclude_optimizations"],
            _stack_phase=args["_stack_phase"],
            diffusion_options=args["diffusion_options"],
            sparse_kv_offload=args["sparse_kv_offload"],
            pd_kv_transfer=args["pd_kv_transfer"],
            scoped_tp_config=args["scoped_tp_config"],
            installed_providers=args["installed_providers"],
            config_package_evidence=args["config_package_evidence"],
        ),
    )
    resolved_mode = (SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
                     if adapter.capabilities().stack_id == StackReleasePin.IDEAL_TARGET.value else args["admission_mode"])
    runtime = _record(case_dict["runtime"], "runtime")
    if args["stack_version"] is not None:
        runtime["stack_version"] = args["stack_version"]
    model_record = _record(case_dict["model"], "model")
    # JSON wire input for Software.from_mapping.
    _record(runtime["metadata"], "metadata").update({
        "stage_e_admission_mode": resolved_mode.value,
        "language_model_only": args["language_model_only"] or model_record.get("language_model_only") is True,
    })
    return _finalize_composed_case(
        case_dict, adapter, checkpoint, single_spine_meta,
        hardware_derivation=args["hardware_derivation"],
        aic_count=args["aic_count"],
        aiv_count=args["aiv_count"],
        memory_bytes=args["memory_bytes"],
        hbm_peak_bytes_per_s=args["hbm_peak_bytes_per_s"],
        hbm_efficiency=args["hbm_efficiency"],
        mte2_ceiling_bytes_per_s=args["mte2_ceiling_bytes_per_s"],
        mte2_efficiency=args["mte2_efficiency"],
    )


__all__ = [
    "HARDWARE_ALIASES",
    "HARDWARE_TOPOLOGY_ALIASES",
    "capture_keys",
    "compose_case",
    "prepare_speculation",
    "register_auto_deployment_solver",
    "resolve_case_contracts",
    "resolve_hardware_sku",
    "va_recommended_config",
]
