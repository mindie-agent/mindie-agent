# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware-neutral simulation inputs.

[Role] Bind model geometry, hardware resources, software policy and requests.
[Invariants] Runtime configuration contains execution mechanisms only.
  Calibration and validation have separate interfaces.
[Timeouts & Locks] Pure metadata validation; no I/O or hardware access.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from types import MappingProxyType
from typing import Literal, TypeAlias, TypeGuard

from mindie_agent.contracts.stage_e_admission import ProvenanceTier
from mindie_agent.sim.ir.bindings import (
    DEFAULT_HCCL_BUFFSIZE_MIB,
    CanonicalValueEncoder,
    normalize_provider_names,
)
from mindie_agent.sim.ir.feature_plan import (
    ArchFamilyCode,
    BindingOriginKind,
    CacheAllocatorKind,
    CapturedExecutionMode,
    EngineFeatureEssenceIR,
    ForceEplbMode,
    ForceEplbTransportKind,
    KdaParallelAxisKind,
    MmEncoderTpMode,
    ResolvedMoeComm,
    RuntimeKvPoolStorageKind,
    RuntimeMambaCacheDtype,
    RuntimeMambaCacheMode,
    RuntimeOptimizationMode,
    SpeculativeDraftMode,
    SpeculativeExecutionPolicy,
    SpScopeKind,
    StageEAdmissionModeKind,
    StageEProvenanceTierKind,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy, SpSourceKind
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance, ProvenanceRecord
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_codec import freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    WireEncoder,
    decode_json_object,
    decode_slot,
    encode_json,
    is_wire_null,
    project_json,
    wire_array,
    wire_mapping,
)

from . import runtime_features
from .checkpoint import (
    CACHE_QUANT_PROVENANCES,
    CACHE_QUANT_SCOPES,
    CHECKPOINT_FORMATS,
    CHECKPOINT_ORIGINS,
    MODEL_SCOPES,
    CacheQuantProvenance,
    CacheQuantRule,
    CacheQuantScope,
    CheckpointFormat,
    CheckpointOrigin,
    CheckpointProvenance,
    CheckpointQuantMap,
    LayerQuantException,
    ModelScope,
    TensorPresenceDomain,
    TensorQuantRule,
)
from .common import ModelingError
from .datapath import SourceRef
from .dspark import DsparkSpec
from .hardware import Hardware
from .model import ModelSpec, SloSpec, WorkloadSpec
from .model_types import CachePageGroupSpec, parse_cache_page_groups_slot
from .operators import KernelReadiness
from .parallel import PARALLEL_AXIS_ALIASES, PARALLEL_SWITCHES, ParallelSpec
from .stack import (
    ManifestBinding,
    ManifestBindingState,
    StackOptimizationMode,
    StackTrack,
    StackTrackSpec,
)
from .workload import normalize_speculative_method

# Legacy compilation ingress maps to graph mode, full phases, and piecewise eligibility.
_CUDAGRAPH_MODES = {
    "NONE": ("none", (), False),
    "PIECEWISE": ("piecewise", (), True),
    "FULL": ("full", ("prefill", "decode"), False),
    "DECODE_ONLY_GRAPH_CAPTURE": ("full", ("decode",), False),
    "FULL_AND_PIECEWISE": ("piecewise", ("decode",), True),
}

#: vLLM-Ascend ``all2all_backend`` -> (moe_recipe, deepep_high_throughput).
_ALL2ALL_BACKENDS = {
    "alltoallv": ("alltoall", False),
    "alltoall": ("alltoall", False),
    "mc2": ("mc2", False),
    "tp_join_reduce": ("tp_join_reduce", False),
    "local_expert_reduce": ("local_expert_reduce", False),
    "ep_alltoall_high_throughput": ("alltoall", True),
    "ep_alltoall_low_latency": ("alltoall", False),
}


_PARALLEL_FIELDS = frozenset({
    "dp", "tp", "ep", "pp", "cp", "pcp", "cp_plan", "expert_tp", "expert_dp",
    "pcp_lane_policy", "enable_dsa_cp", "redundant_experts_per_rank",
    "linear_sharding", "external_dp", "rank_table",
}) | PARALLEL_AXIS_ALIASES.keys() | PARALLEL_SWITCHES
_RUNTIME_FIELDS = frozenset({
    "max_num_batched_tokens", "max_num_seqs", "max_model_len", "max_num_input_tokens",
    "enable_chunked_prefill", "kv_block_size", "gpu_memory_utilization", "parallel",
    "pp_layer_partition", "pp_microbatches", "async_scheduling", "graph_mode",
    "graph_capture_mode", "enable_torch_compile", "enable_npugraph_ex", "graph_buckets",
    "graph_capture_keys", "piecewise_capture_keys", "decode_cudagraph_capture_request_sizes", "mixed_mode",
    "splitting_ops", "invalid_full_modes", "ep_alltoall_high_throughput", "multistream_overlap_shared_expert",
    "moe_recipe", "mc2_chunks", "mtp_acceptance_length", "acceptance_source",
    "mtp_acceptance_by_output_tokens", "recover_ssm", "dspark", "engram_cpu_offload",
    "stack_impl", "stack_version", "kernel_format", "kernels",
    "submission", "serving_io", "attention_policy", "routing",
    "tensor_layouts", "final_norm_scope", "lowering_passes", "memory",
    "collective_startup_mode", "matrix_compute_policy", "prefix_cache_mode",
    "prefix_read_mode", "homogeneous_graph_reuse",
    "environment", "stack_context", "admission", "speculative_input",
    "sharding_overrides", "execution_overrides", "media_engram",
    "spine_contract", "profiler_provenance",
})
PROVIDER_DECLARATION_FIELDS = ("installed_providers", "installed_providers_declared", "config_package_evidence")


def _capture_sizes(value: JsonValue, reason: str) -> tuple[int, ...]:
    if is_wire_null(value):
        return ()
    sizes = []
    for item in wire_array(value, reason):
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ModelingError(reason)
        sizes.append(int(item))
    return tuple(sorted(set(sizes)))


SpeculativeAcceptanceSource = Literal["measured", "explicit"]

RECORDED_SPEC_METHODS = ("eagle3", "dflash", "dflash2", "mtp")
REPORT_CACHE_DTYPES = ("auto", "bf16", "fp16", "fp8_e4m3", "int8")
_CACHE_DTYPE_ALIASES = {"c8": "int8", "fp8": "fp8_e4m3", "bfloat16": "bf16", "float16": "fp16"}


def normalize_kv_cache_dtype(value: str) -> str:
    name = value.strip().lower()
    return _CACHE_DTYPE_ALIASES.get(name, name)


def validate_speculative_acceptance(proposals: int, acceptance: float) -> float:
    if (
        proposals < 0 or isinstance(acceptance, bool) or not isinstance(acceptance, (int, float))
        or not isfinite(acceptance) or not 1 <= acceptance <= proposals + 1
    ):
        raise ModelingError("invalid_mtp_acceptance_length:expected_finite_value_in_[1,K+1]")
    return acceptance


CompilationScalar: TypeAlias = JsonNull | bool | int | float | str


def _value(raw: Mapping[str, JsonValue], key: str) -> JsonValue:
    return raw.get(key, JsonNull.NULL)


def _string(value: JsonValue, code: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(code)
    return value


def _integer(value: JsonValue, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(code)
    return value


def _number(value: JsonValue, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(code)
    return value


def _flag(value: JsonValue, code: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(f"{code}:{value!r}")
    return value


def _string_tuple(value: JsonValue, code: str) -> tuple[str, ...]:
    return tuple(_string(item, code) for item in wire_array(value, code))


def _integer_tuple(value: JsonValue, code: str) -> tuple[int, ...]:
    return tuple(_integer(item, code) for item in wire_array(value, code))


def _integers(record: Mapping[str, JsonValue], key: str) -> tuple[int, ...]:
    value = _value(record, key)
    return () if is_wire_null(value) else _integer_tuple(value, f"runtime_{key}_invalid")


def _optional_text(value: JsonValue) -> str:
    return "" if is_wire_null(value) else str(value or "")


def _declarations(value: JsonValue) -> JsonObject:
    """Read the historical runtime extensions wire field, including pair lists."""
    if is_wire_null(value):
        return {}
    if isinstance(value, dict):
        return dict(value)
    result: JsonObject = {}
    for item in wire_array(value, "runtime_metadata_invalid"):
        key, entry = wire_array(item, "runtime_metadata_pair_invalid")
        result[_string(key, "runtime_metadata_key_invalid")] = entry
    return result


def _optional_mapping(value: JsonValue, code: str) -> JsonObject:
    return {} if is_wire_null(value) else wire_mapping(value, code)


@dataclass(frozen=True, slots=True)
class CompilationDeclaration:
    """Independent vLLM compile and graph-capture declarations."""

    dialect: Literal["level", "mode", "unspecified"]
    mode: Slot[int | str]
    graph_mode: str
    capture_sizes: tuple[int, ...]
    splitting_ops: Slot[tuple[str, ...]]
    custom_ops: Slot[tuple[str, ...]]
    pass_config: tuple[tuple[str, CompilationScalar], ...]

    @classmethod
    def from_mapping(cls, config: Mapping[str, JsonValue]) -> CompilationDeclaration:
        dialect: Literal["level", "mode", "unspecified"] = (
            "mode" if "mode" in config else "level" if "level" in config else "unspecified"
        )
        raw_mode = _value(config, dialect) if dialect != "unspecified" else JsonNull.NULL
        mode: Slot[int | str] = EMPTY_SLOT
        if not is_wire_null(raw_mode):
            if isinstance(raw_mode, bool) or not isinstance(raw_mode, (int, str)) or raw_mode == "":
                raise ModelingError("runtime_compilation_mode_invalid")
            mode = Slot.of(raw_mode)
        passes = wire_mapping(config.get("pass_config", {}), "runtime_compilation_pass_config_invalid")
        pass_config: list[tuple[str, CompilationScalar]] = []
        for name, value in sorted(passes.items()):
            if is_wire_null(value):
                pass_config.append((name, JsonNull.NULL))
            elif isinstance(value, (bool, int, float, str)):
                pass_config.append((name, value))
            else:
                raise ModelingError("runtime_compilation_pass_value_invalid")
        graph_mode = _optional_text(_value(config, "cudagraph_mode")).strip().upper()
        if graph_mode and graph_mode not in _CUDAGRAPH_MODES:
            raise ModelingError(f"runtime_cudagraph_mode_unsupported:{graph_mode}")
        sizes = _value(config, "cudagraph_capture_sizes")
        if is_wire_null(sizes):
            sizes = _value(config, "capture_sizes")
        return cls(
            dialect, mode, graph_mode,
            _capture_sizes(sizes, "runtime_cudagraph_capture_sizes_invalid"),
            _compilation_ops(config, "splitting_ops"), _compilation_ops(config, "custom_ops"),
            tuple(pass_config),
        )


def _compilation_ops(config: Mapping[str, JsonValue], key: str) -> Slot[tuple[str, ...]]:
    value = _value(config, key)
    if is_wire_null(value):
        return EMPTY_SLOT
    ops = _string_tuple(value, f"runtime_{key}_invalid")
    if any(not op for op in ops):
        raise ModelingError(f"runtime_{key}_invalid")
    return Slot.of(ops)


def _compilation_fields(raw: Mapping[str, JsonValue], extensions: JsonObject, default_mode: str) -> JsonObject:
    """Map a vLLM compilation declaration onto the simulation graph fields."""
    value = _value(raw, "compilation_config")
    if is_wire_null(value):
        return {}
    config = wire_mapping(value, "runtime_compilation_config_invalid")
    unknown = set(config) - {
        "cudagraph_mode", "cudagraph_capture_sizes", "decode_cudagraph_capture_request_sizes", "splitting_ops",
        "level", "mode", "pass_config", "custom_ops", "use_cudagraph", "cudagraph_num_of_warmups",
        "capture_sizes", "compile_sizes", "max_capture_size", "backend", "use_inductor",
        "inductor_compile_config", "inductor_passes", "compile_mm_encoder", "cache_dir",
        "debug_dump_path", "cudagraph_copy_inputs", "max_cudagraph_capture_size",
        "npugraph_ex_config", "enable_npugraph_ex",
    }
    if unknown:
        raise ModelingError("runtime_compilation_config_unknown:" + ",".join(sorted(unknown)))
    declaration = CompilationDeclaration.from_mapping(config)
    declared_mode = declaration.graph_mode
    mode_raw = declared_mode or (
        _optional_text(_value(extensions, "captured_execution_mode"))
        or _optional_text(_value(raw, "graph_capture_mode"))
        or default_mode
    ).strip().upper()
    if mode_raw not in _CUDAGRAPH_MODES:
        raise ModelingError(f"runtime_cudagraph_mode_unsupported:{mode_raw}")
    mode, full_phases, piecewise_keys = _CUDAGRAPH_MODES[mode_raw]
    result: JsonObject = {}
    if declared_mode:
        result["graph_capture_mode"] = mode
        _merge_extension(extensions, "captured_execution_mode", mode_raw)
    sizes = declaration.capture_sizes
    request_sizes = _capture_sizes(_value(config, "decode_cudagraph_capture_request_sizes"),
                                   "runtime_decode_cudagraph_capture_request_sizes_invalid")
    if request_sizes:
        result["decode_cudagraph_capture_request_sizes"] = list(request_sizes)
    for key, active in (("graph_capture_keys", bool(full_phases)), ("piecewise_capture_keys", piecewise_keys)):
        if active and sizes:
            result[key] = list(sizes)
    npu_cfg = _optional_mapping(_value(config, "npugraph_ex_config"), "runtime_compilation_config_invalid")
    for flag in (_value(npu_cfg, "enable"), _value(npu_cfg, "enable_npugraph_ex"),
                 _value(config, "enable_npugraph_ex")):
        if not is_wire_null(flag):
            result["enable_npugraph_ex"] = _flag(flag, "runtime_feature_invalid:enable_npugraph_ex")
    ops = declaration.splitting_ops
    if ops.present:
        existing = _compilation_ops(raw, "splitting_ops")
        if existing.present and existing.value != ops.value:
            raise ModelingError("runtime_compilation_conflict:splitting_ops")
        result["splitting_ops"] = list(ops.value)
    return result


def _merge_extension(extensions: JsonObject, key: str, value: JsonValue) -> None:
    if key in extensions and extensions[key] != value:
        raise ModelingError(f"runtime_metadata_conflict:{key}")
    extensions[key] = value


def _acceptance_by_output_tokens(value: JsonValue) -> tuple[tuple[int, float], ...]:
    if isinstance(value, dict):
        return tuple((int(key), _number(item, "runtime_acceptance_invalid")) for key, item in value.items())
    rows = []
    for item in wire_array(value, "runtime_acceptance_invalid"):
        tokens, acceptance = wire_array(item, "runtime_acceptance_invalid")
        rows.append((_integer(tokens, "runtime_acceptance_invalid"), _number(acceptance, "runtime_acceptance_invalid")))
    return tuple(rows)


def _acceptance_source(value: JsonValue, code: str) -> SpeculativeAcceptanceSource:
    if value == "measured":
        return "measured"
    if value == "explicit":
        return "explicit"
    raise ModelingError(code)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProviderPackageDeclarationFields:
    installed_providers: tuple[str, ...] = ()
    installed_providers_declared: bool = False
    provider_evidence: tuple[tuple[str, bool], ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class ProviderPackageDeclaration(_ProviderPackageDeclarationFields):
    """Installed providers and the observations that establish package availability."""

    def __init__(
        self, *, installed_providers: tuple[str, ...] = (),
        installed_providers_declared: bool = False,
        provider_evidence: tuple[tuple[str, bool], ...] = (),
    ) -> None:
        declared = _flag(installed_providers_declared, "installed_providers_declared_requires_bool")
        installed = set(normalize_provider_names(installed_providers))
        evidence: dict[str, bool] = {}
        for name, present in provider_evidence:
            normalized = _string(name, "config_package_evidence_requires_package_names").strip()
            if not normalized:
                raise ModelingError("config_package_evidence_requires_package_names")
            evidence[normalized] = _flag(present, f"config_package_evidence_requires_bool:{normalized}")
        for name, present in evidence.items():
            if present:
                installed.add(name)
            else:
                installed.discard(name)
        _ProviderPackageDeclarationFields.__init__(
            self, installed_providers=tuple(sorted(installed)), installed_providers_declared=declared,
            provider_evidence=tuple(sorted(evidence.items())),
        )

    def package_state(self, name: str) -> bool | None:
        """Return present, absent, or unobserved for a package."""
        name = name.strip()
        if name in self.installed_providers:
            return True
        if self.installed_providers_declared or any(key == name for key, _ in self.provider_evidence):
            return False
        return None

    @staticmethod
    def from_layers(
        *layers: Mapping[str, JsonValue], default_providers: tuple[str, ...] = (),
    ) -> ProviderPackageDeclaration:
        """Fold package declarations from lowest to highest priority."""
        installed = set(normalize_provider_names(default_providers))
        evidence: dict[str, bool] = {}
        declared = False
        for layer in layers:
            inventory = _value(layer, "installed_providers")
            if not is_wire_null(inventory):
                complete: JsonValue = True
                if "installed_providers_declared" in layer:
                    complete = layer["installed_providers_declared"]
                if _flag(complete, "installed_providers_declared_requires_bool"):
                    installed.clear()
                    evidence.clear()
                    declared = True
                for name in normalize_provider_names(wire_array(inventory, "installed_providers_requires_array")):
                    installed.add(name)
                    evidence.pop(name, None)
            for name, present in _optional_mapping(
                _value(layer, "config_package_evidence"), "config_package_evidence_requires_mapping",
            ).items():
                evidence[name.strip()] = _flag(present, f"config_package_evidence_requires_bool:{name}")
        return ProviderPackageDeclaration(
            installed_providers=tuple(installed), installed_providers_declared=declared,
            provider_evidence=tuple(evidence.items()),
        )

    def metadata_fields(self) -> JsonObject:
        """Project the resolved declaration while preserving partial observations."""
        fields: JsonObject = {
            "installed_providers": list(self.installed_providers),
            "installed_providers_declared": self.installed_providers_declared,
        }
        if self.provider_evidence:
            fields["config_package_evidence"] = {name: present for name, present in self.provider_evidence}
        return fields

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "installed_providers": encode(self.installed_providers),
            "installed_providers_declared": encode(self.installed_providers_declared),
            "provider_evidence": encode(self.provider_evidence),
        }


@dataclass(frozen=True, slots=True)
class RuntimeEnvironmentDeclaration:
    """Launch controls selected before architecture-specific defaults are applied."""

    expansion_mode: str
    stack_expansion_mode: str
    task_queue_level: int
    hccl_buffsize_mib: int
    hccl_buffsize_ep_mib: Slot[int]
    hccl_intra_roce_enable: bool
    hccl_intra_pcie_enable: bool
    hccl_algorithms: Slot[str]
    hccl_algo_overrides: tuple[tuple[str, str], ...]
    allocator_settings: str
    cann_version: str
    packages: ProviderPackageDeclaration = field(default_factory=ProviderPackageDeclaration)
    configured_hccl_buffsize_mib: Slot[int] = EMPTY_SLOT

    @property
    def installed_providers(self) -> tuple[str, ...]:
        return self.packages.installed_providers

    @property
    def installed_providers_declared(self) -> bool:
        return self.packages.installed_providers_declared

    @property
    def provider_evidence(self) -> tuple[tuple[str, bool], ...]:
        return self.packages.provider_evidence

    def package_state(self, name: str) -> bool | None:
        return self.packages.package_state(name)

    def metadata_fields(self) -> JsonObject:
        return self.packages.metadata_fields()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocator_settings": encode(self.allocator_settings),
            "cann_version": encode(self.cann_version),
            "configured_hccl_buffsize_mib": encode(self.configured_hccl_buffsize_mib),
            "expansion_mode": encode(self.expansion_mode),
            "hccl_algo_overrides": encode(self.hccl_algo_overrides),
            "hccl_algorithms": encode(self.hccl_algorithms),
            "hccl_buffsize_ep_mib": encode(self.hccl_buffsize_ep_mib),
            "hccl_buffsize_mib": encode(self.hccl_buffsize_mib),
            "hccl_intra_pcie_enable": encode(self.hccl_intra_pcie_enable),
            "hccl_intra_roce_enable": encode(self.hccl_intra_roce_enable),
            "packages": encode(self.packages),
            "stack_expansion_mode": encode(self.stack_expansion_mode),
            "task_queue_level": encode(self.task_queue_level),
        }


def _opt_val(raw: Mapping[str, JsonValue], key: str) -> JsonValue:
    if key in raw:
        return raw[key]
    return JsonNull.NULL


def _env_str(value: JsonValue) -> str:
    if isinstance(value, str):
        return value
    return ""


def _env_int(value: JsonValue) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _env_bool(value: JsonValue) -> bool:
    if isinstance(value, bool):
        return value
    return False


def _env_slot_bool(value: JsonValue) -> Slot[bool]:
    if isinstance(value, bool):
        return Slot.of(value)
    return EMPTY_SLOT


def _env_slot_int(value: JsonValue) -> Slot[int]:
    if isinstance(value, bool):
        return EMPTY_SLOT
    if isinstance(value, int):
        return Slot.of(value)
    return EMPTY_SLOT


def _env_slot_int_or_str(value: JsonValue) -> Slot[int | str]:
    if isinstance(value, bool):
        return EMPTY_SLOT
    if isinstance(value, (int, str)) and value != "":
        return Slot.of(value)
    return EMPTY_SLOT


def _env_str_or_json(value: JsonValue) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return encode_json(project_json(value), ensure_ascii=True)
    return ""


def _env_slot_float(value: JsonValue) -> Slot[float]:
    if isinstance(value, bool):
        return EMPTY_SLOT
    if isinstance(value, (int, float)):
        return Slot.of(float(value))
    return EMPTY_SLOT


def _env_float(value: JsonValue) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _env_float_tuple(value: JsonValue) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(float(item) for item in value if isinstance(item, (int, float)) and not isinstance(item, bool))


def _env_int_tuple(value: JsonValue) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, int) and not isinstance(item, bool))


def _env_int_matrix(value: JsonValue) -> tuple[tuple[int, ...], ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(_env_int_tuple(row) for row in value if isinstance(row, (list, tuple)))


def _env_str_tuple(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _env_str_or_tuple(value: JsonValue) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    return _env_str_tuple(value)


def _meta_entry(entries: Sequence[tuple[str, JsonValue]], key: str) -> Slot[JsonValue]:
    for name, val in reversed(entries):
        if name == key:
            return Slot.of(val)
    return EMPTY_SLOT


def _meta_entry_with_extra(
    entries: Sequence[tuple[str, JsonValue]],
    extra: Mapping[str, JsonValue],
    *keys: str,
) -> Slot[JsonValue]:
    for key in keys:
        found = _meta_entry(entries, key)
        if found.present and not is_wire_null(found.value):
            return found
    for key in keys:
        if key in extra and not is_wire_null(extra[key]):
            return Slot.of(extra[key])
    return EMPTY_SLOT


def _parse_target_arch(value: JsonValue) -> str:
    return _env_str(value).strip().upper()


def _parse_arch_family_code(value: JsonValue) -> ArchFamilyCode:
    text = _env_str(value).strip().upper()
    if text == "A2":
        return "A2"
    if text == "A3":
        return "A3"
    if text == "A5":
        return "A5"
    return ""


def _parse_captured_execution_mode(value: JsonValue) -> CapturedExecutionMode:
    text = _env_str(value).strip().upper()
    if text == "NONE":
        return "NONE"
    if text == "PIECEWISE":
        return "PIECEWISE"
    if text == "FULL":
        return "FULL"
    if text == "DECODE_ONLY_GRAPH_CAPTURE":
        return "DECODE_ONLY_GRAPH_CAPTURE"
    if text == "FULL_AND_PIECEWISE":
        return "FULL_AND_PIECEWISE"
    return ""


def _parse_runtime_opt_mode(value: JsonValue) -> RuntimeOptimizationMode:
    text = _env_str(value).strip().lower()
    if text == "simulation":
        return "simulation"
    if text == "modeling":
        return "modeling"
    return ""


def _parse_stage_e_admission_mode(value: JsonValue) -> StageEAdmissionModeKind:
    text = _env_str(value).strip()
    lowered = text.lower()
    if lowered in {"certified_shipping", "certified_production"}:
        return "certified_shipping"
    if lowered == "uncertified_structural_probe":
        return "uncertified_structural_probe"
    if lowered == "diagnostic_unsealed":
        return "DIAGNOSTIC_UNSEALED"
    return ""


def _parse_stage_e_provenance_tier(value: JsonValue) -> StageEProvenanceTierKind:
    upper = _env_str(value).strip().upper()
    if upper == "SEALED_SIMULATION":
        return "SEALED_SIMULATION"
    if upper == "UNCERTIFIED_STRUCTURAL_PROBE":
        return "UNCERTIFIED_STRUCTURAL_PROBE"
    if upper == "LEGACY_A2_ARCHIVED":
        return "LEGACY_A2_ARCHIVED"
    if upper == "THEORETICAL_UPPER_BOUND":
        return "THEORETICAL_UPPER_BOUND"
    if upper == "DIAGNOSTIC_UNSEALED":
        return "DIAGNOSTIC_UNSEALED"
    return ""


def _parse_force_eplb_mode(value: JsonValue) -> ForceEplbMode:
    text = _env_str(value).strip().lower()
    if text == "sp_mc2":
        return "sp_mc2"
    if text == "mc2_tp":
        return "mc2_tp"
    if text == "dp_ep":
        return "dp_ep"
    return "off"


def _parse_force_eplb_transport(value: JsonValue) -> ForceEplbTransportKind:
    text = _env_str(value).strip().lower()
    if text == "allgather":
        return "allgather"
    if text == "alltoall":
        return "alltoall"
    if text == "mc2":
        return "mc2"
    return ""


def _parse_kda_parallel_axis(value: JsonValue) -> KdaParallelAxisKind:
    text = _env_str(value).strip().lower()
    if text == "head":
        return "head"
    if text == "sequence":
        return "sequence"
    if text == "tp":
        return "tp"
    if text == "cp":
        return "cp"
    if text == "tp_x_pcp":
        return "tp_x_pcp"
    return ""


def _parse_cache_allocator_kind(value: JsonValue) -> CacheAllocatorKind:
    text = _env_str(value).strip().lower()
    if text == "standard":
        return "standard"
    if text == "paired_sfa":
        return "paired_sfa"
    if text == "component":
        return "component"
    if text == "shared_slab":
        return "shared_slab"
    if text == "shared_slab_private_aux":
        return "shared_slab_private_aux"
    return ""


def _parse_kv_pool_storage_kind(value: JsonValue) -> RuntimeKvPoolStorageKind:
    text = _env_str(value).strip().lower()
    if text == "paged":
        return "paged"
    if text == "flat_slab":
        return "flat_slab"
    return ""


def _parse_mamba_cache_mode(value: JsonValue) -> RuntimeMambaCacheMode:
    text = _env_str(value).strip().lower()
    if text == "none":
        return "none"
    if text == "align":
        return "align"
    return ""


def _parse_mamba_cache_dtype(value: JsonValue) -> RuntimeMambaCacheDtype:
    text = _env_str(value).strip().lower()
    if text == "auto":
        return "auto"
    if text in {"bf16", "bfloat16"}:
        return "bf16"
    if text in {"fp16", "float16"}:
        return "fp16"
    if text in {"fp32", "float32"}:
        return "fp32"
    return ""


def _parse_mm_encoder_tp_mode(value: JsonValue) -> MmEncoderTpMode:
    text = _env_str(value).strip().lower()
    if text == "weights":
        return "weights"
    if text == "data":
        return "data"
    return ""


def _parse_draft_mode(value: JsonValue) -> SpeculativeDraftMode:
    text = _env_str(value).strip().lower()
    if text == "none":
        return "none"
    if text == "mtp":
        return "mtp"
    if text == "eagle":
        return "eagle"
    if text == "eagle3":
        return "eagle3"
    if text == "dflash":
        return "dflash"
    if text == "dflash2":
        return "dflash2"
    if text == "dspark":
        return "dspark"
    if text == "ngram":
        return "ngram"
    if text == "ngram_gpu":
        return "ngram_gpu"
    if text == "draft_model":
        return "draft_model"
    if text == "verify":
        return "verify"
    if text == "draft_verify":
        return "draft_verify"
    if text == "custom":
        return "custom"
    return ""


def _parse_draft_proposal_tokens(value: JsonValue) -> int | tuple[int, ...]:
    match value:
        case bool():
            return 0
        case int():
            return value
        case str():
            text = value.strip()
            return int(text) if text.isdigit() else 0
        case list() | tuple():
            return _env_int_tuple(value)
        case _:
            return 0


def _parse_sp_scope(value: JsonValue) -> SpScopeKind:
    text = _env_str(value).strip().lower()
    if text == "all":
        return "all"
    if text == "body":
        return "body"
    if text == "draft":
        return "draft"
    if text == "moe_only":
        return "moe_only"
    if text == "attention_only":
        return "attention_only"
    return ""


def _parse_binding_origin(value: JsonValue) -> Slot[BindingOriginKind]:
    text = _env_str(value).strip().lower()
    if text == "caller":
        return Slot.of("caller")
    if text == "stack_profile":
        return Slot.of("stack_profile")
    if text == "body_default":
        return Slot.of("body_default")
    return EMPTY_SLOT


def _provenance_from_wire(value: JsonValue) -> OpaqueProvenance:
    if is_wire_null(value):
        return EMPTY_PROVENANCE
    if isinstance(value, Mapping):
        if "_entries" in value and isinstance(value["_entries"], list):
            records: list[ProvenanceRecord] = []
            for row in value["_entries"]:
                if isinstance(row, Mapping) and "label" in row and "text" in row:
                    records.append(ProvenanceRecord(_env_str(row["label"]), _env_str(row["text"])))
            return OpaqueProvenance(tuple(records))
        pairs: list[tuple[str, str]] = []
        for key in sorted(value):
            if isinstance(key, str):
                item = value[key]
                pairs.append((key, item if isinstance(item, str) else repr(project_json(item))))
        return OpaqueProvenance.from_pairs(pairs)
    if isinstance(value, str) and value:
        return OpaqueProvenance.from_diagnostic("value", value)
    return EMPTY_PROVENANCE


def _parse_profile_step_phase(value: JsonValue) -> Literal["", "prefill", "decode"]:
    text = _env_str(value).strip().lower()
    if text == "prefill":
        return "prefill"
    if text == "decode":
        return "decode"
    return ""


def _parse_profile_step_scope(value: JsonValue) -> Literal["", "model", "body"]:
    text = _env_str(value).strip().lower()
    if text == "model":
        return "model"
    if text == "body":
        return "body"
    return ""


def _parse_profile_axis_ints(value: JsonValue) -> tuple[int, ...]:
    if isinstance(value, bool):
        return ()
    if isinstance(value, int):
        return (value,)
    return _env_int_tuple(value)


@dataclass(frozen=True, slots=True)
class ProfileStepSequenceEntry:
    """Closed typed sequence record inside ``ProfileStepEntry``."""

    request_id: str
    prompt_tokens: int = 0
    prefix_tokens: int = 0
    prefix_generation: int = 0
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    prefix_cache_key: str = ""
    samples: Slot[bool] = EMPTY_SLOT
    media_encoded: bool = False

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "prefix_tokens": self.prefix_tokens,
            "prefix_generation": self.prefix_generation,
            "draft_proposal_tokens": self.draft_proposal_tokens,
            "draft_accepted_tokens": self.draft_accepted_tokens,
            "prefix_cache_key": self.prefix_cache_key,
            "media_encoded": self.media_encoded,
        }
        if self.samples.present:
            out["samples"] = self.samples.value
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "draft_accepted_tokens": encode(self.draft_accepted_tokens),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "media_encoded": encode(self.media_encoded),
            "prefix_cache_key": encode(self.prefix_cache_key),
            "prefix_generation": encode(self.prefix_generation),
            "prefix_tokens": encode(self.prefix_tokens),
            "prompt_tokens": encode(self.prompt_tokens),
            "request_id": encode(self.request_id),
            "samples": encode(self.samples),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ProfileStepSequenceEntry:
        return cls(
            request_id=_env_str(raw["request_id"]) if "request_id" in raw else "",
            prompt_tokens=_env_int(raw["prompt_tokens"]) if "prompt_tokens" in raw else 0,
            prefix_tokens=_env_int(raw["prefix_tokens"]) if "prefix_tokens" in raw else 0,
            prefix_generation=_env_int(raw["prefix_generation"]) if "prefix_generation" in raw else 0,
            draft_proposal_tokens=_env_int(raw["draft_proposal_tokens"]) if "draft_proposal_tokens" in raw else 0,
            draft_accepted_tokens=_env_int(raw["draft_accepted_tokens"]) if "draft_accepted_tokens" in raw else 0,
            prefix_cache_key=_env_str(raw["prefix_cache_key"]) if "prefix_cache_key" in raw else "",
            samples=_env_slot_bool(raw["samples"]) if "samples" in raw else EMPTY_SLOT,
            media_encoded=_env_bool(raw["media_encoded"]) if "media_encoded" in raw else False,
        )


@dataclass(frozen=True, slots=True)
class ProfileReplicaAssignmentEntry:
    """Closed typed request-to-DP-replica mapping entry inside ``ProfileStepEntry``."""

    request_id: str
    replica: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replica": encode(self.replica),
            "request_id": encode(self.request_id),
        }


@dataclass(frozen=True, slots=True)
class ProfileStepEntry:
    """Closed typed profiler step geometry consumed by ``ProfileStepEvidence``."""

    step_id: str = ""
    selection_basis: str = ""
    scenario: str = ""
    phase: Literal["", "prefill", "decode"] = ""
    scope: Literal["", "model", "body"] = ""
    query_tokens: tuple[int, ...] = ()
    context_tokens: tuple[int, ...] = ()
    sequences: tuple[ProfileStepSequenceEntry, ...] = ()
    replica_assignment: tuple[ProfileReplicaAssignmentEntry, ...] = ()
    media_tokens_per_sequence: Slot[int] = EMPTY_SLOT
    image_size_declared: bool = False
    image_size: Slot[tuple[int, ...]] = EMPTY_SLOT
    chunk_id: int = 0

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {
            "phase": self.phase,
            "scope": self.scope,
            "sequences": [seq.to_wire_dict() for seq in self.sequences],
            "replica_assignment": {row.request_id: row.replica for row in self.replica_assignment},
            "chunk_id": self.chunk_id,
        }
        if self.step_id:
            out["step_id"] = self.step_id
        if self.selection_basis:
            out["selection_basis"] = self.selection_basis
        if self.scenario:
            out["scenario"] = self.scenario
        if len(self.query_tokens) == 1 and len(self.sequences) != 1:
            out["query_tokens"] = self.query_tokens[0]
        elif self.query_tokens:
            out["query_tokens"] = list(self.query_tokens)
        if len(self.context_tokens) == 1 and len(self.sequences) != 1:
            out["context_tokens"] = self.context_tokens[0]
        elif self.context_tokens:
            out["context_tokens"] = list(self.context_tokens)
        if self.media_tokens_per_sequence.present:
            out["media_tokens_per_sequence"] = self.media_tokens_per_sequence.value
        if self.image_size_declared:
            out["image_size"] = list(self.image_size.value) if self.image_size.present else True
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "chunk_id": encode(self.chunk_id),
            "context_tokens": encode(self.context_tokens),
            "image_size": encode(self.image_size),
            "image_size_declared": encode(self.image_size_declared),
            "media_tokens_per_sequence": encode(self.media_tokens_per_sequence),
            "phase": encode(self.phase),
            "query_tokens": encode(self.query_tokens),
            "replica_assignment": encode(self.replica_assignment),
            "scenario": encode(self.scenario),
            "scope": encode(self.scope),
            "selection_basis": encode(self.selection_basis),
            "sequences": encode(self.sequences),
            "step_id": encode(self.step_id),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ProfileStepEntry:
        seqs: list[ProfileStepSequenceEntry] = []
        if "sequences" in raw and isinstance(raw["sequences"], list):
            for item in raw["sequences"]:
                if isinstance(item, Mapping):
                    seqs.append(ProfileStepSequenceEntry.from_mapping(item))
        assigns: list[ProfileReplicaAssignmentEntry] = []
        assign_raw = _opt_val(raw, "replica_assignment")
        if isinstance(assign_raw, Mapping):
            for req_id in sorted(assign_raw):
                if isinstance(req_id, str):
                    assigns.append(ProfileReplicaAssignmentEntry(req_id, _env_int(assign_raw[req_id])))
        elif isinstance(assign_raw, list):
            for item in assign_raw:
                if isinstance(item, Mapping) and "request_id" in item:
                    assigns.append(ProfileReplicaAssignmentEntry(
                        request_id=_env_str(item["request_id"]),
                        replica=_env_int(item["replica"]) if "replica" in item else 0,
                    ))
        img_raw = _opt_val(raw, "image_size")
        img_declared = (
            _env_bool(raw["image_size_declared"])
            if "image_size_declared" in raw
            else not is_wire_null(img_raw)
        )
        img_dims = _parse_profile_axis_ints(img_raw)
        return cls(
            step_id=_env_str(raw["step_id"]) if "step_id" in raw else "",
            selection_basis=_env_str(raw["selection_basis"]) if "selection_basis" in raw else "",
            scenario=_env_str(raw["scenario"]) if "scenario" in raw else "",
            phase=_parse_profile_step_phase(raw["phase"]) if "phase" in raw else "",
            scope=_parse_profile_step_scope(raw["scope"]) if "scope" in raw else "",
            query_tokens=_parse_profile_axis_ints(raw["query_tokens"]) if "query_tokens" in raw else (),
            context_tokens=_parse_profile_axis_ints(raw["context_tokens"]) if "context_tokens" in raw else (),
            sequences=tuple(seqs),
            replica_assignment=tuple(assigns),
            media_tokens_per_sequence=(
                _env_slot_int(raw["media_tokens_per_sequence"]) if "media_tokens_per_sequence" in raw else EMPTY_SLOT
            ),
            image_size_declared=img_declared,
            image_size=Slot.of(img_dims) if img_dims else EMPTY_SLOT,
            chunk_id=_env_int(raw["chunk_id"]) if "chunk_id" in raw else 0,
        )


@dataclass(frozen=True, slots=True)
class ProfileStepGeometrySpec:
    """Closed strongly-typed profiler step geometry (single step or multi-step list)."""

    steps: tuple[ProfileStepEntry, ...] = ()
    multi_step: bool = False

    def to_wire_dict(self) -> JsonObject:
        if self.multi_step:
            return {"steps": [entry.to_wire_dict() for entry in self.steps]}
        if len(self.steps) == 1:
            return self.steps[0].to_wire_dict()
        return {"steps": [entry.to_wire_dict() for entry in self.steps]}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "multi_step": encode(self.multi_step),
            "steps": encode(self.steps),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ProfileStepGeometrySpec:
        if "steps" in raw and isinstance(raw["steps"], list):
            items = tuple(
                ProfileStepEntry.from_mapping(item)
                for item in raw["steps"]
                if isinstance(item, Mapping)
            )
            multi = _env_bool(raw["multi_step"]) if "multi_step" in raw else True
            return cls(steps=items, multi_step=multi)
        return cls(steps=(ProfileStepEntry.from_mapping(raw),), multi_step=False)


@dataclass(frozen=True, slots=True)
class ProfilerProvenance:
    """Non-causal profiler provenance attached to ``Software`` (C7-aligned)."""

    source_kind: str
    no_forward_latency_leakage: bool = True
    schema_version: str = ""
    parser_version: str = ""
    source_path: str = ""
    quantization_initialization: str = ""
    execution_mode: str = ""
    graph_capture_gap: str = ""
    runtime_origins: OpaqueProvenance = EMPTY_PROVENANCE
    observed_profile: OpaqueProvenance = EMPTY_PROVENANCE
    profile_step: OpaqueProvenance = EMPTY_PROVENANCE
    profile_step_geometry: Slot[ProfileStepGeometrySpec] = EMPTY_SLOT
    bridge_summary: OpaqueProvenance = EMPTY_PROVENANCE
    capture_model_config: OpaqueProvenance = EMPTY_PROVENANCE
    trace_geometry: OpaqueProvenance = EMPTY_PROVENANCE
    workload_timing: OpaqueProvenance = EMPTY_PROVENANCE
    extra: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bridge_summary": encode(self.bridge_summary),
            "capture_model_config": encode(self.capture_model_config),
            "execution_mode": encode(self.execution_mode),
            "extra": encode(self.extra),
            "graph_capture_gap": encode(self.graph_capture_gap),
            "no_forward_latency_leakage": encode(self.no_forward_latency_leakage),
            "observed_profile": encode(self.observed_profile),
            "parser_version": encode(self.parser_version),
            "profile_step": encode(self.profile_step),
            "profile_step_geometry": encode(self.profile_step_geometry),
            "quantization_initialization": encode(self.quantization_initialization),
            "runtime_origins": encode(self.runtime_origins),
            "schema_version": encode(self.schema_version),
            "source_kind": encode(self.source_kind),
            "source_path": encode(self.source_path),
            "trace_geometry": encode(self.trace_geometry),
            "workload_timing": encode(self.workload_timing),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ProfilerProvenance:
        source_kind = _env_str(raw["source_kind"]) if "source_kind" in raw else ""
        no_leak = raw["no_forward_latency_leakage"] is not False if "no_forward_latency_leakage" in raw else True
        known = {
            "source_kind", "no_forward_latency_leakage", "schema_version",
            "parser_version", "source_path", "quantization_initialization",
            "execution_mode", "graph_capture_gap",
            "runtime_origins", "observed_profile", "profile_step", "profile_step_geometry",
            "bridge_summary", "capture_model_config", "trace_geometry", "workload_timing", "extra",
        }
        extra_pairs: list[tuple[str, str]] = []
        for key in sorted(raw):
            if key not in known:
                item = raw[key]
                extra_pairs.append((key, item if isinstance(item, str) else repr(project_json(item))))
        extra_prov = _provenance_from_wire(raw["extra"]) if "extra" in raw else EMPTY_PROVENANCE
        if extra_pairs:
            extra_prov = extra_prov.merged(OpaqueProvenance.from_pairs(extra_pairs))
        step_geom_raw = _opt_val(raw, "profile_step_geometry")
        step_geom_slot: Slot[ProfileStepGeometrySpec] = EMPTY_SLOT
        if isinstance(step_geom_raw, Mapping):
            step_geom_slot = Slot.of(ProfileStepGeometrySpec.from_mapping(step_geom_raw))
        elif "profile_step" in raw and isinstance(raw["profile_step"], Mapping) and "_entries" not in raw["profile_step"]:
            step_geom_slot = Slot.of(ProfileStepGeometrySpec.from_mapping(raw["profile_step"]))
        return cls(
            source_kind=source_kind,
            no_forward_latency_leakage=no_leak,
            schema_version=_env_str(raw["schema_version"]) if "schema_version" in raw else "",
            parser_version=_env_str(raw["parser_version"]) if "parser_version" in raw else "",
            source_path=_env_str(raw["source_path"]) if "source_path" in raw else "",
            quantization_initialization=(
                _env_str(raw["quantization_initialization"]) if "quantization_initialization" in raw else ""
            ),
            execution_mode=_env_str(raw["execution_mode"]) if "execution_mode" in raw else "",
            graph_capture_gap=_env_str(raw["graph_capture_gap"]) if "graph_capture_gap" in raw else "",
            runtime_origins=_provenance_from_wire(raw["runtime_origins"]) if "runtime_origins" in raw else EMPTY_PROVENANCE,
            observed_profile=(
                _provenance_from_wire(raw["observed_profile"]) if "observed_profile" in raw else EMPTY_PROVENANCE
            ),
            profile_step=_provenance_from_wire(raw["profile_step"]) if "profile_step" in raw else EMPTY_PROVENANCE,
            profile_step_geometry=step_geom_slot,
            bridge_summary=(
                _provenance_from_wire(raw["bridge_summary"]) if "bridge_summary" in raw else EMPTY_PROVENANCE
            ),
            capture_model_config=(
                _provenance_from_wire(raw["capture_model_config"]) if "capture_model_config" in raw else EMPTY_PROVENANCE
            ),
            trace_geometry=(
                _provenance_from_wire(raw["trace_geometry"]) if "trace_geometry" in raw else EMPTY_PROVENANCE
            ),
            workload_timing=(
                _provenance_from_wire(raw["workload_timing"]) if "workload_timing" in raw else EMPTY_PROVENANCE
            ),
            extra=extra_prov,
        )


@dataclass(frozen=True, slots=True)
class FeatureTrackMechanismEntry:
    """Closed typed mechanism binding record inside ``FeatureTrackReportSpec``."""

    mechanism_id: str = ""
    state: str = ""
    ref: str = ""
    lowering_pass_id: str = ""
    notes: str = ""
    archs: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    phase_scope: Slot[tuple[str, ...]] = EMPTY_SLOT
    capability_predicates: tuple[str, ...] = ()
    options: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "archs": encode(self.archs),
            "capability_predicates": encode(self.capability_predicates),
            "lowering_pass_id": encode(self.lowering_pass_id),
            "mechanism_id": encode(self.mechanism_id),
            "models": encode(self.models),
            "notes": encode(self.notes),
            "options": encode(self.options),
            "phase_scope": encode(self.phase_scope),
            "ref": encode(self.ref),
            "state": encode(self.state),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> FeatureTrackMechanismEntry:
        mech_id = (
            _env_str(raw["mechanism_id"])
            if "mechanism_id" in raw and _env_str(raw["mechanism_id"])
            else (_env_str(raw["id"]) if "id" in raw else "")
        )
        phase_scopes = _env_str_tuple(raw["phase_scope"]) if "phase_scope" in raw else ()
        return cls(
            mechanism_id=mech_id,
            state=_env_str(raw["state"]) if "state" in raw else "",
            ref=_env_str(raw["ref"]) if "ref" in raw else "",
            lowering_pass_id=_env_str(raw["lowering_pass_id"]) if "lowering_pass_id" in raw else "",
            notes=_env_str(raw["notes"]) if "notes" in raw else "",
            archs=_env_str_tuple(raw["archs"]) if "archs" in raw else (),
            models=_env_str_tuple(raw["models"]) if "models" in raw else (),
            phase_scope=Slot.of(phase_scopes) if phase_scopes else EMPTY_SLOT,
            capability_predicates=(
                _env_str_tuple(raw["capability_predicates"]) if "capability_predicates" in raw else ()
            ),
            options=_provenance_from_wire(raw["options"]) if "options" in raw else EMPTY_PROVENANCE,
        )


@dataclass(frozen=True, slots=True)
class FeatureTrackGapEntry:
    """Closed typed unimplemented target-track mechanism gap entry."""

    mechanism_id: str = ""
    category: str = ""
    summary: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "category": encode(self.category),
            "mechanism_id": encode(self.mechanism_id),
            "summary": encode(self.summary),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> FeatureTrackGapEntry:
        return cls(
            mechanism_id=_env_str(raw["mechanism_id"]) if "mechanism_id" in raw else "",
            category=_env_str(raw["category"]) if "category" in raw else "",
            summary=_env_str(raw["summary"]) if "summary" in raw else "",
        )


def _parse_track_mechanisms(raw: JsonValue) -> tuple[FeatureTrackMechanismEntry, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(
        FeatureTrackMechanismEntry.from_mapping(entry)
        for entry in raw
        if isinstance(entry, Mapping)
    )


def _parse_track_gaps(raw: JsonValue) -> tuple[FeatureTrackGapEntry, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(
        FeatureTrackGapEntry.from_mapping(entry)
        for entry in raw
        if isinstance(entry, Mapping)
    )


@dataclass(frozen=True, slots=True)
class FeatureTrackReportSpec:
    """Closed strongly-typed feature track resolution report attached to ``RuntimeStackContext``."""

    stack: str = ""
    repository: str = ""
    feature_track: str = ""
    arch: str = ""
    active_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    merged_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    unmerged_pr_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    unimplemented_gaps: tuple[FeatureTrackGapEntry, ...] = ()
    explicit_included: Slot[tuple[str, ...]] = EMPTY_SLOT
    explicit_excluded: Slot[tuple[str, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_mechanisms": encode(self.active_mechanisms),
            "arch": encode(self.arch),
            "explicit_excluded": encode(self.explicit_excluded),
            "explicit_included": encode(self.explicit_included),
            "feature_track": encode(self.feature_track),
            "merged_mechanisms": encode(self.merged_mechanisms),
            "repository": encode(self.repository),
            "stack": encode(self.stack),
            "unimplemented_gaps": encode(self.unimplemented_gaps),
            "unmerged_pr_mechanisms": encode(self.unmerged_pr_mechanisms),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> FeatureTrackReportSpec:
        included = _env_str_tuple(raw["explicit_included"]) if "explicit_included" in raw else ()
        excluded = _env_str_tuple(raw["explicit_excluded"]) if "explicit_excluded" in raw else ()
        return cls(
            stack=_env_str(raw["stack"]) if "stack" in raw else "",
            repository=_env_str(raw["repository"]) if "repository" in raw else "",
            feature_track=_env_str(raw["feature_track"]) if "feature_track" in raw else "",
            arch=_env_str(raw["arch"]) if "arch" in raw else "",
            active_mechanisms=(
                _parse_track_mechanisms(raw["active_mechanisms"]) if "active_mechanisms" in raw else ()
            ),
            merged_mechanisms=(
                _parse_track_mechanisms(raw["merged_mechanisms"]) if "merged_mechanisms" in raw else ()
            ),
            unmerged_pr_mechanisms=(
                _parse_track_mechanisms(raw["unmerged_pr_mechanisms"]) if "unmerged_pr_mechanisms" in raw else ()
            ),
            unimplemented_gaps=(
                _parse_track_gaps(raw["unimplemented_gaps"]) if "unimplemented_gaps" in raw else ()
            ),
            explicit_included=Slot.of(included) if included else EMPTY_SLOT,
            explicit_excluded=Slot.of(excluded) if excluded else EMPTY_SLOT,
        )


def _parse_manifest_binding_state(value: JsonValue) -> ManifestBindingState:
    text = _env_str(value).strip().lower()
    if text == "unmerged_pr":
        return "unmerged_pr"
    return "merged"


def _parse_stack_track_literal(value: JsonValue) -> Slot[StackTrack]:
    text = _env_str(value).strip().lower()
    if text == "eager":
        return Slot.of("eager")
    if text == "shipping":
        return Slot.of("shipping")
    if text == "proposed":
        return Slot.of("proposed")
    if text == "target":
        return Slot.of("target")
    return EMPTY_SLOT


def _parse_stack_opt_mode(value: JsonValue) -> StackOptimizationMode:
    text = _env_str(value).strip().lower()
    if text == "modeling":
        return "modeling"
    return "simulation"


def _parse_kernel_readiness(value: JsonValue) -> Slot[KernelReadiness]:
    text = _env_str(value).strip().lower()
    if text == "shipping":
        return Slot.of("shipping")
    if text == "proposed_pr":
        return Slot.of("proposed_pr")
    if text == "synthesized_target":
        return Slot.of("synthesized_target")
    if text == "tiler_extension":
        return Slot.of("tiler_extension")
    return EMPTY_SLOT


def _parse_manifest_binding_wire(raw: JsonValue) -> Slot[ManifestBinding]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    mech_id = _env_str(raw["mechanism_id"]).strip() if "mechanism_id" in raw else ""
    if not mech_id and "id" in raw:
        mech_id = _env_str(raw["id"]).strip()
    if not mech_id:
        return EMPTY_SLOT
    ref = _env_str(raw["ref"]).strip() if "ref" in raw else ""
    if not ref:
        ref = mech_id
    prov_raw = _opt_val(raw, "provenance")
    prov = (
        SourceRef(
            repository=_env_str(prov_raw["repository"]) if "repository" in prov_raw else "",
            revision=_env_str(prov_raw["revision"]) if "revision" in prov_raw else "",
            relative_path=_env_str(prov_raw["relative_path"]) if "relative_path" in prov_raw else "",
            source_sha256=_env_str(prov_raw["source_sha256"]) if "source_sha256" in prov_raw else "",
        )
        if isinstance(prov_raw, Mapping)
        else SourceRef("", "", "", "")
    )
    opts_list: list[tuple[str, JsonValue]] = []
    opts_raw = _opt_val(raw, "options")
    if isinstance(opts_raw, Mapping):
        for key in sorted(opts_raw):
            opts_list.append((str(key), opts_raw[key]))
    elif isinstance(opts_raw, (list, tuple)):
        for pair in opts_raw:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                opts_list.append((str(pair[0]), pair[1]))
    return Slot.of(ManifestBinding(
        mechanism_id=mech_id,
        state=_parse_manifest_binding_state(raw["state"]) if "state" in raw else "merged",
        ref=ref,
        lowering_pass_id=_env_str(raw["lowering_pass_id"]) if "lowering_pass_id" in raw else "",
        provenance=prov,
        archs=_env_str_or_tuple(raw["archs"]) if "archs" in raw else (),
        models=_env_str_or_tuple(raw["models"]) if "models" in raw else (),
        options=tuple(opts_list),
        capability_predicates=(
            _env_str_or_tuple(raw["capability_predicates"]) if "capability_predicates" in raw else ()
        ),
        phase_scope=_env_str_or_tuple(raw["phase_scope"]) if "phase_scope" in raw else (),
        notes=_env_str(raw["notes"]) if "notes" in raw else "",
    ))


def _parse_manifest_bindings_wire(raw: JsonValue) -> tuple[ManifestBinding, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    rows: list[ManifestBinding] = []
    for item in raw:
        parsed = _parse_manifest_binding_wire(item)
        if parsed.present:
            rows.append(parsed.value)
    return tuple(rows)


def _parse_stack_track_spec_wire(raw: JsonValue) -> Slot[StackTrackSpec]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    stack_id = _env_str(raw["stack_id"]).strip() if "stack_id" in raw else ""
    track_slot = _parse_stack_track_literal(raw["track"]) if "track" in raw else EMPTY_SLOT
    if not stack_id or not track_slot.present:
        return EMPTY_SLOT
    opt_mode = _parse_stack_opt_mode(raw["optimization_mode"]) if "optimization_mode" in raw else "simulation"
    bindings = _parse_manifest_bindings_wire(raw["active_bindings"]) if "active_bindings" in raw else ()
    readiness_set: set[KernelReadiness] = set()
    if "allowed_readiness" in raw and isinstance(raw["allowed_readiness"], (list, tuple)):
        for item in raw["allowed_readiness"]:
            parsed_r = _parse_kernel_readiness(item)
            if parsed_r.present:
                readiness_set.add(parsed_r.value)
    if not readiness_set:
        readiness_set.add("shipping")
    allows_synth = _env_bool(raw["allows_target_synthesis"]) if "allows_target_synthesis" in raw else False
    return Slot.of(StackTrackSpec(
        stack_id=stack_id,
        track=track_slot.value,
        optimization_mode=opt_mode,
        active_bindings=bindings,
        allowed_readiness=frozenset(readiness_set),
        allows_target_synthesis=allows_synth,
    ))


@dataclass(frozen=True, slots=True)
class RuntimeStackContext:
    """Typed stack identity, capture mode, profile, and scope context for ``Software``."""

    stack_id: str = ""
    feature_track: str = ""
    stack_track: str = ""
    deployment_role: str = ""
    target_arch: str = ""
    hardware_sku: str = ""
    raw_eager: bool = False
    captured_execution_mode: CapturedExecutionMode = ""
    model_runner_v2: Slot[bool] = EMPTY_SLOT
    va_recommended: bool = False
    va_recommended_explicit: Slot[bool] = EMPTY_SLOT
    va_recommended_mtp_proposal_tokens: int = 0
    va_profile_present: bool = False
    va_profile_sp: Slot[bool] = EMPTY_SLOT
    va_profile_name: str = ""
    va_profile_hardware_arch: str = ""
    optimization_mode: RuntimeOptimizationMode = ""
    scenario_declared: Slot[bool] = EMPTY_SLOT
    language_model_only: bool = False
    legacy_service_regime_diagnostics: bool = False
    feature_track_report: Slot[FeatureTrackReportSpec] = EMPTY_SLOT
    abi_track_spec: Slot[StackTrackSpec] = EMPTY_SLOT
    abi_pr_track: str = ""
    abi_manifest_bindings: tuple[ManifestBinding, ...] = ()

    def resolved_abi_track(self, *, spine_track: str = "") -> str:
        """Resolve the effective ABI PR track from typed stack context fields."""
        if self.abi_track_spec.present and self.abi_track_spec.value.track:
            return self.abi_track_spec.value.track.strip().lower()
        if self.abi_pr_track:
            return self.abi_pr_track.strip().lower()
        if self.raw_eager:
            return "eager"
        if self.feature_track_report.present and self.feature_track_report.value.feature_track:
            return self.feature_track_report.value.feature_track.strip().lower()
        if spine_track:
            return spine_track.strip().lower()
        return "shipping"

    def resolved_abi_bindings(self, *, pr_track: str) -> tuple[ManifestBinding, ...]:
        """Resolve active ABI manifest bindings from typed stack context fields."""
        if self.abi_manifest_bindings:
            return self.abi_manifest_bindings
        if self.abi_track_spec.present and self.abi_track_spec.value.active_bindings:
            return self.abi_track_spec.value.active_bindings
        if pr_track in {"proposed", "target"} and self.feature_track_report.present:
            report = self.feature_track_report.value
            active_ids = {
                entry.mechanism_id.strip()
                for entry in report.active_mechanisms
                if entry.mechanism_id.strip()
            }
            bindings: list[ManifestBinding] = []
            for entry in report.unmerged_pr_mechanisms:
                if entry.mechanism_id and entry.mechanism_id in active_ids:
                    bindings.append(ManifestBinding(
                        mechanism_id=entry.mechanism_id,
                        state=_parse_manifest_binding_state(entry.state),
                        ref=entry.ref if entry.ref else entry.mechanism_id,
                        lowering_pass_id=entry.lowering_pass_id,
                        archs=entry.archs,
                        models=entry.models,
                        options=(),
                        capability_predicates=entry.capability_predicates,
                        phase_scope=entry.phase_scope.value_or(()),
                        notes=entry.notes,
                    ))
            return tuple(bindings)
        return ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_manifest_bindings": encode(self.abi_manifest_bindings),
            "abi_pr_track": encode(self.abi_pr_track),
            "abi_track_spec": encode(self.abi_track_spec),
            "captured_execution_mode": encode(self.captured_execution_mode),
            "deployment_role": encode(self.deployment_role),
            "feature_track": encode(self.feature_track),
            "feature_track_report": encode(self.feature_track_report),
            "hardware_sku": encode(self.hardware_sku),
            "language_model_only": encode(self.language_model_only),
            "legacy_service_regime_diagnostics": encode(self.legacy_service_regime_diagnostics),
            "model_runner_v2": encode(self.model_runner_v2),
            "optimization_mode": encode(self.optimization_mode),
            "raw_eager": encode(self.raw_eager),
            "scenario_declared": encode(self.scenario_declared),
            "stack_id": encode(self.stack_id),
            "stack_track": encode(self.stack_track),
            "target_arch": encode(self.target_arch),
            "va_profile_hardware_arch": encode(self.va_profile_hardware_arch),
            "va_profile_name": encode(self.va_profile_name),
            "va_profile_present": encode(self.va_profile_present),
            "va_profile_sp": encode(self.va_profile_sp),
            "va_recommended": encode(self.va_recommended),
            "va_recommended_explicit": encode(self.va_recommended_explicit),
            "va_recommended_mtp_proposal_tokens": encode(self.va_recommended_mtp_proposal_tokens),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeStackContext:
        role = _env_str(raw["deployment_role"]) if "deployment_role" in raw else ""
        if not role and "deployment_mode" in raw:
            role = _env_str(raw["deployment_mode"])
        target_arch = ""
        for key in ("target_arch", "soc_arch", "arch_family", "device_arch"):
            if key in raw and not is_wire_null(raw[key]):
                target_arch = _parse_target_arch(raw[key])
                if target_arch:
                    break
        sku_text = _env_str(raw["hardware_sku"]) if "hardware_sku" in raw else ""
        if not sku_text and "sku_id" in raw:
            sku_text = _env_str(raw["sku_id"])
        report_raw = _opt_val(raw, "feature_track_report")
        track_spec_raw = _opt_val(raw, "abi_track_spec")
        bindings_raw = _opt_val(raw, "abi_manifest_bindings")
        va_rec_explicit = (
            _env_slot_bool(raw["va_recommended_explicit"])
            if "va_recommended_explicit" in raw
            else (_env_slot_bool(raw["va_recommended"]) if "va_recommended" in raw else EMPTY_SLOT)
        )
        return cls(
            stack_id=_env_str(raw["stack_id"]) if "stack_id" in raw else "",
            feature_track=_env_str(raw["feature_track"]) if "feature_track" in raw else "",
            stack_track=_env_str(raw["stack_track"]) if "stack_track" in raw else "",
            deployment_role=role,
            target_arch=target_arch,
            hardware_sku=sku_text,
            raw_eager=_env_bool(raw["raw_eager"]) if "raw_eager" in raw else False,
            captured_execution_mode=(
                _parse_captured_execution_mode(raw["captured_execution_mode"])
                if "captured_execution_mode" in raw else ""
            ),
            model_runner_v2=_env_slot_bool(raw["model_runner_v2"]) if "model_runner_v2" in raw else EMPTY_SLOT,
            va_recommended=_env_bool(raw["va_recommended"]) if "va_recommended" in raw else False,
            va_recommended_explicit=va_rec_explicit,
            va_recommended_mtp_proposal_tokens=(
                _env_int(raw["va_recommended_mtp_proposal_tokens"])
                if "va_recommended_mtp_proposal_tokens" in raw else 0
            ),
            va_profile_present=_env_bool(raw["va_profile_present"]) if "va_profile_present" in raw else False,
            va_profile_sp=_env_slot_bool(raw["va_profile_sp"]) if "va_profile_sp" in raw else EMPTY_SLOT,
            va_profile_name=_env_str(raw["va_profile_name"]) if "va_profile_name" in raw else "",
            va_profile_hardware_arch=(
                _env_str(raw["va_profile_hardware_arch"]) if "va_profile_hardware_arch" in raw else ""
            ),
            optimization_mode=(
                _parse_runtime_opt_mode(raw["optimization_mode"]) if "optimization_mode" in raw else ""
            ),
            scenario_declared=(
                _env_slot_bool(raw["scenario_declared"]) if "scenario_declared" in raw else EMPTY_SLOT
            ),
            language_model_only=_env_bool(raw["language_model_only"]) if "language_model_only" in raw else False,
            legacy_service_regime_diagnostics=(
                _env_bool(raw["legacy_service_regime_diagnostics"])
                if "legacy_service_regime_diagnostics" in raw else False
            ),
            feature_track_report=(
                Slot.of(FeatureTrackReportSpec.from_mapping(report_raw))
                if isinstance(report_raw, Mapping) else EMPTY_SLOT
            ),
            abi_track_spec=_parse_stack_track_spec_wire(track_spec_raw),
            abi_pr_track=_env_str(raw["abi_pr_track"]).strip().lower() if "abi_pr_track" in raw else "",
            abi_manifest_bindings=_parse_manifest_bindings_wire(bindings_raw),
        )


@dataclass(frozen=True, slots=True)
class RuntimeAdmissionPolicy:
    """Typed Stage E admission, provenance tier, and diagnostic flags for ``Software``."""

    stage_e_admission_mode: StageEAdmissionModeKind = ""
    provenance_tier: StageEProvenanceTierKind = ""
    production_prediction: bool = True
    diagnostic_mode: bool = False
    diagnostic_gaps: tuple[str, ...] = ()
    model_checkpoint_fingerprint: str = ""
    effective_quant_class: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "diagnostic_gaps": encode(self.diagnostic_gaps),
            "diagnostic_mode": encode(self.diagnostic_mode),
            "effective_quant_class": encode(self.effective_quant_class),
            "model_checkpoint_fingerprint": encode(self.model_checkpoint_fingerprint),
            "production_prediction": encode(self.production_prediction),
            "provenance_tier": encode(self.provenance_tier),
            "stage_e_admission_mode": encode(self.stage_e_admission_mode),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeAdmissionPolicy:
        return cls(
            stage_e_admission_mode=(
                _parse_stage_e_admission_mode(raw["stage_e_admission_mode"])
                if "stage_e_admission_mode" in raw else ""
            ),
            provenance_tier=(
                _parse_stage_e_provenance_tier(raw["provenance_tier"]) if "provenance_tier" in raw else ""
            ),
            production_prediction=(
                _env_bool(raw["production_prediction"]) if "production_prediction" in raw else True
            ),
            diagnostic_mode=_env_bool(raw["diagnostic_mode"]) if "diagnostic_mode" in raw else False,
            diagnostic_gaps=_env_str_or_tuple(raw["diagnostic_gaps"]) if "diagnostic_gaps" in raw else (),
            model_checkpoint_fingerprint=(
                _env_str(raw["model_checkpoint_fingerprint"]) if "model_checkpoint_fingerprint" in raw else ""
            ),
            effective_quant_class=(
                _env_str(raw["effective_quant_class"]) if "effective_quant_class" in raw else ""
            ),
        )


@dataclass(frozen=True, slots=True)
class DsparkSlotOverrides:
    """Typed DSpark draft override geometry attached to ``RuntimeSpeculativeInput``."""

    num_speculative_tokens: int = 0
    mtp_layers: int = 0
    context_window: int = 0
    context_stride: int = 0
    max_num_seqs: int = 0
    draft_layers: int = 0
    draft_hidden_size: int = 0
    draft_num_heads: int = 0
    draft_num_kv_heads: int = 0
    draft_head_dim: int = 0
    draft_intermediate_size: int = 0
    draft_moe_intermediate_size: int = 0
    draft_num_experts: int = 0
    draft_top_k: int = 0
    draft_num_shared_experts: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "context_stride": encode(self.context_stride),
            "context_window": encode(self.context_window),
            "draft_head_dim": encode(self.draft_head_dim),
            "draft_hidden_size": encode(self.draft_hidden_size),
            "draft_intermediate_size": encode(self.draft_intermediate_size),
            "draft_layers": encode(self.draft_layers),
            "draft_moe_intermediate_size": encode(self.draft_moe_intermediate_size),
            "draft_num_experts": encode(self.draft_num_experts),
            "draft_num_heads": encode(self.draft_num_heads),
            "draft_num_kv_heads": encode(self.draft_num_kv_heads),
            "draft_num_shared_experts": encode(self.draft_num_shared_experts),
            "draft_top_k": encode(self.draft_top_k),
            "max_num_seqs": encode(self.max_num_seqs),
            "mtp_layers": encode(self.mtp_layers),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> DsparkSlotOverrides:
        return cls(
            num_speculative_tokens=_env_int(raw["num_speculative_tokens"]) if "num_speculative_tokens" in raw else 0,
            mtp_layers=_env_int(raw["mtp_layers"]) if "mtp_layers" in raw else 0,
            context_window=_env_int(raw["context_window"]) if "context_window" in raw else 0,
            context_stride=_env_int(raw["context_stride"]) if "context_stride" in raw else 0,
            max_num_seqs=_env_int(raw["max_num_seqs"]) if "max_num_seqs" in raw else 0,
            draft_layers=_env_int(raw["draft_layers"]) if "draft_layers" in raw else 0,
            draft_hidden_size=_env_int(raw["draft_hidden_size"]) if "draft_hidden_size" in raw else 0,
            draft_num_heads=_env_int(raw["draft_num_heads"]) if "draft_num_heads" in raw else 0,
            draft_num_kv_heads=_env_int(raw["draft_num_kv_heads"]) if "draft_num_kv_heads" in raw else 0,
            draft_head_dim=_env_int(raw["draft_head_dim"]) if "draft_head_dim" in raw else 0,
            draft_intermediate_size=(
                _env_int(raw["draft_intermediate_size"]) if "draft_intermediate_size" in raw else 0
            ),
            draft_moe_intermediate_size=(
                _env_int(raw["draft_moe_intermediate_size"]) if "draft_moe_intermediate_size" in raw else 0
            ),
            draft_num_experts=_env_int(raw["draft_num_experts"]) if "draft_num_experts" in raw else 0,
            draft_top_k=_env_int(raw["draft_top_k"]) if "draft_top_k" in raw else 0,
            draft_num_shared_experts=(
                _env_int(raw["draft_num_shared_experts"]) if "draft_num_shared_experts" in raw else 0
            ),
        )


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeContractSpec:
    """Closed typed speculative execution contract mirror attached to ``RuntimeSpeculativeInput``."""

    archetype: str = ""
    spec_method: str = ""
    num_speculative_tokens: int = 0
    requires_draft_spec: bool = False
    draft_kv_dtype: str = ""
    draft_tp: int = 0
    draft_pp: int = 0
    draft_dcp: int = 0
    draft_ep_enabled: bool = False
    draft_eplb_enabled: bool = False
    neural_draft_forwards: int = 0
    requires_draft_prepare: bool = False
    sample_from_anchor: bool = False
    hc_collapse_before_sp_gather: bool = False
    connector_kind: str = ""
    layout_kind: str = ""
    optimization_mode: RuntimeOptimizationMode = ""
    allow_synthetic_gqa: bool = False
    draft_provenance: str = ""
    acceptance_rate: Slot[float] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "acceptance_rate": encode(self.acceptance_rate),
            "allow_synthetic_gqa": encode(self.allow_synthetic_gqa),
            "archetype": encode(self.archetype),
            "connector_kind": encode(self.connector_kind),
            "draft_dcp": encode(self.draft_dcp),
            "draft_ep_enabled": encode(self.draft_ep_enabled),
            "draft_eplb_enabled": encode(self.draft_eplb_enabled),
            "draft_kv_dtype": encode(self.draft_kv_dtype),
            "draft_pp": encode(self.draft_pp),
            "draft_provenance": encode(self.draft_provenance),
            "draft_tp": encode(self.draft_tp),
            "hc_collapse_before_sp_gather": encode(self.hc_collapse_before_sp_gather),
            "layout_kind": encode(self.layout_kind),
            "neural_draft_forwards": encode(self.neural_draft_forwards),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "optimization_mode": encode(self.optimization_mode),
            "requires_draft_prepare": encode(self.requires_draft_prepare),
            "requires_draft_spec": encode(self.requires_draft_spec),
            "sample_from_anchor": encode(self.sample_from_anchor),
            "spec_method": encode(self.spec_method),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeSpeculativeContractSpec:
        return cls(
            archetype=_env_str(raw["archetype"]) if "archetype" in raw else "",
            spec_method=_env_str(raw["spec_method"]) if "spec_method" in raw else "",
            num_speculative_tokens=_env_int(raw["num_speculative_tokens"]) if "num_speculative_tokens" in raw else 0,
            requires_draft_spec=_env_bool(raw["requires_draft_spec"]) if "requires_draft_spec" in raw else False,
            draft_kv_dtype=_env_str(raw["draft_kv_dtype"]) if "draft_kv_dtype" in raw else "",
            draft_tp=_env_int(raw["draft_tp"]) if "draft_tp" in raw else 0,
            draft_pp=_env_int(raw["draft_pp"]) if "draft_pp" in raw else 0,
            draft_dcp=_env_int(raw["draft_dcp"]) if "draft_dcp" in raw else 0,
            draft_ep_enabled=_env_bool(raw["draft_ep_enabled"]) if "draft_ep_enabled" in raw else False,
            draft_eplb_enabled=_env_bool(raw["draft_eplb_enabled"]) if "draft_eplb_enabled" in raw else False,
            neural_draft_forwards=_env_int(raw["neural_draft_forwards"]) if "neural_draft_forwards" in raw else 0,
            requires_draft_prepare=(
                _env_bool(raw["requires_draft_prepare"]) if "requires_draft_prepare" in raw else False
            ),
            sample_from_anchor=_env_bool(raw["sample_from_anchor"]) if "sample_from_anchor" in raw else False,
            hc_collapse_before_sp_gather=(
                _env_bool(raw["hc_collapse_before_sp_gather"]) if "hc_collapse_before_sp_gather" in raw else False
            ),
            connector_kind=_env_str(raw["connector_kind"]) if "connector_kind" in raw else "",
            layout_kind=_env_str(raw["layout_kind"]) if "layout_kind" in raw else "",
            optimization_mode=(
                _parse_runtime_opt_mode(raw["optimization_mode"]) if "optimization_mode" in raw else ""
            ),
            allow_synthetic_gqa=_env_bool(raw["allow_synthetic_gqa"]) if "allow_synthetic_gqa" in raw else False,
            draft_provenance=_env_str(raw["draft_provenance"]) if "draft_provenance" in raw else "",
            acceptance_rate=_env_slot_float(raw["acceptance_rate"]) if "acceptance_rate" in raw else EMPTY_SLOT,
        )


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeAcceptanceSpec:
    """Closed slotted acceptance spec hydrated from ``metadata['speculative']``."""

    draft_len: int = 0
    acceptance: Slot[tuple[float, ...]] = EMPTY_SLOT
    acceptance_mode: Literal["marginal", "conditional"] = "marginal"
    accepted_distribution: Slot[tuple[float, ...]] = EMPTY_SLOT
    source: str = ""
    label: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "acceptance": encode(self.acceptance),
            "acceptance_mode": encode(self.acceptance_mode),
            "accepted_distribution": encode(self.accepted_distribution),
            "draft_len": encode(self.draft_len),
            "label": encode(self.label),
            "source": encode(self.source),
        }

    @classmethod
    def from_wire(cls, raw: JsonValue) -> Slot[RuntimeSpeculativeAcceptanceSpec]:
        if is_wire_null(raw):
            return EMPTY_SLOT
        mapping: JsonValue = raw
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return EMPTY_SLOT
            mapping = decode_json_object(text)
        if not isinstance(mapping, Mapping):
            return EMPTY_SLOT
        draft_len = (
            _env_int(mapping["draft_len"])
            if "draft_len" in mapping
            else (_env_int(mapping["num_speculative_tokens"]) if "num_speculative_tokens" in mapping else 0)
        )
        mode_raw = _env_str(mapping["acceptance_mode"]).strip().lower() if "acceptance_mode" in mapping else "marginal"
        mode: Literal["marginal", "conditional"] = "conditional" if mode_raw == "conditional" else "marginal"
        dist_raw = _opt_val(mapping, "accepted_distribution")
        dist_vals = _env_float_tuple(dist_raw)
        acc_vals = _env_float_tuple(mapping["acceptance"]) if "acceptance" in mapping else ()
        return Slot.of(cls(
            draft_len=draft_len,
            acceptance=Slot.of(acc_vals) if acc_vals else EMPTY_SLOT,
            acceptance_mode=mode,
            accepted_distribution=Slot.of(dist_vals) if dist_vals else EMPTY_SLOT,
            source=_env_str(mapping["source"]) if "source" in mapping else "",
            label=_env_str(mapping["label"]) if "label" in mapping else "",
        ))


def _parse_speculative_policy_method(
    value: JsonValue,
) -> Literal["none", "mtp", "eagle", "eagle3", "dflash", "dflash2", "ngram", "dspark", "draft_model", "custom"]:
    text = _env_str(value).strip().lower()
    if text == "mtp":
        return "mtp"
    if text == "eagle":
        return "eagle"
    if text == "eagle3":
        return "eagle3"
    if text == "dflash":
        return "dflash"
    if text == "dflash2":
        return "dflash2"
    if text == "ngram":
        return "ngram"
    if text == "dspark":
        return "dspark"
    if text == "draft_model":
        return "draft_model"
    if text == "custom":
        return "custom"
    return "none"


def _parse_speculative_execution_policy(raw: JsonValue) -> Slot[SpeculativeExecutionPolicy]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    method = _parse_speculative_policy_method(raw["method"]) if "method" in raw else "none"
    num_tokens = max(0, _env_int(raw["num_speculative_tokens"]) if "num_speculative_tokens" in raw else 0)
    probs = _env_float_tuple(raw["conditional_accept_probs"]) if "conditional_accept_probs" in raw else ()
    raw_mode = _env_str(raw["acceptance_mode"]).strip().lower() if "acceptance_mode" in raw else ""
    acc_mode: Literal["conditional", "uniform_geometric"]
    if raw_mode == "uniform_geometric" or (
        raw_mode != "conditional" and method != "none" and num_tokens > 0 and len(probs) != num_tokens
    ):
        acc_mode = "uniform_geometric"
    else:
        acc_mode = "conditional"
    if acc_mode == "conditional" and method != "none" and num_tokens > 0 and len(probs) != num_tokens:
        return EMPTY_SLOT
    lookup_raw = _env_int_tuple(raw["prompt_lookup_min_max"]) if "prompt_lookup_min_max" in raw else ()
    lookup_pair = (lookup_raw[0], lookup_raw[1]) if len(lookup_raw) == 2 else (0, 0)
    rec_raw = _env_str(raw["recurrent_checkpoint_mode"]).strip().lower() if "recurrent_checkpoint_mode" in raw else ""
    rec_mode: Literal["none", "copy_on_verify", "prefix_aligned_snapshot"]
    if rec_raw == "copy_on_verify":
        rec_mode = "copy_on_verify"
    elif rec_raw == "prefix_aligned_snapshot":
        rec_mode = "prefix_aligned_snapshot"
    else:
        rec_mode = "none"
    recover_rec = (
        _env_bool(raw["recover_recurrent_state_enabled"]) if "recover_recurrent_state_enabled" in raw else False
    )
    cube_ver = _env_bool(raw["cube_speculative_verify"]) if "cube_speculative_verify" in raw else False
    if recover_rec and num_tokens == 0:
        recover_rec = False
        cube_ver = False
    if cube_ver and not recover_rec:
        cube_ver = False
    return Slot.of(SpeculativeExecutionPolicy(
        method=method,
        draft_mode=_parse_draft_mode(raw["draft_mode"]) if "draft_mode" in raw else "",
        num_speculative_tokens=num_tokens,
        verify_tree_non_root_nodes=(
            max(0, _env_int(raw["verify_tree_non_root_nodes"])) if "verify_tree_non_root_nodes" in raw else 0
        ),
        tree_parent_indices=_env_int_tuple(raw["tree_parent_indices"]) if "tree_parent_indices" in raw else (),
        draft_sequential_steps=_env_int(raw["draft_sequential_steps"]) if "draft_sequential_steps" in raw else 0,
        acceptance_mode=acc_mode,
        conditional_accept_probs=probs,
        uniform_alpha=_env_float(raw["uniform_alpha"]) if "uniform_alpha" in raw else 0.0,
        use_eagle_block_drop=_env_bool(raw["use_eagle_block_drop"]) if "use_eagle_block_drop" in raw else False,
        num_hash_lookahead_tokens=(
            _env_int(raw["num_hash_lookahead_tokens"]) if "num_hash_lookahead_tokens" in raw else 0
        ),
        prompt_lookup_min_max=lookup_pair,
        recurrent_checkpoint_mode=rec_mode,
        recover_recurrent_state_enabled=recover_rec,
        cube_speculative_verify=cube_ver,
    ))


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeInput:
    """Typed speculative decoding inputs and draft overrides for ``Software``."""

    spec_method: str = ""
    draft_mode: SpeculativeDraftMode = ""
    num_speculative_tokens: int = 0
    num_speculative_tokens_declared: bool = False
    draft_proposal_tokens: int | tuple[int, ...] = 0
    draft_proposal_tokens_declared: bool = False
    draft_accept_tokens: Slot[float] = EMPTY_SLOT
    speculative_draft_tensor_parallel_size: int = 0
    draft_max_model_len: int = 0
    draft_enforce_eager: Slot[bool] = EMPTY_SLOT
    allow_synthetic_gqa_draft: bool = False
    draft_capture_bucket: Slot[int] = EMPTY_SLOT
    multi_module_mtp_n_predict: int = 0
    num_speculative_state_blocks: Slot[int] = EMPTY_SLOT
    num_prefill_checkpoint_blocks: int = 0
    mamba_cache_mode: RuntimeMambaCacheMode = ""
    mamba_cache_dtype: RuntimeMambaCacheDtype = ""
    mamba_ssm_cache_dtype: RuntimeMambaCacheDtype = ""
    record_stride: Slot[int] = EMPTY_SLOT
    speculative_kv_dtype: str = ""
    draft_model_name: str = ""
    draft_model_key: str = ""
    draft_quantization: str = ""
    draft_sample_method: str = ""
    draft_activation_dtype: str = ""
    draft_weight_dtype: str = ""
    latent_moe_dspark_c8_mla: bool = False
    mtp_propose_kv_dtype: str = ""
    mtp_draft_decode_mode: str = ""
    wy_cube_speculative_verify: bool = False
    async_recover_ssm_commit: bool = False
    recover_ssm_readiness: str = ""
    dspark_overrides: Slot[DsparkSlotOverrides] = EMPTY_SLOT
    speculative_contract: Slot[RuntimeSpeculativeContractSpec] = EMPTY_SLOT
    speculative_spec: Slot[RuntimeSpeculativeAcceptanceSpec] = EMPTY_SLOT
    speculative_policy: Slot[SpeculativeExecutionPolicy] = EMPTY_SLOT

    @property
    def draft_proposal_count(self) -> int:
        if isinstance(self.draft_proposal_tokens, int):
            return self.draft_proposal_tokens
        return max(self.draft_proposal_tokens, default=0)

    @property
    def declared_proposal_tokens(self) -> Slot[int]:
        """Distinguish explicit ``0`` proposal width from undeclared fallback."""
        has_draft_prop = (
            self.draft_proposal_tokens_declared
            or (isinstance(self.draft_proposal_tokens, int) and self.draft_proposal_tokens != 0)
            or (isinstance(self.draft_proposal_tokens, tuple) and bool(self.draft_proposal_tokens))
        )
        if has_draft_prop:
            return Slot.of(self.draft_proposal_count)
        if self.num_speculative_tokens_declared or self.num_speculative_tokens != 0:
            return Slot.of(self.num_speculative_tokens)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allow_synthetic_gqa_draft": encode(self.allow_synthetic_gqa_draft),
            "async_recover_ssm_commit": encode(self.async_recover_ssm_commit),
            "draft_accept_tokens": encode(self.draft_accept_tokens),
            "draft_activation_dtype": encode(self.draft_activation_dtype),
            "draft_capture_bucket": encode(self.draft_capture_bucket),
            "draft_enforce_eager": encode(self.draft_enforce_eager),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "draft_mode": encode(self.draft_mode),
            "draft_model_key": encode(self.draft_model_key),
            "draft_model_name": encode(self.draft_model_name),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "draft_proposal_tokens_declared": encode(self.draft_proposal_tokens_declared),
            "draft_quantization": encode(self.draft_quantization),
            "draft_sample_method": encode(self.draft_sample_method),
            "draft_weight_dtype": encode(self.draft_weight_dtype),
            "dspark_overrides": encode(self.dspark_overrides),
            "latent_moe_dspark_c8_mla": encode(self.latent_moe_dspark_c8_mla),
            "mamba_cache_dtype": encode(self.mamba_cache_dtype),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
            "mamba_ssm_cache_dtype": encode(self.mamba_ssm_cache_dtype),
            "mtp_draft_decode_mode": encode(self.mtp_draft_decode_mode),
            "mtp_propose_kv_dtype": encode(self.mtp_propose_kv_dtype),
            "multi_module_mtp_n_predict": encode(self.multi_module_mtp_n_predict),
            "num_prefill_checkpoint_blocks": encode(self.num_prefill_checkpoint_blocks),
            "num_speculative_state_blocks": encode(self.num_speculative_state_blocks),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "num_speculative_tokens_declared": encode(self.num_speculative_tokens_declared),
            "record_stride": encode(self.record_stride),
            "recover_ssm_readiness": encode(self.recover_ssm_readiness),
            "spec_method": encode(self.spec_method),
            "speculative_contract": encode(self.speculative_contract),
            "speculative_draft_tensor_parallel_size": encode(self.speculative_draft_tensor_parallel_size),
            "speculative_kv_dtype": encode(self.speculative_kv_dtype),
            "speculative_policy": encode(self.speculative_policy),
            "speculative_spec": encode(self.speculative_spec),
            "wy_cube_speculative_verify": encode(self.wy_cube_speculative_verify),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeSpeculativeInput:
        dspark_raw = _opt_val(raw, "dspark_overrides")
        dspark_slot = (
            Slot.of(DsparkSlotOverrides.from_mapping(dspark_raw))
            if isinstance(dspark_raw, Mapping) else EMPTY_SLOT
        )
        contract_raw = _opt_val(raw, "speculative_contract")
        contract_slot = (
            Slot.of(RuntimeSpeculativeContractSpec.from_mapping(contract_raw))
            if isinstance(contract_raw, Mapping) else EMPTY_SLOT
        )
        spec_raw = raw["speculative_spec"] if "speculative_spec" in raw else _opt_val(raw, "speculative")
        spec_slot = RuntimeSpeculativeAcceptanceSpec.from_wire(spec_raw)
        pol_raw = _opt_val(raw, "speculative_policy")
        pol_slot = _parse_speculative_execution_policy(pol_raw)
        has_num_tokens = (
            ("num_speculative_tokens" in raw and not is_wire_null(raw["num_speculative_tokens"]))
            or ("spec_tokens" in raw and not is_wire_null(raw["spec_tokens"]))
        )
        num_tokens = (
            _env_int(raw["num_speculative_tokens"])
            if "num_speculative_tokens" in raw
            else (_env_int(raw["spec_tokens"]) if "spec_tokens" in raw else 0)
        )
        num_declared = (
            _env_bool(raw["num_speculative_tokens_declared"])
            if "num_speculative_tokens_declared" in raw
            else has_num_tokens
        )
        has_draft_prop = "draft_proposal_tokens" in raw and not is_wire_null(raw["draft_proposal_tokens"])
        prop_declared = (
            _env_bool(raw["draft_proposal_tokens_declared"])
            if "draft_proposal_tokens_declared" in raw
            else has_draft_prop
        )
        draft_tp = (
            _env_int(raw["speculative_draft_tensor_parallel_size"])
            if "speculative_draft_tensor_parallel_size" in raw else 0
        )
        if draft_tp <= 0 and contract_slot.present and contract_slot.value.draft_tp > 0:
            draft_tp = contract_slot.value.draft_tp
        if draft_tp <= 0 and "draft_tp" in raw:
            draft_tp = _env_int(raw["draft_tp"])
        sample_method = _env_str(raw["draft_sample_method"]).strip().lower() if "draft_sample_method" in raw else ""
        spec_cfg_raw = _opt_val(raw, "speculative_config")
        if not sample_method and isinstance(spec_cfg_raw, Mapping) and "draft_sample_method" in spec_cfg_raw:
            sample_method = _env_str(spec_cfg_raw["draft_sample_method"]).strip().lower()
        return cls(
            spec_method=_env_str(raw["spec_method"]) if "spec_method" in raw else "",
            draft_mode=_parse_draft_mode(raw["draft_mode"]) if "draft_mode" in raw else "",
            num_speculative_tokens=num_tokens,
            num_speculative_tokens_declared=num_declared,
            draft_proposal_tokens=(
                _parse_draft_proposal_tokens(raw["draft_proposal_tokens"]) if "draft_proposal_tokens" in raw else 0
            ),
            draft_proposal_tokens_declared=prop_declared,
            draft_accept_tokens=(
                _env_slot_float(raw["draft_accept_tokens"]) if "draft_accept_tokens" in raw else EMPTY_SLOT
            ),
            speculative_draft_tensor_parallel_size=draft_tp,
            draft_max_model_len=_env_int(raw["draft_max_model_len"]) if "draft_max_model_len" in raw else 0,
            draft_enforce_eager=(
                _env_slot_bool(raw["draft_enforce_eager"]) if "draft_enforce_eager" in raw else EMPTY_SLOT
            ),
            allow_synthetic_gqa_draft=(
                _env_bool(raw["allow_synthetic_gqa_draft"]) if "allow_synthetic_gqa_draft" in raw else False
            ),
            draft_capture_bucket=(
                _env_slot_int(raw["draft_capture_bucket"]) if "draft_capture_bucket" in raw else EMPTY_SLOT
            ),
            multi_module_mtp_n_predict=(
                _env_int(raw["multi_module_mtp_n_predict"]) if "multi_module_mtp_n_predict" in raw else 0
            ),
            num_speculative_state_blocks=(
                _env_slot_int(raw["num_speculative_state_blocks"])
                if "num_speculative_state_blocks" in raw else EMPTY_SLOT
            ),
            num_prefill_checkpoint_blocks=(
                _env_int(raw["num_prefill_checkpoint_blocks"]) if "num_prefill_checkpoint_blocks" in raw else 0
            ),
            mamba_cache_mode=(
                _parse_mamba_cache_mode(raw["mamba_cache_mode"]) if "mamba_cache_mode" in raw else ""
            ),
            mamba_cache_dtype=(
                _parse_mamba_cache_dtype(raw["mamba_cache_dtype"]) if "mamba_cache_dtype" in raw else ""
            ),
            mamba_ssm_cache_dtype=(
                _parse_mamba_cache_dtype(raw["mamba_ssm_cache_dtype"]) if "mamba_ssm_cache_dtype" in raw else ""
            ),
            record_stride=_env_slot_int(raw["record_stride"]) if "record_stride" in raw else EMPTY_SLOT,
            speculative_kv_dtype=_env_str(raw["speculative_kv_dtype"]) if "speculative_kv_dtype" in raw else "",
            draft_model_name=_env_str(raw["draft_model_name"]) if "draft_model_name" in raw else "",
            draft_model_key=_env_str(raw["draft_model_key"]) if "draft_model_key" in raw else "",
            draft_quantization=_env_str(raw["draft_quantization"]) if "draft_quantization" in raw else "",
            draft_sample_method=sample_method,
            draft_activation_dtype=_env_str(raw["draft_activation_dtype"]) if "draft_activation_dtype" in raw else "",
            draft_weight_dtype=_env_str(raw["draft_weight_dtype"]) if "draft_weight_dtype" in raw else "",
            latent_moe_dspark_c8_mla=(
                _env_bool(raw["latent_moe_dspark_c8_mla"]) if "latent_moe_dspark_c8_mla" in raw else False
            ),
            mtp_propose_kv_dtype=_env_str(raw["mtp_propose_kv_dtype"]) if "mtp_propose_kv_dtype" in raw else "",
            mtp_draft_decode_mode=_env_str(raw["mtp_draft_decode_mode"]) if "mtp_draft_decode_mode" in raw else "",
            wy_cube_speculative_verify=(
                _env_bool(raw["wy_cube_speculative_verify"]) if "wy_cube_speculative_verify" in raw else False
            ),
            async_recover_ssm_commit=(
                _env_bool(raw["async_recover_ssm_commit"]) if "async_recover_ssm_commit" in raw else False
            ),
            recover_ssm_readiness=_env_str(raw["recover_ssm_readiness"]) if "recover_ssm_readiness" in raw else "",
            dspark_overrides=dspark_slot,
            speculative_contract=contract_slot,
            speculative_spec=spec_slot,
            speculative_policy=pol_slot,
        )


def _scoped_tp_width(raw: Mapping[str, JsonValue], stems: tuple[str, ...]) -> int:
    for key, value in raw.items():
        stem = key.removesuffix("_tensor_parallel_size").removesuffix("_tp_size").removesuffix("_tp")
        if stem in stems:
            width = _env_int(value)
            if width:
                return width
    return 0


@dataclass(frozen=True, slots=True)
class ScopedTpOverride:
    """Typed per-submodule tensor-parallelism override record."""

    o_proj_tp_size: int = 0
    mlp_tp_size: int = 0
    lmhead_tp_size: int = 0
    embed_tp_size: int = 0
    qkv_iproj_tp_size: int = 0
    g_proj_tp_size: int = 0
    shared_expert_tp_size: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "embed_tp_size": encode(self.embed_tp_size),
            "g_proj_tp_size": encode(self.g_proj_tp_size),
            "lmhead_tp_size": encode(self.lmhead_tp_size),
            "mlp_tp_size": encode(self.mlp_tp_size),
            "o_proj_tp_size": encode(self.o_proj_tp_size),
            "qkv_iproj_tp_size": encode(self.qkv_iproj_tp_size),
            "shared_expert_tp_size": encode(self.shared_expert_tp_size),
        }

    def to_scoped_tp_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.o_proj_tp_size:
            out["oproj_tensor_parallel_size"] = self.o_proj_tp_size
        if self.mlp_tp_size:
            out["mlp_tensor_parallel_size"] = self.mlp_tp_size
        if self.lmhead_tp_size:
            out["lmhead_tensor_parallel_size"] = self.lmhead_tp_size
        if self.embed_tp_size:
            out["embedding_tensor_parallel_size"] = self.embed_tp_size
        if self.qkv_iproj_tp_size:
            out["qkv_iproj_tensor_parallel_size"] = self.qkv_iproj_tp_size
        if self.g_proj_tp_size:
            out["gproj_tensor_parallel_size"] = self.g_proj_tp_size
        if self.shared_expert_tp_size:
            out["shared_expert_tensor_parallel_size"] = self.shared_expert_tp_size
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ScopedTpOverride:
        return cls(
            o_proj_tp_size=_scoped_tp_width(raw, ("o_proj", "oproj")),
            mlp_tp_size=_scoped_tp_width(raw, ("mlp",)),
            lmhead_tp_size=_scoped_tp_width(raw, ("lmhead",)),
            embed_tp_size=_scoped_tp_width(raw, ("embed", "embedding")),
            qkv_iproj_tp_size=_scoped_tp_width(raw, ("qkv_iproj",)),
            g_proj_tp_size=_scoped_tp_width(raw, ("g_proj", "gproj")),
            shared_expert_tp_size=_scoped_tp_width(raw, ("shared_expert",)),
        )


@dataclass(frozen=True, slots=True)
class QuantizedAllReduceOverride:
    """Typed quantized all-reduce collective configuration."""

    enabled: bool = False
    dtype: str = ""
    scope: str = ""
    min_numel: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "enabled": encode(self.enabled),
            "min_numel": encode(self.min_numel),
            "scope": encode(self.scope),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> QuantizedAllReduceOverride:
        if "enabled" in raw and not is_wire_null(raw["enabled"]):
            enabled = _env_bool(raw["enabled"])
        elif "enable" in raw and not is_wire_null(raw["enable"]):
            enabled = _env_bool(raw["enable"])
        else:
            enabled = False
        min_raw = _opt_val(raw, "min_numel")
        if isinstance(min_raw, float) and min_raw.is_integer():
            min_numel: Slot[int] = Slot.of(int(min_raw))
        else:
            min_numel = _env_slot_int(min_raw)
        return cls(
            enabled=enabled,
            dtype=_env_str(raw["dtype"]) if "dtype" in raw else "",
            scope=_env_str(raw["scope"]) if "scope" in raw else "",
            min_numel=min_numel,
        )


def _parse_quantized_allreduce_override(raw: JsonValue) -> Slot[QuantizedAllReduceOverride]:
    if isinstance(raw, Mapping):
        return Slot.of(QuantizedAllReduceOverride.from_mapping(raw))
    if isinstance(raw, bool):
        return Slot.of(QuantizedAllReduceOverride(enabled=raw))
    return EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class ShippingCollectivePolicy:
    """Typed shipping collective algorithm policy projected from stack lowering."""

    allreduce_algo: str = ""
    allgather_algo: str = ""
    reduce_scatter_algo: str = ""
    alltoall_algo: str = ""
    alltoallv_algo: str = ""
    transport: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allgather_algo": encode(self.allgather_algo),
            "allreduce_algo": encode(self.allreduce_algo),
            "alltoall_algo": encode(self.alltoall_algo),
            "alltoallv_algo": encode(self.alltoallv_algo),
            "reduce_scatter_algo": encode(self.reduce_scatter_algo),
            "transport": encode(self.transport),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ShippingCollectivePolicy:
        return cls(
            allreduce_algo=_env_str(raw["allreduce_algo"]) if "allreduce_algo" in raw else "",
            allgather_algo=_env_str(raw["allgather_algo"]) if "allgather_algo" in raw else "",
            reduce_scatter_algo=_env_str(raw["reduce_scatter_algo"]) if "reduce_scatter_algo" in raw else "",
            alltoall_algo=_env_str(raw["alltoall_algo"]) if "alltoall_algo" in raw else "",
            alltoallv_algo=_env_str(raw["alltoallv_algo"]) if "alltoallv_algo" in raw else "",
            transport=_env_str(raw["transport"]) if "transport" in raw else "",
        )


@dataclass(frozen=True, slots=True)
class RuntimeShardingOverrides:
    """Typed fine-grained TP, sequence-parallel, CP, EPLB, and collective overrides."""

    o_proj_tp_size: int = 0
    mlp_tp_size: int = 0
    lmhead_tp_size: int = 0
    embed_tp_size: int = 0
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    draft_tp_overrides: Slot[ScopedTpOverride] = EMPTY_SLOT
    enable_flashcomm1: bool = False
    sp_enabled: Slot[bool] = EMPTY_SLOT
    sp_scope: SpScopeKind = ""
    force_eplb_mode: ForceEplbMode = "off"
    force_eplb_transport: ForceEplbTransportKind = ""
    enable_ep_alltoall: bool = False
    ep_ranks_per_node: int = 0
    kda_parallel_axis: KdaParallelAxisKind = ""
    kda_pcp_head_sharding: Slot[bool] = EMPTY_SLOT
    all2all_backend: str = ""
    moe_comm_mode: str = ""
    moe_dynamic_comm_enabled: Slot[bool] = EMPTY_SLOT
    moe_dynamic_default_max_seqs: int = 0
    quantized_allreduce: Slot[QuantizedAllReduceOverride] = EMPTY_SLOT
    shipping_collective_policy: Slot[ShippingCollectivePolicy] = EMPTY_SLOT
    enable_shared_expert_dp: bool = False
    enable_multistream_moe: bool = False
    multistream_overlap_gate: bool = False
    cp_kv_cache_interleave_size: int = 0
    enable_sfa_dcp_sharded_indexer: Slot[bool] = EMPTY_SLOT
    dcp_q_replicate: bool = False
    universal_dcp_query_gather: Slot[bool] = EMPTY_SLOT
    mm_encoder_tp_mode: MmEncoderTpMode = ""
    enable_pcp_o_proj_weight_sharding: bool = False
    dcp_sparse_imbalance: Slot[float] = EMPTY_SLOT
    pcp_w8a8_quantized_allgather: bool = False
    sfa_dcp_force_tmajor_restore: bool = False
    moe_dispatch_quantization: str = ""
    eplb_peak_to_avg: Slot[float] = EMPTY_SLOT
    ep_overlap_ratio: Slot[float] = EMPTY_SLOT
    enable_group_send: Slot[bool] = EMPTY_SLOT
    shared_expert_layout: str = ""
    shared_expert_parallel_mode: str = ""
    moe_grouped_gemm_rows: Slot[int | str] = EMPTY_SLOT
    moe_mega_moe_supported: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "all2all_backend": encode(self.all2all_backend),
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "dcp_sparse_imbalance": encode(self.dcp_sparse_imbalance),
            "draft_tp_overrides": encode(self.draft_tp_overrides),
            "embed_tp_size": encode(self.embed_tp_size),
            "enable_ep_alltoall": encode(self.enable_ep_alltoall),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_group_send": encode(self.enable_group_send),
            "enable_multistream_moe": encode(self.enable_multistream_moe),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_sfa_dcp_sharded_indexer": encode(self.enable_sfa_dcp_sharded_indexer),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "ep_overlap_ratio": encode(self.ep_overlap_ratio),
            "ep_ranks_per_node": encode(self.ep_ranks_per_node),
            "eplb_peak_to_avg": encode(self.eplb_peak_to_avg),
            "force_eplb_mode": encode(self.force_eplb_mode),
            "force_eplb_transport": encode(self.force_eplb_transport),
            "kda_parallel_axis": encode(self.kda_parallel_axis),
            "kda_pcp_head_sharding": encode(self.kda_pcp_head_sharding),
            "lmhead_tp_size": encode(self.lmhead_tp_size),
            "mlp_tp_size": encode(self.mlp_tp_size),
            "mm_encoder_tp_mode": encode(self.mm_encoder_tp_mode),
            "moe_comm_mode": encode(self.moe_comm_mode),
            "moe_dispatch_quantization": encode(self.moe_dispatch_quantization),
            "moe_dynamic_comm_enabled": encode(self.moe_dynamic_comm_enabled),
            "moe_dynamic_default_max_seqs": encode(self.moe_dynamic_default_max_seqs),
            "moe_grouped_gemm_rows": encode(self.moe_grouped_gemm_rows),
            "moe_mega_moe_supported": encode(self.moe_mega_moe_supported),
            "multistream_overlap_gate": encode(self.multistream_overlap_gate),
            "o_proj_tp_size": encode(self.o_proj_tp_size),
            "pcp_w8a8_quantized_allgather": encode(self.pcp_w8a8_quantized_allgather),
            "quantized_allreduce": encode(self.quantized_allreduce),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "sfa_dcp_force_tmajor_restore": encode(self.sfa_dcp_force_tmajor_restore),
            "shared_expert_layout": encode(self.shared_expert_layout),
            "shared_expert_parallel_mode": encode(self.shared_expert_parallel_mode),
            "shipping_collective_policy": encode(self.shipping_collective_policy),
            "sp_enabled": encode(self.sp_enabled),
            "sp_scope": encode(self.sp_scope),
            "universal_dcp_query_gather": encode(self.universal_dcp_query_gather),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeShardingOverrides:
        extra_raw = _opt_val(raw, "stack_extra_config")
        extra_map: Mapping[str, JsonValue] = extra_raw if isinstance(extra_raw, Mapping) else {}
        scoped_raw = _opt_val(raw, "scoped_tp_config")
        if not isinstance(scoped_raw, Mapping) and "scoped_tp_config" in extra_map:
            scoped_raw = extra_map["scoped_tp_config"]
        draft_raw = _opt_val(raw, "draft_tp_overrides")
        qar_raw = (
            raw["quantized_allreduce"]
            if "quantized_allreduce" in raw and not is_wire_null(raw["quantized_allreduce"])
            else _opt_val(raw, "quantized_all_reduce_config")
        )
        ship_raw = _opt_val(raw, "shipping_collective_policy")
        sharded_idx = (
            _env_slot_bool(raw["enable_sfa_dcp_sharded_indexer"])
            if "enable_sfa_dcp_sharded_indexer" in raw
            else (_env_slot_bool(raw["dcp_indexer_sharded"]) if "dcp_indexer_sharded" in raw else EMPTY_SLOT)
        )
        dcp_q_rep = (
            _env_bool(raw["dcp_q_replicate"])
            if "dcp_q_replicate" in raw
            else (_env_bool(raw["enable_dcp_q_replicate"]) if "enable_dcp_q_replicate" in raw else False)
        )
        dcp_imb = (
            _env_slot_float(raw["dcp_sparse_imbalance"])
            if "dcp_sparse_imbalance" in raw
            else (_env_slot_float(raw["sfa_dcp_imbalance"]) if "sfa_dcp_imbalance" in raw else EMPTY_SLOT)
        )
        pcp_qag = (
            _env_bool(raw["pcp_w8a8_quantized_allgather"])
            if "pcp_w8a8_quantized_allgather" in raw
            else (_env_bool(raw["enable_pcp_w8a8_allgather"]) if "enable_pcp_w8a8_allgather" in raw else False)
        )
        tmajor_restore = (
            _env_bool(raw["sfa_dcp_force_tmajor_restore"])
            if "sfa_dcp_force_tmajor_restore" in raw
            else (
                _env_bool(extra_map["sfa_dcp_force_tmajor_restore"])
                if "sfa_dcp_force_tmajor_restore" in extra_map else False
            )
        )
        group_send = (
            _env_slot_bool(raw["enable_group_send"])
            if "enable_group_send" in raw
            else (_env_slot_bool(extra_map["enable_group_send"]) if "enable_group_send" in extra_map else EMPTY_SLOT)
        )
        mega_moe = (
            _env_slot_bool(raw["moe_mega_moe_supported"])
            if "moe_mega_moe_supported" in raw
            else (
                _env_slot_bool(extra_map["moe_mega_moe_supported"])
                if "moe_mega_moe_supported" in extra_map else EMPTY_SLOT
            )
        )
        return cls(
            o_proj_tp_size=_env_int(raw["o_proj_tp_size"]) if "o_proj_tp_size" in raw else 0,
            mlp_tp_size=_env_int(raw["mlp_tp_size"]) if "mlp_tp_size" in raw else 0,
            lmhead_tp_size=_env_int(raw["lmhead_tp_size"]) if "lmhead_tp_size" in raw else 0,
            embed_tp_size=_env_int(raw["embed_tp_size"]) if "embed_tp_size" in raw else 0,
            scoped_tp_config=(
                Slot.of(ScopedTpOverride.from_mapping(scoped_raw)) if isinstance(scoped_raw, Mapping) else EMPTY_SLOT
            ),
            draft_tp_overrides=(
                Slot.of(ScopedTpOverride.from_mapping(draft_raw)) if isinstance(draft_raw, Mapping) else EMPTY_SLOT
            ),
            enable_flashcomm1=_env_bool(raw["enable_flashcomm1"]) if "enable_flashcomm1" in raw else False,
            sp_enabled=_env_slot_bool(raw["sp_enabled"]) if "sp_enabled" in raw else EMPTY_SLOT,
            sp_scope=_parse_sp_scope(raw["sp_scope"]) if "sp_scope" in raw else "",
            force_eplb_mode=(
                _parse_force_eplb_mode(raw["force_eplb_mode"]) if "force_eplb_mode" in raw else "off"
            ),
            force_eplb_transport=(
                _parse_force_eplb_transport(raw["force_eplb_transport"]) if "force_eplb_transport" in raw else ""
            ),
            enable_ep_alltoall=_env_bool(raw["enable_ep_alltoall"]) if "enable_ep_alltoall" in raw else False,
            ep_ranks_per_node=_env_int(raw["ep_ranks_per_node"]) if "ep_ranks_per_node" in raw else 0,
            kda_parallel_axis=(
                _parse_kda_parallel_axis(raw["kda_parallel_axis"]) if "kda_parallel_axis" in raw else ""
            ),
            kda_pcp_head_sharding=(
                _env_slot_bool(raw["kda_pcp_head_sharding"]) if "kda_pcp_head_sharding" in raw else EMPTY_SLOT
            ),
            all2all_backend=_env_str(raw["all2all_backend"]) if "all2all_backend" in raw else "",
            moe_comm_mode=_env_str(raw["moe_comm_mode"]) if "moe_comm_mode" in raw else "",
            moe_dynamic_comm_enabled=(
                _env_slot_bool(raw["moe_dynamic_comm_enabled"]) if "moe_dynamic_comm_enabled" in raw else EMPTY_SLOT
            ),
            moe_dynamic_default_max_seqs=(
                _env_int(raw["moe_dynamic_default_max_seqs"]) if "moe_dynamic_default_max_seqs" in raw else 0
            ),
            quantized_allreduce=_parse_quantized_allreduce_override(qar_raw),
            shipping_collective_policy=(
                Slot.of(ShippingCollectivePolicy.from_mapping(ship_raw))
                if isinstance(ship_raw, Mapping) else EMPTY_SLOT
            ),
            enable_shared_expert_dp=(
                _env_bool(raw["enable_shared_expert_dp"]) if "enable_shared_expert_dp" in raw else False
            ),
            enable_multistream_moe=(
                _env_bool(raw["enable_multistream_moe"]) if "enable_multistream_moe" in raw else False
            ),
            multistream_overlap_gate=(
                _env_bool(raw["multistream_overlap_gate"]) if "multistream_overlap_gate" in raw else False
            ),
            cp_kv_cache_interleave_size=(
                _env_int(raw["cp_kv_cache_interleave_size"]) if "cp_kv_cache_interleave_size" in raw else 0
            ),
            enable_sfa_dcp_sharded_indexer=sharded_idx,
            dcp_q_replicate=dcp_q_rep,
            universal_dcp_query_gather=(
                _env_slot_bool(raw["universal_dcp_query_gather"]) if "universal_dcp_query_gather" in raw else EMPTY_SLOT
            ),
            mm_encoder_tp_mode=(
                _parse_mm_encoder_tp_mode(raw["mm_encoder_tp_mode"]) if "mm_encoder_tp_mode" in raw else ""
            ),
            enable_pcp_o_proj_weight_sharding=(
                _env_bool(raw["enable_pcp_o_proj_weight_sharding"])
                if "enable_pcp_o_proj_weight_sharding" in raw else False
            ),
            dcp_sparse_imbalance=dcp_imb,
            pcp_w8a8_quantized_allgather=pcp_qag,
            sfa_dcp_force_tmajor_restore=tmajor_restore,
            moe_dispatch_quantization=(
                _env_str(raw["moe_dispatch_quantization"]) if "moe_dispatch_quantization" in raw else ""
            ),
            eplb_peak_to_avg=_env_slot_float(raw["eplb_peak_to_avg"]) if "eplb_peak_to_avg" in raw else EMPTY_SLOT,
            ep_overlap_ratio=_env_slot_float(raw["ep_overlap_ratio"]) if "ep_overlap_ratio" in raw else EMPTY_SLOT,
            enable_group_send=group_send,
            shared_expert_layout=_env_str(raw["shared_expert_layout"]) if "shared_expert_layout" in raw else "",
            shared_expert_parallel_mode=(
                _env_str(raw["shared_expert_parallel_mode"]) if "shared_expert_parallel_mode" in raw else ""
            ),
            moe_grouped_gemm_rows=(
                _env_slot_int_or_str(raw["moe_grouped_gemm_rows"]) if "moe_grouped_gemm_rows" in raw else EMPTY_SLOT
            ),
            moe_mega_moe_supported=mega_moe,
        )


@dataclass(frozen=True, slots=True)
class IndexCacheLayerGeometryEntry:
    """Typed per-layer index-cache page geometry entry."""

    layer_key: str
    manager_block_size: int = 0
    kernel_block_size: int = 0
    pages_per_manager_block: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kernel_block_size": encode(self.kernel_block_size),
            "layer_key": encode(self.layer_key),
            "manager_block_size": encode(self.manager_block_size),
            "pages_per_manager_block": encode(self.pages_per_manager_block),
        }


@dataclass(frozen=True, slots=True)
class IndexCachePageGeometrySpec:
    """Typed sparse index-cache page geometry declaration."""

    manager_block_size: int = 0
    default_kernel_block_size: int = 0
    pages_per_manager_block: int = 0
    layers: tuple[IndexCacheLayerGeometryEntry, ...] = ()

    def layer_for(self, layer_key: str) -> Slot[IndexCacheLayerGeometryEntry]:
        for entry in self.layers:
            if entry.layer_key == layer_key:
                return Slot.of(entry)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "default_kernel_block_size": encode(self.default_kernel_block_size),
            "layers": encode(self.layers),
            "manager_block_size": encode(self.manager_block_size),
            "pages_per_manager_block": encode(self.pages_per_manager_block),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> IndexCachePageGeometrySpec:
        layer_rows: list[IndexCacheLayerGeometryEntry] = []
        layers_raw = _opt_val(raw, "layers")
        if isinstance(layers_raw, Mapping):
            for key in sorted(layers_raw):
                item = layers_raw[key]
                if isinstance(key, str) and isinstance(item, Mapping):
                    layer_rows.append(IndexCacheLayerGeometryEntry(
                        layer_key=key,
                        manager_block_size=_env_int(item["manager_block_size"]) if "manager_block_size" in item else 0,
                        kernel_block_size=_env_int(item["kernel_block_size"]) if "kernel_block_size" in item else 0,
                        pages_per_manager_block=(
                            _env_int(item["pages_per_manager_block"]) if "pages_per_manager_block" in item else 0
                        ),
                    ))
        elif isinstance(layers_raw, list):
            for item in layers_raw:
                if isinstance(item, Mapping) and "layer_key" in item:
                    layer_rows.append(IndexCacheLayerGeometryEntry(
                        layer_key=_env_str(item["layer_key"]),
                        manager_block_size=_env_int(item["manager_block_size"]) if "manager_block_size" in item else 0,
                        kernel_block_size=_env_int(item["kernel_block_size"]) if "kernel_block_size" in item else 0,
                        pages_per_manager_block=(
                            _env_int(item["pages_per_manager_block"]) if "pages_per_manager_block" in item else 0
                        ),
                    ))
        return cls(
            manager_block_size=_env_int(raw["manager_block_size"]) if "manager_block_size" in raw else 0,
            default_kernel_block_size=(
                _env_int(raw["default_kernel_block_size"]) if "default_kernel_block_size" in raw else 0
            ),
            pages_per_manager_block=(
                _env_int(raw["pages_per_manager_block"]) if "pages_per_manager_block" in raw else 0
            ),
            layers=tuple(layer_rows),
        )


@dataclass(frozen=True, slots=True)
class LayerIntEntry:
    """Closed typed per-layer integer entry (e.g. per-layer row byte count)."""

    layer_index: int
    value: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layer_index": encode(self.layer_index),
            "value": encode(self.value),
        }


def _layer_int_entry_index(entry: LayerIntEntry) -> int:
    return entry.layer_index


def _parse_layer_int_entries(raw: JsonValue) -> tuple[LayerIntEntry, ...]:
    rows: list[LayerIntEntry] = []
    if isinstance(raw, Mapping):
        for key, val in raw.items():
            if isinstance(key, str) and key.isdigit():
                rows.append(LayerIntEntry(layer_index=int(key), value=_env_int(val)))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and "layer_index" in item:
                rows.append(LayerIntEntry(
                    layer_index=_env_int(item["layer_index"]),
                    value=_env_int(item["value"]) if "value" in item else 0,
                ))
    rows.sort(key=_layer_int_entry_index)
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class RuntimeStartupMemoryProfile:
    """Closed typed worker startup HBM observation used for KV pool sizing."""

    total_hbm_bytes: int = 0
    peak_activation_bytes: int = 0
    non_torch_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "non_torch_bytes": encode(self.non_torch_bytes),
            "peak_activation_bytes": encode(self.peak_activation_bytes),
            "total_hbm_bytes": encode(self.total_hbm_bytes),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeStartupMemoryProfile:
        return cls(
            total_hbm_bytes=_env_int(raw["total_hbm_bytes"]) if "total_hbm_bytes" in raw else 0,
            peak_activation_bytes=_env_int(raw["peak_activation_bytes"]) if "peak_activation_bytes" in raw else 0,
            non_torch_bytes=_env_int(raw["non_torch_bytes"]) if "non_torch_bytes" in raw else 0,
        )


@dataclass(frozen=True, slots=True)
class RuntimeOffloadSpec:
    """Closed typed host-DDR/SSD offload and prefetch declaration."""

    expert_offload_enabled: bool = False
    force_expert_offload: bool = False
    expert_ddr_ratio: float = 0.0
    weight_ddr_ratio: float = 0.0
    ddr_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_bw_util: Slot[float] = EMPTY_SLOT
    ddr_latency_us: Slot[float] = EMPTY_SLOT
    ssd_bw_gbps: Slot[float] = EMPTY_SLOT
    ssd_bw_util: Slot[float] = EMPTY_SLOT
    ssd_latency_us: Slot[float] = EMPTY_SLOT
    kvc_ddr_ratio: float = 0.0
    kvc_ssd_ratio: float = 0.0
    kvc_prefetch_version: str = ""
    mtp_ffn_hit_rate: float = 0.0
    mtp_kvc_hit_rate: float = 0.0
    ddr_h2d_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_d2h_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_h2d_bw_util: Slot[float] = EMPTY_SLOT
    ddr_d2h_bw_util: Slot[float] = EMPTY_SLOT
    ddr_h2d_latency_us: Slot[float] = EMPTY_SLOT
    ddr_d2h_latency_us: Slot[float] = EMPTY_SLOT
    kv_block_size: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "ddr_bw_gbps": encode(self.ddr_bw_gbps),
            "ddr_bw_util": encode(self.ddr_bw_util),
            "ddr_d2h_bw_gbps": encode(self.ddr_d2h_bw_gbps),
            "ddr_d2h_bw_util": encode(self.ddr_d2h_bw_util),
            "ddr_d2h_latency_us": encode(self.ddr_d2h_latency_us),
            "ddr_h2d_bw_gbps": encode(self.ddr_h2d_bw_gbps),
            "ddr_h2d_bw_util": encode(self.ddr_h2d_bw_util),
            "ddr_h2d_latency_us": encode(self.ddr_h2d_latency_us),
            "ddr_latency_us": encode(self.ddr_latency_us),
            "expert_ddr_ratio": encode(self.expert_ddr_ratio),
            "expert_offload_enabled": encode(self.expert_offload_enabled),
            "force_expert_offload": encode(self.force_expert_offload),
            "kv_block_size": encode(self.kv_block_size),
            "kvc_ddr_ratio": encode(self.kvc_ddr_ratio),
            "kvc_prefetch_version": encode(self.kvc_prefetch_version),
            "kvc_ssd_ratio": encode(self.kvc_ssd_ratio),
            "mtp_ffn_hit_rate": encode(self.mtp_ffn_hit_rate),
            "mtp_kvc_hit_rate": encode(self.mtp_kvc_hit_rate),
            "ssd_bw_gbps": encode(self.ssd_bw_gbps),
            "ssd_bw_util": encode(self.ssd_bw_util),
            "ssd_latency_us": encode(self.ssd_latency_us),
            "weight_ddr_ratio": encode(self.weight_ddr_ratio),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeOffloadSpec:
        return cls(
            expert_offload_enabled=(
                _env_bool(raw["expert_offload_enabled"]) if "expert_offload_enabled" in raw else False
            ),
            force_expert_offload=_env_bool(raw["force_expert_offload"]) if "force_expert_offload" in raw else False,
            expert_ddr_ratio=_env_float(raw["expert_ddr_ratio"]) if "expert_ddr_ratio" in raw else 0.0,
            weight_ddr_ratio=_env_float(raw["weight_ddr_ratio"]) if "weight_ddr_ratio" in raw else 0.0,
            ddr_bw_gbps=_env_slot_float(raw["ddr_bw_gbps"]) if "ddr_bw_gbps" in raw else EMPTY_SLOT,
            ddr_bw_util=_env_slot_float(raw["ddr_bw_util"]) if "ddr_bw_util" in raw else EMPTY_SLOT,
            ddr_latency_us=_env_slot_float(raw["ddr_latency_us"]) if "ddr_latency_us" in raw else EMPTY_SLOT,
            ssd_bw_gbps=_env_slot_float(raw["ssd_bw_gbps"]) if "ssd_bw_gbps" in raw else EMPTY_SLOT,
            ssd_bw_util=_env_slot_float(raw["ssd_bw_util"]) if "ssd_bw_util" in raw else EMPTY_SLOT,
            ssd_latency_us=_env_slot_float(raw["ssd_latency_us"]) if "ssd_latency_us" in raw else EMPTY_SLOT,
            kvc_ddr_ratio=_env_float(raw["kvc_ddr_ratio"]) if "kvc_ddr_ratio" in raw else 0.0,
            kvc_ssd_ratio=_env_float(raw["kvc_ssd_ratio"]) if "kvc_ssd_ratio" in raw else 0.0,
            kvc_prefetch_version=_env_str(raw["kvc_prefetch_version"]) if "kvc_prefetch_version" in raw else "",
            mtp_ffn_hit_rate=_env_float(raw["mtp_ffn_hit_rate"]) if "mtp_ffn_hit_rate" in raw else 0.0,
            mtp_kvc_hit_rate=_env_float(raw["mtp_kvc_hit_rate"]) if "mtp_kvc_hit_rate" in raw else 0.0,
            ddr_h2d_bw_gbps=_env_slot_float(raw["ddr_h2d_bw_gbps"]) if "ddr_h2d_bw_gbps" in raw else EMPTY_SLOT,
            ddr_d2h_bw_gbps=_env_slot_float(raw["ddr_d2h_bw_gbps"]) if "ddr_d2h_bw_gbps" in raw else EMPTY_SLOT,
            ddr_h2d_bw_util=_env_slot_float(raw["ddr_h2d_bw_util"]) if "ddr_h2d_bw_util" in raw else EMPTY_SLOT,
            ddr_d2h_bw_util=_env_slot_float(raw["ddr_d2h_bw_util"]) if "ddr_d2h_bw_util" in raw else EMPTY_SLOT,
            ddr_h2d_latency_us=(
                _env_slot_float(raw["ddr_h2d_latency_us"]) if "ddr_h2d_latency_us" in raw else EMPTY_SLOT
            ),
            ddr_d2h_latency_us=(
                _env_slot_float(raw["ddr_d2h_latency_us"]) if "ddr_d2h_latency_us" in raw else EMPTY_SLOT
            ),
            kv_block_size=_env_int(raw["kv_block_size"]) if "kv_block_size" in raw else 0,
        )


@dataclass(frozen=True, slots=True)
class SparseKvOffloadBudgetSpec:
    """Closed typed sparse KV offload memory budget contract."""

    implementation: str = ""
    options: Slot[SparseKvOffloadOptions] = EMPTY_SLOT
    tp: int = 0
    tp_groups: tuple[tuple[int, ...], ...] = ()
    offload_layers: tuple[int, ...] = ()
    offload_layers_by_stage: tuple[tuple[int, ...], ...] = ()
    full_indexer_layers: tuple[int, ...] = ()
    shared_indexer_layers: tuple[int, ...] = ()
    kv_row_bytes: int = 0
    index_row_bytes: int = 0
    kv_row_bytes_by_layer: tuple[LayerIntEntry, ...] = ()
    index_row_bytes_by_layer: tuple[LayerIntEntry, ...] = ()
    block_size: int = 0
    topk_buffer_size: int = 0
    copy_sfa_pool_capacity: int = 0
    topk_buffer_rows: int = 0
    topk_buffer_width: int = 0
    topk_buffer_bytes_per_layer: int = 0
    lru_table_bytes_per_layer: int = 0
    slot_map_bytes_per_layer: int = 0
    static_npu_bytes_per_offload_layer: int = 0
    static_npu_bytes_per_stage_rank: Slot[tuple[float, ...]] = EMPTY_SLOT
    dram_pool_bytes_per_dp: int = 0
    dram_alignment_reserve_bytes: int = 0
    usable_dram_bytes_per_dp: int = 0
    usable_dram_bytes_per_layer: int = 0
    dram_block_bytes: int = 0
    dram_limit_blocks: int = 0
    dram_max_tokens_per_dp: int = 0
    workload_limit_blocks: int = 0
    active_npu_kv_layers: int = 0
    h2d_effective_bw_gbps: float = 0.0
    d2h_effective_bw_gbps: float = 0.0
    h2d_alpha_us: float = 0.0
    d2h_alpha_us: float = 0.0
    provenance: OpaqueProvenance = EMPTY_PROVENANCE

    def kv_row_bytes_for(self, layer_index: int) -> int:
        for entry in self.kv_row_bytes_by_layer:
            if entry.layer_index == layer_index:
                return entry.value
        return self.kv_row_bytes

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_npu_kv_layers": encode(self.active_npu_kv_layers),
            "block_size": encode(self.block_size),
            "copy_sfa_pool_capacity": encode(self.copy_sfa_pool_capacity),
            "d2h_alpha_us": encode(self.d2h_alpha_us),
            "d2h_effective_bw_gbps": encode(self.d2h_effective_bw_gbps),
            "dram_alignment_reserve_bytes": encode(self.dram_alignment_reserve_bytes),
            "dram_block_bytes": encode(self.dram_block_bytes),
            "dram_limit_blocks": encode(self.dram_limit_blocks),
            "dram_max_tokens_per_dp": encode(self.dram_max_tokens_per_dp),
            "dram_pool_bytes_per_dp": encode(self.dram_pool_bytes_per_dp),
            "full_indexer_layers": encode(self.full_indexer_layers),
            "h2d_alpha_us": encode(self.h2d_alpha_us),
            "h2d_effective_bw_gbps": encode(self.h2d_effective_bw_gbps),
            "implementation": encode(self.implementation),
            "index_row_bytes": encode(self.index_row_bytes),
            "index_row_bytes_by_layer": encode(self.index_row_bytes_by_layer),
            "kv_row_bytes": encode(self.kv_row_bytes),
            "kv_row_bytes_by_layer": encode(self.kv_row_bytes_by_layer),
            "lru_table_bytes_per_layer": encode(self.lru_table_bytes_per_layer),
            "offload_layers": encode(self.offload_layers),
            "offload_layers_by_stage": encode(self.offload_layers_by_stage),
            "options": encode(self.options),
            "provenance": encode(self.provenance),
            "shared_indexer_layers": encode(self.shared_indexer_layers),
            "slot_map_bytes_per_layer": encode(self.slot_map_bytes_per_layer),
            "static_npu_bytes_per_offload_layer": encode(self.static_npu_bytes_per_offload_layer),
            "static_npu_bytes_per_stage_rank": encode(self.static_npu_bytes_per_stage_rank),
            "topk_buffer_bytes_per_layer": encode(self.topk_buffer_bytes_per_layer),
            "topk_buffer_rows": encode(self.topk_buffer_rows),
            "topk_buffer_size": encode(self.topk_buffer_size),
            "topk_buffer_width": encode(self.topk_buffer_width),
            "tp": encode(self.tp),
            "tp_groups": encode(self.tp_groups),
            "usable_dram_bytes_per_dp": encode(self.usable_dram_bytes_per_dp),
            "usable_dram_bytes_per_layer": encode(self.usable_dram_bytes_per_layer),
            "workload_limit_blocks": encode(self.workload_limit_blocks),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> SparseKvOffloadBudgetSpec:
        opts_slot = SparseKvOffloadOptions.from_wire(raw["options"]) if "options" in raw else EMPTY_SLOT
        prov = _provenance_from_wire(raw["provenance"]) if "provenance" in raw else EMPTY_PROVENANCE
        if "hardware_support" in raw and not is_wire_null(raw["hardware_support"]):
            prov = prov.merged(_provenance_from_wire(raw["hardware_support"]))
        if "source" in raw and not is_wire_null(raw["source"]):
            prov = prov.merged(_provenance_from_wire(raw["source"]))
        return cls(
            implementation=_env_str(raw["implementation"]) if "implementation" in raw else "",
            options=opts_slot,
            tp=_env_int(raw["tp"]) if "tp" in raw else 0,
            tp_groups=_env_int_matrix(raw["tp_groups"]) if "tp_groups" in raw else (),
            offload_layers=_env_int_tuple(raw["offload_layers"]) if "offload_layers" in raw else (),
            offload_layers_by_stage=(
                _env_int_matrix(raw["offload_layers_by_stage"]) if "offload_layers_by_stage" in raw else ()
            ),
            full_indexer_layers=_env_int_tuple(raw["full_indexer_layers"]) if "full_indexer_layers" in raw else (),
            shared_indexer_layers=(
                _env_int_tuple(raw["shared_indexer_layers"]) if "shared_indexer_layers" in raw else ()
            ),
            kv_row_bytes=_env_int(raw["kv_row_bytes"]) if "kv_row_bytes" in raw else 0,
            index_row_bytes=_env_int(raw["index_row_bytes"]) if "index_row_bytes" in raw else 0,
            kv_row_bytes_by_layer=(
                _parse_layer_int_entries(raw["kv_row_bytes_by_layer"]) if "kv_row_bytes_by_layer" in raw else ()
            ),
            index_row_bytes_by_layer=(
                _parse_layer_int_entries(raw["index_row_bytes_by_layer"]) if "index_row_bytes_by_layer" in raw else ()
            ),
            block_size=_env_int(raw["block_size"]) if "block_size" in raw else 0,
            topk_buffer_size=_env_int(raw["topk_buffer_size"]) if "topk_buffer_size" in raw else 0,
            copy_sfa_pool_capacity=_env_int(raw["copy_sfa_pool_capacity"]) if "copy_sfa_pool_capacity" in raw else 0,
            topk_buffer_rows=_env_int(raw["topk_buffer_rows"]) if "topk_buffer_rows" in raw else 0,
            topk_buffer_width=_env_int(raw["topk_buffer_width"]) if "topk_buffer_width" in raw else 0,
            topk_buffer_bytes_per_layer=(
                _env_int(raw["topk_buffer_bytes_per_layer"]) if "topk_buffer_bytes_per_layer" in raw else 0
            ),
            lru_table_bytes_per_layer=(
                _env_int(raw["lru_table_bytes_per_layer"]) if "lru_table_bytes_per_layer" in raw else 0
            ),
            slot_map_bytes_per_layer=(
                _env_int(raw["slot_map_bytes_per_layer"]) if "slot_map_bytes_per_layer" in raw else 0
            ),
            static_npu_bytes_per_offload_layer=(
                _env_int(raw["static_npu_bytes_per_offload_layer"])
                if "static_npu_bytes_per_offload_layer" in raw else 0
            ),
            static_npu_bytes_per_stage_rank=(
                Slot.of(stage_bytes)
                if (
                    stage_bytes := (
                        _env_float_tuple(raw["static_npu_bytes_per_stage_rank"])
                        if "static_npu_bytes_per_stage_rank" in raw else ()
                    )
                )
                else EMPTY_SLOT
            ),
            dram_pool_bytes_per_dp=_env_int(raw["dram_pool_bytes_per_dp"]) if "dram_pool_bytes_per_dp" in raw else 0,
            dram_alignment_reserve_bytes=(
                _env_int(raw["dram_alignment_reserve_bytes"]) if "dram_alignment_reserve_bytes" in raw else 0
            ),
            usable_dram_bytes_per_dp=(
                _env_int(raw["usable_dram_bytes_per_dp"]) if "usable_dram_bytes_per_dp" in raw else 0
            ),
            usable_dram_bytes_per_layer=(
                _env_int(raw["usable_dram_bytes_per_layer"]) if "usable_dram_bytes_per_layer" in raw else 0
            ),
            dram_block_bytes=_env_int(raw["dram_block_bytes"]) if "dram_block_bytes" in raw else 0,
            dram_limit_blocks=_env_int(raw["dram_limit_blocks"]) if "dram_limit_blocks" in raw else 0,
            dram_max_tokens_per_dp=_env_int(raw["dram_max_tokens_per_dp"]) if "dram_max_tokens_per_dp" in raw else 0,
            workload_limit_blocks=_env_int(raw["workload_limit_blocks"]) if "workload_limit_blocks" in raw else 0,
            active_npu_kv_layers=_env_int(raw["active_npu_kv_layers"]) if "active_npu_kv_layers" in raw else 0,
            h2d_effective_bw_gbps=_env_float(raw["h2d_effective_bw_gbps"]) if "h2d_effective_bw_gbps" in raw else 0.0,
            d2h_effective_bw_gbps=_env_float(raw["d2h_effective_bw_gbps"]) if "d2h_effective_bw_gbps" in raw else 0.0,
            h2d_alpha_us=_env_float(raw["h2d_alpha_us"]) if "h2d_alpha_us" in raw else 0.0,
            d2h_alpha_us=_env_float(raw["d2h_alpha_us"]) if "d2h_alpha_us" in raw else 0.0,
            provenance=prov,
        )


@dataclass(frozen=True, slots=True)
class RankTokenOwnerPartition:
    """Closed typed per-rank token ownership counts or [lo, hi) spans."""

    counts: tuple[int, ...] = ()
    spans: tuple[tuple[int, int], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "counts": encode(self.counts),
            "spans": encode(self.spans),
        }

    @classmethod
    def from_wire(cls, raw: JsonValue) -> Slot[RankTokenOwnerPartition]:
        if is_wire_null(raw):
            return EMPTY_SLOT
        if isinstance(raw, Mapping):
            if "counts" in raw or "spans" in raw:
                counts = _env_int_tuple(raw["counts"]) if "counts" in raw else ()
                spans = _parse_owner_spans(raw["spans"]) if "spans" in raw else ()
                if counts or spans:
                    return Slot.of(cls(counts=counts, spans=spans))
            for key in ("token_spans", "spans", "rows"):
                if key in raw and not is_wire_null(raw[key]):
                    raw = raw[key]
                    break
            else:
                return EMPTY_SLOT
        if not isinstance(raw, (list, tuple)) or not raw:
            return EMPTY_SLOT
        counts = tuple(item for item in raw if isinstance(item, int) and not isinstance(item, bool))
        if len(counts) == len(raw):
            return Slot.of(cls(counts=counts))
        spans = _parse_owner_spans(raw)
        return Slot.of(cls(spans=spans)) if spans else EMPTY_SLOT


def _parse_owner_spans(raw: JsonValue) -> tuple[tuple[int, int], ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    spans: list[tuple[int, int]] = []
    for row in raw:
        if isinstance(row, (list, tuple)) and len(row) == 2:
            lo, hi = row[0], row[1]
            if (isinstance(lo, (int, float)) and not isinstance(lo, bool)
                    and isinstance(hi, (int, float)) and not isinstance(hi, bool)):
                spans.append((int(lo), int(hi)))
    return tuple(spans)


@dataclass(frozen=True, slots=True)
class LoraRuntimeSpec:
    """Typed LoRA adapter runtime capacity declaration."""

    max_loras: int = 0
    max_lora_rank: int = 0
    active_loras: int = 0
    lora_dtype: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_loras": encode(self.active_loras),
            "lora_dtype": encode(self.lora_dtype),
            "max_lora_rank": encode(self.max_lora_rank),
            "max_loras": encode(self.max_loras),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> LoraRuntimeSpec:
        return cls(
            max_loras=_env_int(raw["max_loras"]) if "max_loras" in raw else 0,
            max_lora_rank=_env_int(raw["max_lora_rank"]) if "max_lora_rank" in raw else 0,
            active_loras=_env_int(raw["active_loras"]) if "active_loras" in raw else 0,
            lora_dtype=_env_str(raw["lora_dtype"]) if "lora_dtype" in raw else "",
        )


@dataclass(frozen=True, slots=True)
class VisionAccountingOverride:
    """Typed multimodal vision accounting override."""

    mode: str = ""
    include_vision_encoder: Slot[bool] = EMPTY_SLOT
    include_vision_weights: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "include_vision_encoder": encode(self.include_vision_encoder),
            "include_vision_weights": encode(self.include_vision_weights),
            "mode": encode(self.mode),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> VisionAccountingOverride:
        return cls(
            mode=_env_str(raw["mode"]) if "mode" in raw else "",
            include_vision_encoder=(
                _env_slot_bool(raw["include_vision_encoder"]) if "include_vision_encoder" in raw else EMPTY_SLOT
            ),
            include_vision_weights=(
                _env_slot_bool(raw["include_vision_weights"]) if "include_vision_weights" in raw else EMPTY_SLOT
            ),
        )


@dataclass(frozen=True, slots=True)
class PdPoolSummarySpec:
    """Typed disaggregated prefill/decode pool summary."""

    prefill_instances: int = 0
    decode_instances: int = 0
    prefill_dp: int = 0
    decode_dp: int = 0
    transfer_mode: str = ""
    transport_kind: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "decode_dp": encode(self.decode_dp),
            "decode_instances": encode(self.decode_instances),
            "prefill_dp": encode(self.prefill_dp),
            "prefill_instances": encode(self.prefill_instances),
            "transfer_mode": encode(self.transfer_mode),
            "transport_kind": encode(self.transport_kind),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> PdPoolSummarySpec:
        return cls(
            prefill_instances=_env_int(raw["prefill_instances"]) if "prefill_instances" in raw else 0,
            decode_instances=_env_int(raw["decode_instances"]) if "decode_instances" in raw else 0,
            prefill_dp=_env_int(raw["prefill_dp"]) if "prefill_dp" in raw else 0,
            decode_dp=_env_int(raw["decode_dp"]) if "decode_dp" in raw else 0,
            transfer_mode=_env_str(raw["transfer_mode"]) if "transfer_mode" in raw else "",
            transport_kind=_env_str(raw["transport_kind"]) if "transport_kind" in raw else "",
        )


@dataclass(frozen=True, slots=True)
class RecipeBindingOriginEntry:
    """One typed recipe-binding provenance record (``<section>.<name>`` -> origin)."""

    binding_key: str
    origin: BindingOriginKind

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "binding_key": encode(self.binding_key),
            "origin": encode(self.origin),
        }


@dataclass(frozen=True, slots=True)
class OperatorSelectionNoteEntry:
    """One deterministic operator-selection explanation entry."""

    family: str
    binding: str = ""
    native_kind: str = ""
    reason: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "binding": encode(self.binding),
            "family": encode(self.family),
            "native_kind": encode(self.native_kind),
            "reason": encode(self.reason),
        }


@dataclass(frozen=True, slots=True)
class OperatorSelectionSummarySpec:
    """Typed projection of selected native operator bindings and notes."""

    selected: tuple[OperatorSelectionNoteEntry, ...] = ()
    notes: tuple[OperatorSelectionNoteEntry, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "notes": encode(self.notes),
            "selected": encode(self.selected),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> OperatorSelectionSummarySpec:
        selected: list[OperatorSelectionNoteEntry] = []
        if "selected" in raw and isinstance(raw["selected"], list):
            for entry in raw["selected"]:
                if isinstance(entry, Mapping):
                    selected.append(OperatorSelectionNoteEntry(
                        family=_env_str(entry["family"]) if "family" in entry else "",
                        binding=_env_str(entry["binding"]) if "binding" in entry else "",
                        native_kind=_env_str(entry["native_kind"]) if "native_kind" in entry else "",
                        reason=_env_str(entry["reason"]) if "reason" in entry else "",
                    ))
        notes: list[OperatorSelectionNoteEntry] = []
        if "notes" in raw and isinstance(raw["notes"], list):
            for entry in raw["notes"]:
                if isinstance(entry, Mapping):
                    notes.append(OperatorSelectionNoteEntry(
                        family=_env_str(entry["family"]) if "family" in entry else "",
                        binding=_env_str(entry["binding"]) if "binding" in entry else "",
                        native_kind=_env_str(entry["native_kind"]) if "native_kind" in entry else "",
                        reason=_env_str(entry["reason"]) if "reason" in entry else "",
                    ))
        return cls(selected=tuple(selected), notes=tuple(notes))


def _parse_op_execution_policy(raw: Mapping[str, JsonValue]) -> OpExecutionPolicy:
    graph_mode_str = _env_str(raw["graph_capture_mode"]).strip().lower() if "graph_capture_mode" in raw else ""
    graph_mode: Slot[Literal["none", "piecewise", "full"]] = EMPTY_SLOT
    if graph_mode_str == "none":
        graph_mode = Slot.of("none")
    elif graph_mode_str == "piecewise":
        graph_mode = Slot.of("piecewise")
    elif graph_mode_str == "full":
        graph_mode = Slot.of("full")
    cap_mode_raw = _parse_captured_execution_mode(raw["captured_execution_mode"]) if "captured_execution_mode" in raw else ""
    cap_mode: Slot[CapturedExecutionMode] = Slot.of(cap_mode_raw) if cap_mode_raw else EMPTY_SLOT
    sp_src_str = _env_str(raw["sp_source"]).strip().lower() if "sp_source" in raw else ""
    sp_src: Slot[SpSourceKind] = EMPTY_SLOT
    if sp_src_str == "explicit":
        sp_src = Slot.of("explicit")
    elif sp_src_str == "structural":
        sp_src = Slot.of("structural")
    elif sp_src_str == "default":
        sp_src = Slot.of("default")
    elif sp_src_str == "production":
        sp_src = Slot.of("production")
    elif sp_src_str == "profile":
        sp_src = Slot.of("profile")
    elif sp_src_str == "raw_eager":
        sp_src = Slot.of("raw_eager")
    fc1_slot = _env_slot_bool(raw["enable_flashcomm1"]) if "enable_flashcomm1" in raw else EMPTY_SLOT
    if not fc1_slot.present and "tutorial_flags_applied" in raw and isinstance(raw["tutorial_flags_applied"], Mapping):
        tflags = raw["tutorial_flags_applied"]
        if "enable_flashcomm1" in tflags:
            fc1_slot = _env_slot_bool(tflags["enable_flashcomm1"])
    h2d_src = _env_str(raw["host_dma_h2d_source"]) if "host_dma_h2d_source" in raw else ""
    mem_src = _env_str(raw["host_dma_memory_source"]) if "host_dma_memory_source" in raw else ""
    if (not h2d_src or not mem_src) and "host_dma_sources" in raw and isinstance(raw["host_dma_sources"], Mapping):
        dma_sources = raw["host_dma_sources"]
        if not h2d_src and "h2d" in dma_sources:
            h2d_src = _env_str(dma_sources["h2d"])
        if not mem_src and "host_memory" in dma_sources:
            mem_src = _env_str(dma_sources["host_memory"])
    return OpExecutionPolicy(
        raw_eager=_env_slot_bool(raw["raw_eager"]) if "raw_eager" in raw else EMPTY_SLOT,
        production=_env_slot_bool(raw["production"]) if "production" in raw else EMPTY_SLOT,
        va_recommended=_env_slot_bool(raw["va_recommended"]) if "va_recommended" in raw else EMPTY_SLOT,
        automatic_optional_fusions=(
            _env_slot_bool(raw["automatic_optional_fusions"]) if "automatic_optional_fusions" in raw else EMPTY_SLOT
        ),
        target_only=_env_slot_bool(raw["target_only"]) if "target_only" in raw else EMPTY_SLOT,
        allow_unmerged_pr=_env_slot_bool(raw["allow_unmerged_pr"]) if "allow_unmerged_pr" in raw else EMPTY_SLOT,
        prefer_native=_env_slot_bool(raw["prefer_native"]) if "prefer_native" in raw else EMPTY_SLOT,
        graph_capture_mode=graph_mode,
        captured_execution_mode=cap_mode,
        enable_torch_compile=(
            _env_slot_bool(raw["enable_torch_compile"]) if "enable_torch_compile" in raw else EMPTY_SLOT
        ),
        enable_npugraph_ex=_env_slot_bool(raw["enable_npugraph_ex"]) if "enable_npugraph_ex" in raw else EMPTY_SLOT,
        mlapo=_env_slot_bool(raw["mlapo"]) if "mlapo" in raw else EMPTY_SLOT,
        sp=_env_slot_bool(raw["sp"]) if "sp" in raw else EMPTY_SLOT,
        sp_source=sp_src,
        enable_flashcomm1=fc1_slot,
        host_dma_h2d_source=h2d_src,
        host_dma_memory_source=mem_src,
    )


def _parse_vision_accounting(raw: JsonValue) -> Slot[VisionAccountingOverride]:
    if isinstance(raw, Mapping):
        return Slot.of(VisionAccountingOverride.from_mapping(raw))
    if isinstance(raw, str) and raw.strip():
        return Slot.of(VisionAccountingOverride(mode=raw.strip()))
    return EMPTY_SLOT


def _parse_offload_policy(raw: JsonValue) -> Slot[RuntimeOffloadSpec]:
    if isinstance(raw, Mapping):
        return Slot.of(RuntimeOffloadSpec.from_mapping(raw))
    if raw is True:
        return Slot.of(RuntimeOffloadSpec(expert_offload_enabled=True))
    return EMPTY_SLOT


def _sparse_budget_enabled(budget: SparseKvOffloadBudgetSpec) -> bool:
    if budget.options.present and budget.options.value.enabled.present:
        return budget.options.value.enabled.value
    return True


@dataclass(frozen=True, slots=True)
class RuntimeExecutionOverrides:
    """Typed execution policy, binding provenance, cache, and memory overrides."""

    execution_policy: Slot[OpExecutionPolicy] = EMPTY_SLOT
    recipe_binding_origins: tuple[RecipeBindingOriginEntry, ...] = ()
    automatic_lowerings: tuple[str, ...] = ()
    operator_selection_summary: Slot[OperatorSelectionSummarySpec] = EMPTY_SLOT
    index_cache_page_geometry: Slot[IndexCachePageGeometrySpec] = EMPTY_SLOT
    lora: Slot[LoraRuntimeSpec] = EMPTY_SLOT
    vision_accounting: Slot[VisionAccountingOverride] = EMPTY_SLOT
    pd_pool_summary: Slot[PdPoolSummarySpec] = EMPTY_SLOT
    kv_cache_dtype: str = ""
    gbsa_cache_layout: str = ""
    cache_allocator: CacheAllocatorKind = ""
    kv_pool_storage: RuntimeKvPoolStorageKind = ""
    kv_cache_memory_bytes: Slot[int] = EMPTY_SLOT
    num_gpu_blocks_override: Slot[int] = EMPTY_SLOT
    handoff_tpot_ms: Slot[float] = EMPTY_SLOT
    startup_memory_profile: Slot[RuntimeStartupMemoryProfile] = EMPTY_SLOT
    offload: Slot[RuntimeOffloadSpec] = EMPTY_SLOT
    offload_policy: Slot[RuntimeOffloadSpec] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_weight_nz: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_nz: Slot[bool] = EMPTY_SLOT
    enable_mlapo: Slot[bool] = EMPTY_SLOT
    is_strided_kv_cache: bool = False
    kv_transfer_config: Slot[KvTransferConfigOption] = EMPTY_SLOT
    analytical_implementations: tuple[str, ...] = ()
    enable_eplb: bool = False
    redundant_experts_per_rank: int = 0
    sparse_kv_offload: bool = False
    sparse_kv_offload_budget: Slot[SparseKvOffloadBudgetSpec] = EMPTY_SLOT
    sparse_kv_offload_base_page_groups: Slot[tuple[CachePageGroupSpec, ...]] = EMPTY_SLOT
    attnres_shipping_arch: ArchFamilyCode = ""
    rank_token_owners: Slot[RankTokenOwnerPartition] = EMPTY_SLOT
    multistream_dsv4_dsa_overlap: Slot[bool] = EMPTY_SLOT
    resource_fusion: Slot[bool] = EMPTY_SLOT
    fuse_muls_add: Slot[bool] = EMPTY_SLOT
    collective_readiness: str = ""
    collective_participant_profile: str = ""

    def binding_origin_for(self, section: str, name: str) -> Slot[BindingOriginKind]:
        key = f"{section}.{name}"
        for entry in self.recipe_binding_origins:
            if entry.binding_key == key:
                return Slot.of(entry.origin)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "analytical_implementations": encode(self.analytical_implementations),
            "attnres_shipping_arch": encode(self.attnres_shipping_arch),
            "automatic_lowerings": encode(self.automatic_lowerings),
            "cache_allocator": encode(self.cache_allocator),
            "collective_participant_profile": encode(self.collective_participant_profile),
            "collective_readiness": encode(self.collective_readiness),
            "enable_eplb": encode(self.enable_eplb),
            "enable_mlapo": encode(self.enable_mlapo),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "enable_shared_expert_nz": encode(self.enable_shared_expert_nz),
            "enable_weight_nz": encode(self.enable_weight_nz),
            "execution_policy": encode(self.execution_policy),
            "fuse_muls_add": encode(self.fuse_muls_add),
            "gbsa_cache_layout": encode(self.gbsa_cache_layout),
            "handoff_tpot_ms": encode(self.handoff_tpot_ms),
            "index_cache_page_geometry": encode(self.index_cache_page_geometry),
            "is_strided_kv_cache": encode(self.is_strided_kv_cache),
            "kv_cache_dtype": encode(self.kv_cache_dtype),
            "kv_cache_memory_bytes": encode(self.kv_cache_memory_bytes),
            "kv_pool_storage": encode(self.kv_pool_storage),
            "kv_transfer_config": encode(self.kv_transfer_config),
            "lora": encode(self.lora),
            "multistream_dsv4_dsa_overlap": encode(self.multistream_dsv4_dsa_overlap),
            "num_gpu_blocks_override": encode(self.num_gpu_blocks_override),
            "offload": encode(self.offload),
            "offload_policy": encode(self.offload_policy),
            "operator_selection_summary": encode(self.operator_selection_summary),
            "pd_pool_summary": encode(self.pd_pool_summary),
            "rank_token_owners": encode(self.rank_token_owners),
            "recipe_binding_origins": encode(self.recipe_binding_origins),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "resource_fusion": encode(self.resource_fusion),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "sparse_kv_offload_base_page_groups": encode(self.sparse_kv_offload_base_page_groups),
            "sparse_kv_offload_budget": encode(self.sparse_kv_offload_budget),
            "startup_memory_profile": encode(self.startup_memory_profile),
            "vision_accounting": encode(self.vision_accounting),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeExecutionOverrides:
        exec_raw = _opt_val(raw, "execution_policy")
        summary_raw = _opt_val(raw, "operator_selection_summary")
        idx_raw = _opt_val(raw, "index_cache_page_geometry")
        lora_raw = _opt_val(raw, "lora")
        vis_raw = _opt_val(raw, "vision_accounting")
        pd_raw = _opt_val(raw, "pd_pool_summary")
        startup_raw = _opt_val(raw, "startup_memory_profile")
        offload_raw = _opt_val(raw, "offload")
        offload_pol_raw = _opt_val(raw, "offload_policy")
        kv_xfer_raw = _opt_val(raw, "kv_transfer_config")
        sparse_raw = _opt_val(raw, "sparse_kv_offload")
        budget_raw = _opt_val(raw, "sparse_kv_offload_budget")
        owners_raw = raw["rank_token_owners"] if "rank_token_owners" in raw else _opt_val(raw, "token_owner_partition")
        budget_slot: Slot[SparseKvOffloadBudgetSpec] = EMPTY_SLOT
        if isinstance(budget_raw, Mapping):
            budget_slot = Slot.of(SparseKvOffloadBudgetSpec.from_mapping(budget_raw))
        elif isinstance(sparse_raw, Mapping):
            budget_slot = Slot.of(SparseKvOffloadBudgetSpec.from_mapping(sparse_raw))
        sparse_flag = (
            _env_bool(sparse_raw)
            if isinstance(sparse_raw, bool)
            else (_sparse_budget_enabled(budget_slot.value) if budget_slot.present else False)
        )
        origins: list[RecipeBindingOriginEntry] = []
        if "recipe_binding_origins" in raw and isinstance(raw["recipe_binding_origins"], list):
            for entry in raw["recipe_binding_origins"]:
                if isinstance(entry, Mapping) and "binding_key" in entry and "origin" in entry:
                    orig = _parse_binding_origin(entry["origin"])
                    if orig.present:
                        origins.append(RecipeBindingOriginEntry(_env_str(entry["binding_key"]), orig.value))
        mlapo_slot = (
            _env_slot_bool(raw["enable_mlapo"])
            if "enable_mlapo" in raw
            else (_env_slot_bool(raw["mlapo"]) if "mlapo" in raw else EMPTY_SLOT)
        )
        return cls(
            execution_policy=(
                Slot.of(_parse_op_execution_policy(exec_raw)) if isinstance(exec_raw, Mapping) else EMPTY_SLOT
            ),
            recipe_binding_origins=tuple(origins),
            automatic_lowerings=_env_str_tuple(raw["automatic_lowerings"]) if "automatic_lowerings" in raw else (),
            operator_selection_summary=(
                Slot.of(OperatorSelectionSummarySpec.from_mapping(summary_raw))
                if isinstance(summary_raw, Mapping) else EMPTY_SLOT
            ),
            index_cache_page_geometry=(
                Slot.of(IndexCachePageGeometrySpec.from_mapping(idx_raw))
                if isinstance(idx_raw, Mapping) else EMPTY_SLOT
            ),
            lora=Slot.of(LoraRuntimeSpec.from_mapping(lora_raw)) if isinstance(lora_raw, Mapping) else EMPTY_SLOT,
            vision_accounting=_parse_vision_accounting(vis_raw),
            pd_pool_summary=(
                Slot.of(PdPoolSummarySpec.from_mapping(pd_raw)) if isinstance(pd_raw, Mapping) else EMPTY_SLOT
            ),
            kv_cache_dtype=_env_str(raw["kv_cache_dtype"]) if "kv_cache_dtype" in raw else "",
            gbsa_cache_layout=_env_str(raw["gbsa_cache_layout"]) if "gbsa_cache_layout" in raw else "",
            cache_allocator=(
                _parse_cache_allocator_kind(raw["cache_allocator"]) if "cache_allocator" in raw else ""
            ),
            kv_pool_storage=(
                _parse_kv_pool_storage_kind(raw["kv_pool_storage"]) if "kv_pool_storage" in raw else ""
            ),
            kv_cache_memory_bytes=(
                _env_slot_int(raw["kv_cache_memory_bytes"]) if "kv_cache_memory_bytes" in raw else EMPTY_SLOT
            ),
            num_gpu_blocks_override=(
                _env_slot_int(raw["num_gpu_blocks_override"]) if "num_gpu_blocks_override" in raw else EMPTY_SLOT
            ),
            handoff_tpot_ms=_env_slot_float(raw["handoff_tpot_ms"]) if "handoff_tpot_ms" in raw else EMPTY_SLOT,
            startup_memory_profile=(
                Slot.of(RuntimeStartupMemoryProfile.from_mapping(startup_raw))
                if isinstance(startup_raw, Mapping) else EMPTY_SLOT
            ),
            offload=(
                Slot.of(RuntimeOffloadSpec.from_mapping(offload_raw))
                if isinstance(offload_raw, Mapping) else EMPTY_SLOT
            ),
            offload_policy=_parse_offload_policy(offload_pol_raw),
            enable_prefix_caching=(
                _env_slot_bool(raw["enable_prefix_caching"]) if "enable_prefix_caching" in raw else EMPTY_SLOT
            ),
            enable_weight_nz=_env_slot_bool(raw["enable_weight_nz"]) if "enable_weight_nz" in raw else EMPTY_SLOT,
            enable_shared_expert_nz=(
                _env_slot_bool(raw["enable_shared_expert_nz"]) if "enable_shared_expert_nz" in raw else EMPTY_SLOT
            ),
            enable_mlapo=mlapo_slot,
            is_strided_kv_cache=(
                _env_bool(raw["is_strided_kv_cache"]) if "is_strided_kv_cache" in raw else False
            ),
            kv_transfer_config=(
                Slot.of(KvTransferConfigOption.from_mapping(kv_xfer_raw))
                if isinstance(kv_xfer_raw, Mapping) else EMPTY_SLOT
            ),
            analytical_implementations=(
                _env_str_or_tuple(raw["analytical_implementations"]) if "analytical_implementations" in raw else ()
            ),
            enable_eplb=_env_bool(raw["enable_eplb"]) if "enable_eplb" in raw else False,
            redundant_experts_per_rank=(
                _env_int(raw["redundant_experts_per_rank"]) if "redundant_experts_per_rank" in raw else 0
            ),
            sparse_kv_offload=sparse_flag,
            sparse_kv_offload_budget=budget_slot,
            sparse_kv_offload_base_page_groups=(
                parse_cache_page_groups_slot(raw["sparse_kv_offload_base_page_groups"])
                if "sparse_kv_offload_base_page_groups" in raw else EMPTY_SLOT
            ),
            attnres_shipping_arch=(
                _parse_arch_family_code(raw["attnres_shipping_arch"]) if "attnres_shipping_arch" in raw else ""
            ),
            rank_token_owners=RankTokenOwnerPartition.from_wire(owners_raw),
            multistream_dsv4_dsa_overlap=(
                _env_slot_bool(raw["multistream_dsv4_dsa_overlap"])
                if "multistream_dsv4_dsa_overlap" in raw else EMPTY_SLOT
            ),
            resource_fusion=_env_slot_bool(raw["resource_fusion"]) if "resource_fusion" in raw else EMPTY_SLOT,
            fuse_muls_add=_env_slot_bool(raw["fuse_muls_add"]) if "fuse_muls_add" in raw else EMPTY_SLOT,
            collective_readiness=(
                _env_str_or_json(raw["collective_readiness"]) if "collective_readiness" in raw else ""
            ),
            collective_participant_profile=(
                _env_str_or_json(raw["collective_participant_profile"])
                if "collective_participant_profile" in raw else ""
            ),
        )


@dataclass(frozen=True, slots=True)
class MediaGridSpec:
    """Typed temporal/spatial patch grid for one multimodal media item."""

    frames: int = 1
    height_patches: int = 0
    width_patches: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "frames": encode(self.frames),
            "height_patches": encode(self.height_patches),
            "width_patches": encode(self.width_patches),
        }


@dataclass(frozen=True, slots=True)
class RequestMediaGridEntry:
    """Typed multimodal grid list keyed by request identifier."""

    request_id: str
    grids: tuple[MediaGridSpec, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "grids": encode(self.grids),
            "request_id": encode(self.request_id),
        }


@dataclass(frozen=True, slots=True)
class RequestMediaTokensEntry:
    """Typed multimodal media-token count keyed by request identifier."""

    request_id: str
    tokens: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "request_id": encode(self.request_id),
            "tokens": encode(self.tokens),
        }


def _parse_media_tokens_entries(raw: JsonValue) -> tuple[RequestMediaTokensEntry, ...]:
    source: JsonValue = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ()
        source = decode_json_object(text)
    if isinstance(source, Mapping):
        rows: list[RequestMediaTokensEntry] = []
        for req_id in sorted(source):
            if isinstance(req_id, str):
                rows.append(RequestMediaTokensEntry(request_id=req_id, tokens=_env_int(source[req_id])))
        return tuple(rows)
    if isinstance(source, list):
        rows = []
        for entry in source:
            if isinstance(entry, Mapping) and "request_id" in entry:
                rows.append(RequestMediaTokensEntry(
                    request_id=_env_str(entry["request_id"]),
                    tokens=_env_int(entry["tokens"]) if "tokens" in entry else 0,
                ))
        return tuple(rows)
    return ()


@dataclass(frozen=True, slots=True)
class RuntimeMediaEngramInput:
    """Typed per-request multimodal grids/tokens and Engram host offload parameters."""

    request_media_grids: tuple[RequestMediaGridEntry, ...] = ()
    request_media_tokens: tuple[RequestMediaTokensEntry, ...] = ()
    engram_host_hit_rate: Slot[float] = EMPTY_SLOT
    engram_prefetch_overlap: Slot[float] = EMPTY_SLOT

    def tokens_for(self, request_id: str) -> int:
        for entry in self.request_media_tokens:
            if entry.request_id == request_id:
                return entry.tokens
        return 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "engram_host_hit_rate": encode(self.engram_host_hit_rate),
            "engram_prefetch_overlap": encode(self.engram_prefetch_overlap),
            "request_media_grids": encode(self.request_media_grids),
            "request_media_tokens": encode(self.request_media_tokens),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> RuntimeMediaEngramInput:
        grid_entries: list[RequestMediaGridEntry] = []
        if "request_media_grids" in raw and isinstance(raw["request_media_grids"], list):
            for entry in raw["request_media_grids"]:
                if isinstance(entry, Mapping) and "request_id" in entry:
                    grids: list[MediaGridSpec] = []
                    if "grids" in entry and isinstance(entry["grids"], list):
                        for item in entry["grids"]:
                            if isinstance(item, Mapping):
                                grids.append(MediaGridSpec(
                                    frames=_env_int(item["frames"]) if "frames" in item else 1,
                                    height_patches=_env_int(item["height_patches"]) if "height_patches" in item else 0,
                                    width_patches=_env_int(item["width_patches"]) if "width_patches" in item else 0,
                                ))
                    grid_entries.append(RequestMediaGridEntry(_env_str(entry["request_id"]), tuple(grids)))
        tokens_raw = (
            raw["request_media_tokens"]
            if "request_media_tokens" in raw and not is_wire_null(raw["request_media_tokens"])
            else _opt_val(raw, "media_tokens_by_request")
        )
        return cls(
            request_media_grids=tuple(grid_entries),
            request_media_tokens=_parse_media_tokens_entries(tokens_raw),
            engram_host_hit_rate=(
                _env_slot_float(raw["engram_host_hit_rate"]) if "engram_host_hit_rate" in raw else EMPTY_SLOT
            ),
            engram_prefetch_overlap=(
                _env_slot_float(raw["engram_prefetch_overlap"]) if "engram_prefetch_overlap" in raw else EMPTY_SLOT
            ),
        )


@dataclass(frozen=True, slots=True)
class PdKvTransferOptions:
    """Typed disaggregated KV-transfer options inside ``SpineRequestedOptions``."""

    protocol: str = ""
    transport_path: str = ""
    release_policy: str = ""
    mode: str = ""
    transport: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "protocol": encode(self.protocol),
            "release_policy": encode(self.release_policy),
            "transport": encode(self.transport),
            "transport_path": encode(self.transport_path),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.protocol:
            out["protocol"] = self.protocol
        if self.transport_path:
            out["transport_path"] = self.transport_path
        if self.release_policy:
            out["release_policy"] = self.release_policy
        if self.mode:
            out["mode"] = self.mode
        if self.transport:
            out["transport"] = self.transport
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> PdKvTransferOptions:
        return cls(
            protocol=_env_str(raw["protocol"]) if "protocol" in raw else "",
            transport_path=_env_str(raw["transport_path"]) if "transport_path" in raw else "",
            release_policy=_env_str(raw["release_policy"]) if "release_policy" in raw else "",
            mode=_env_str(raw["mode"]) if "mode" in raw else "",
            transport=_env_str(raw["transport"]) if "transport" in raw else "",
        )


@dataclass(frozen=True, slots=True)
class SparseKvOffloadOptions:
    """Typed sparse KV offload configuration inside ``SpineRequestedOptions``."""

    as_boolean: bool = False
    enabled: Slot[bool] = EMPTY_SLOT
    dram_size_per_dp_gb: Slot[float] = EMPTY_SLOT
    topk_buffer_size: Slot[int] = EMPTY_SLOT
    miss_rate: Slot[float] = EMPTY_SLOT
    use_fused_copy_sfa: Slot[bool] = EMPTY_SLOT
    use_fused_overlap: Slot[bool] = EMPTY_SLOT
    keep_device_kv_cache: Slot[bool] = EMPTY_SLOT
    store_index_k_on_host: Slot[bool] = EMPTY_SLOT
    layerwise_kv_offload: Slot[bool] = EMPTY_SLOT
    num_shared_layers: Slot[int] = EMPTY_SLOT
    soc_family: Slot[str] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "as_boolean": encode(self.as_boolean),
            "dram_size_per_dp_gb": encode(self.dram_size_per_dp_gb),
            "enabled": encode(self.enabled),
            "keep_device_kv_cache": encode(self.keep_device_kv_cache),
            "layerwise_kv_offload": encode(self.layerwise_kv_offload),
            "miss_rate": encode(self.miss_rate),
            "num_shared_layers": encode(self.num_shared_layers),
            "page_size": encode(self.page_size),
            "soc_family": encode(self.soc_family),
            "store_index_k_on_host": encode(self.store_index_k_on_host),
            "topk_buffer_size": encode(self.topk_buffer_size),
            "use_fused_copy_sfa": encode(self.use_fused_copy_sfa),
            "use_fused_overlap": encode(self.use_fused_overlap),
        }

    def to_wire_value(self) -> JsonValue:
        if self.as_boolean and self.enabled.present:
            return self.enabled.value
        out: JsonObject = {}
        if self.enabled.present:
            out["enabled"] = self.enabled.value
        if self.dram_size_per_dp_gb.present:
            out["dram_size_per_dp_gb"] = self.dram_size_per_dp_gb.value
        if self.topk_buffer_size.present:
            out["topk_buffer_size"] = self.topk_buffer_size.value
        if self.miss_rate.present:
            out["miss_rate"] = self.miss_rate.value
        if self.use_fused_copy_sfa.present:
            out["use_fused_copy_sfa"] = self.use_fused_copy_sfa.value
        if self.use_fused_overlap.present:
            out["use_fused_overlap"] = self.use_fused_overlap.value
        if self.keep_device_kv_cache.present:
            out["keep_device_kv_cache"] = self.keep_device_kv_cache.value
        if self.store_index_k_on_host.present:
            out["store_index_k_on_host"] = self.store_index_k_on_host.value
        if self.layerwise_kv_offload.present:
            out["layerwise_kv_offload"] = self.layerwise_kv_offload.value
        if self.num_shared_layers.present:
            out["num_shared_layers"] = self.num_shared_layers.value
        if self.soc_family.present:
            out["soc_family"] = self.soc_family.value
        if self.page_size.present:
            out["page_size"] = self.page_size.value
        return out

    @classmethod
    def from_wire(cls, raw: JsonValue) -> Slot[SparseKvOffloadOptions]:
        if is_wire_null(raw):
            return EMPTY_SLOT
        if isinstance(raw, bool):
            return Slot.of(cls(as_boolean=True, enabled=Slot.of(raw)))
        if not isinstance(raw, Mapping):
            return EMPTY_SLOT
        sf_raw = _opt_val(raw, "soc_family")
        return Slot.of(cls(
            as_boolean=_env_bool(raw["as_boolean"]) if "as_boolean" in raw else False,
            enabled=_env_slot_bool(raw["enabled"]) if "enabled" in raw else EMPTY_SLOT,
            dram_size_per_dp_gb=(
                _env_slot_float(raw["dram_size_per_dp_gb"]) if "dram_size_per_dp_gb" in raw else EMPTY_SLOT
            ),
            topk_buffer_size=_env_slot_int(raw["topk_buffer_size"]) if "topk_buffer_size" in raw else EMPTY_SLOT,
            miss_rate=_env_slot_float(raw["miss_rate"]) if "miss_rate" in raw else EMPTY_SLOT,
            use_fused_copy_sfa=(
                _env_slot_bool(raw["use_fused_copy_sfa"]) if "use_fused_copy_sfa" in raw else EMPTY_SLOT
            ),
            use_fused_overlap=_env_slot_bool(raw["use_fused_overlap"]) if "use_fused_overlap" in raw else EMPTY_SLOT,
            keep_device_kv_cache=(
                _env_slot_bool(raw["keep_device_kv_cache"]) if "keep_device_kv_cache" in raw else EMPTY_SLOT
            ),
            store_index_k_on_host=(
                _env_slot_bool(raw["store_index_k_on_host"]) if "store_index_k_on_host" in raw else EMPTY_SLOT
            ),
            layerwise_kv_offload=(
                _env_slot_bool(raw["layerwise_kv_offload"]) if "layerwise_kv_offload" in raw else EMPTY_SLOT
            ),
            num_shared_layers=_env_slot_int(raw["num_shared_layers"]) if "num_shared_layers" in raw else EMPTY_SLOT,
            soc_family=Slot.of(sf_raw) if isinstance(sf_raw, str) and sf_raw else EMPTY_SLOT,
            page_size=_env_slot_int(raw["page_size"]) if "page_size" in raw else EMPTY_SLOT,
        ))


@dataclass(frozen=True, slots=True)
class AscendCompilationOptions:
    """Typed ``ascend_compilation_config`` sub-options inside ``AdditionalStackOptions``."""

    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    enable_static_kernel: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    use_gegraph: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "enable_static_kernel": encode(self.enable_static_kernel),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "use_gegraph": encode(self.use_gegraph),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.enable_npugraph_ex.present:
            out["enable_npugraph_ex"] = self.enable_npugraph_ex.value
        if self.enable_static_kernel.present:
            out["enable_static_kernel"] = self.enable_static_kernel.value
        if self.enable_super_kernel.present:
            out["enable_super_kernel"] = self.enable_super_kernel.value
        if self.use_gegraph.present:
            out["use_gegraph"] = self.use_gegraph.value
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> AscendCompilationOptions:
        return cls(
            enable_npugraph_ex=(
                _env_slot_bool(raw["enable_npugraph_ex"]) if "enable_npugraph_ex" in raw else EMPTY_SLOT
            ),
            enable_static_kernel=(
                _env_slot_bool(raw["enable_static_kernel"]) if "enable_static_kernel" in raw else EMPTY_SLOT
            ),
            enable_super_kernel=(
                _env_slot_bool(raw["enable_super_kernel"]) if "enable_super_kernel" in raw else EMPTY_SLOT
            ),
            use_gegraph=_env_slot_bool(raw["use_gegraph"]) if "use_gegraph" in raw else EMPTY_SLOT,
        )


@dataclass(frozen=True, slots=True)
class StackExtraOptions:
    """Typed ``stack_extra_config`` options inside ``SpineRequestedOptions``."""

    ascend_compilation_config: Slot[AscendCompilationOptions] = EMPTY_SLOT
    enable_flashcomm1: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    weight_nz_mode: str = ""
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    kv_trace_enabled: Slot[bool] = EMPTY_SLOT
    combine_quant_mode: Slot[int] = EMPTY_SLOT
    enable_mc2_hierarchy_comm: Slot[bool] = EMPTY_SLOT
    mc2_comm_alg: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "ascend_compilation_config": encode(self.ascend_compilation_config),
            "combine_quant_mode": encode(self.combine_quant_mode),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "enable_mc2_hierarchy_comm": encode(self.enable_mc2_hierarchy_comm),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "kv_trace_enabled": encode(self.kv_trace_enabled),
            "mc2_comm_alg": encode(self.mc2_comm_alg),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "weight_nz_mode": encode(self.weight_nz_mode),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.ascend_compilation_config.present:
            out["ascend_compilation_config"] = self.ascend_compilation_config.value.to_wire_dict()
        if self.enable_flashcomm1.present:
            out["enable_flashcomm1"] = self.enable_flashcomm1.value
        if self.enable_super_kernel.present:
            out["enable_super_kernel"] = self.enable_super_kernel.value
        if self.enable_shared_expert_dp.present:
            out["enable_shared_expert_dp"] = self.enable_shared_expert_dp.value
        if self.enable_fused_mc2.present:
            out["enable_fused_mc2"] = self.enable_fused_mc2.value
        if self.multistream_overlap_shared_expert.present:
            out["multistream_overlap_shared_expert"] = self.multistream_overlap_shared_expert.value
        if self.weight_nz_mode:
            out["weight_nz_mode"] = self.weight_nz_mode
        if self.scoped_tp_config.present:
            out["scoped_tp_config"] = self.scoped_tp_config.value.to_scoped_tp_dict()
        if self.kv_trace_enabled.present:
            out["kv_trace"] = {"enabled": self.kv_trace_enabled.value}
        if self.combine_quant_mode.present:
            out["combine_quant_mode"] = self.combine_quant_mode.value
        if self.enable_mc2_hierarchy_comm.present:
            out["enable_mc2_hierarchy_comm"] = self.enable_mc2_hierarchy_comm.value
        if self.mc2_comm_alg:
            out["mc2_comm_alg"] = self.mc2_comm_alg
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> StackExtraOptions:
        comp_raw = _opt_val(raw, "ascend_compilation_config")
        scoped_raw = _opt_val(raw, "scoped_tp_config")
        kv_trace_slot: Slot[bool] = EMPTY_SLOT
        if "kv_trace" in raw:
            kv_raw = raw["kv_trace"]
            kv_trace_slot = (
                _env_slot_bool(kv_raw["enabled"])
                if isinstance(kv_raw, Mapping) and "enabled" in kv_raw
                else _env_slot_bool(kv_raw)
            )
        elif "kv_trace_enabled" in raw:
            kv_trace_slot = _env_slot_bool(raw["kv_trace_enabled"])
        return cls(
            ascend_compilation_config=(
                Slot.of(AscendCompilationOptions.from_mapping(comp_raw))
                if isinstance(comp_raw, Mapping) else EMPTY_SLOT
            ),
            enable_flashcomm1=_env_slot_bool(raw["enable_flashcomm1"]) if "enable_flashcomm1" in raw else EMPTY_SLOT,
            enable_super_kernel=(
                _env_slot_bool(raw["enable_super_kernel"]) if "enable_super_kernel" in raw else EMPTY_SLOT
            ),
            enable_shared_expert_dp=(
                _env_slot_bool(raw["enable_shared_expert_dp"]) if "enable_shared_expert_dp" in raw else EMPTY_SLOT
            ),
            enable_fused_mc2=_env_slot_int(raw["enable_fused_mc2"]) if "enable_fused_mc2" in raw else EMPTY_SLOT,
            multistream_overlap_shared_expert=(
                _env_slot_bool(raw["multistream_overlap_shared_expert"])
                if "multistream_overlap_shared_expert" in raw else EMPTY_SLOT
            ),
            weight_nz_mode=_env_str(raw["weight_nz_mode"]) if "weight_nz_mode" in raw else "",
            scoped_tp_config=(
                Slot.of(ScopedTpOverride.from_mapping(scoped_raw)) if isinstance(scoped_raw, Mapping) else EMPTY_SLOT
            ),
            kv_trace_enabled=kv_trace_slot,
            combine_quant_mode=_env_slot_int(raw["combine_quant_mode"]) if "combine_quant_mode" in raw else EMPTY_SLOT,
            enable_mc2_hierarchy_comm=(
                _env_slot_bool(raw["enable_mc2_hierarchy_comm"])
                if "enable_mc2_hierarchy_comm" in raw else EMPTY_SLOT
            ),
            mc2_comm_alg=_env_str(raw["mc2_comm_alg"]) if "mc2_comm_alg" in raw else "",
        )


@dataclass(frozen=True, slots=True)
class DiffusionRequestedOptions:
    """Typed diffusion stack options inside ``SpineRequestedOptions``."""

    denoise_timesteps: Slot[int] = EMPTY_SLOT
    effective_denoise_timesteps: Slot[int] = EMPTY_SLOT
    latent_patches: Slot[int] = EMPTY_SLOT
    cfg_branches: Slot[int] = EMPTY_SLOT
    include_text_encode: Slot[bool] = EMPTY_SLOT
    include_vae_decode: Slot[bool] = EMPTY_SLOT
    text_encode_tokens: Slot[int] = EMPTY_SLOT
    sparse_attention_op: str = ""
    sparse_attention_keep_blocks: Slot[int] = EMPTY_SLOT
    sparsity_ratio: Slot[float] = EMPTY_SLOT
    block_size: Slot[int] = EMPTY_SLOT
    laurel_low_rank: Slot[int] = EMPTY_SLOT
    step_cache_warmup: Slot[int] = EMPTY_SLOT
    step_cache_interval: Slot[int] = EMPTY_SLOT
    step_cache_hit_ratio: Slot[float] = EMPTY_SLOT
    custom_ops: tuple[str, ...] = ()
    kv_dtype: str = ""
    wan22_weight_switch_step: Slot[int] = EMPTY_SLOT
    high_noise_weight_prefix: str = ""
    low_noise_weight_prefix: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "block_size": encode(self.block_size),
            "cfg_branches": encode(self.cfg_branches),
            "custom_ops": encode(self.custom_ops),
            "denoise_timesteps": encode(self.denoise_timesteps),
            "effective_denoise_timesteps": encode(self.effective_denoise_timesteps),
            "high_noise_weight_prefix": encode(self.high_noise_weight_prefix),
            "include_text_encode": encode(self.include_text_encode),
            "include_vae_decode": encode(self.include_vae_decode),
            "kv_dtype": encode(self.kv_dtype),
            "latent_patches": encode(self.latent_patches),
            "laurel_low_rank": encode(self.laurel_low_rank),
            "low_noise_weight_prefix": encode(self.low_noise_weight_prefix),
            "sparse_attention_keep_blocks": encode(self.sparse_attention_keep_blocks),
            "sparse_attention_op": encode(self.sparse_attention_op),
            "sparsity_ratio": encode(self.sparsity_ratio),
            "step_cache_hit_ratio": encode(self.step_cache_hit_ratio),
            "step_cache_interval": encode(self.step_cache_interval),
            "step_cache_warmup": encode(self.step_cache_warmup),
            "text_encode_tokens": encode(self.text_encode_tokens),
            "wan22_weight_switch_step": encode(self.wan22_weight_switch_step),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.denoise_timesteps.present:
            out["denoise_timesteps"] = self.denoise_timesteps.value
        if self.effective_denoise_timesteps.present:
            out["effective_denoise_timesteps"] = self.effective_denoise_timesteps.value
        if self.latent_patches.present:
            out["latent_patches"] = self.latent_patches.value
        if self.cfg_branches.present:
            out["cfg_branches"] = self.cfg_branches.value
        if self.include_text_encode.present:
            out["include_text_encode"] = self.include_text_encode.value
        if self.include_vae_decode.present:
            out["include_vae_decode"] = self.include_vae_decode.value
        if self.text_encode_tokens.present:
            out["text_encode_tokens"] = self.text_encode_tokens.value
        if self.sparse_attention_op:
            out["sparse_attention_op"] = self.sparse_attention_op
        if self.sparse_attention_keep_blocks.present:
            out["sparse_attention_keep_blocks"] = self.sparse_attention_keep_blocks.value
        if self.sparsity_ratio.present:
            out["sparsity_ratio"] = self.sparsity_ratio.value
        if self.block_size.present:
            out["block_size"] = self.block_size.value
        if self.laurel_low_rank.present:
            out["laurel_low_rank"] = self.laurel_low_rank.value
        if self.step_cache_warmup.present:
            out["step_cache_warmup"] = self.step_cache_warmup.value
        if self.step_cache_interval.present:
            out["step_cache_interval"] = self.step_cache_interval.value
        if self.step_cache_hit_ratio.present:
            out["step_cache_hit_ratio"] = self.step_cache_hit_ratio.value
        if self.custom_ops:
            out["custom_ops"] = list(self.custom_ops)
        if self.kv_dtype:
            out["kv_dtype"] = self.kv_dtype
        if self.wan22_weight_switch_step.present:
            out["wan22_weight_switch_step"] = self.wan22_weight_switch_step.value
        if self.high_noise_weight_prefix:
            out["high_noise_weight_prefix"] = self.high_noise_weight_prefix
        if self.low_noise_weight_prefix:
            out["low_noise_weight_prefix"] = self.low_noise_weight_prefix
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> DiffusionRequestedOptions:
        return cls(
            denoise_timesteps=_env_slot_int(raw["denoise_timesteps"]) if "denoise_timesteps" in raw else EMPTY_SLOT,
            effective_denoise_timesteps=(
                _env_slot_int(raw["effective_denoise_timesteps"])
                if "effective_denoise_timesteps" in raw else EMPTY_SLOT
            ),
            latent_patches=_env_slot_int(raw["latent_patches"]) if "latent_patches" in raw else EMPTY_SLOT,
            cfg_branches=_env_slot_int(raw["cfg_branches"]) if "cfg_branches" in raw else EMPTY_SLOT,
            include_text_encode=(
                _env_slot_bool(raw["include_text_encode"]) if "include_text_encode" in raw else EMPTY_SLOT
            ),
            include_vae_decode=(
                _env_slot_bool(raw["include_vae_decode"]) if "include_vae_decode" in raw else EMPTY_SLOT
            ),
            text_encode_tokens=_env_slot_int(raw["text_encode_tokens"]) if "text_encode_tokens" in raw else EMPTY_SLOT,
            sparse_attention_op=_env_str(raw["sparse_attention_op"]) if "sparse_attention_op" in raw else "",
            sparse_attention_keep_blocks=(
                _env_slot_int(raw["sparse_attention_keep_blocks"])
                if "sparse_attention_keep_blocks" in raw else EMPTY_SLOT
            ),
            sparsity_ratio=_env_slot_float(raw["sparsity_ratio"]) if "sparsity_ratio" in raw else EMPTY_SLOT,
            block_size=_env_slot_int(raw["block_size"]) if "block_size" in raw else EMPTY_SLOT,
            laurel_low_rank=_env_slot_int(raw["laurel_low_rank"]) if "laurel_low_rank" in raw else EMPTY_SLOT,
            step_cache_warmup=_env_slot_int(raw["step_cache_warmup"]) if "step_cache_warmup" in raw else EMPTY_SLOT,
            step_cache_interval=(
                _env_slot_int(raw["step_cache_interval"]) if "step_cache_interval" in raw else EMPTY_SLOT
            ),
            step_cache_hit_ratio=(
                _env_slot_float(raw["step_cache_hit_ratio"]) if "step_cache_hit_ratio" in raw else EMPTY_SLOT
            ),
            custom_ops=_env_str_tuple(raw["custom_ops"]) if "custom_ops" in raw else (),
            kv_dtype=_env_str(raw["kv_dtype"]) if "kv_dtype" in raw else "",
            wan22_weight_switch_step=(
                _env_slot_int(raw["wan22_weight_switch_step"]) if "wan22_weight_switch_step" in raw else EMPTY_SLOT
            ),
            high_noise_weight_prefix=(
                _env_str(raw["high_noise_weight_prefix"]) if "high_noise_weight_prefix" in raw else ""
            ),
            low_noise_weight_prefix=(
                _env_str(raw["low_noise_weight_prefix"]) if "low_noise_weight_prefix" in raw else ""
            ),
        )


@dataclass(frozen=True, slots=True)
class ConfigPackageEvidenceEntry:
    """One typed provider package presence observation."""

    package_name: str
    present: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "package_name": encode(self.package_name),
            "present": encode(self.present),
        }


@dataclass(frozen=True, slots=True)
class KvTransferConfigOption:
    """Typed KV connector configuration inside ``SpineRequestedOptions``."""

    kv_connector: str = ""
    kv_role: str = ""
    is_kv_consumer: Slot[bool] = EMPTY_SLOT
    is_kv_producer: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "is_kv_consumer": encode(self.is_kv_consumer),
            "is_kv_producer": encode(self.is_kv_producer),
            "kv_connector": encode(self.kv_connector),
            "kv_role": encode(self.kv_role),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.kv_connector:
            out["kv_connector"] = self.kv_connector
        if self.kv_role:
            out["kv_role"] = self.kv_role
        if self.is_kv_consumer.present:
            out["is_kv_consumer"] = self.is_kv_consumer.value
        if self.is_kv_producer.present:
            out["is_kv_producer"] = self.is_kv_producer.value
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> KvTransferConfigOption:
        return cls(
            kv_connector=_env_str(raw["kv_connector"]) if "kv_connector" in raw else "",
            kv_role=_env_str(raw["kv_role"]) if "kv_role" in raw else "",
            is_kv_consumer=_env_slot_bool(raw["is_kv_consumer"]) if "is_kv_consumer" in raw else EMPTY_SLOT,
            is_kv_producer=_env_slot_bool(raw["is_kv_producer"]) if "is_kv_producer" in raw else EMPTY_SLOT,
        )


@dataclass(frozen=True, slots=True)
class SpineFieldOriginEntry:
    """One option provenance record (option field name -> origin label)."""

    field_name: str
    origin: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "field_name": encode(self.field_name),
            "origin": encode(self.origin),
        }


SPINE_REQUESTED_OPTION_KEYS = frozenset({
    "stack_version", "stack_revision", "installed_providers", "installed_providers_declared",
    "config_package_evidence", "optimization_mode", "phase", "target_quant_projection",
    "optimizations", "exclude_optimizations", "max_num_seqs", "max_num_batched_tokens",
    "kv_block_size", "prompt_tokens", "pp_layer_partition", "draft_max_model_len",
    "sp", "dcp_q_replicate", "enable_pcp_o_proj_weight_sharding",
    "enable_sfa_dcp_sharded_indexer", "scoped_tp_config", "num_speculative_tokens",
    "speculative_k", "spec_method", "mtp_acceptance_length", "kv_cache_dtype",
    "kv_cache_dtype_explicit", "indexer_kv_dtype", "indexer_kv_dtype_explicit",
    "mamba_cache_mode", "kv_transfer_config", "cudagraph_mode", "cudagraph_capture_sizes", "graph_capture_mode",
    "enforce_eager", "enable_torch_compile", "enable_npugraph_ex", "enable_chunked_prefill",
    "chunked_prefill", "async_scheduling", "draft_enforce_eager", "enforce_eager_draft",
    "use_replayssm", "recover_ssm", "enable_prefix_caching", "enable_flashcomm1",
    "enable_prefill_mc2", "enable_shared_expert_dp", "enable_force_eplb",
    "force_eplb_transport", "enable_mlapo", "mix_placement", "moe_comm_mode",
    "enable_fused_mc2", "multistream_overlap_shared_expert", "engram_cpu_offload",
    "enable_super_kernel", "enable_weight_nz_layout", "include_proposed_pr",
    "is_strided_kv_cache", "grouped_gemm_bf16_nd", "index_kernel_block_size",
    "hccl_op_expansion_mode", "pd_kv_transfer", "pd_kv_transfer_mode", "pd_kv_transport",
    "sparse_kv_offload", "diffusion_options", "stack_extra_config",
    "unmapped_legacy_notes",
})


def _parse_config_package_evidence(raw: JsonValue) -> tuple[ConfigPackageEvidenceEntry, ...]:
    if isinstance(raw, Mapping):
        return tuple(
            ConfigPackageEvidenceEntry(package_name=key, present=_env_bool(raw[key]))
            for key in sorted(raw)
        )
    if isinstance(raw, list):
        rows: list[ConfigPackageEvidenceEntry] = []
        for item in raw:
            if isinstance(item, Mapping) and "package_name" in item:
                rows.append(ConfigPackageEvidenceEntry(
                    package_name=_env_str(item["package_name"]),
                    present=_env_bool(item["present"]) if "present" in item else False,
                ))
        return tuple(rows)
    return ()


@dataclass(frozen=True, slots=True)
class SpineRequestedOptions:
    """Closed strongly-typed options carried by ``SingleSpineContractReceipt``."""

    stack_version: str = ""
    stack_revision: str = ""
    installed_providers: Slot[tuple[str, ...]] = EMPTY_SLOT
    installed_providers_declared: Slot[bool] = EMPTY_SLOT
    config_package_evidence: tuple[ConfigPackageEvidenceEntry, ...] = ()
    optimization_mode: str = ""
    phase: str = ""
    target_quant_projection: str = ""
    optimizations: tuple[str, ...] = ()
    exclude_optimizations: tuple[str, ...] = ()
    max_num_seqs: Slot[int] = EMPTY_SLOT
    max_num_batched_tokens: Slot[int] = EMPTY_SLOT
    kv_block_size: Slot[int] = EMPTY_SLOT
    prompt_tokens: Slot[int] = EMPTY_SLOT
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT
    draft_max_model_len: Slot[int] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    dcp_q_replicate: Slot[bool] = EMPTY_SLOT
    enable_pcp_o_proj_weight_sharding: Slot[bool] = EMPTY_SLOT
    enable_sfa_dcp_sharded_indexer: Slot[bool] = EMPTY_SLOT
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    num_speculative_tokens: Slot[int] = EMPTY_SLOT
    speculative_k: Slot[int] = EMPTY_SLOT
    spec_method: str = ""
    mtp_acceptance_length: Slot[float] = EMPTY_SLOT
    kv_cache_dtype: str = ""
    kv_cache_dtype_explicit: Slot[bool] = EMPTY_SLOT
    indexer_kv_dtype: str = ""
    indexer_kv_dtype_explicit: Slot[bool] = EMPTY_SLOT
    mamba_cache_mode: str = ""
    kv_transfer_config: Slot[KvTransferConfigOption] = EMPTY_SLOT
    cudagraph_mode: str = ""
    cudagraph_capture_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT
    graph_capture_mode: str = ""
    enforce_eager: Slot[bool] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    enable_chunked_prefill: Slot[bool] = EMPTY_SLOT
    chunked_prefill: Slot[bool] = EMPTY_SLOT
    async_scheduling: Slot[bool] = EMPTY_SLOT
    draft_enforce_eager: Slot[bool] = EMPTY_SLOT
    enforce_eager_draft: Slot[bool] = EMPTY_SLOT
    use_replayssm: Slot[bool] = EMPTY_SLOT
    recover_ssm: Slot[bool] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_flashcomm1: Slot[bool] = EMPTY_SLOT
    enable_prefill_mc2: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    enable_force_eplb: Slot[bool] = EMPTY_SLOT
    force_eplb_transport: str = ""
    enable_mlapo: Slot[bool] = EMPTY_SLOT
    mix_placement: Slot[bool] = EMPTY_SLOT
    moe_comm_mode: str = ""
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    engram_cpu_offload: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    enable_weight_nz_layout: Slot[bool] = EMPTY_SLOT
    include_proposed_pr: Slot[bool] = EMPTY_SLOT
    is_strided_kv_cache: Slot[bool] = EMPTY_SLOT
    grouped_gemm_bf16_nd: Slot[bool] = EMPTY_SLOT
    index_kernel_block_size: Slot[int] = EMPTY_SLOT
    hccl_op_expansion_mode: str = ""
    pd_kv_transfer: Slot[PdKvTransferOptions] = EMPTY_SLOT
    pd_kv_transfer_mode: str = ""
    pd_kv_transport: str = ""
    sparse_kv_offload: Slot[SparseKvOffloadOptions] = EMPTY_SLOT
    diffusion_options: Slot[DiffusionRequestedOptions] = EMPTY_SLOT
    stack_extra_config: Slot[StackExtraOptions] = EMPTY_SLOT
    unmapped_legacy_notes: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_scheduling": encode(self.async_scheduling),
            "chunked_prefill": encode(self.chunked_prefill),
            "config_package_evidence": encode(self.config_package_evidence),
            "cudagraph_capture_sizes": encode(self.cudagraph_capture_sizes),
            "cudagraph_mode": encode(self.cudagraph_mode),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "diffusion_options": encode(self.diffusion_options),
            "draft_enforce_eager": encode(self.draft_enforce_eager),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_force_eplb": encode(self.enable_force_eplb),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "enable_mlapo": encode(self.enable_mlapo),
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_prefill_mc2": encode(self.enable_prefill_mc2),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "enable_sfa_dcp_sharded_indexer": encode(self.enable_sfa_dcp_sharded_indexer),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "enable_weight_nz_layout": encode(self.enable_weight_nz_layout),
            "enforce_eager": encode(self.enforce_eager),
            "enforce_eager_draft": encode(self.enforce_eager_draft),
            "engram_cpu_offload": encode(self.engram_cpu_offload),
            "exclude_optimizations": encode(self.exclude_optimizations),
            "force_eplb_transport": encode(self.force_eplb_transport),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "grouped_gemm_bf16_nd": encode(self.grouped_gemm_bf16_nd),
            "hccl_op_expansion_mode": encode(self.hccl_op_expansion_mode),
            "include_proposed_pr": encode(self.include_proposed_pr),
            "index_kernel_block_size": encode(self.index_kernel_block_size),
            "indexer_kv_dtype": encode(self.indexer_kv_dtype),
            "indexer_kv_dtype_explicit": encode(self.indexer_kv_dtype_explicit),
            "installed_providers": encode(self.installed_providers),
            "installed_providers_declared": encode(self.installed_providers_declared),
            "is_strided_kv_cache": encode(self.is_strided_kv_cache),
            "kv_block_size": encode(self.kv_block_size),
            "kv_cache_dtype": encode(self.kv_cache_dtype),
            "kv_cache_dtype_explicit": encode(self.kv_cache_dtype_explicit),
            "kv_transfer_config": encode(self.kv_transfer_config),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
            "max_num_batched_tokens": encode(self.max_num_batched_tokens),
            "max_num_seqs": encode(self.max_num_seqs),
            "mix_placement": encode(self.mix_placement),
            "moe_comm_mode": encode(self.moe_comm_mode),
            "mtp_acceptance_length": encode(self.mtp_acceptance_length),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "optimization_mode": encode(self.optimization_mode),
            "optimizations": encode(self.optimizations),
            "pd_kv_transfer": encode(self.pd_kv_transfer),
            "pd_kv_transfer_mode": encode(self.pd_kv_transfer_mode),
            "pd_kv_transport": encode(self.pd_kv_transport),
            "phase": encode(self.phase),
            "pp_layer_partition": encode(self.pp_layer_partition),
            "prompt_tokens": encode(self.prompt_tokens),
            "recover_ssm": encode(self.recover_ssm),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "sp": encode(self.sp),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "spec_method": encode(self.spec_method),
            "speculative_k": encode(self.speculative_k),
            "stack_extra_config": encode(self.stack_extra_config),
            "stack_revision": encode(self.stack_revision),
            "stack_version": encode(self.stack_version),
            "target_quant_projection": encode(self.target_quant_projection),
            "unmapped_legacy_notes": encode(self.unmapped_legacy_notes),
            "use_replayssm": encode(self.use_replayssm),
        }

    def to_adapter_mapping(self) -> JsonObject:
        """Project closed typed options into the adapter wire mapping."""
        out: JsonObject = {}
        _project_spine_core_options(self, out)
        _project_spine_runtime_flags(self, out)
        _project_spine_nested_options(self, out)
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> SpineRequestedOptions:
        return _parse_spine_requested_options(raw)


def _project_spine_core_options(opts: SpineRequestedOptions, out: JsonObject) -> None:
    for key, text in (
        ("stack_version", opts.stack_version),
        ("stack_revision", opts.stack_revision),
        ("optimization_mode", opts.optimization_mode),
        ("phase", opts.phase),
        ("target_quant_projection", opts.target_quant_projection),
        ("spec_method", opts.spec_method),
        ("kv_cache_dtype", opts.kv_cache_dtype),
        ("indexer_kv_dtype", opts.indexer_kv_dtype),
        ("mamba_cache_mode", opts.mamba_cache_mode),
        ("cudagraph_mode", opts.cudagraph_mode),
        ("graph_capture_mode", opts.graph_capture_mode),
        ("force_eplb_transport", opts.force_eplb_transport),
        ("moe_comm_mode", opts.moe_comm_mode),
        ("hccl_op_expansion_mode", opts.hccl_op_expansion_mode),
        ("pd_kv_transfer_mode", opts.pd_kv_transfer_mode),
        ("pd_kv_transport", opts.pd_kv_transport),
    ):
        if text:
            out[key] = text
    if opts.installed_providers.present:
        out["installed_providers"] = list(opts.installed_providers.value)
    if opts.installed_providers_declared.present:
        out["installed_providers_declared"] = opts.installed_providers_declared.value
    if opts.config_package_evidence:
        out["config_package_evidence"] = {
            entry.package_name: entry.present for entry in opts.config_package_evidence
        }
    if opts.optimizations:
        out["optimizations"] = list(opts.optimizations)
    if opts.exclude_optimizations:
        out["exclude_optimizations"] = list(opts.exclude_optimizations)
    for key, int_slot in (
        ("max_num_seqs", opts.max_num_seqs),
        ("max_num_batched_tokens", opts.max_num_batched_tokens),
        ("kv_block_size", opts.kv_block_size),
        ("prompt_tokens", opts.prompt_tokens),
        ("draft_max_model_len", opts.draft_max_model_len),
        ("num_speculative_tokens", opts.num_speculative_tokens),
        ("speculative_k", opts.speculative_k),
        ("enable_fused_mc2", opts.enable_fused_mc2),
        ("index_kernel_block_size", opts.index_kernel_block_size),
    ):
        if int_slot.present:
            out[key] = int_slot.value
    if opts.pp_layer_partition.present:
        out["pp_layer_partition"] = list(opts.pp_layer_partition.value)
    if opts.cudagraph_capture_sizes.present:
        out["cudagraph_capture_sizes"] = list(opts.cudagraph_capture_sizes.value)
    if opts.mtp_acceptance_length.present:
        out["mtp_acceptance_length"] = opts.mtp_acceptance_length.value


def _project_spine_runtime_flags(opts: SpineRequestedOptions, out: JsonObject) -> None:
    for key, flag_slot in (
        ("sp", opts.sp),
        ("dcp_q_replicate", opts.dcp_q_replicate),
        ("enable_pcp_o_proj_weight_sharding", opts.enable_pcp_o_proj_weight_sharding),
        ("enable_sfa_dcp_sharded_indexer", opts.enable_sfa_dcp_sharded_indexer),
        ("kv_cache_dtype_explicit", opts.kv_cache_dtype_explicit),
        ("indexer_kv_dtype_explicit", opts.indexer_kv_dtype_explicit),
        ("enforce_eager", opts.enforce_eager),
        ("enable_torch_compile", opts.enable_torch_compile),
        ("enable_npugraph_ex", opts.enable_npugraph_ex),
        ("enable_chunked_prefill", opts.enable_chunked_prefill),
        ("chunked_prefill", opts.chunked_prefill),
        ("async_scheduling", opts.async_scheduling),
        ("draft_enforce_eager", opts.draft_enforce_eager),
        ("enforce_eager_draft", opts.enforce_eager_draft),
        ("use_replayssm", opts.use_replayssm),
        ("recover_ssm", opts.recover_ssm),
        ("enable_prefix_caching", opts.enable_prefix_caching),
        ("enable_flashcomm1", opts.enable_flashcomm1),
        ("enable_prefill_mc2", opts.enable_prefill_mc2),
        ("enable_shared_expert_dp", opts.enable_shared_expert_dp),
        ("enable_force_eplb", opts.enable_force_eplb),
        ("enable_mlapo", opts.enable_mlapo),
        ("mix_placement", opts.mix_placement),
        ("multistream_overlap_shared_expert", opts.multistream_overlap_shared_expert),
        ("engram_cpu_offload", opts.engram_cpu_offload),
        ("enable_super_kernel", opts.enable_super_kernel),
        ("enable_weight_nz_layout", opts.enable_weight_nz_layout),
        ("include_proposed_pr", opts.include_proposed_pr),
        ("is_strided_kv_cache", opts.is_strided_kv_cache),
        ("grouped_gemm_bf16_nd", opts.grouped_gemm_bf16_nd),
    ):
        if flag_slot.present:
            out[key] = flag_slot.value


def _project_spine_nested_options(opts: SpineRequestedOptions, out: JsonObject) -> None:
    if opts.scoped_tp_config.present:
        out["scoped_tp_config"] = opts.scoped_tp_config.value.to_scoped_tp_dict()
    if opts.kv_transfer_config.present:
        out["kv_transfer_config"] = opts.kv_transfer_config.value.to_wire_dict()
    if opts.pd_kv_transfer.present:
        out["pd_kv_transfer"] = opts.pd_kv_transfer.value.to_wire_dict()
    if opts.sparse_kv_offload.present:
        out["sparse_kv_offload"] = opts.sparse_kv_offload.value.to_wire_value()
    if opts.diffusion_options.present:
        out["diffusion_options"] = opts.diffusion_options.value.to_wire_dict()
    if opts.stack_extra_config.present:
        out["stack_extra_config"] = opts.stack_extra_config.value.to_wire_dict()


def _parse_spine_nested_groups(
    raw: Mapping[str, JsonValue],
) -> tuple[
    Slot[ScopedTpOverride],
    Slot[KvTransferConfigOption],
    Slot[PdKvTransferOptions],
    Slot[SparseKvOffloadOptions],
    Slot[DiffusionRequestedOptions],
    Slot[StackExtraOptions],
    OpaqueProvenance,
]:
    scoped_raw = _opt_val(raw, "scoped_tp_config")
    kv_xfer_raw = _opt_val(raw, "kv_transfer_config")
    pd_raw = _opt_val(raw, "pd_kv_transfer")
    diff_raw = _opt_val(raw, "diffusion_options")
    extra_raw = _opt_val(raw, "stack_extra_config")
    notes = (
        _provenance_from_wire(raw["unmapped_legacy_notes"])
        if "unmapped_legacy_notes" in raw else EMPTY_PROVENANCE
    )
    unmapped_pairs: list[tuple[str, str]] = []
    for key in sorted(raw):
        if key not in SPINE_REQUESTED_OPTION_KEYS:
            val = raw[key]
            if not is_wire_null(val):
                unmapped_pairs.append((key, val if isinstance(val, str) else repr(project_json(val))))
    if unmapped_pairs:
        notes = notes.merged(OpaqueProvenance.from_pairs(unmapped_pairs))
    return (
        Slot.of(ScopedTpOverride.from_mapping(scoped_raw)) if isinstance(scoped_raw, Mapping) else EMPTY_SLOT,
        Slot.of(KvTransferConfigOption.from_mapping(kv_xfer_raw)) if isinstance(kv_xfer_raw, Mapping) else EMPTY_SLOT,
        Slot.of(PdKvTransferOptions.from_mapping(pd_raw)) if isinstance(pd_raw, Mapping) else EMPTY_SLOT,
        SparseKvOffloadOptions.from_wire(raw["sparse_kv_offload"]) if "sparse_kv_offload" in raw else EMPTY_SLOT,
        Slot.of(DiffusionRequestedOptions.from_mapping(diff_raw)) if isinstance(diff_raw, Mapping) else EMPTY_SLOT,
        Slot.of(StackExtraOptions.from_mapping(extra_raw)) if isinstance(extra_raw, Mapping) else EMPTY_SLOT,
        notes,
    )


def _opt_str(raw: Mapping[str, JsonValue], key: str) -> str:
    return _env_str(raw[key]) if key in raw else ""


def _opt_sbool(raw: Mapping[str, JsonValue], key: str) -> Slot[bool]:
    return _env_slot_bool(raw[key]) if key in raw else EMPTY_SLOT


def _opt_sint(raw: Mapping[str, JsonValue], key: str) -> Slot[int]:
    return _env_slot_int(raw[key]) if key in raw else EMPTY_SLOT


def _opt_sfloat(raw: Mapping[str, JsonValue], key: str) -> Slot[float]:
    return _env_slot_float(raw[key]) if key in raw else EMPTY_SLOT


def _parse_spine_requested_options(raw: Mapping[str, JsonValue]) -> SpineRequestedOptions:
    prov_raw = _opt_val(raw, "installed_providers")
    pp_raw = _opt_val(raw, "pp_layer_partition")
    cg_raw = _opt_val(raw, "cudagraph_capture_sizes")
    (
        scoped_tp, kv_xfer, pd_xfer, sparse_offload, diff_opts, add_cfg, notes,
    ) = _parse_spine_nested_groups(raw)
    return SpineRequestedOptions(
        stack_version=_opt_str(raw, "stack_version"),
        stack_revision=_opt_str(raw, "stack_revision"),
        installed_providers=Slot.of(_env_str_tuple(prov_raw)) if isinstance(prov_raw, (list, tuple)) else EMPTY_SLOT,
        installed_providers_declared=_opt_sbool(raw, "installed_providers_declared"),
        config_package_evidence=(
            _parse_config_package_evidence(raw["config_package_evidence"])
            if "config_package_evidence" in raw else ()
        ),
        optimization_mode=_opt_str(raw, "optimization_mode"),
        phase=_opt_str(raw, "phase"),
        target_quant_projection=_opt_str(raw, "target_quant_projection"),
        optimizations=_env_str_tuple(raw["optimizations"]) if "optimizations" in raw else (),
        exclude_optimizations=_env_str_tuple(raw["exclude_optimizations"]) if "exclude_optimizations" in raw else (),
        max_num_seqs=_opt_sint(raw, "max_num_seqs"),
        max_num_batched_tokens=_opt_sint(raw, "max_num_batched_tokens"),
        kv_block_size=_opt_sint(raw, "kv_block_size"),
        prompt_tokens=_opt_sint(raw, "prompt_tokens"),
        pp_layer_partition=Slot.of(_env_int_tuple(pp_raw)) if isinstance(pp_raw, (list, tuple)) else EMPTY_SLOT,
        draft_max_model_len=_opt_sint(raw, "draft_max_model_len"),
        sp=_opt_sbool(raw, "sp"),
        dcp_q_replicate=_opt_sbool(raw, "dcp_q_replicate"),
        enable_pcp_o_proj_weight_sharding=_opt_sbool(raw, "enable_pcp_o_proj_weight_sharding"),
        enable_sfa_dcp_sharded_indexer=_opt_sbool(raw, "enable_sfa_dcp_sharded_indexer"),
        scoped_tp_config=scoped_tp,
        num_speculative_tokens=_opt_sint(raw, "num_speculative_tokens"),
        speculative_k=_opt_sint(raw, "speculative_k"),
        spec_method=_opt_str(raw, "spec_method"),
        mtp_acceptance_length=_opt_sfloat(raw, "mtp_acceptance_length"),
        kv_cache_dtype=_opt_str(raw, "kv_cache_dtype"),
        kv_cache_dtype_explicit=_opt_sbool(raw, "kv_cache_dtype_explicit"),
        indexer_kv_dtype=_opt_str(raw, "indexer_kv_dtype"),
        indexer_kv_dtype_explicit=_opt_sbool(raw, "indexer_kv_dtype_explicit"),
        mamba_cache_mode=_opt_str(raw, "mamba_cache_mode"),
        kv_transfer_config=kv_xfer,
        cudagraph_mode=_opt_str(raw, "cudagraph_mode"),
        cudagraph_capture_sizes=(
            Slot.of(_env_int_tuple(cg_raw)) if isinstance(cg_raw, (list, tuple)) else EMPTY_SLOT
        ),
        graph_capture_mode=_opt_str(raw, "graph_capture_mode"),
        enforce_eager=_opt_sbool(raw, "enforce_eager"),
        enable_torch_compile=_opt_sbool(raw, "enable_torch_compile"),
        enable_npugraph_ex=_opt_sbool(raw, "enable_npugraph_ex"),
        enable_chunked_prefill=_opt_sbool(raw, "enable_chunked_prefill"),
        chunked_prefill=_opt_sbool(raw, "chunked_prefill"),
        async_scheduling=_opt_sbool(raw, "async_scheduling"),
        draft_enforce_eager=_opt_sbool(raw, "draft_enforce_eager"),
        enforce_eager_draft=_opt_sbool(raw, "enforce_eager_draft"),
        use_replayssm=_opt_sbool(raw, "use_replayssm"),
        recover_ssm=_opt_sbool(raw, "recover_ssm"),
        enable_prefix_caching=_opt_sbool(raw, "enable_prefix_caching"),
        enable_flashcomm1=_opt_sbool(raw, "enable_flashcomm1"),
        enable_prefill_mc2=_opt_sbool(raw, "enable_prefill_mc2"),
        enable_shared_expert_dp=_opt_sbool(raw, "enable_shared_expert_dp"),
        enable_force_eplb=_opt_sbool(raw, "enable_force_eplb"),
        force_eplb_transport=_opt_str(raw, "force_eplb_transport"),
        enable_mlapo=_opt_sbool(raw, "enable_mlapo"),
        mix_placement=_opt_sbool(raw, "mix_placement"),
        moe_comm_mode=_opt_str(raw, "moe_comm_mode"),
        enable_fused_mc2=_opt_sint(raw, "enable_fused_mc2"),
        multistream_overlap_shared_expert=_opt_sbool(raw, "multistream_overlap_shared_expert"),
        engram_cpu_offload=_opt_sbool(raw, "engram_cpu_offload"),
        enable_super_kernel=_opt_sbool(raw, "enable_super_kernel"),
        enable_weight_nz_layout=_opt_sbool(raw, "enable_weight_nz_layout"),
        include_proposed_pr=_opt_sbool(raw, "include_proposed_pr"),
        is_strided_kv_cache=_opt_sbool(raw, "is_strided_kv_cache"),
        grouped_gemm_bf16_nd=_opt_sbool(raw, "grouped_gemm_bf16_nd"),
        index_kernel_block_size=_opt_sint(raw, "index_kernel_block_size"),
        hccl_op_expansion_mode=_opt_str(raw, "hccl_op_expansion_mode"),
        pd_kv_transfer=pd_xfer,
        pd_kv_transfer_mode=_opt_str(raw, "pd_kv_transfer_mode"),
        pd_kv_transport=_opt_str(raw, "pd_kv_transport"),
        sparse_kv_offload=sparse_offload,
        diffusion_options=diff_opts,
        stack_extra_config=add_cfg,
        unmapped_legacy_notes=notes,
    )


def _is_checkpoint_format(value: JsonValue) -> TypeGuard[CheckpointFormat]:
    return isinstance(value, str) and value in CHECKPOINT_FORMATS


def _is_checkpoint_origin(value: JsonValue) -> TypeGuard[CheckpointOrigin]:
    return isinstance(value, str) and value in CHECKPOINT_ORIGINS


def _is_model_scope(value: JsonValue) -> TypeGuard[ModelScope]:
    return isinstance(value, str) and value in MODEL_SCOPES


def _is_cache_origin(value: JsonValue) -> TypeGuard[CacheQuantProvenance]:
    return isinstance(value, str) and value in CACHE_QUANT_PROVENANCES


def _is_cache_scope(value: JsonValue) -> TypeGuard[CacheQuantScope]:
    return isinstance(value, str) and value in CACHE_QUANT_SCOPES


def _checkpoint_map_from_wire(raw: Mapping[str, JsonValue]) -> Slot[CheckpointQuantMap]:
    prov_val = _opt_val(raw, "provenance")
    if not isinstance(prov_val, Mapping):
        return EMPTY_SLOT
    source_format = _opt_val(prov_val, "source_format")
    origin_val = _opt_val(prov_val, "origin")
    origin: JsonValue = origin_val if not is_wire_null(origin_val) else "verified_checkpoint_descriptor"
    if not _is_checkpoint_format(source_format) or not _is_checkpoint_origin(origin):
        return EMPTY_SLOT
    prov = CheckpointProvenance(
        checkpoint_id=_env_str(prov_val["checkpoint_id"]) if "checkpoint_id" in prov_val else "",
        source_format=source_format,
        origin=origin,
        descriptor_path=_env_str(prov_val["descriptor_path"]) if "descriptor_path" in prov_val else "",
        source_sha256=_env_str(prov_val["source_sha256"]) if "source_sha256" in prov_val else "",
        source_revision=_env_str(prov_val["source_revision"]) if "source_revision" in prov_val else "",
    )
    rules: list[TensorQuantRule] = []
    if "rules" in raw and isinstance(raw["rules"], list):
        for entry in raw["rules"]:
            if not isinstance(entry, Mapping):
                continue
            presence_slot: Slot[TensorPresenceDomain] = EMPTY_SLOT
            if "presence" in entry and isinstance(entry["presence"], Mapping):
                pm = entry["presence"]
                pscope = _opt_val(pm, "scope")
                if _is_model_scope(pscope):
                    presence_slot = Slot.of(TensorPresenceDomain(
                        scope=pscope,
                        layer_indices=_env_int_tuple(pm["layer_indices"]) if "layer_indices" in pm else (),
                        expert_indices=_env_int_tuple(pm["expert_indices"]) if "expert_indices" in pm else (),
                    ))
            sym_slot = _env_slot_bool(entry["symmetric"]) if "symmetric" in entry else EMPTY_SLOT
            rules.append(TensorQuantRule(
                pattern=_env_str(entry["pattern"]) if "pattern" in entry else "",
                raw_tag=_env_str(entry["raw_tag"]) if "raw_tag" in entry else "",
                presence=presence_slot,
                weight_dtype=_env_str(entry["weight_dtype"]) if "weight_dtype" in entry else "",
                activation_dtype=_env_str(entry["activation_dtype"]) if "activation_dtype" in entry else "",
                scale_dtype=_env_str(entry["scale_dtype"]) if "scale_dtype" in entry else "",
                group_size=_env_int_tuple(entry["group_size"]) if "group_size" in entry else (),
                symmetric=sym_slot,
            ))
    exceptions: list[LayerQuantException] = []
    if "layer_exceptions" in raw and isinstance(raw["layer_exceptions"], list):
        for entry in raw["layer_exceptions"]:
            if not isinstance(entry, Mapping):
                continue
            escope = _opt_val(entry, "scope")
            if not _is_model_scope(escope):
                continue
            exceptions.append(LayerQuantException(
                pattern=_env_str(entry["pattern"]) if "pattern" in entry else "",
                scope=escope,
                layer_indices=_env_int_tuple(entry["layer_indices"]) if "layer_indices" in entry else (),
                raw_tag=_env_str(entry["raw_tag"]) if "raw_tag" in entry else "",
                expert_indices=_env_int_tuple(entry["expert_indices"]) if "expert_indices" in entry else (),
            ))
    cache_rule = CacheQuantRule()
    if "cache_rule" in raw and isinstance(raw["cache_rule"], Mapping):
        cr = raw["cache_rule"]
        cprov_raw = _opt_val(cr, "provenance")
        cprov: JsonValue = cprov_raw if not is_wire_null(cprov_raw) else "native"
        cscope_raw = _opt_val(cr, "scope")
        cscope: JsonValue = cscope_raw if not is_wire_null(cscope_raw) else "target"
        if _is_cache_origin(cprov) and _is_cache_scope(cscope):

            def _pair_rows(field_key: str) -> tuple[tuple[int, str], ...]:
                raw_rows = _opt_val(cr, field_key)
                if not isinstance(raw_rows, list):
                    return ()
                out_pairs: list[tuple[int, str]] = []
                for row in raw_rows:
                    if (isinstance(row, list) and len(row) == 2
                            and isinstance(row[0], int) and not isinstance(row[0], bool)
                            and isinstance(row[1], str)):
                        out_pairs.append((row[0], row[1]))
                return tuple(out_pairs)

            cache_rule = CacheQuantRule(
                kv_tag=_env_str(cr["kv_tag"]) if "kv_tag" in cr else "",
                index_tag=_env_str(cr["index_tag"]) if "index_tag" in cr else "",
                kv_scale_dtype=_env_str(cr["kv_scale_dtype"]) if "kv_scale_dtype" in cr else "",
                index_scale_dtype=_env_str(cr["index_scale_dtype"]) if "index_scale_dtype" in cr else "",
                kv_offset_dtype=_env_str(cr["kv_offset_dtype"]) if "kv_offset_dtype" in cr else "",
                layer_scoped_kv=_pair_rows("layer_scoped_kv"),
                layer_scoped_index=_pair_rows("layer_scoped_index"),
                provenance=cprov,
                scope=cscope,
                draft_layer_scoped_kv=_pair_rows("draft_layer_scoped_kv"),
                draft_layer_scoped_index=_pair_rows("draft_layer_scoped_index"),
            )
    hf_pairs: list[tuple[str, JsonValue]] = []
    hf_raw = _opt_val(raw, "hf_quant_config")
    if isinstance(hf_raw, list):
        for row in hf_raw:
            if isinstance(row, list) and len(row) == 2 and isinstance(row[0], str):
                hf_pairs.append((row[0], row[1]))
    frozen_hf = tuple((k, freeze_json_pairs(v)) for k, v in hf_pairs)
    return Slot.of(CheckpointQuantMap(
        provenance=prov,
        native_float_dtype=_env_str(raw["native_float_dtype"]) if "native_float_dtype" in raw else "",
        model_quant_type=_env_str(raw["model_quant_type"]) if "model_quant_type" in raw else "",
        rules=tuple(rules),
        layer_exceptions=tuple(exceptions),
        auxiliary_buffers=_env_str_tuple(raw["auxiliary_buffers"]) if "auxiliary_buffers" in raw else (),
        hf_quant_config=frozen_hf,
        ignored_modules=_env_str_tuple(raw["ignored_modules"]) if "ignored_modules" in raw else (),
        cache_rule=cache_rule,
    ))


@dataclass(frozen=True, slots=True)
class SingleSpineContractReceipt:
    """Typed single-spine composition summary and stateless contract rehydration inputs."""

    stack_id: str = ""
    stack_track: str = ""
    workload_domain: str = ""
    work_unit_kind: str = ""
    deployment_mode: str = ""
    deployment_mode_origin: str = ""
    checkpoint_id: str = ""
    checkpoint_digest: str = ""
    checkpoint_format: str = ""
    checkpoint_origin: str = ""
    quant_plan_digest: str = ""
    quant_provenance: str = ""
    kv_cache_abi_count: int = 0
    index_cache_abi_count: int = 0
    recurrent_state_abi_count: int = 0
    prepared_weights: tuple[str, ...] = ()
    packed_groups_count: int = 0
    lowering_plan_digest: str = ""
    allowed_rewrite_tracks: tuple[str, ...] = ()
    recipe_bindings_count: int = 0
    scenario_contract_digest: str = ""
    has_contract_inputs: bool = False
    checkpoint: Slot[CheckpointQuantMap] = EMPTY_SLOT
    checkpoint_ref: str = ""
    eff_role: str = ""
    eff_phase: str = ""
    norm_role: str = ""
    canonical_track: str = ""
    prompt_tokens: Slot[int] = EMPTY_SLOT
    concurrency: Slot[int] = EMPTY_SLOT
    mtp_tokens: int = 0
    require_scenario: bool = False
    speculative_policy_method: str = ""
    speculative_policy_tokens: int = 0
    requested_options: SpineRequestedOptions = field(default_factory=SpineRequestedOptions)
    field_origins: tuple[SpineFieldOriginEntry, ...] = ()

    def requested_options_dict(self) -> JsonObject:
        return self.requested_options.to_adapter_mapping()

    def field_origins_dict(self) -> dict[str, str]:
        return {entry.field_name: entry.origin for entry in self.field_origins}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allowed_rewrite_tracks": encode(self.allowed_rewrite_tracks),
            "canonical_track": encode(self.canonical_track),
            "checkpoint": encode(self.checkpoint),
            "checkpoint_digest": encode(self.checkpoint_digest),
            "checkpoint_format": encode(self.checkpoint_format),
            "checkpoint_id": encode(self.checkpoint_id),
            "checkpoint_origin": encode(self.checkpoint_origin),
            "checkpoint_ref": encode(self.checkpoint_ref),
            "concurrency": encode(self.concurrency),
            "deployment_mode": encode(self.deployment_mode),
            "deployment_mode_origin": encode(self.deployment_mode_origin),
            "eff_phase": encode(self.eff_phase),
            "eff_role": encode(self.eff_role),
            "field_origins": encode(self.field_origins),
            "has_contract_inputs": encode(self.has_contract_inputs),
            "index_cache_abi_count": encode(self.index_cache_abi_count),
            "kv_cache_abi_count": encode(self.kv_cache_abi_count),
            "lowering_plan_digest": encode(self.lowering_plan_digest),
            "mtp_tokens": encode(self.mtp_tokens),
            "norm_role": encode(self.norm_role),
            "packed_groups_count": encode(self.packed_groups_count),
            "prepared_weights": encode(self.prepared_weights),
            "prompt_tokens": encode(self.prompt_tokens),
            "quant_plan_digest": encode(self.quant_plan_digest),
            "quant_provenance": encode(self.quant_provenance),
            "recipe_bindings_count": encode(self.recipe_bindings_count),
            "recurrent_state_abi_count": encode(self.recurrent_state_abi_count),
            "requested_options": encode(self.requested_options),
            "require_scenario": encode(self.require_scenario),
            "scenario_contract_digest": encode(self.scenario_contract_digest),
            "speculative_policy_method": encode(self.speculative_policy_method),
            "speculative_policy_tokens": encode(self.speculative_policy_tokens),
            "stack_id": encode(self.stack_id),
            "stack_track": encode(self.stack_track),
            "work_unit_kind": encode(self.work_unit_kind),
            "workload_domain": encode(self.workload_domain),
        }

    @classmethod
    def from_wire_spine_mapping(cls, raw: Mapping[str, JsonValue]) -> SingleSpineContractReceipt:
        """Parse wire ``single_spine`` ingress dict into a typed receipt."""
        has_inputs = "contract_inputs" in raw and isinstance(raw["contract_inputs"], Mapping)
        ckpt_slot: Slot[CheckpointQuantMap] = EMPTY_SLOT
        ckpt_ref = ""
        eff_role = ""
        eff_phase = ""
        norm_role = ""
        canonical_track = ""
        prompt_tokens: Slot[int] = EMPTY_SLOT
        concurrency: Slot[int] = EMPTY_SLOT
        mtp_tokens = 0
        require_scenario = False
        spec_pol_method = ""
        spec_pol_tokens = 0
        req_opts = SpineRequestedOptions()
        origins: tuple[SpineFieldOriginEntry, ...] = ()
        ckpt_digest = _env_str(raw["checkpoint_digest"]) if "checkpoint_digest" in raw else ""
        if "scenario_contract" in raw and isinstance(raw["scenario_contract"], Mapping):
            scen = raw["scenario_contract"]
            if "speculative_policy" in scen and isinstance(scen["speculative_policy"], Mapping):
                pol = scen["speculative_policy"]
                spec_pol_method = _env_str(pol["spec_method"]).strip().lower() if "spec_method" in pol else ""
                spec_pol_tokens = _env_int(pol["num_speculative_tokens"]) if "num_speculative_tokens" in pol else 0
        if has_inputs:
            inputs = raw["contract_inputs"]
            if isinstance(inputs, Mapping):
                eff_role = _env_str(inputs["eff_role"]) if "eff_role" in inputs else ""
                eff_phase = _env_str(inputs["eff_phase"]) if "eff_phase" in inputs else ""
                norm_role = _env_str(inputs["norm_role"]) if "norm_role" in inputs else ""
                canonical_track = _env_str(inputs["canonical_track"]) if "canonical_track" in inputs else ""
                prompt_tokens = _env_slot_int(inputs["prompt_tokens"]) if "prompt_tokens" in inputs else EMPTY_SLOT
                concurrency = _env_slot_int(inputs["concurrency"]) if "concurrency" in inputs else EMPTY_SLOT
                mtp_tokens = _env_int(inputs["mtp_tokens"]) if "mtp_tokens" in inputs else 0
                require_scenario = _env_bool(inputs["require_scenario"]) if "require_scenario" in inputs else False
                if "requested_options" in inputs and isinstance(inputs["requested_options"], Mapping):
                    req_opts = SpineRequestedOptions.from_mapping(inputs["requested_options"])
                if "field_origins" in inputs and isinstance(inputs["field_origins"], Mapping):
                    origins = tuple(
                        SpineFieldOriginEntry(field_name=k, origin=_env_str(inputs["field_origins"][k]))
                        for k in sorted(inputs["field_origins"])
                        if isinstance(k, str)
                    )
                if "checkpoint" in inputs and isinstance(inputs["checkpoint"], Mapping):
                    ckpt_enc = inputs["checkpoint"]
                    if "digest" in ckpt_enc and not ckpt_digest:
                        ckpt_digest = _env_str(ckpt_enc["digest"])
                    if "ref" in ckpt_enc and isinstance(ckpt_enc["ref"], str):
                        ckpt_ref = ckpt_enc["ref"]
                    elif "payload" in ckpt_enc and isinstance(ckpt_enc["payload"], Mapping):
                        ckpt_slot = _checkpoint_map_from_wire(ckpt_enc["payload"])
        return cls(
            stack_id=_env_str(raw["stack_id"]) if "stack_id" in raw else "",
            stack_track=_env_str(raw["stack_track"]) if "stack_track" in raw else "",
            workload_domain=_env_str(raw["workload_domain"]) if "workload_domain" in raw else "",
            work_unit_kind=_env_str(raw["work_unit_kind"]) if "work_unit_kind" in raw else "",
            deployment_mode=_env_str(raw["deployment_mode"]) if "deployment_mode" in raw else "",
            deployment_mode_origin=(
                _env_str(raw["deployment_mode_origin"]) if "deployment_mode_origin" in raw else ""
            ),
            checkpoint_id=_env_str(raw["checkpoint_id"]) if "checkpoint_id" in raw else "",
            checkpoint_digest=ckpt_digest,
            checkpoint_format=_env_str(raw["checkpoint_format"]) if "checkpoint_format" in raw else "",
            checkpoint_origin=_env_str(raw["checkpoint_origin"]) if "checkpoint_origin" in raw else "",
            quant_plan_digest=_env_str(raw["quant_plan_digest"]) if "quant_plan_digest" in raw else "",
            quant_provenance=_env_str(raw["quant_provenance"]) if "quant_provenance" in raw else "",
            kv_cache_abi_count=_env_int(raw["kv_cache_abi_count"]) if "kv_cache_abi_count" in raw else 0,
            index_cache_abi_count=_env_int(raw["index_cache_abi_count"]) if "index_cache_abi_count" in raw else 0,
            recurrent_state_abi_count=(
                _env_int(raw["recurrent_state_abi_count"]) if "recurrent_state_abi_count" in raw else 0
            ),
            prepared_weights=_env_str_tuple(raw["prepared_weights"]) if "prepared_weights" in raw else (),
            packed_groups_count=_env_int(raw["packed_groups_count"]) if "packed_groups_count" in raw else 0,
            lowering_plan_digest=_env_str(raw["lowering_plan_digest"]) if "lowering_plan_digest" in raw else "",
            allowed_rewrite_tracks=(
                _env_str_tuple(raw["allowed_rewrite_tracks"]) if "allowed_rewrite_tracks" in raw else ()
            ),
            recipe_bindings_count=_env_int(raw["recipe_bindings_count"]) if "recipe_bindings_count" in raw else 0,
            scenario_contract_digest=(
                _env_str(raw["scenario_contract_digest"]) if "scenario_contract_digest" in raw else ""
            ),
            has_contract_inputs=has_inputs,
            checkpoint=ckpt_slot,
            checkpoint_ref=ckpt_ref,
            eff_role=eff_role,
            eff_phase=eff_phase,
            norm_role=norm_role,
            canonical_track=canonical_track,
            prompt_tokens=prompt_tokens,
            concurrency=concurrency,
            mtp_tokens=mtp_tokens,
            require_scenario=require_scenario,
            speculative_policy_method=spec_pol_method,
            speculative_policy_tokens=spec_pol_tokens,
            requested_options=req_opts,
            field_origins=origins,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> SingleSpineContractReceipt:
        if "contract_inputs" in raw:
            return cls.from_wire_spine_mapping(raw)
        req_raw = _opt_val(raw, "requested_options")
        req_opts = (
            SpineRequestedOptions.from_mapping(req_raw)
            if isinstance(req_raw, Mapping) else SpineRequestedOptions()
        )
        origins: list[SpineFieldOriginEntry] = []
        if "field_origins" in raw and isinstance(raw["field_origins"], list):
            for entry in raw["field_origins"]:
                if isinstance(entry, Mapping) and "field_name" in entry:
                    origins.append(SpineFieldOriginEntry(
                        field_name=_env_str(entry["field_name"]),
                        origin=_env_str(entry["origin"]) if "origin" in entry else "",
                    ))
        ckpt_raw = _opt_val(raw, "checkpoint")
        ckpt_slot = _checkpoint_map_from_wire(ckpt_raw) if isinstance(ckpt_raw, Mapping) else EMPTY_SLOT
        return cls(
            stack_id=_env_str(raw["stack_id"]) if "stack_id" in raw else "",
            stack_track=_env_str(raw["stack_track"]) if "stack_track" in raw else "",
            workload_domain=_env_str(raw["workload_domain"]) if "workload_domain" in raw else "",
            work_unit_kind=_env_str(raw["work_unit_kind"]) if "work_unit_kind" in raw else "",
            deployment_mode=_env_str(raw["deployment_mode"]) if "deployment_mode" in raw else "",
            deployment_mode_origin=(
                _env_str(raw["deployment_mode_origin"]) if "deployment_mode_origin" in raw else ""
            ),
            checkpoint_id=_env_str(raw["checkpoint_id"]) if "checkpoint_id" in raw else "",
            checkpoint_digest=_env_str(raw["checkpoint_digest"]) if "checkpoint_digest" in raw else "",
            checkpoint_format=_env_str(raw["checkpoint_format"]) if "checkpoint_format" in raw else "",
            checkpoint_origin=_env_str(raw["checkpoint_origin"]) if "checkpoint_origin" in raw else "",
            quant_plan_digest=_env_str(raw["quant_plan_digest"]) if "quant_plan_digest" in raw else "",
            quant_provenance=_env_str(raw["quant_provenance"]) if "quant_provenance" in raw else "",
            kv_cache_abi_count=_env_int(raw["kv_cache_abi_count"]) if "kv_cache_abi_count" in raw else 0,
            index_cache_abi_count=_env_int(raw["index_cache_abi_count"]) if "index_cache_abi_count" in raw else 0,
            recurrent_state_abi_count=(
                _env_int(raw["recurrent_state_abi_count"]) if "recurrent_state_abi_count" in raw else 0
            ),
            prepared_weights=_env_str_tuple(raw["prepared_weights"]) if "prepared_weights" in raw else (),
            packed_groups_count=_env_int(raw["packed_groups_count"]) if "packed_groups_count" in raw else 0,
            lowering_plan_digest=_env_str(raw["lowering_plan_digest"]) if "lowering_plan_digest" in raw else "",
            allowed_rewrite_tracks=(
                _env_str_tuple(raw["allowed_rewrite_tracks"]) if "allowed_rewrite_tracks" in raw else ()
            ),
            recipe_bindings_count=_env_int(raw["recipe_bindings_count"]) if "recipe_bindings_count" in raw else 0,
            scenario_contract_digest=(
                _env_str(raw["scenario_contract_digest"]) if "scenario_contract_digest" in raw else ""
            ),
            has_contract_inputs=_env_bool(raw["has_contract_inputs"]) if "has_contract_inputs" in raw else False,
            checkpoint=ckpt_slot,
            checkpoint_ref=_env_str(raw["checkpoint_ref"]) if "checkpoint_ref" in raw else "",
            eff_role=_env_str(raw["eff_role"]) if "eff_role" in raw else "",
            eff_phase=_env_str(raw["eff_phase"]) if "eff_phase" in raw else "",
            norm_role=_env_str(raw["norm_role"]) if "norm_role" in raw else "",
            canonical_track=_env_str(raw["canonical_track"]) if "canonical_track" in raw else "",
            prompt_tokens=_env_slot_int(raw["prompt_tokens"]) if "prompt_tokens" in raw else EMPTY_SLOT,
            concurrency=_env_slot_int(raw["concurrency"]) if "concurrency" in raw else EMPTY_SLOT,
            mtp_tokens=_env_int(raw["mtp_tokens"]) if "mtp_tokens" in raw else 0,
            require_scenario=_env_bool(raw["require_scenario"]) if "require_scenario" in raw else False,
            speculative_policy_method=(
                _env_str(raw["speculative_policy_method"]) if "speculative_policy_method" in raw else ""
            ),
            speculative_policy_tokens=(
                _env_int(raw["speculative_policy_tokens"]) if "speculative_policy_tokens" in raw else 0
            ),
            requested_options=req_opts,
            field_origins=tuple(origins),
        )


def _hccl_buffer_mib(raw: JsonValue, label: str) -> int:
    if isinstance(raw, str) and raw.isascii() and raw.isdecimal():
        raw = int(raw)
    if type(raw) is not int or raw <= 0:
        raise ModelingError(f"runtime_env_integer_must_be_positive:{label}")
    return raw


def _environment_from_mapping(raw: Mapping[str, JsonValue]) -> RuntimeEnvironmentDeclaration:
    packages = ProviderPackageDeclaration()
    if "packages" in raw and isinstance(raw["packages"], Mapping):
        pkg_raw = raw["packages"]
        ev_rows: list[tuple[str, bool]] = []
        if "provider_evidence" in pkg_raw and isinstance(pkg_raw["provider_evidence"], (list, tuple)):
            for row in pkg_raw["provider_evidence"]:
                if isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], str) and isinstance(row[1], bool):
                    ev_rows.append((row[0], row[1]))
        packages = ProviderPackageDeclaration(
            installed_providers=_env_str_tuple(pkg_raw["installed_providers"]) if "installed_providers" in pkg_raw else (),
            installed_providers_declared=(
                _env_bool(pkg_raw["installed_providers_declared"]) if "installed_providers_declared" in pkg_raw else False
            ),
            provider_evidence=tuple(ev_rows),
        )
    overrides: list[tuple[str, str]] = []
    if "hccl_algo_overrides" in raw and isinstance(raw["hccl_algo_overrides"], (list, tuple)):
        for row in raw["hccl_algo_overrides"]:
            if isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], str) and isinstance(row[1], str):
                overrides.append((row[0], row[1]))
    algos_raw = _opt_val(raw, "hccl_algorithms")
    declared = _opt_val(
        raw, "configured_hccl_buffsize_mib" if "configured_hccl_buffsize_mib" in raw else "hccl_buffsize_mib",
    )
    configured = EMPTY_SLOT if is_wire_null(declared) else Slot.of(_hccl_buffer_mib(declared, "HCCL_BUFFSIZE"))
    effective = (
        _hccl_buffer_mib(raw["hccl_buffsize_mib"], "HCCL_BUFFSIZE") if "hccl_buffsize_mib" in raw
        else configured.value_or(DEFAULT_HCCL_BUFFSIZE_MIB)
    )
    if configured.present and effective != configured.value:
        raise ModelingError("runtime_environment_hccl_buffer_mismatch")
    ep = _opt_val(raw, "hccl_buffsize_ep_mib")
    return RuntimeEnvironmentDeclaration(
        expansion_mode=_env_str(raw["expansion_mode"]) if "expansion_mode" in raw else "",
        stack_expansion_mode=_env_str(raw["stack_expansion_mode"]) if "stack_expansion_mode" in raw else "",
        task_queue_level=_env_int(raw["task_queue_level"]) if "task_queue_level" in raw else 2,
        hccl_buffsize_mib=effective,
        hccl_buffsize_ep_mib=EMPTY_SLOT if is_wire_null(ep) else Slot.of(_hccl_buffer_mib(ep, "HCCL_BUFFSIZE_EP")),
        hccl_intra_roce_enable=_env_bool(raw["hccl_intra_roce_enable"]) if "hccl_intra_roce_enable" in raw else False,
        hccl_intra_pcie_enable=_env_bool(raw["hccl_intra_pcie_enable"]) if "hccl_intra_pcie_enable" in raw else False,
        hccl_algorithms=Slot.of(algos_raw) if isinstance(algos_raw, str) else EMPTY_SLOT,
        hccl_algo_overrides=tuple(overrides),
        allocator_settings=_env_str(raw["allocator_settings"]) if "allocator_settings" in raw else "",
        cann_version=_env_str(raw["cann_version"]) if "cann_version" in raw else "9.3",
        packages=packages,
        configured_hccl_buffsize_mib=configured,
    )


_ENV_META_KEYS = frozenset({
    "va_env", "env_vars", "runtime_env",
    *PROVIDER_DECLARATION_FIELDS,
    "HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode",
    "TASK_QUEUE_ENABLE", "task_queue_level",
    "HCCL_BUFFSIZE", "hccl_buffsize_mib",
    "HCCL_BUFFSIZE_EP", "hccl_buffsize_ep_mib",
    "HCCL_INTRA_ROCE_ENABLE", "hccl_intra_roce_enable",
    "HCCL_INTRA_PCIE_ENABLE", "hccl_intra_pcie_enable",
    "HCCL_ALGO", "hccl_algo_overrides",
    "PYTORCH_NPU_ALLOC_CONF", "cann_version",
})
_STACK_CONTEXT_META_KEYS = frozenset({
    "stack_id", "feature_track", "stack_track", "deployment_role", "deployment_mode",
    "target_arch", "soc_arch", "arch_family", "device_arch", "hardware_sku", "sku_id",
    "raw_eager", "captured_execution_mode", "model_runner_v2", "va_recommended",
    "va_recommended_mtp_proposal_tokens", "va_profile", "optimization_mode",
    "scenario_declared", "language_model_only", "legacy_service_regime_diagnostics",
    "feature_track_report", "abi_track_spec", "abi_pr_track", "abi_manifest_bindings",
})
_ADMISSION_META_KEYS = frozenset({
    "stage_e_admission_mode", "admission_mode", "provenance_tier",
    "production_prediction", "diagnostic_mode", "diagnostic_gaps",
    "model_checkpoint_fingerprint", "effective_quant_class",
})
_SPECULATIVE_META_KEYS = frozenset({
    "spec_method", "draft_mode", "num_speculative_tokens", "spec_tokens",
    "draft_proposal_tokens", "draft_accept_tokens", "speculative_draft_tensor_parallel_size", "draft_tp",
    "draft_max_model_len", "draft_enforce_eager", "allow_synthetic_gqa_draft",
    "draft_capture_bucket", "multi_module_mtp_n_predict",
    "num_speculative_state_blocks", "num_prefill_checkpoint_blocks",
    "mamba_cache_mode", "mamba_cache_dtype", "mamba_ssm_cache_dtype", "record_stride",
    "speculative_kv_dtype", "draft_model_name", "draft_model_key",
    "draft_quantization", "draft_sample_method", "draft_activation_dtype", "draft_weight_dtype",
    "latent_moe_dspark_c8_mla", "mtp_propose_kv_dtype", "mtp_draft_decode_mode",
    "wy_cube_speculative_verify", "async_recover_ssm_commit", "recover_ssm_readiness",
    "dspark_overrides", "speculative_contract", "speculative_config",
    "speculative", "speculative_policy",
})
_SHARDING_META_KEYS = frozenset({
    "o_proj_tensor_parallel_size", "mlp_tensor_parallel_size",
    "lmhead_tensor_parallel_size", "embed_tensor_parallel_size", "embedding_tensor_parallel_size",
    "scoped_tp_config",
    "draft_tp_overrides", "enable_flashcomm1", "sp", "sp_scope",
    "force_eplb_mode", "force_eplb_transport", "enable_ep_alltoall", "ep_ranks_per_node",
    "kda_parallel_axis", "kda_pcp_head_sharding", "all2all_backend",
    "moe_comm_mode", "moe_dynamic_comm_enabled", "moe_dynamic_default_max_seqs",
    "quantized_allreduce", "quantized_all_reduce_config", "shipping_collective_policy",
    "enable_shared_expert_dp", "enable_multistream_moe", "multistream_overlap_gate",
    "cp_kv_cache_interleave_size", "enable_sfa_dcp_sharded_indexer",
    "dcp_indexer_sharded", "dcp_q_replicate", "enable_dcp_q_replicate",
    "universal_dcp_query_gather", "mm_encoder_tp_mode",
    "enable_pcp_o_proj_weight_sharding", "parallel_sharding",
    "dcp_sparse_imbalance", "sfa_dcp_imbalance",
    "pcp_w8a8_quantized_allgather", "enable_pcp_w8a8_allgather",
    "sfa_dcp_force_tmajor_restore", "moe_dispatch_quantization",
    "eplb_peak_to_avg", "ep_overlap_ratio", "enable_group_send",
    "shared_expert_layout", "shared_expert_parallel_mode",
    "moe_grouped_gemm_rows", "moe_mega_moe_supported",
    "stack_extra_config",
})
_EXECUTION_META_KEYS = frozenset({
    "execution_policy", "recipe_binding_origins", "automatic_lowerings",
    "operator_selection_summary", "index_cache_page_geometry", "lora",
    "vision_accounting", "pd_pool_summary", "kv_cache_dtype",
    "gbsa_cache_layout", "cache_allocator", "kv_pool_storage",
    "kv_cache_memory_bytes", "num_gpu_blocks_override", "handoff_tpot_ms",
    "startup_memory_profile", "offload", "offload_policy",
    "enable_prefix_caching", "enable_weight_nz", "enable_shared_expert_nz",
    "enable_mlapo", "mlapo", "stack_extra_config",
    "is_strided_kv_cache", "kv_transfer_config", "analytical_implementations",
    "enable_eplb", "redundant_experts_per_rank", "sparse_kv_offload",
    "sparse_kv_offload_base_page_groups", "attnres_shipping_arch",
    "rank_token_owners", "token_owner_partition",
    "multistream_dsv4_dsa_overlap", "resource_fusion", "fuse_muls_add",
    "collective_readiness", "collective_participant_profile",
})
_MEDIA_ENGRAM_META_KEYS = frozenset({
    "request_media_grids", "request_media_tokens", "media_tokens_by_request",
    "engram_host_hit_rate", "engram_prefetch_overlap",
})
_SPINE_META_KEYS = frozenset({"single_spine"})
_PROFILER_PROV_META_KEYS = frozenset({
    "profiler_provenance",
    "observed_profile",
    "profile_step",
    "bridge_summary",
    "capture_model_config",
    "trace_geometry",
    "workload_timing",
    "execution_mode",
    "graph_capture_gap",
})
_TYPED_RUNTIME_SECTIONS = frozenset({
    "environment", "stack_context", "admission", "speculative_input",
    "sharding_overrides", "execution_overrides", "media_engram",
    "spine_contract", "profiler_provenance",
})


def _resolve_environment_from_metadata(
    entries: tuple[tuple[str, JsonValue], ...],
) -> RuntimeEnvironmentDeclaration:
    stack = _environment_pairs(_meta_entry(entries, "va_env").value_or(JsonNull.NULL), "va_env")
    env_vars = _environment_pairs(_meta_entry(entries, "env_vars").value_or(JsonNull.NULL), "env_vars")
    runtime_env = _environment_pairs(
        _meta_entry(entries, "runtime_env").value_or(JsonNull.NULL), "runtime_env",
    )
    provider_metadata: JsonObject = {
        key: declaration.value for key in PROVIDER_DECLARATION_FIELDS
        if (declaration := _meta_entry(entries, key)).present
    }
    providers = ProviderPackageDeclaration.from_layers(stack, provider_metadata, env_vars, runtime_env)
    overrides = (*entries, *env_vars.items(), *runtime_env.items())

    def effective(name: str) -> JsonValue:
        found = _meta_entry(overrides, name)
        if found.present:
            return found.value
        if name in stack:
            return stack[name]
        return JsonNull.NULL

    def declared(name: str, alias: str, default: JsonValue) -> JsonValue:
        first = _meta_entry(overrides, name)
        if first.present:
            return first.value
        second = _meta_entry(overrides, alias)
        if second.present:
            return second.value
        if name in stack:
            return stack[name]
        return default

    expansion_mode = next((mode for key in ("HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode")
                           if (mode := str(_meta_entry(overrides, key).value_or("")).strip().upper())
                           not in {"", "UNSPECIFIED"}), "")
    ep = declared("HCCL_BUFFSIZE_EP", "hccl_buffsize_ep_mib", JsonNull.NULL)
    hccl_buffer = declared("HCCL_BUFFSIZE", "hccl_buffsize_mib", JsonNull.NULL)
    configured_hccl_buffer = (
        EMPTY_SLOT if is_wire_null(hccl_buffer)
        else Slot.of(_hccl_buffer_mib(hccl_buffer, "HCCL_BUFFSIZE"))
    )
    algorithms = effective("HCCL_ALGO")
    algo_overrides: list[tuple[str, str]] = []
    if is_wire_null(algorithms):
        for key, value in _environment_pairs(
            effective("hccl_algo_overrides"), "hccl_algo_overrides",
        ).items():
            algo_overrides.append((key, _string(value, "hccl_algo_override")))
    cann_text = _optional_text(effective("cann_version"))
    stack_exp = str(stack["HCCL_OP_EXPANSION_MODE"]).strip().upper() if "HCCL_OP_EXPANSION_MODE" in stack else ""
    return RuntimeEnvironmentDeclaration(
        expansion_mode=expansion_mode,
        stack_expansion_mode=stack_exp,
        task_queue_level=_environment_integer(declared("TASK_QUEUE_ENABLE", "task_queue_level", 2), "task_queue_level"),
        hccl_buffsize_mib=configured_hccl_buffer.value_or(DEFAULT_HCCL_BUFFSIZE_MIB),
        hccl_buffsize_ep_mib=Slot.of(_hccl_buffer_mib(ep, "HCCL_BUFFSIZE_EP")) if not is_wire_null(ep) else Slot(),
        configured_hccl_buffsize_mib=configured_hccl_buffer,
        hccl_intra_roce_enable=str(declared("HCCL_INTRA_ROCE_ENABLE", "hccl_intra_roce_enable", False)).lower()
        in {"1", "true"},
        hccl_intra_pcie_enable=str(declared("HCCL_INTRA_PCIE_ENABLE", "hccl_intra_pcie_enable", False)).lower()
        in {"1", "true"},
        hccl_algorithms=Slot.of(str(algorithms)) if not is_wire_null(algorithms) else Slot(),
        hccl_algo_overrides=tuple(sorted(algo_overrides)),
        allocator_settings=_optional_text(effective("PYTORCH_NPU_ALLOC_CONF")),
        cann_version=cann_text if cann_text else "9.3",
        packages=providers,
    )


def _hydrate_runtime_stack_context_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeStackContext:
    """Hydrate ``RuntimeStackContext`` from wire ingress metadata pairs."""
    stack_slot = _meta_entry(entries, "stack_id")
    track_slot = _meta_entry(entries, "feature_track")
    stack_track_slot = _meta_entry(entries, "stack_track")
    role_slot = _meta_entry(entries, "deployment_role")
    role_text = _env_str(role_slot.value) if role_slot.present else ""
    if not role_text:
        mode_slot = _meta_entry(entries, "deployment_mode")
        role_text = _env_str(mode_slot.value) if mode_slot.present else ""
    target_arch = ""
    for key in ("target_arch", "soc_arch", "arch_family", "device_arch"):
        arch_slot = _meta_entry(entries, key)
        if arch_slot.present:
            target_arch = _parse_target_arch(arch_slot.value)
            if target_arch:
                break
    sku_slot = _meta_entry(entries, "hardware_sku")
    sku_text = _env_str(sku_slot.value) if sku_slot.present else ""
    if not sku_text:
        sku_id_slot = _meta_entry(entries, "sku_id")
        sku_text = _env_str(sku_id_slot.value) if sku_id_slot.present else ""
    raw_eager_slot = _meta_entry(entries, "raw_eager")
    cap_slot = _meta_entry(entries, "captured_execution_mode")
    mr_v2_slot = _meta_entry(entries, "model_runner_v2")
    va_rec_slot = _meta_entry(entries, "va_recommended")
    va_mtp_slot = _meta_entry(entries, "va_recommended_mtp_proposal_tokens")
    va_prof_slot = _meta_entry(entries, "va_profile")
    va_present = False
    va_sp: Slot[bool] = EMPTY_SLOT
    va_name = ""
    va_hw_arch = ""
    if va_prof_slot.present and isinstance(va_prof_slot.value, Mapping):
        va_present = True
        if "sp" in va_prof_slot.value:
            va_sp = _env_slot_bool(va_prof_slot.value["sp"])
        if "name" in va_prof_slot.value:
            va_name = _env_str(va_prof_slot.value["name"])
        if "hardware_arch" in va_prof_slot.value:
            va_hw_arch = _env_str(va_prof_slot.value["hardware_arch"])
    opt_slot = _meta_entry(entries, "optimization_mode")
    scen_slot = _meta_entry(entries, "scenario_declared")
    lm_only_slot = _meta_entry(entries, "language_model_only")
    legacy_diag_slot = _meta_entry(entries, "legacy_service_regime_diagnostics")
    report_slot = _meta_entry(entries, "feature_track_report")
    abi_spec_slot = _meta_entry(entries, "abi_track_spec")
    abi_track_slot = _meta_entry(entries, "abi_pr_track")
    abi_bind_slot = _meta_entry(entries, "abi_manifest_bindings")
    return RuntimeStackContext(
        stack_id=_env_str(stack_slot.value) if stack_slot.present else "",
        feature_track=_env_str(track_slot.value) if track_slot.present else "",
        stack_track=_env_str(stack_track_slot.value) if stack_track_slot.present else "",
        deployment_role=role_text,
        target_arch=target_arch,
        hardware_sku=sku_text,
        raw_eager=_env_bool(raw_eager_slot.value) if raw_eager_slot.present else False,
        captured_execution_mode=_parse_captured_execution_mode(cap_slot.value) if cap_slot.present else "",
        model_runner_v2=_env_slot_bool(mr_v2_slot.value) if mr_v2_slot.present else EMPTY_SLOT,
        va_recommended=_env_bool(va_rec_slot.value) if va_rec_slot.present else False,
        va_recommended_explicit=_env_slot_bool(va_rec_slot.value) if va_rec_slot.present else EMPTY_SLOT,
        va_recommended_mtp_proposal_tokens=_env_int(va_mtp_slot.value) if va_mtp_slot.present else 0,
        va_profile_present=va_present,
        va_profile_sp=va_sp,
        va_profile_name=va_name,
        va_profile_hardware_arch=va_hw_arch,
        optimization_mode=_parse_runtime_opt_mode(opt_slot.value) if opt_slot.present else "",
        scenario_declared=_env_slot_bool(scen_slot.value) if scen_slot.present else EMPTY_SLOT,
        language_model_only=_env_bool(lm_only_slot.value) if lm_only_slot.present else False,
        legacy_service_regime_diagnostics=_env_bool(legacy_diag_slot.value) if legacy_diag_slot.present else False,
        feature_track_report=(
            Slot.of(FeatureTrackReportSpec.from_mapping(report_slot.value))
            if report_slot.present and isinstance(report_slot.value, Mapping) else EMPTY_SLOT
        ),
        abi_track_spec=_parse_stack_track_spec_wire(abi_spec_slot.value) if abi_spec_slot.present else EMPTY_SLOT,
        abi_pr_track=_env_str(abi_track_slot.value).strip().lower() if abi_track_slot.present else "",
        abi_manifest_bindings=_parse_manifest_bindings_wire(abi_bind_slot.value) if abi_bind_slot.present else (),
    )


def _hydrate_runtime_admission_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeAdmissionPolicy:
    """Hydrate ``RuntimeAdmissionPolicy`` from wire ingress metadata pairs."""
    mode_slot = _meta_entry(entries, "stage_e_admission_mode")
    alias_mode_slot = _meta_entry(entries, "admission_mode")
    parsed_mode = _parse_stage_e_admission_mode(mode_slot.value) if mode_slot.present else ""
    parsed_alias = _parse_stage_e_admission_mode(alias_mode_slot.value) if alias_mode_slot.present else ""
    if parsed_alias == "DIAGNOSTIC_UNSEALED" or not parsed_mode:
        parsed_mode = parsed_alias if parsed_alias else parsed_mode
    tier_slot = _meta_entry(entries, "provenance_tier")
    prod_slot = _meta_entry(entries, "production_prediction")
    diag_slot = _meta_entry(entries, "diagnostic_mode")
    gaps_slot = _meta_entry(entries, "diagnostic_gaps")
    fp_slot = _meta_entry(entries, "model_checkpoint_fingerprint")
    qclass_slot = _meta_entry(entries, "effective_quant_class")
    return RuntimeAdmissionPolicy(
        stage_e_admission_mode=parsed_mode,
        provenance_tier=_parse_stage_e_provenance_tier(tier_slot.value) if tier_slot.present else "",
        production_prediction=(prod_slot.value is not False) if prod_slot.present else True,
        diagnostic_mode=(diag_slot.value is True) if diag_slot.present else False,
        diagnostic_gaps=_env_str_or_tuple(gaps_slot.value) if gaps_slot.present else (),
        model_checkpoint_fingerprint=_env_str(fp_slot.value) if fp_slot.present else "",
        effective_quant_class=_env_str(qclass_slot.value) if qclass_slot.present else "",
    )


def _resolve_draft_tp_bridge(
    entries: Sequence[tuple[str, JsonValue]],
    contract: Slot[RuntimeSpeculativeContractSpec],
    spec_cfg: Mapping[str, JsonValue],
) -> int:
    dtp_slot = _meta_entry(entries, "speculative_draft_tensor_parallel_size")
    if dtp_slot.present and _env_int(dtp_slot.value) > 0:
        return _env_int(dtp_slot.value)
    if contract.present and contract.value.draft_tp > 0:
        return contract.value.draft_tp
    alt_tp = _meta_entry(entries, "draft_tp")
    if alt_tp.present and _env_int(alt_tp.value) > 0:
        return _env_int(alt_tp.value)
    for key in ("draft_tensor_parallel_size", "draft_tp"):
        if key in spec_cfg and _env_int(spec_cfg[key]) > 0:
            return _env_int(spec_cfg[key])
    return 0


def _resolve_draft_max_len_bridge(
    entries: Sequence[tuple[str, JsonValue]],
    spec_cfg: Mapping[str, JsonValue],
) -> int:
    candidates: list[int] = []
    direct = _meta_entry(entries, "draft_max_model_len")
    if direct.present and _env_int(direct.value) > 0:
        candidates.append(_env_int(direct.value))
    for key in ("draft_max_model_len", "max_model_len", "max_position_embeddings"):
        if key in spec_cfg and _env_int(spec_cfg[key]) > 0:
            candidates.append(_env_int(spec_cfg[key]))
    return min(candidates) if candidates else 0


def _hydrate_runtime_speculative_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeSpeculativeInput:
    """Hydrate ``RuntimeSpeculativeInput`` from wire ingress metadata pairs."""
    method_slot = _meta_entry(entries, "spec_method")
    dmode_slot = _meta_entry(entries, "draft_mode")
    num_slot = _meta_entry(entries, "num_speculative_tokens")
    if not num_slot.present or is_wire_null(num_slot.value):
        num_slot = _meta_entry(entries, "spec_tokens")
    num_declared = num_slot.present and not is_wire_null(num_slot.value)
    prop_slot = _meta_entry(entries, "draft_proposal_tokens")
    prop_declared = prop_slot.present and not is_wire_null(prop_slot.value)
    accept_slot = _meta_entry(entries, "draft_accept_tokens")
    deager_slot = _meta_entry(entries, "draft_enforce_eager")
    synth_slot = _meta_entry(entries, "allow_synthetic_gqa_draft")
    bucket_slot = _meta_entry(entries, "draft_capture_bucket")
    mm_mtp_slot = _meta_entry(entries, "multi_module_mtp_n_predict")
    state_blk_slot = _meta_entry(entries, "num_speculative_state_blocks")
    pref_chk_slot = _meta_entry(entries, "num_prefill_checkpoint_blocks")
    mamba_mode_slot = _meta_entry(entries, "mamba_cache_mode")
    mamba_dt_slot = _meta_entry(entries, "mamba_cache_dtype")
    mamba_ssm_slot = _meta_entry(entries, "mamba_ssm_cache_dtype")
    stride_slot = _meta_entry(entries, "record_stride")
    skv_slot = _meta_entry(entries, "speculative_kv_dtype")
    dname_slot = _meta_entry(entries, "draft_model_name")
    dkey_slot = _meta_entry(entries, "draft_model_key")
    dq_slot = _meta_entry(entries, "draft_quantization")
    sample_slot = _meta_entry(entries, "draft_sample_method")
    dact_slot = _meta_entry(entries, "draft_activation_dtype")
    dw_slot = _meta_entry(entries, "draft_weight_dtype")
    c8_slot = _meta_entry(entries, "latent_moe_dspark_c8_mla")
    mtp_kv_slot = _meta_entry(entries, "mtp_propose_kv_dtype")
    mtp_mode_slot = _meta_entry(entries, "mtp_draft_decode_mode")
    wy_slot = _meta_entry(entries, "wy_cube_speculative_verify")
    async_ssm_slot = _meta_entry(entries, "async_recover_ssm_commit")
    ssm_ready_slot = _meta_entry(entries, "recover_ssm_readiness")
    dspark_slot_raw = _meta_entry(entries, "dspark_overrides")
    contract_raw = _meta_entry(entries, "speculative_contract")
    spec_cfg_raw = _meta_entry(entries, "speculative_config")
    spec_raw = _meta_entry(entries, "speculative")
    pol_raw = _meta_entry(entries, "speculative_policy")
    spec_cfg: Mapping[str, JsonValue] = (
        spec_cfg_raw.value if spec_cfg_raw.present and isinstance(spec_cfg_raw.value, Mapping) else {}
    )
    sample_method = _env_str(sample_slot.value).strip().lower() if sample_slot.present else ""
    if not sample_method and "draft_sample_method" in spec_cfg:
        sample_method = _env_str(spec_cfg["draft_sample_method"]).strip().lower()
    dspark_slot = (
        Slot.of(DsparkSlotOverrides.from_mapping(dspark_slot_raw.value))
        if dspark_slot_raw.present and isinstance(dspark_slot_raw.value, Mapping)
        else EMPTY_SLOT
    )
    contract_slot = (
        Slot.of(RuntimeSpeculativeContractSpec.from_mapping(contract_raw.value))
        if contract_raw.present and isinstance(contract_raw.value, Mapping)
        else EMPTY_SLOT
    )
    return RuntimeSpeculativeInput(
        spec_method=_env_str(method_slot.value) if method_slot.present else "",
        draft_mode=_parse_draft_mode(dmode_slot.value) if dmode_slot.present else "",
        num_speculative_tokens=_env_int(num_slot.value) if num_declared else 0,
        num_speculative_tokens_declared=num_declared,
        draft_proposal_tokens=_parse_draft_proposal_tokens(prop_slot.value) if prop_declared else 0,
        draft_proposal_tokens_declared=prop_declared,
        draft_accept_tokens=_env_slot_float(accept_slot.value) if accept_slot.present else EMPTY_SLOT,
        speculative_draft_tensor_parallel_size=_resolve_draft_tp_bridge(entries, contract_slot, spec_cfg),
        draft_max_model_len=_resolve_draft_max_len_bridge(entries, spec_cfg),
        draft_enforce_eager=_env_slot_bool(deager_slot.value) if deager_slot.present else EMPTY_SLOT,
        allow_synthetic_gqa_draft=_env_bool(synth_slot.value) if synth_slot.present else False,
        draft_capture_bucket=_env_slot_int(bucket_slot.value) if bucket_slot.present else EMPTY_SLOT,
        multi_module_mtp_n_predict=_env_int(mm_mtp_slot.value) if mm_mtp_slot.present else 0,
        num_speculative_state_blocks=_env_slot_int(state_blk_slot.value) if state_blk_slot.present else EMPTY_SLOT,
        num_prefill_checkpoint_blocks=_env_int(pref_chk_slot.value) if pref_chk_slot.present else 0,
        mamba_cache_mode=_parse_mamba_cache_mode(mamba_mode_slot.value) if mamba_mode_slot.present else "",
        mamba_cache_dtype=_parse_mamba_cache_dtype(mamba_dt_slot.value) if mamba_dt_slot.present else "",
        mamba_ssm_cache_dtype=_parse_mamba_cache_dtype(mamba_ssm_slot.value) if mamba_ssm_slot.present else "",
        record_stride=_env_slot_int(stride_slot.value) if stride_slot.present else EMPTY_SLOT,
        speculative_kv_dtype=_env_str(skv_slot.value) if skv_slot.present else "",
        draft_model_name=_env_str(dname_slot.value) if dname_slot.present else "",
        draft_model_key=_env_str(dkey_slot.value) if dkey_slot.present else "",
        draft_quantization=_env_str(dq_slot.value) if dq_slot.present else "",
        draft_sample_method=sample_method,
        draft_activation_dtype=_env_str(dact_slot.value) if dact_slot.present else "",
        draft_weight_dtype=_env_str(dw_slot.value) if dw_slot.present else "",
        latent_moe_dspark_c8_mla=_env_bool(c8_slot.value) if c8_slot.present else False,
        mtp_propose_kv_dtype=_env_str(mtp_kv_slot.value) if mtp_kv_slot.present else "",
        mtp_draft_decode_mode=_env_str(mtp_mode_slot.value) if mtp_mode_slot.present else "",
        wy_cube_speculative_verify=_env_bool(wy_slot.value) if wy_slot.present else False,
        async_recover_ssm_commit=_env_bool(async_ssm_slot.value) if async_ssm_slot.present else False,
        recover_ssm_readiness=_env_str(ssm_ready_slot.value) if ssm_ready_slot.present else "",
        dspark_overrides=dspark_slot,
        speculative_contract=contract_slot,
        speculative_spec=RuntimeSpeculativeAcceptanceSpec.from_wire(spec_raw.value) if spec_raw.present else EMPTY_SLOT,
        speculative_policy=_parse_speculative_execution_policy(pol_raw.value) if pol_raw.present else EMPTY_SLOT,
    )


def _hydrate_runtime_sharding_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeShardingOverrides:
    """Hydrate ``RuntimeShardingOverrides`` from wire ingress metadata pairs."""
    extra_slot = _meta_entry(entries, "stack_extra_config")
    extra_map: Mapping[str, JsonValue] = (
        extra_slot.value if extra_slot.present and isinstance(extra_slot.value, Mapping) else {}
    )
    o_slot = _meta_entry(entries, "o_proj_tensor_parallel_size")
    mlp_slot = _meta_entry(entries, "mlp_tensor_parallel_size")
    lm_slot = _meta_entry(entries, "lmhead_tensor_parallel_size")
    emb_slot = _meta_entry(entries, "embed_tensor_parallel_size")
    if not emb_slot.present or is_wire_null(emb_slot.value):
        emb_slot = _meta_entry(entries, "embedding_tensor_parallel_size")
    scoped_slot = _meta_entry_with_extra(entries, extra_map, "scoped_tp_config")
    dtp_slot = _meta_entry(entries, "draft_tp_overrides")
    fc1_slot = _meta_entry(entries, "enable_flashcomm1")
    sp_slot = _meta_entry(entries, "sp")
    sp_scope_slot = _meta_entry(entries, "sp_scope")
    eplb_mode_slot = _meta_entry(entries, "force_eplb_mode")
    eplb_slot = _meta_entry(entries, "force_eplb_transport")
    ep_a2a_slot = _meta_entry(entries, "enable_ep_alltoall")
    ep_rpn_slot = _meta_entry(entries, "ep_ranks_per_node")
    kda_slot = _meta_entry(entries, "kda_parallel_axis")
    kda_pcp_slot = _meta_entry(entries, "kda_pcp_head_sharding")
    a2a_slot = _meta_entry(entries, "all2all_backend")
    moe_mode_slot = _meta_entry(entries, "moe_comm_mode")
    moe_dyn_slot = _meta_entry_with_extra(entries, extra_map, "moe_dynamic_comm_enabled")
    moe_max_seqs_slot = _meta_entry_with_extra(entries, extra_map, "moe_dynamic_default_max_seqs")
    qar_cfg_slot = _meta_entry_with_extra(entries, extra_map, "quantized_all_reduce_config")
    qar_slot = qar_cfg_slot if qar_cfg_slot.present else _meta_entry_with_extra(entries, extra_map, "quantized_allreduce")
    ship_slot = _meta_entry(entries, "shipping_collective_policy")
    sedp_slot = _meta_entry(entries, "enable_shared_expert_dp")
    ms_moe_slot = _meta_entry(entries, "enable_multistream_moe")
    ms_gate_slot = _meta_entry(entries, "multistream_overlap_gate")
    interleave_slot = _meta_entry_with_extra(entries, extra_map, "cp_kv_cache_interleave_size")
    sharded_idx_slot = _meta_entry_with_extra(
        entries, extra_map, "enable_sfa_dcp_sharded_indexer", "dcp_indexer_sharded",
    )
    dcp_q_slot = _meta_entry_with_extra(entries, extra_map, "dcp_q_replicate", "enable_dcp_q_replicate")
    univ_q_slot = _meta_entry_with_extra(entries, extra_map, "universal_dcp_query_gather")
    mm_tp_slot = _meta_entry(entries, "mm_encoder_tp_mode")
    pcp_o_slot = _meta_entry_with_extra(entries, extra_map, "enable_pcp_o_proj_weight_sharding")
    pcp_o_flag = _env_bool(pcp_o_slot.value) if pcp_o_slot.present else False
    if not pcp_o_flag:
        ps_slot = _meta_entry(entries, "parallel_sharding")
        if ps_slot.present and isinstance(ps_slot.value, Mapping) and "pcp_o_proj_weight_sharding" in ps_slot.value:
            pcp_o_flag = _env_bool(ps_slot.value["pcp_o_proj_weight_sharding"])
    dcp_imb_slot = _meta_entry_with_extra(entries, extra_map, "dcp_sparse_imbalance", "sfa_dcp_imbalance")
    pcp_qag_slot = _meta_entry_with_extra(
        entries, extra_map, "pcp_w8a8_quantized_allgather", "enable_pcp_w8a8_allgather",
    )
    tmajor_slot = _meta_entry_with_extra(entries, extra_map, "sfa_dcp_force_tmajor_restore")
    dispatch_q_slot = _meta_entry(entries, "moe_dispatch_quantization")
    eplb_peak_slot = _meta_entry(entries, "eplb_peak_to_avg")
    ep_overlap_slot = _meta_entry(entries, "ep_overlap_ratio")
    group_send_slot = _meta_entry_with_extra(entries, extra_map, "enable_group_send")
    shared_layout_slot = _meta_entry(entries, "shared_expert_layout")
    shared_par_slot = _meta_entry(entries, "shared_expert_parallel_mode")
    grouped_rows_slot = _meta_entry(entries, "moe_grouped_gemm_rows")
    mega_moe_slot = _meta_entry_with_extra(entries, extra_map, "moe_mega_moe_supported")
    return RuntimeShardingOverrides(
        o_proj_tp_size=_env_int(o_slot.value) if o_slot.present else 0,
        mlp_tp_size=_env_int(mlp_slot.value) if mlp_slot.present else 0,
        lmhead_tp_size=_env_int(lm_slot.value) if lm_slot.present else 0,
        embed_tp_size=_env_int(emb_slot.value) if emb_slot.present else 0,
        scoped_tp_config=(
            Slot.of(ScopedTpOverride.from_mapping(scoped_slot.value))
            if scoped_slot.present and isinstance(scoped_slot.value, Mapping) else EMPTY_SLOT
        ),
        draft_tp_overrides=(
            Slot.of(ScopedTpOverride.from_mapping(dtp_slot.value))
            if dtp_slot.present and isinstance(dtp_slot.value, Mapping) else EMPTY_SLOT
        ),
        enable_flashcomm1=_env_bool(fc1_slot.value) if fc1_slot.present else False,
        sp_enabled=_env_slot_bool(sp_slot.value) if sp_slot.present else EMPTY_SLOT,
        sp_scope=_parse_sp_scope(sp_scope_slot.value) if sp_scope_slot.present else "",
        force_eplb_mode=_parse_force_eplb_mode(eplb_mode_slot.value) if eplb_mode_slot.present else "off",
        force_eplb_transport=_parse_force_eplb_transport(eplb_slot.value) if eplb_slot.present else "",
        enable_ep_alltoall=_env_bool(ep_a2a_slot.value) if ep_a2a_slot.present else False,
        ep_ranks_per_node=_env_int(ep_rpn_slot.value) if ep_rpn_slot.present else 0,
        kda_parallel_axis=_parse_kda_parallel_axis(kda_slot.value) if kda_slot.present else "",
        kda_pcp_head_sharding=_env_slot_bool(kda_pcp_slot.value) if kda_pcp_slot.present else EMPTY_SLOT,
        all2all_backend=_env_str(a2a_slot.value) if a2a_slot.present else "",
        moe_comm_mode=_env_str(moe_mode_slot.value) if moe_mode_slot.present else "",
        moe_dynamic_comm_enabled=_env_slot_bool(moe_dyn_slot.value) if moe_dyn_slot.present else EMPTY_SLOT,
        moe_dynamic_default_max_seqs=_env_int(moe_max_seqs_slot.value) if moe_max_seqs_slot.present else 0,
        quantized_allreduce=(
            _parse_quantized_allreduce_override(qar_slot.value) if qar_slot.present else EMPTY_SLOT
        ),
        shipping_collective_policy=(
            Slot.of(ShippingCollectivePolicy.from_mapping(ship_slot.value))
            if ship_slot.present and isinstance(ship_slot.value, Mapping) else EMPTY_SLOT
        ),
        enable_shared_expert_dp=_env_bool(sedp_slot.value) if sedp_slot.present else False,
        enable_multistream_moe=_env_bool(ms_moe_slot.value) if ms_moe_slot.present else False,
        multistream_overlap_gate=_env_bool(ms_gate_slot.value) if ms_gate_slot.present else False,
        cp_kv_cache_interleave_size=_env_int(interleave_slot.value) if interleave_slot.present else 0,
        enable_sfa_dcp_sharded_indexer=_env_slot_bool(sharded_idx_slot.value) if sharded_idx_slot.present else EMPTY_SLOT,
        dcp_q_replicate=_env_bool(dcp_q_slot.value) if dcp_q_slot.present else False,
        universal_dcp_query_gather=_env_slot_bool(univ_q_slot.value) if univ_q_slot.present else EMPTY_SLOT,
        mm_encoder_tp_mode=_parse_mm_encoder_tp_mode(mm_tp_slot.value) if mm_tp_slot.present else "",
        enable_pcp_o_proj_weight_sharding=pcp_o_flag,
        dcp_sparse_imbalance=_env_slot_float(dcp_imb_slot.value) if dcp_imb_slot.present else EMPTY_SLOT,
        pcp_w8a8_quantized_allgather=_env_bool(pcp_qag_slot.value) if pcp_qag_slot.present else False,
        sfa_dcp_force_tmajor_restore=_env_bool(tmajor_slot.value) if tmajor_slot.present else False,
        moe_dispatch_quantization=_env_str(dispatch_q_slot.value) if dispatch_q_slot.present else "",
        eplb_peak_to_avg=_env_slot_float(eplb_peak_slot.value) if eplb_peak_slot.present else EMPTY_SLOT,
        ep_overlap_ratio=_env_slot_float(ep_overlap_slot.value) if ep_overlap_slot.present else EMPTY_SLOT,
        enable_group_send=_env_slot_bool(group_send_slot.value) if group_send_slot.present else EMPTY_SLOT,
        shared_expert_layout=_env_str(shared_layout_slot.value) if shared_layout_slot.present else "",
        shared_expert_parallel_mode=_env_str(shared_par_slot.value) if shared_par_slot.present else "",
        moe_grouped_gemm_rows=(
            _env_slot_int_or_str(grouped_rows_slot.value) if grouped_rows_slot.present else EMPTY_SLOT
        ),
        moe_mega_moe_supported=_env_slot_bool(mega_moe_slot.value) if mega_moe_slot.present else EMPTY_SLOT,
    )


def _resolve_enable_mlapo_bridge(entries: Sequence[tuple[str, JsonValue]]) -> Slot[bool]:
    top_slot = _meta_entry(entries, "enable_mlapo")
    if top_slot.present and not is_wire_null(top_slot.value):
        return _env_slot_bool(top_slot.value)
    extra_slot = _meta_entry(entries, "stack_extra_config")
    extra_mlapo: Slot[bool] = EMPTY_SLOT
    if extra_slot.present and isinstance(extra_slot.value, Mapping) and "enable_mlapo" in extra_slot.value:
        extra_mlapo = _env_slot_bool(extra_slot.value["enable_mlapo"])
    alias_slot = _meta_entry(entries, "mlapo")
    alias_mlapo = _env_slot_bool(alias_slot.value) if alias_slot.present else EMPTY_SLOT
    if extra_mlapo.present and extra_mlapo.value:
        return Slot.of(True)
    if alias_mlapo.present:
        return alias_mlapo
    return extra_mlapo


def _parse_legacy_binding_origins(raw: JsonValue) -> tuple[RecipeBindingOriginEntry, ...]:
    if not isinstance(raw, Mapping):
        return ()
    rows: dict[str, BindingOriginKind] = {}
    for key, val in raw.items():
        if isinstance(val, Mapping):
            for sub_key, sub_val in val.items():
                orig = _parse_binding_origin(sub_val)
                if orig.present:
                    rows[f"{key}.{sub_key}"] = orig.value
        else:
            orig = _parse_binding_origin(val)
            if orig.present:
                rows[key] = orig.value
    return tuple(RecipeBindingOriginEntry(binding_key=k, origin=rows[k]) for k in sorted(rows))


def _hydrate_runtime_execution_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeExecutionOverrides:
    """Hydrate ``RuntimeExecutionOverrides`` from wire ingress metadata pairs."""
    extra_slot = _meta_entry(entries, "stack_extra_config")
    extra_map: Mapping[str, JsonValue] = (
        extra_slot.value if extra_slot.present and isinstance(extra_slot.value, Mapping) else {}
    )
    exec_slot = _meta_entry(entries, "execution_policy")
    orig_slot = _meta_entry(entries, "recipe_binding_origins")
    auto_slot = _meta_entry(entries, "automatic_lowerings")
    sum_slot = _meta_entry(entries, "operator_selection_summary")
    idx_slot = _meta_entry(entries, "index_cache_page_geometry")
    lora_slot = _meta_entry(entries, "lora")
    vis_slot = _meta_entry(entries, "vision_accounting")
    pd_slot = _meta_entry(entries, "pd_pool_summary")
    kv_slot = _meta_entry(entries, "kv_cache_dtype")
    gbsa_slot = _meta_entry(entries, "gbsa_cache_layout")
    alloc_slot = _meta_entry(entries, "cache_allocator")
    pool_stor_slot = _meta_entry(entries, "kv_pool_storage")
    kv_mem_slot = _meta_entry(entries, "kv_cache_memory_bytes")
    gpu_blk_slot = _meta_entry(entries, "num_gpu_blocks_override")
    handoff_slot = _meta_entry(entries, "handoff_tpot_ms")
    startup_slot = _meta_entry(entries, "startup_memory_profile")
    offload_slot = _meta_entry(entries, "offload")
    offload_pol_slot = _meta_entry(entries, "offload_policy")
    pref_slot = _meta_entry(entries, "enable_prefix_caching")
    wnz_slot = _meta_entry(entries, "enable_weight_nz")
    senz_slot = _meta_entry(entries, "enable_shared_expert_nz")
    mlapo_slot = _resolve_enable_mlapo_bridge(entries)
    strided_slot = _meta_entry(entries, "is_strided_kv_cache")
    kv_xfer_slot = _meta_entry(entries, "kv_transfer_config")
    ana_slot = _meta_entry(entries, "analytical_implementations")
    eplb_slot = _meta_entry(entries, "enable_eplb")
    red_slot = _meta_entry(entries, "redundant_experts_per_rank")
    off_slot = _meta_entry(entries, "sparse_kv_offload")
    off_pg_slot = _meta_entry(entries, "sparse_kv_offload_base_page_groups")
    attnres_slot = _meta_entry(entries, "attnres_shipping_arch")
    owners_slot = _meta_entry(entries, "rank_token_owners")
    if not owners_slot.present or is_wire_null(owners_slot.value):
        owners_slot = _meta_entry(entries, "token_owner_partition")
    dsa_overlap_slot = _meta_entry_with_extra(entries, extra_map, "multistream_dsv4_dsa_overlap")
    res_fusion_slot = _meta_entry(entries, "resource_fusion")
    muls_add_slot = _meta_entry_with_extra(entries, extra_map, "fuse_muls_add")
    coll_ready_slot = _meta_entry(entries, "collective_readiness")
    coll_prof_slot = _meta_entry(entries, "collective_participant_profile")
    budget_slot: Slot[SparseKvOffloadBudgetSpec] = EMPTY_SLOT
    sparse_flag = False
    if off_slot.present:
        if isinstance(off_slot.value, Mapping):
            budget = SparseKvOffloadBudgetSpec.from_mapping(off_slot.value)
            budget_slot = Slot.of(budget)
            sparse_flag = _sparse_budget_enabled(budget)
        else:
            sparse_flag = _env_bool(off_slot.value)
    return RuntimeExecutionOverrides(
        execution_policy=(
            Slot.of(_parse_op_execution_policy(exec_slot.value))
            if exec_slot.present and isinstance(exec_slot.value, Mapping) else EMPTY_SLOT
        ),
        recipe_binding_origins=_parse_legacy_binding_origins(orig_slot.value) if orig_slot.present else (),
        automatic_lowerings=_env_str_tuple(auto_slot.value) if auto_slot.present else (),
        operator_selection_summary=(
            Slot.of(OperatorSelectionSummarySpec.from_mapping(sum_slot.value))
            if sum_slot.present and isinstance(sum_slot.value, Mapping) else EMPTY_SLOT
        ),
        index_cache_page_geometry=(
            Slot.of(IndexCachePageGeometrySpec.from_mapping(idx_slot.value))
            if idx_slot.present and isinstance(idx_slot.value, Mapping) else EMPTY_SLOT
        ),
        lora=(
            Slot.of(LoraRuntimeSpec.from_mapping(lora_slot.value))
            if lora_slot.present and isinstance(lora_slot.value, Mapping) else EMPTY_SLOT
        ),
        vision_accounting=_parse_vision_accounting(vis_slot.value) if vis_slot.present else EMPTY_SLOT,
        pd_pool_summary=(
            Slot.of(PdPoolSummarySpec.from_mapping(pd_slot.value))
            if pd_slot.present and isinstance(pd_slot.value, Mapping) else EMPTY_SLOT
        ),
        kv_cache_dtype=_env_str(kv_slot.value) if kv_slot.present else "",
        gbsa_cache_layout=_env_str(gbsa_slot.value) if gbsa_slot.present else "",
        cache_allocator=_parse_cache_allocator_kind(alloc_slot.value) if alloc_slot.present else "",
        kv_pool_storage=_parse_kv_pool_storage_kind(pool_stor_slot.value) if pool_stor_slot.present else "",
        kv_cache_memory_bytes=_env_slot_int(kv_mem_slot.value) if kv_mem_slot.present else EMPTY_SLOT,
        num_gpu_blocks_override=_env_slot_int(gpu_blk_slot.value) if gpu_blk_slot.present else EMPTY_SLOT,
        handoff_tpot_ms=_env_slot_float(handoff_slot.value) if handoff_slot.present else EMPTY_SLOT,
        startup_memory_profile=(
            Slot.of(RuntimeStartupMemoryProfile.from_mapping(startup_slot.value))
            if startup_slot.present and isinstance(startup_slot.value, Mapping) else EMPTY_SLOT
        ),
        offload=(
            Slot.of(RuntimeOffloadSpec.from_mapping(offload_slot.value))
            if offload_slot.present and isinstance(offload_slot.value, Mapping) else EMPTY_SLOT
        ),
        offload_policy=_parse_offload_policy(offload_pol_slot.value) if offload_pol_slot.present else EMPTY_SLOT,
        enable_prefix_caching=_env_slot_bool(pref_slot.value) if pref_slot.present else EMPTY_SLOT,
        enable_weight_nz=_env_slot_bool(wnz_slot.value) if wnz_slot.present else EMPTY_SLOT,
        enable_shared_expert_nz=_env_slot_bool(senz_slot.value) if senz_slot.present else EMPTY_SLOT,
        enable_mlapo=mlapo_slot,
        is_strided_kv_cache=_env_bool(strided_slot.value) if strided_slot.present else False,
        kv_transfer_config=(
            Slot.of(KvTransferConfigOption.from_mapping(kv_xfer_slot.value))
            if kv_xfer_slot.present and isinstance(kv_xfer_slot.value, Mapping) else EMPTY_SLOT
        ),
        analytical_implementations=_env_str_or_tuple(ana_slot.value) if ana_slot.present else (),
        enable_eplb=_env_bool(eplb_slot.value) if eplb_slot.present else False,
        redundant_experts_per_rank=_env_int(red_slot.value) if red_slot.present else 0,
        sparse_kv_offload=sparse_flag,
        sparse_kv_offload_budget=budget_slot,
        sparse_kv_offload_base_page_groups=(
            parse_cache_page_groups_slot(off_pg_slot.value) if off_pg_slot.present else EMPTY_SLOT
        ),
        attnres_shipping_arch=_parse_arch_family_code(attnres_slot.value) if attnres_slot.present else "",
        rank_token_owners=RankTokenOwnerPartition.from_wire(owners_slot.value) if owners_slot.present else EMPTY_SLOT,
        multistream_dsv4_dsa_overlap=(
            _env_slot_bool(dsa_overlap_slot.value) if dsa_overlap_slot.present else EMPTY_SLOT
        ),
        resource_fusion=_env_slot_bool(res_fusion_slot.value) if res_fusion_slot.present else EMPTY_SLOT,
        fuse_muls_add=_env_slot_bool(muls_add_slot.value) if muls_add_slot.present else EMPTY_SLOT,
        collective_readiness=_env_str_or_json(coll_ready_slot.value) if coll_ready_slot.present else "",
        collective_participant_profile=_env_str_or_json(coll_prof_slot.value) if coll_prof_slot.present else "",
    )


def _hydrate_runtime_media_engram_wire(entries: Sequence[tuple[str, JsonValue]]) -> RuntimeMediaEngramInput:
    """Hydrate ``RuntimeMediaEngramInput`` from wire ingress metadata pairs."""
    grids_slot = _meta_entry(entries, "request_media_grids")
    tokens_slot = _meta_entry(entries, "media_tokens_by_request")
    if not tokens_slot.present or is_wire_null(tokens_slot.value):
        tokens_slot = _meta_entry(entries, "request_media_tokens")
    hit_slot = _meta_entry(entries, "engram_host_hit_rate")
    ov_slot = _meta_entry(entries, "engram_prefetch_overlap")
    grid_rows: list[RequestMediaGridEntry] = []
    if grids_slot.present and isinstance(grids_slot.value, Mapping):
        for req_id in sorted(grids_slot.value):
            raw_list = grids_slot.value[req_id]
            grids: list[MediaGridSpec] = []
            if isinstance(raw_list, (list, tuple)):
                for item in raw_list:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        grids.append(MediaGridSpec(
                            frames=_env_int(item[0]),
                            height_patches=_env_int(item[1]),
                            width_patches=_env_int(item[2]),
                        ))
                    elif isinstance(item, Mapping):
                        grids.append(MediaGridSpec(
                            frames=_env_int(item["frames"]) if "frames" in item else 1,
                            height_patches=_env_int(item["height_patches"]) if "height_patches" in item else 0,
                            width_patches=_env_int(item["width_patches"]) if "width_patches" in item else 0,
                        ))
            grid_rows.append(RequestMediaGridEntry(request_id=req_id, grids=tuple(grids)))
    token_rows = _parse_media_tokens_entries(tokens_slot.value) if tokens_slot.present else ()
    return RuntimeMediaEngramInput(
        request_media_grids=tuple(grid_rows),
        request_media_tokens=token_rows,
        engram_host_hit_rate=_env_slot_float(hit_slot.value) if hit_slot.present else EMPTY_SLOT,
        engram_prefetch_overlap=_env_slot_float(ov_slot.value) if ov_slot.present else EMPTY_SLOT,
    )


def _hydrate_single_spine_wire(entries: Sequence[tuple[str, JsonValue]]) -> Slot[SingleSpineContractReceipt]:
    """Hydrate ``SingleSpineContractReceipt`` from wire ingress metadata."""
    slot = _meta_entry(entries, "single_spine")
    if slot.present and isinstance(slot.value, Mapping):
        return Slot.of(SingleSpineContractReceipt.from_wire_spine_mapping(slot.value))
    return EMPTY_SLOT


def _hydrate_profiler_provenance_wire(entries: Sequence[tuple[str, JsonValue]]) -> Slot[ProfilerProvenance]:
    """Hydrate ``ProfilerProvenance`` and sibling capture keys from wire ingress metadata."""
    pp_slot = _meta_entry(entries, "profiler_provenance")
    obs_slot = _meta_entry(entries, "observed_profile")
    step_slot = _meta_entry(entries, "profile_step")
    bridge_slot = _meta_entry(entries, "bridge_summary")
    cap_cfg_slot = _meta_entry(entries, "capture_model_config")
    trace_slot = _meta_entry(entries, "trace_geometry")
    timing_slot = _meta_entry(entries, "workload_timing")
    exec_mode_slot = _meta_entry(entries, "execution_mode")
    gap_slot = _meta_entry(entries, "graph_capture_gap")
    has_any = any(
        slot.present and not is_wire_null(slot.value)
        for slot in (
            pp_slot, obs_slot, step_slot, bridge_slot, cap_cfg_slot,
            trace_slot, timing_slot, exec_mode_slot, gap_slot,
        )
    )
    if not has_any:
        return EMPTY_SLOT
    inner: Mapping[str, JsonValue] = (
        pp_slot.value if pp_slot.present and isinstance(pp_slot.value, Mapping) else {}
    )
    prov = ProfilerProvenance.from_mapping(inner)
    if obs_slot.present and not is_wire_null(obs_slot.value) and "observed_profile" not in inner:
        prov = replace(prov, observed_profile=_provenance_from_wire(obs_slot.value))
    if step_slot.present and not is_wire_null(step_slot.value):
        if "profile_step" not in inner:
            prov = replace(prov, profile_step=_provenance_from_wire(step_slot.value))
        if not prov.profile_step_geometry.present and isinstance(step_slot.value, Mapping):
            prov = replace(prov, profile_step_geometry=Slot.of(ProfileStepGeometrySpec.from_mapping(step_slot.value)))
    if bridge_slot.present and not is_wire_null(bridge_slot.value) and "bridge_summary" not in inner:
        prov = replace(prov, bridge_summary=_provenance_from_wire(bridge_slot.value))
    if cap_cfg_slot.present and not is_wire_null(cap_cfg_slot.value) and "capture_model_config" not in inner:
        prov = replace(prov, capture_model_config=_provenance_from_wire(cap_cfg_slot.value))
    if trace_slot.present and not is_wire_null(trace_slot.value) and "trace_geometry" not in inner:
        prov = replace(prov, trace_geometry=_provenance_from_wire(trace_slot.value))
    if timing_slot.present and not is_wire_null(timing_slot.value) and "workload_timing" not in inner:
        prov = replace(prov, workload_timing=_provenance_from_wire(timing_slot.value))
    if exec_mode_slot.present and not is_wire_null(exec_mode_slot.value) and not prov.execution_mode:
        prov = replace(prov, execution_mode=_env_str(exec_mode_slot.value))
    if gap_slot.present and not is_wire_null(gap_slot.value) and not prov.graph_capture_gap:
        prov = replace(prov, graph_capture_gap=_env_str(gap_slot.value))
    return Slot.of(prov)


def _environment_pairs(value: JsonValue, label: str) -> JsonObject:
    if is_wire_null(value) or not value:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, (tuple, list)):
        pairs: JsonObject = {}
        for item in value:
            key, entry = wire_array(item, label)
            pairs[_string(key, label)] = entry
        return pairs
    raise ModelingError(f"invalid_runtime_environment:{label}")


def _environment_integer(value: JsonValue, name: str) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"invalid_runtime_environment_integer:{name}")


def _decode_typed_runtime_sections(
    kwargs: JsonObject,
) -> tuple[
    Slot[RuntimeEnvironmentDeclaration],
    RuntimeStackContext,
    RuntimeAdmissionPolicy,
    RuntimeSpeculativeInput,
    RuntimeShardingOverrides,
    RuntimeExecutionOverrides,
    RuntimeMediaEngramInput,
    Slot[SingleSpineContractReceipt],
    Slot[ProfilerProvenance],
    frozenset[str],
]:
    env_raw = _value(kwargs, "environment")
    env_slot = (
        Slot.of(_environment_from_mapping(wire_mapping(env_raw, "runtime_environment_invalid")))
        if not is_wire_null(env_raw) else EMPTY_SLOT
    )
    sc_map = _value(kwargs, "stack_context")
    stack_ctx = (
        RuntimeStackContext.from_mapping(wire_mapping(sc_map, "runtime_stack_context_invalid"))
        if not is_wire_null(sc_map) else _DEFAULT_RUNTIME_STACK_CONTEXT
    )
    adm_map = _value(kwargs, "admission")
    admission_cfg = (
        RuntimeAdmissionPolicy.from_mapping(wire_mapping(adm_map, "runtime_admission_invalid"))
        if not is_wire_null(adm_map) else _DEFAULT_RUNTIME_ADMISSION
    )
    spec_map = _value(kwargs, "speculative_input")
    spec_cfg = (
        RuntimeSpeculativeInput.from_mapping(wire_mapping(spec_map, "runtime_speculative_input_invalid"))
        if not is_wire_null(spec_map) else _DEFAULT_RUNTIME_SPECULATIVE
    )
    shard_map = _value(kwargs, "sharding_overrides")
    shard_cfg = (
        RuntimeShardingOverrides.from_mapping(wire_mapping(shard_map, "runtime_sharding_overrides_invalid"))
        if not is_wire_null(shard_map) else _DEFAULT_RUNTIME_SHARDING
    )
    exec_map = _value(kwargs, "execution_overrides")
    exec_cfg = (
        RuntimeExecutionOverrides.from_mapping(wire_mapping(exec_map, "runtime_execution_overrides_invalid"))
        if not is_wire_null(exec_map) else _DEFAULT_RUNTIME_EXECUTION
    )
    media_map = _value(kwargs, "media_engram")
    media_cfg = (
        RuntimeMediaEngramInput.from_mapping(wire_mapping(media_map, "runtime_media_engram_invalid"))
        if not is_wire_null(media_map) else _DEFAULT_RUNTIME_MEDIA_ENGRAM
    )
    spine_map = _value(kwargs, "spine_contract")
    spine_slot = (
        Slot.of(SingleSpineContractReceipt.from_mapping(wire_mapping(spine_map, "runtime_spine_contract_invalid")))
        if not is_wire_null(spine_map) else EMPTY_SLOT
    )
    prov_map = _value(kwargs, "profiler_provenance")
    prov_slot = (
        Slot.of(ProfilerProvenance.from_mapping(wire_mapping(prov_map, "runtime_profiler_provenance_invalid")))
        if not is_wire_null(prov_map) else EMPTY_SLOT
    )
    explicit_sections = frozenset(
        sec for sec in _TYPED_RUNTIME_SECTIONS if sec in kwargs and not is_wire_null(kwargs[sec])
    )
    if "recover_ssm" in kwargs and not is_wire_null(kwargs["recover_ssm"]):
        explicit_sections = explicit_sections | frozenset({"recover_ssm"})
    return (
        env_slot, stack_ctx, admission_cfg, spec_cfg, shard_cfg,
        exec_cfg, media_cfg, spine_slot, prov_slot, explicit_sections,
    )


def _hydrate_software_wire_sections(
    wire_entries: tuple[tuple[str, JsonValue], ...],
    explicit_sections: frozenset[str],
    environment: Slot[RuntimeEnvironmentDeclaration],
    stack_context: RuntimeStackContext,
    admission: RuntimeAdmissionPolicy,
    speculative_input: RuntimeSpeculativeInput,
    sharding_overrides: RuntimeShardingOverrides,
    execution_overrides: RuntimeExecutionOverrides,
    media_engram: RuntimeMediaEngramInput,
    spine_contract: Slot[SingleSpineContractReceipt],
    profiler_provenance: Slot[ProfilerProvenance],
    recover_ssm: bool,
) -> tuple[
    Slot[RuntimeEnvironmentDeclaration],
    RuntimeStackContext,
    RuntimeAdmissionPolicy,
    RuntimeSpeculativeInput,
    RuntimeShardingOverrides,
    RuntimeExecutionOverrides,
    RuntimeMediaEngramInput,
    Slot[SingleSpineContractReceipt],
    Slot[ProfilerProvenance],
    bool,
]:
    """Hydrate typed ``Software`` sections from JSON wire ``metadata`` at ``from_mapping`` ingress."""
    if not wire_entries:
        return (
            environment, stack_context, admission, speculative_input,
            sharding_overrides, execution_overrides, media_engram, spine_contract, profiler_provenance, recover_ssm,
        )
    cur_keys = frozenset(key for key, _ in wire_entries)
    if (
        "recover_ssm" in cur_keys
        and "recover_ssm" not in explicit_sections
        and not speculative_input.speculative_policy.present
    ):
        ssm_slot = _meta_entry(wire_entries, "recover_ssm")
        recover_ssm = _env_bool(ssm_slot.value) if ssm_slot.present else False
    if (cur_keys & _ENV_META_KEYS) and not environment.present and "environment" not in explicit_sections:
        environment = Slot.of(_resolve_environment_from_metadata(wire_entries))
    if (
        (cur_keys & _STACK_CONTEXT_META_KEYS)
        and stack_context == _DEFAULT_RUNTIME_STACK_CONTEXT
        and "stack_context" not in explicit_sections
    ):
        stack_context = _hydrate_runtime_stack_context_wire(wire_entries)
    if (
        (cur_keys & _ADMISSION_META_KEYS)
        and admission == _DEFAULT_RUNTIME_ADMISSION
        and "admission" not in explicit_sections
    ):
        admission = _hydrate_runtime_admission_wire(wire_entries)
    if (
        (cur_keys & _SPECULATIVE_META_KEYS)
        and speculative_input == _DEFAULT_RUNTIME_SPECULATIVE
        and "speculative_input" not in explicit_sections
    ):
        speculative_input = _hydrate_runtime_speculative_wire(wire_entries)
    if (
        (cur_keys & _SHARDING_META_KEYS)
        and sharding_overrides == _DEFAULT_RUNTIME_SHARDING
        and "sharding_overrides" not in explicit_sections
    ):
        sharding_overrides = _hydrate_runtime_sharding_wire(wire_entries)
    if (
        (cur_keys & _EXECUTION_META_KEYS)
        and execution_overrides == _DEFAULT_RUNTIME_EXECUTION
        and "execution_overrides" not in explicit_sections
    ):
        execution_overrides = _hydrate_runtime_execution_wire(wire_entries)
    if (
        (cur_keys & _MEDIA_ENGRAM_META_KEYS)
        and media_engram == _DEFAULT_RUNTIME_MEDIA_ENGRAM
        and "media_engram" not in explicit_sections
    ):
        media_engram = _hydrate_runtime_media_engram_wire(wire_entries)
    if (cur_keys & _SPINE_META_KEYS) and not spine_contract.present and "spine_contract" not in explicit_sections:
        spine_contract = _hydrate_single_spine_wire(wire_entries)
    if (
        (cur_keys & _PROFILER_PROV_META_KEYS)
        and not profiler_provenance.present
        and "profiler_provenance" not in explicit_sections
    ):
        profiler_provenance = _hydrate_profiler_provenance_wire(wire_entries)
    return (
        environment, stack_context, admission, speculative_input,
        sharding_overrides, execution_overrides, media_engram, spine_contract, profiler_provenance, recover_ssm,
    )


def _validate_software_record(result: Software) -> None:
    if not 0 < result.gpu_memory_utilization <= 1:
        raise ModelingError("memory_utilization_must_be_in_0_1")
    if min(
        result.max_num_batched_tokens, result.max_num_seqs, result.max_model_len,
        result.kv_block_size, result.pp_microbatches,
    ) < 1:
        raise ModelingError("scheduler_capacities_must_be_positive")
    if result.moe_recipe not in {"alltoall", "mc2", "tp_join_reduce",
                                 "local_expert_reduce"} or result.mc2_chunks < 1:
        raise ModelingError("moe_requires_registered_recipe_and_positive_mc2_chunks")
    if result.final_norm_scope not in {"all", "selected"}:
        raise ModelingError("final_norm_scope_requires_all_or_selected")
    if not isinstance(result.recover_ssm, bool):
        raise ModelingError("runtime_recover_ssm_invalid")
    runtime_features.validate_runtime_features(result)


_DEFAULT_KV_BLOCK_SIZE = 128
_DEFAULT_MTP_ACCEPTANCE: Slot[float] = Slot.of(1.0)
_EMPTY_JSON_MAPPING: Mapping[str, JsonValue] = MappingProxyType({})
_EMPTY_TREE_MAPPING: Mapping[str, JsonTree] = MappingProxyType({})
_DEFAULT_PARALLEL_SPEC = ParallelSpec()
_DEFAULT_RUNTIME_STACK_CONTEXT = RuntimeStackContext()
_DEFAULT_RUNTIME_ADMISSION = RuntimeAdmissionPolicy()
_DEFAULT_RUNTIME_SPECULATIVE = RuntimeSpeculativeInput()
_DEFAULT_RUNTIME_SHARDING = RuntimeShardingOverrides()
_DEFAULT_RUNTIME_EXECUTION = RuntimeExecutionOverrides()
_DEFAULT_RUNTIME_MEDIA_ENGRAM = RuntimeMediaEngramInput()
_DEFAULT_RUNTIME_ENVIRONMENT = RuntimeEnvironmentDeclaration(
    expansion_mode="",
    stack_expansion_mode="",
    task_queue_level=2,
    hccl_buffsize_mib=DEFAULT_HCCL_BUFFSIZE_MIB,
    hccl_buffsize_ep_mib=EMPTY_SLOT,
    hccl_intra_roce_enable=False,
    hccl_intra_pcie_enable=False,
    hccl_algorithms=EMPTY_SLOT,
    hccl_algo_overrides=(),
    allocator_settings="",
    cann_version="9.3",
    packages=ProviderPackageDeclaration(),
    configured_hccl_buffsize_mib=EMPTY_SLOT,
)


@dataclass(frozen=True, slots=True)
class _SoftwareFields:
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 256
    max_model_len: int = 32768
    max_num_input_tokens: Slot[int] = EMPTY_SLOT
    enable_chunked_prefill: bool = True
    kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE
    kv_block_size_defaulted: bool = field(default=True, kw_only=True)
    gpu_memory_utilization: float = .9
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT
    pp_microbatches: int = 1
    async_scheduling: bool = False
    graph_mode: str = "auto"
    graph_capture_mode: str = "full"
    enable_torch_compile: bool = True
    enable_npugraph_ex: bool = True
    graph_buckets: tuple[int, ...] = ()
    graph_capture_keys: tuple[int, ...] = ()
    piecewise_capture_keys: tuple[int, ...] = ()
    decode_cudagraph_capture_request_sizes: tuple[int, ...] = ()
    mixed_mode: str = "none"
    splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT
    invalid_full_modes: bool = False
    ep_alltoall_high_throughput: bool = False
    multistream_overlap_shared_expert: bool = False
    moe_recipe: str = "alltoall"
    mc2_chunks: int = 4
    mtp_acceptance_length: Slot[float] = Slot.of(1.0)
    acceptance_source: Slot[SpeculativeAcceptanceSource] = EMPTY_SLOT
    mtp_acceptance_by_output_tokens: tuple[tuple[int, float], ...] = ()
    recover_ssm: bool = False
    dspark: Slot[DsparkSpec] = EMPTY_SLOT
    engram_cpu_offload: bool = False
    stack_impl: str = ""
    stack_version: str = ""
    kernel_format: str = ""
    kernels: JsonObject = field(default_factory=dict)
    submission: Mapping[str, JsonTree] = field(default_factory=dict)
    serving_io: JsonObject = field(default_factory=dict)
    attention_policy: JsonObject = field(default_factory=dict)
    routing: JsonObject = field(default_factory=dict)
    tensor_layouts: JsonObject = field(default_factory=dict)
    final_norm_scope: str = "all"
    lowering_passes: tuple[str, ...] = ("activation_quantization",)
    memory: JsonObject = field(default_factory=dict)
    engine_feature_essence: Slot[EngineFeatureEssenceIR] = field(default=EMPTY_SLOT, repr=False, kw_only=True)
    resolved_moe_comm: Slot[ResolvedMoeComm] = field(default=EMPTY_SLOT, repr=False, kw_only=True)
    #: AllToAll/AllToAllV startup model: legacy, ring, log2, concurrent
    #: (direct/concurrent normalize here) or topology (declared by hardware).
    collective_startup_mode: str = "legacy"
    #: ``auto`` resolves eligible generic packed FP4 work on FP8 hardware.
    matrix_compute_policy: str = "auto"
    #: Shared prefix pools assert that equal keys denote equal immutable tokens.
    prefix_cache_mode: str = "private"
    #: Whether the semantic indexer reuses a physical prefix across queries.
    prefix_read_mode: str = "auto"
    #: Homogeneous cohort semantic-graph reuse: off, auto or require.
    homogeneous_graph_reuse: str = "off"
    environment: Slot[RuntimeEnvironmentDeclaration] = field(default=EMPTY_SLOT, kw_only=True)
    stack_context: RuntimeStackContext = field(default_factory=RuntimeStackContext, kw_only=True)
    admission: RuntimeAdmissionPolicy = field(default_factory=RuntimeAdmissionPolicy, kw_only=True)
    speculative_input: RuntimeSpeculativeInput = field(default_factory=RuntimeSpeculativeInput, kw_only=True)
    sharding_overrides: RuntimeShardingOverrides = field(default_factory=RuntimeShardingOverrides, kw_only=True)
    execution_overrides: RuntimeExecutionOverrides = field(default_factory=RuntimeExecutionOverrides, kw_only=True)
    media_engram: RuntimeMediaEngramInput = field(default_factory=RuntimeMediaEngramInput, kw_only=True)
    spine_contract: Slot[SingleSpineContractReceipt] = field(default=EMPTY_SLOT, kw_only=True)
    profiler_provenance: Slot[ProfilerProvenance] = field(default=EMPTY_SLOT, kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class Software(_SoftwareFields):
    def __init__(
        self,
        max_num_batched_tokens: int = 16384,
        max_num_seqs: int = 256,
        max_model_len: int = 32768,
        max_num_input_tokens: Slot[int] = EMPTY_SLOT,
        enable_chunked_prefill: bool = True,
        kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE,
        gpu_memory_utilization: float = .9,
        parallel: ParallelSpec = _DEFAULT_PARALLEL_SPEC,
        pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT,
        pp_microbatches: int = 1,
        async_scheduling: bool = False,
        graph_mode: str = "auto",
        graph_capture_mode: str = "full",
        enable_torch_compile: bool = True,
        enable_npugraph_ex: bool = True,
        graph_buckets: tuple[int, ...] = (),
        graph_capture_keys: tuple[int, ...] = (),
        piecewise_capture_keys: tuple[int, ...] = (),
        decode_cudagraph_capture_request_sizes: tuple[int, ...] = (),
        mixed_mode: str = "none",
        splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT,
        invalid_full_modes: bool = False,
        ep_alltoall_high_throughput: bool = False,
        multistream_overlap_shared_expert: bool = False,
        moe_recipe: str = "alltoall",
        mc2_chunks: int = 4,
        mtp_acceptance_length: Slot[float] = _DEFAULT_MTP_ACCEPTANCE,
        acceptance_source: Slot[SpeculativeAcceptanceSource] = EMPTY_SLOT,
        mtp_acceptance_by_output_tokens: tuple[tuple[int, float], ...] = (),
        recover_ssm: bool = False,
        dspark: Slot[DsparkSpec] = EMPTY_SLOT,
        engram_cpu_offload: bool = False,
        stack_impl: str = "",
        stack_version: str = "",
        kernel_format: str = "",
        kernels: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        submission: Mapping[str, JsonTree] = _EMPTY_TREE_MAPPING,
        serving_io: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        attention_policy: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        routing: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        tensor_layouts: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        final_norm_scope: str = "all",
        lowering_passes: tuple[str, ...] = ("activation_quantization",),
        memory: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        collective_startup_mode: str = "legacy",
        matrix_compute_policy: str = "auto",
        prefix_cache_mode: str = "private",
        prefix_read_mode: str = "auto",
        homogeneous_graph_reuse: str = "off",
        *,
        kv_block_size_defaulted: bool = True,
        engine_feature_essence: Slot[EngineFeatureEssenceIR] = EMPTY_SLOT,
        resolved_moe_comm: Slot[ResolvedMoeComm] = EMPTY_SLOT,
        environment: Slot[RuntimeEnvironmentDeclaration] = EMPTY_SLOT,
        stack_context: RuntimeStackContext = _DEFAULT_RUNTIME_STACK_CONTEXT,
        admission: RuntimeAdmissionPolicy = _DEFAULT_RUNTIME_ADMISSION,
        speculative_input: RuntimeSpeculativeInput = _DEFAULT_RUNTIME_SPECULATIVE,
        sharding_overrides: RuntimeShardingOverrides = _DEFAULT_RUNTIME_SHARDING,
        execution_overrides: RuntimeExecutionOverrides = _DEFAULT_RUNTIME_EXECUTION,
        media_engram: RuntimeMediaEngramInput = _DEFAULT_RUNTIME_MEDIA_ENGRAM,
        spine_contract: Slot[SingleSpineContractReceipt] = EMPTY_SLOT,
        profiler_provenance: Slot[ProfilerProvenance] = EMPTY_SLOT,
    ) -> None:
        _flag(enable_torch_compile, "runtime_feature_invalid:enable_torch_compile")
        _flag(enable_npugraph_ex, "runtime_feature_invalid:enable_npugraph_ex")
        _SoftwareFields.__init__(
            self,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_num_input_tokens=max_num_input_tokens,
            enable_chunked_prefill=enable_chunked_prefill,
            kv_block_size=kv_block_size,
            kv_block_size_defaulted=kv_block_size_defaulted,
            gpu_memory_utilization=gpu_memory_utilization,
            parallel=parallel,
            pp_layer_partition=pp_layer_partition,
            pp_microbatches=pp_microbatches,
            async_scheduling=async_scheduling,
            graph_mode=graph_mode,
            graph_capture_mode=graph_capture_mode,
            enable_torch_compile=enable_torch_compile,
            enable_npugraph_ex=enable_npugraph_ex,
            graph_buckets=graph_buckets,
            graph_capture_keys=graph_capture_keys,
            piecewise_capture_keys=piecewise_capture_keys,
            decode_cudagraph_capture_request_sizes=decode_cudagraph_capture_request_sizes,
            mixed_mode=mixed_mode,
            splitting_ops=splitting_ops,
            invalid_full_modes=invalid_full_modes,
            ep_alltoall_high_throughput=ep_alltoall_high_throughput,
            multistream_overlap_shared_expert=multistream_overlap_shared_expert,
            moe_recipe=moe_recipe,
            mc2_chunks=mc2_chunks,
            mtp_acceptance_length=mtp_acceptance_length,
            acceptance_source=acceptance_source,
            mtp_acceptance_by_output_tokens=mtp_acceptance_by_output_tokens,
            recover_ssm=recover_ssm,
            dspark=dspark,
            engram_cpu_offload=engram_cpu_offload,
            stack_impl=stack_impl,
            stack_version=stack_version,
            kernel_format=kernel_format,
            kernels={} if kernels is _EMPTY_JSON_MAPPING else dict(kernels),
            submission={} if submission is _EMPTY_TREE_MAPPING else submission,
            serving_io={} if serving_io is _EMPTY_JSON_MAPPING else dict(serving_io),
            attention_policy={} if attention_policy is _EMPTY_JSON_MAPPING else dict(attention_policy),
            routing={} if routing is _EMPTY_JSON_MAPPING else dict(routing),
            tensor_layouts={} if tensor_layouts is _EMPTY_JSON_MAPPING else dict(tensor_layouts),
            final_norm_scope=final_norm_scope,
            lowering_passes=lowering_passes,
            memory={} if memory is _EMPTY_JSON_MAPPING else dict(memory),
            engine_feature_essence=engine_feature_essence,
            resolved_moe_comm=resolved_moe_comm,
            collective_startup_mode=collective_startup_mode,
            matrix_compute_policy=matrix_compute_policy,
            prefix_cache_mode=prefix_cache_mode,
            prefix_read_mode=prefix_read_mode,
            homogeneous_graph_reuse=homogeneous_graph_reuse,
            environment=environment,
            stack_context=stack_context,
            admission=admission,
            speculative_input=speculative_input,
            sharding_overrides=sharding_overrides,
            execution_overrides=execution_overrides,
            media_engram=media_engram,
            spine_contract=spine_contract,
            profiler_provenance=profiler_provenance,
        )

    @property
    def kv_block_size_override(self) -> Slot[int]:
        if self.kv_block_size_defaulted and self.kv_block_size == _DEFAULT_KV_BLOCK_SIZE:
            return EMPTY_SLOT
        return Slot.of(self.kv_block_size)

    def mtp_acceptance_for_output(self, output_tokens: int) -> Slot[float]:
        for length, mean in reversed(self.mtp_acceptance_by_output_tokens):
            if length == output_tokens:
                return Slot.of(mean)
        return self.mtp_acceptance_length

    @property
    def environment_declaration(self) -> RuntimeEnvironmentDeclaration:
        """Resolve precedence across stack recommendations and caller launch inputs."""
        if self.environment.present:
            return self.environment.value
        return _DEFAULT_RUNTIME_ENVIRONMENT

    @property
    def model_runner_v2(self) -> bool:
        return self.stack_context.model_runner_v2.value_or(False)

    @property
    def npugraph_ex_enabled(self) -> bool:
        return self.enable_npugraph_ex and self.enable_torch_compile and (
            self.graph_capture_mode == "full" or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        )

    @property
    def captured_execution_mode(self) -> str:
        """Return declared raw capture mode (preserving ``FULL_AND_PIECEWISE`` and ``DECODE_ONLY_GRAPH_CAPTURE``)."""
        return self.stack_context.captured_execution_mode

    @property
    def supports_full_decode_capture(self) -> bool:
        """True when decode steps may select full-graph capture (including ``FULL_AND_PIECEWISE``)."""
        return (
            not self.invalid_full_modes
            and (
                self.graph_capture_mode == "full"
                or self.captured_execution_mode == "FULL_AND_PIECEWISE"
            )
        )

    @property
    def supports_full_prefill_capture(self) -> bool:
        """True when prefill steps may select full-graph capture (excludes ``DECODE_ONLY_GRAPH_CAPTURE``)."""
        return (
            not self.invalid_full_modes
            and self.graph_capture_mode == "full"
            and "prefill" in _CUDAGRAPH_MODES[self.captured_execution_mode or "FULL"][1]
        )

    @property
    def supports_piecewise_capture(self) -> bool:
        """True when piecewise capture is eligible (``piecewise`` or ``FULL_AND_PIECEWISE``)."""
        return (
            self.graph_capture_mode == "piecewise"
            or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        )

    def effective_capture_scope(self, phase: str, *, uniform: bool = True) -> str:
        """Resolve non-lossy capture scope for ``phase`` without collapsing ``FULL_AND_PIECEWISE``."""
        if self.graph_mode.lower() in {"none", "off", "eager", "disabled"} or self.ep_alltoall_high_throughput:
            return "none"
        norm_phase = str(phase or "").strip().lower()
        if norm_phase == "decode" and uniform and self.supports_full_decode_capture:
            return "full"
        if norm_phase == "prefill" and uniform and self.supports_full_prefill_capture:
            return "full"
        if self.supports_piecewise_capture and (
            norm_phase in {"decode", "prefill"}
            or self.mixed_mode not in {"none", "off"}
            or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        ):
            return "piecewise"
        return "none"

    @staticmethod
    def parallel_mapping(raw: Mapping[str, JsonValue]) -> JsonObject:
        """Combine the two accepted axis locations without hiding a declaration."""
        parallel = dict(_optional_mapping(_value(raw, "parallel"), "runtime_parallel_invalid"))
        for key in raw.keys() & _PARALLEL_FIELDS:
            if key in parallel and parallel[key] != raw[key]:
                raise ModelingError(f"runtime_parallel_conflict:{key}")
            parallel[key] = raw[key]
        # A partial edit must update the physical axis, not leave a shadow alias.
        for alias, name in (("dcp", "cp"), ("prefill_context_parallel_size", "pcp"),
                            ("context_parallel_plan", "cp_plan"), ("etp", "expert_tp")):
            if alias in parallel:
                if name in parallel and parallel[name] != parallel[alias]:
                    raise ModelingError(f"runtime_parallel_conflict:{name}:{alias}")
                parallel[name] = parallel.pop(alias)
        return parallel

    @staticmethod
    def _prepare_mapping_fields(
        raw: Mapping[str, JsonValue], defaults: Software,
    ) -> tuple[JsonObject, JsonObject]:
        aliases = {"compilation_config", "all2all_backend", "block_size", "metadata", *PROVIDER_DECLARATION_FIELDS}
        unknown = raw.keys() - _RUNTIME_FIELDS - _PARALLEL_FIELDS - aliases
        if unknown:
            raise ModelingError("runtime_unknown_fields:" + ",".join(sorted(unknown)))
        kwargs: JsonObject = {key: value for key, value in raw.items() if key in _RUNTIME_FIELDS}
        extensions = _declarations(_value(raw, "metadata"))
        for key in PROVIDER_DECLARATION_FIELDS:
            if key in raw:
                _merge_extension(extensions, key, raw[key])
        compiled = _compilation_fields(raw, extensions, defaults.graph_capture_mode)
        for key, value in compiled.items():
            if key in kwargs and key in {"graph_capture_keys", "piecewise_capture_keys",
                                         "decode_cudagraph_capture_request_sizes"}:
                kwargs[key] = list(_capture_sizes(kwargs[key], f"runtime_{key}_invalid"))
            if key in kwargs and kwargs[key] != value and key != "splitting_ops":
                raise ModelingError(f"runtime_compilation_conflict:{key}")
            kwargs[key] = value
        backend = _value(raw, "all2all_backend")
        if not is_wire_null(backend):
            entry = _ALL2ALL_BACKENDS.get(str(backend).strip().lower())
            if entry is None:
                raise ModelingError(f"runtime_all2all_backend_unsupported:{backend}")
            recipe, high_throughput = entry
            if "moe_recipe" in kwargs and kwargs["moe_recipe"] != recipe:
                raise ModelingError(
                    f"runtime_all2all_backend_conflict:moe_recipe:"
                    f"{kwargs['moe_recipe']}!={recipe}")
            if ("ep_alltoall_high_throughput" in kwargs
                    and bool(kwargs["ep_alltoall_high_throughput"]) != high_throughput
                    and str(backend).strip().lower().startswith("ep_alltoall")):
                raise ModelingError(
                    "runtime_all2all_backend_conflict:ep_alltoall_high_throughput")
            kwargs["moe_recipe"] = recipe
            kwargs["ep_alltoall_high_throughput"] = high_throughput
            _merge_extension(extensions, "all2all_backend", str(backend))
            extensions["all2all_backend"] = str(backend).strip().lower()
        if not is_wire_null(_value(raw, "block_size")):
            block = raw["block_size"]
            if isinstance(block, bool) or not isinstance(block, int) or block < 1:
                raise ModelingError("runtime_block_size_invalid")
            if "kv_block_size" in kwargs and kwargs["kv_block_size"] != block:
                raise ModelingError(
                    f"runtime_block_size_conflict:{kwargs['kv_block_size']}!={block}")
            kwargs["kv_block_size"] = block
        request_sizes = _capture_sizes(_value(kwargs, "decode_cudagraph_capture_request_sizes"),
                                       "runtime_decode_cudagraph_capture_request_sizes_invalid")
        if request_sizes:
            kwargs["decode_cudagraph_capture_request_sizes"] = list(request_sizes)
            kwargs.setdefault("graph_capture_keys", list(request_sizes))
        if "spec_method" in extensions:
            method = normalize_speculative_method(project_json(extensions["spec_method"]))
            if method.present:
                extensions["spec_method"] = method.value
            else:
                extensions.pop("spec_method")
        return kwargs, extensions

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> Software:
        from mindie_agent.sim.ir.stack_protocol import stack_wire_codec

        defaults = _DEFAULT_SOFTWARE
        raw = runtime_features.normalize_runtime_features(stack_wire_codec().normalize_wire(raw))
        kwargs, extensions = cls._prepare_mapping_fields(raw, defaults)
        partition = _integers(kwargs, "pp_layer_partition")
        draft = _value(kwargs, "dspark")
        graph_capture_mode = _string(
            kwargs.get("graph_capture_mode", defaults.graph_capture_mode), "runtime_graph_capture_mode_invalid",
        )
        enable_torch_compile = _flag(
            kwargs.get("enable_torch_compile", defaults.enable_torch_compile), "runtime_enable_torch_compile_invalid",
        )
        enable_npugraph_ex = _flag(
            kwargs.get("enable_npugraph_ex", defaults.enable_npugraph_ex), "runtime_enable_npugraph_ex_invalid",
        )
        captured_mode = _optional_text(_value(extensions, "captured_execution_mode")).strip().upper()
        if not captured_mode and "stack_context" in kwargs and isinstance(kwargs["stack_context"], Mapping):
            sc_raw = kwargs["stack_context"]
            if "captured_execution_mode" in sc_raw:
                captured_mode = _optional_text(sc_raw["captured_execution_mode"]).strip().upper()
        enable_npugraph_ex = enable_npugraph_ex and enable_torch_compile and (
            graph_capture_mode == "full" or captured_mode == "FULL_AND_PIECEWISE"
        )
        (
            env_slot, stack_ctx, admission_cfg, spec_cfg, shard_cfg,
            exec_cfg, media_cfg, spine_slot, prov_slot, explicit_sections,
        ) = _decode_typed_runtime_sections(kwargs)
        recover_ssm_val = (
            _flag(kwargs["recover_ssm"], "runtime_recover_ssm_invalid")
            if "recover_ssm" in kwargs else False
        )
        if extensions:
            (
                env_slot, stack_ctx, admission_cfg, spec_cfg, shard_cfg,
                exec_cfg, media_cfg, spine_slot, prov_slot, recover_ssm_val,
            ) = _hydrate_software_wire_sections(
                tuple(sorted(extensions.items())),
                explicit_sections,
                env_slot, stack_ctx, admission_cfg, spec_cfg, shard_cfg,
                exec_cfg, media_cfg, spine_slot, prov_slot, recover_ssm_val,
            )
        result = cls(
            max_num_batched_tokens=_integer(kwargs.get("max_num_batched_tokens", defaults.max_num_batched_tokens), "runtime_max_num_batched_tokens_invalid"),
            max_num_seqs=_integer(kwargs.get("max_num_seqs", defaults.max_num_seqs), "runtime_max_num_seqs_invalid"),
            max_model_len=_integer(kwargs.get("max_model_len", defaults.max_model_len), "runtime_max_model_len_invalid"),
            max_num_input_tokens=decode_slot(_value(kwargs, "max_num_input_tokens"), _integer, "runtime_max_num_input_tokens_invalid"),
            enable_chunked_prefill=_flag(kwargs.get("enable_chunked_prefill", defaults.enable_chunked_prefill), "runtime_enable_chunked_prefill_invalid"),
            kv_block_size=_integer(kwargs.get("kv_block_size", defaults.kv_block_size), "runtime_kv_block_size_invalid"),
            kv_block_size_defaulted="kv_block_size" not in kwargs,
            gpu_memory_utilization=_number(kwargs.get("gpu_memory_utilization", defaults.gpu_memory_utilization), "runtime_gpu_memory_utilization_invalid"),
            parallel=ParallelSpec.from_mapping(cls.parallel_mapping(raw)),
            pp_layer_partition=Slot.of(partition) if partition else EMPTY_SLOT,
            pp_microbatches=_integer(kwargs.get("pp_microbatches", defaults.pp_microbatches), "runtime_pp_microbatches_invalid"),
            async_scheduling=_flag(kwargs.get("async_scheduling", defaults.async_scheduling), "runtime_async_scheduling_invalid"),
            graph_mode=_string(kwargs.get("graph_mode", defaults.graph_mode), "runtime_graph_mode_invalid"),
            graph_capture_mode=graph_capture_mode,
            enable_torch_compile=enable_torch_compile,
            enable_npugraph_ex=enable_npugraph_ex,
            graph_buckets=_integers(kwargs, "graph_buckets"),
            graph_capture_keys=_integers(kwargs, "graph_capture_keys"),
            piecewise_capture_keys=_integers(kwargs, "piecewise_capture_keys"),
            decode_cudagraph_capture_request_sizes=_integers(kwargs, "decode_cudagraph_capture_request_sizes"),
            mixed_mode=_string(kwargs.get("mixed_mode", defaults.mixed_mode), "runtime_mixed_mode_invalid"),
            splitting_ops=_compilation_ops(kwargs, "splitting_ops"),
            invalid_full_modes=_flag(kwargs.get("invalid_full_modes", defaults.invalid_full_modes), "runtime_invalid_full_modes_invalid"),
            ep_alltoall_high_throughput=_flag(kwargs.get("ep_alltoall_high_throughput", defaults.ep_alltoall_high_throughput), "runtime_ep_alltoall_high_throughput_invalid"),
            multistream_overlap_shared_expert=_flag(kwargs.get("multistream_overlap_shared_expert", defaults.multistream_overlap_shared_expert), "runtime_multistream_overlap_shared_expert_invalid"),
            moe_recipe=_string(kwargs.get("moe_recipe", defaults.moe_recipe), "runtime_moe_recipe_invalid"),
            mc2_chunks=_integer(kwargs.get("mc2_chunks", defaults.mc2_chunks), "runtime_mc2_chunks_invalid"),
            mtp_acceptance_length=decode_slot(kwargs.get("mtp_acceptance_length", 1), _number, "runtime_mtp_acceptance_length_invalid"),
            acceptance_source=decode_slot(_value(kwargs, "acceptance_source"), _acceptance_source, "runtime_acceptance_source_invalid"),
            mtp_acceptance_by_output_tokens=_acceptance_by_output_tokens(kwargs.get("mtp_acceptance_by_output_tokens", [])),
            recover_ssm=recover_ssm_val,
            dspark=Slot.of(DsparkSpec.from_mapping(wire_mapping(draft, "runtime_dspark_invalid"))) if not is_wire_null(draft) else EMPTY_SLOT,
            engram_cpu_offload=_flag(kwargs.get("engram_cpu_offload", defaults.engram_cpu_offload), "runtime_engram_cpu_offload_invalid"),
            stack_impl=_string(kwargs.get("stack_impl", defaults.stack_impl), "runtime_stack_impl_invalid"),
            stack_version=_string(kwargs.get("stack_version", defaults.stack_version), "runtime_stack_version_invalid"),
            kernel_format=_string(kwargs.get("kernel_format", defaults.kernel_format), "runtime_kernel_format_invalid"),
            kernels=_optional_mapping(_value(kwargs, "kernels"), "runtime_kernels_invalid"),
            submission=_optional_mapping(_value(kwargs, "submission"), "runtime_submission_invalid"),
            serving_io=_optional_mapping(_value(kwargs, "serving_io"), "runtime_serving_io_invalid"),
            attention_policy=_optional_mapping(_value(kwargs, "attention_policy"), "runtime_attention_policy_invalid"),
            routing=_optional_mapping(_value(kwargs, "routing"), "runtime_routing_invalid"),
            tensor_layouts=_optional_mapping(_value(kwargs, "tensor_layouts"), "runtime_tensor_layouts_invalid"),
            final_norm_scope=_string(kwargs.get("final_norm_scope", defaults.final_norm_scope), "runtime_final_norm_scope_invalid"),
            lowering_passes=_string_tuple(kwargs.get("lowering_passes", list(defaults.lowering_passes)), "runtime_lowering_passes_invalid"),
            memory=_optional_mapping(_value(kwargs, "memory"), "runtime_memory_invalid"),
            collective_startup_mode=_string(kwargs.get("collective_startup_mode", defaults.collective_startup_mode), "runtime_collective_startup_mode_invalid"),
            matrix_compute_policy=_string(kwargs.get("matrix_compute_policy", defaults.matrix_compute_policy), "runtime_matrix_compute_policy_invalid"),
            prefix_cache_mode=_string(kwargs.get("prefix_cache_mode", defaults.prefix_cache_mode), "runtime_prefix_cache_mode_invalid"),
            prefix_read_mode=_string(kwargs.get("prefix_read_mode", defaults.prefix_read_mode), "runtime_prefix_read_mode_invalid"),
            homogeneous_graph_reuse=_string(kwargs.get("homogeneous_graph_reuse", defaults.homogeneous_graph_reuse), "runtime_homogeneous_graph_reuse_invalid"),
            environment=env_slot,
            stack_context=stack_ctx,
            admission=admission_cfg,
            speculative_input=spec_cfg,
            sharding_overrides=shard_cfg,
            execution_overrides=exec_cfg,
            media_engram=media_cfg,
            spine_contract=spine_slot,
            profiler_provenance=prov_slot,
        )
        _validate_software_record(result)
        return result

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        out: JsonObject = {
            "max_num_batched_tokens": encode(self.max_num_batched_tokens),
            "max_num_seqs": encode(self.max_num_seqs),
            "max_model_len": encode(self.max_model_len),
            "max_num_input_tokens": encode(self.max_num_input_tokens),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            **({"kv_block_size": encode(self.kv_block_size)} if self.kv_block_size_override.present else {}),
            "gpu_memory_utilization": encode(self.gpu_memory_utilization),
            "parallel": self.parallel.to_dict(),
            "pp_layer_partition": encode(self.pp_layer_partition.value_or(())),
            "pp_microbatches": encode(self.pp_microbatches),
            "async_scheduling": encode(self.async_scheduling),
            "graph_mode": encode(self.graph_mode),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "enable_npugraph_ex": self.npugraph_ex_enabled,
            "graph_buckets": encode(self.graph_buckets),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "piecewise_capture_keys": encode(self.piecewise_capture_keys),
            "decode_cudagraph_capture_request_sizes": encode(self.decode_cudagraph_capture_request_sizes),
            "mixed_mode": encode(self.mixed_mode),
            "splitting_ops": encode(self.splitting_ops),
            "invalid_full_modes": encode(self.invalid_full_modes),
            "ep_alltoall_high_throughput": encode(self.ep_alltoall_high_throughput),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "moe_recipe": encode(self.moe_recipe),
            "mc2_chunks": encode(self.mc2_chunks),
            "mtp_acceptance_length": encode(self.mtp_acceptance_length),
            "acceptance_source": encode(self.acceptance_source),
            "mtp_acceptance_by_output_tokens": encode(self.mtp_acceptance_by_output_tokens),
            "recover_ssm": encode(self.recover_ssm),
            "dspark": encode(self.dspark.value) if self.dspark.present else JsonNull.NULL,
            "engram_cpu_offload": encode(self.engram_cpu_offload),
            "stack_impl": encode(self.stack_impl),
            "stack_version": encode(self.stack_version),
            "kernel_format": encode(self.kernel_format),
            "kernels": encode(self.kernels),
            "submission": encode(self.submission),
            "serving_io": encode(self.serving_io),
            "attention_policy": encode(self.attention_policy),
            "routing": encode(self.routing),
            "tensor_layouts": encode(self.tensor_layouts),
            "final_norm_scope": encode(self.final_norm_scope),
            "lowering_passes": encode(self.lowering_passes),
            "memory": encode(self.memory),
            "collective_startup_mode": encode(self.collective_startup_mode),
            "matrix_compute_policy": encode(self.matrix_compute_policy),
            "prefix_cache_mode": encode(self.prefix_cache_mode),
            "prefix_read_mode": encode(self.prefix_read_mode),
            "homogeneous_graph_reuse": encode(self.homogeneous_graph_reuse),
        }
        if self.environment.present:
            out["environment"] = encode(self.environment.value)
        if self.stack_context != _DEFAULT_RUNTIME_STACK_CONTEXT:
            out["stack_context"] = encode(self.stack_context)
        if self.admission != _DEFAULT_RUNTIME_ADMISSION:
            out["admission"] = encode(self.admission)
        if self.speculative_input != _DEFAULT_RUNTIME_SPECULATIVE:
            out["speculative_input"] = encode(self.speculative_input)
        if self.sharding_overrides != _DEFAULT_RUNTIME_SHARDING:
            out["sharding_overrides"] = encode(self.sharding_overrides)
        if self.execution_overrides != _DEFAULT_RUNTIME_EXECUTION:
            out["execution_overrides"] = encode(self.execution_overrides)
        if self.media_engram != _DEFAULT_RUNTIME_MEDIA_ENGRAM:
            out["media_engram"] = encode(self.media_engram)
        if self.spine_contract.present:
            out["spine_contract"] = encode(self.spine_contract.value)
        if self.profiler_provenance.present:
            out["profiler_provenance"] = encode(self.profiler_provenance.value)
        return out

    def to_dict(self) -> JsonObject:
        return self.wire_fields(project_json)


_DEFAULT_SOFTWARE = Software()


@dataclass(frozen=True, slots=True)
class Case:
    machine: Hardware
    model: ModelSpec
    workload: WorkloadSpec
    runtime: Software = field(default_factory=Software)
    slo: SloSpec = field(default_factory=SloSpec)

    def to_dict(self) -> JsonObject:
        return {
            "machine": self.machine.to_dict(),
            "model": self.model.to_dict(),
            "workload": self.workload.to_dict(),
            "runtime": self.runtime.to_dict(),
            "slo": self.slo.to_dict(),
        }


def reject_diagnostic_case(case: Case) -> None:
    """Reject diagnostic runtime declarations at execution boundaries."""
    admission = case.runtime.admission
    diagnostic_value = ProvenanceTier.DIAGNOSTIC_UNSEALED.value
    if (admission.provenance_tier == diagnostic_value
            or admission.stage_e_admission_mode == diagnostic_value
            or admission.production_prediction is False
            or admission.diagnostic_mode is True):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
