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

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, TypeAlias

from mindie_agent.contracts.stage_e_admission import ProvenanceTier
from mindie_agent.sim.ir.bindings import normalize_provider_names
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, ResolvedMoeComm
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    WireEncoder,
    decode_slot,
    is_wire_null,
    project_json,
    wire_array,
    wire_mapping,
)

from . import runtime_features
from .common import ModelingError
from .dspark import DsparkSpec
from .hardware import Hardware
from .model import ModelSpec, SloSpec, WorkloadSpec
from .parallel import PARALLEL_AXIS_ALIASES, PARALLEL_SWITCHES, ParallelSpec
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
    "metadata", "collective_startup_mode", "matrix_compute_policy", "prefix_cache_mode",
    "prefix_read_mode", "homogeneous_graph_reuse",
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


_DEFAULT_KV_BLOCK_SIZE = 128


@dataclass(frozen=True, slots=True)
class Software:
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
    metadata: tuple[tuple[str, JsonValue], ...] = ()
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

    def __post_init__(self) -> None:
        _flag(self.enable_torch_compile, "runtime_feature_invalid:enable_torch_compile")
        _flag(self.enable_npugraph_ex, "runtime_feature_invalid:enable_npugraph_ex")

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
        stack = _environment_pairs(declared_field(self.metadata, "va_env").value_or(JsonNull.NULL), "va_env")
        env_vars = _environment_pairs(declared_field(self.metadata, "env_vars").value_or(JsonNull.NULL), "env_vars")
        runtime_env = _environment_pairs(
            declared_field(self.metadata, "runtime_env").value_or(JsonNull.NULL), "runtime_env",
        )
        provider_metadata: JsonObject = {
            key: declaration.value for key in PROVIDER_DECLARATION_FIELDS
            if (declaration := declared_field(self.metadata, key)).present
        }
        providers = ProviderPackageDeclaration.from_layers(stack, provider_metadata, env_vars, runtime_env)
        overrides = (
            *self.metadata, *env_vars.items(), *runtime_env.items(),
        )

        def effective(name: str) -> JsonValue:
            return declared_field(overrides, name).value_or(stack.get(name, JsonNull.NULL))

        def declared(name: str, alias: str, default: JsonValue) -> JsonValue:
            return declared_field(overrides, name).value_or(
                declared_field(overrides, alias).value_or(stack.get(name, default)),
            )

        expansion_mode = next((mode for key in ("HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode")
                               if (mode := str(declared_field(overrides, key).value_or("")).strip().upper())
                               not in {"", "UNSPECIFIED"}), "")
        ep = declared("HCCL_BUFFSIZE_EP", "hccl_buffsize_ep_mib", JsonNull.NULL)
        hccl_buffer = declared("HCCL_BUFFSIZE", "hccl_buffsize_mib", JsonNull.NULL)
        configured_hccl_buffer = (
            EMPTY_SLOT if is_wire_null(hccl_buffer)
            else Slot.of(_environment_integer(hccl_buffer, "hccl_buffsize_mib"))
        )
        algorithms = effective("HCCL_ALGO")
        algo_overrides: list[tuple[str, str]] = []
        if is_wire_null(algorithms):
            for key, value in _environment_pairs(
                effective("hccl_algo_overrides"), "hccl_algo_overrides",
            ).items():
                algo_overrides.append((key, _string(value, "hccl_algo_override")))
        return RuntimeEnvironmentDeclaration(
            expansion_mode=expansion_mode,
            stack_expansion_mode=str(stack.get("HCCL_OP_EXPANSION_MODE", "")).strip().upper(),
            task_queue_level=_environment_integer(declared("TASK_QUEUE_ENABLE", "task_queue_level", 2), "task_queue_level"),
            hccl_buffsize_mib=configured_hccl_buffer.value_or(512),
            hccl_buffsize_ep_mib=Slot.of(_environment_integer(ep, "hccl_buffsize_ep_mib")) if not is_wire_null(ep) else Slot(),
            configured_hccl_buffsize_mib=configured_hccl_buffer,
            hccl_intra_roce_enable=str(declared("HCCL_INTRA_ROCE_ENABLE", "hccl_intra_roce_enable", False)).lower()
            in {"1", "true"},
            hccl_intra_pcie_enable=str(declared("HCCL_INTRA_PCIE_ENABLE", "hccl_intra_pcie_enable", False)).lower()
            in {"1", "true"},
            hccl_algorithms=Slot.of(str(algorithms)) if not is_wire_null(algorithms) else Slot(),
            hccl_algo_overrides=tuple(sorted(algo_overrides)),
            allocator_settings=_optional_text(effective("PYTORCH_NPU_ALLOC_CONF")),
            cann_version=_optional_text(effective("cann_version")) or "9.3",
            packages=providers,
        )

    @property
    def model_runner_v2(self) -> bool:
        return next((value is True for key, value in reversed(self.metadata) if key == "model_runner_v2"), False)

    @property
    def npugraph_ex_enabled(self) -> bool:
        return self.enable_npugraph_ex and self.enable_torch_compile and (
            self.graph_capture_mode == "full" or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        )

    @property
    def captured_execution_mode(self) -> str:
        """Return declared raw capture mode (preserving ``FULL_AND_PIECEWISE`` and ``DECODE_ONLY_GRAPH_CAPTURE``)."""
        for key, value in self.metadata:
            if key == "captured_execution_mode" and isinstance(value, str):
                return value.strip().upper()
        return ""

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

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> Software:
        from mindie_agent.sim.ir.stack_protocol import stack_wire_codec

        defaults = _DEFAULT_SOFTWARE
        raw = runtime_features.normalize_runtime_features(stack_wire_codec().normalize_wire(raw))
        aliases = {"compilation_config", "all2all_backend", "block_size", *PROVIDER_DECLARATION_FIELDS}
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
        # --- vLLM-Ascend MoE token dispatcher ---------------------------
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
        # --- vLLM block size spelling ------------------------------------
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
        enable_npugraph_ex = enable_npugraph_ex and enable_torch_compile and (
            graph_capture_mode == "full" or captured_mode == "FULL_AND_PIECEWISE"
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
            recover_ssm=_flag(kwargs.get("recover_ssm", defaults.recover_ssm), "runtime_recover_ssm_invalid"),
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
            metadata=tuple(sorted(extensions.items())),
            collective_startup_mode=_string(kwargs.get("collective_startup_mode", defaults.collective_startup_mode), "runtime_collective_startup_mode_invalid"),
            matrix_compute_policy=_string(kwargs.get("matrix_compute_policy", defaults.matrix_compute_policy), "runtime_matrix_compute_policy_invalid"),
            prefix_cache_mode=_string(kwargs.get("prefix_cache_mode", defaults.prefix_cache_mode), "runtime_prefix_cache_mode_invalid"),
            prefix_read_mode=_string(kwargs.get("prefix_read_mode", defaults.prefix_read_mode), "runtime_prefix_read_mode_invalid"),
            homogeneous_graph_reuse=_string(kwargs.get("homogeneous_graph_reuse", defaults.homogeneous_graph_reuse), "runtime_homogeneous_graph_reuse_invalid"),
        )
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
        return result

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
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
            "metadata": {key: encode(value) for key, value in self.metadata},
            "collective_startup_mode": encode(self.collective_startup_mode),
            "matrix_compute_policy": encode(self.matrix_compute_policy),
            "prefix_cache_mode": encode(self.prefix_cache_mode),
            "prefix_read_mode": encode(self.prefix_read_mode),
            "homogeneous_graph_reuse": encode(self.homogeneous_graph_reuse),
        }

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
    metadata = case.runtime.metadata
    if (any(declared_field(metadata, name).value_or("") == ProvenanceTier.DIAGNOSTIC_UNSEALED
            for name in ("provenance_tier", "admission_mode", "stage_e_admission_mode"))
            or declared_field(metadata, "production_prediction").value_or(True) is False
            or declared_field(metadata, "diagnostic_mode").value_or(False) is True):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
