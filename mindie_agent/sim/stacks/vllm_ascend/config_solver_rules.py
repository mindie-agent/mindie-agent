# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed inputs and field validators for the pinned Ascend configuration solver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NewType, Protocol, TypeAlias, TypeVar, Union

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.ir.total_values import JsonNull

from .checkpoint_registry import (
    EXPERT_OFFLOAD_DSPARK_ARCHITECTURES,
    EXPERT_OFFLOAD_DSPARK_MODEL_TYPES,
    EXPERT_OFFLOAD_GLM_DRAFT_ARCHITECTURES,
    EXPERT_OFFLOAD_GLM_DRAFT_TYPES,
    EXPERT_OFFLOAD_GLM_TARGET_TYPES,
    QKV_IPROJ_TP_MODEL_TYPES,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

ExactBuiltinConfigValue: TypeAlias = (
    None | bool | int | float | str | bytes | list["ExactBuiltinConfigValue"]
    | tuple["ExactBuiltinConfigValue", ...]
    | dict["ExactBuiltinConfigValue", "ExactBuiltinConfigValue"] | dict[str, "ExactBuiltinConfigValue"]
)
RawConfig: TypeAlias = dict[str, ExactBuiltinConfigValue]
ConversionKind: TypeAlias = Literal["str_or_repr", "decimal_parse", "json_encode"]
MC2Algorithm: TypeAlias = Literal["", "fullmesh", "hierarchy", "fullmesh_v2"]


class ValidationError(ValueError):
    """The configuration schema rejected an input or validator value."""


class RuntimeConversion(Protocol):
    def perform(self, op_kind: ConversionKind, site: str, *, depth: int = 0, digits: int = 0) -> None: ...


@dataclass(frozen=True, slots=True)
class AscendConfigEnvironment:
    VLLM_ASCEND_ENABLE_FLASHCOMM1: str = "0"
    DYNAMIC_EPLB: str = "false"
    EXPERT_MAP_RECORD: str = "false"
    readable_expert_maps: tuple[str, ...] = ()
    expert_map_mkdir_error: str | None = None
    all2all_backend: str = "allgather_reducescatter"
    VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS: str | None = None


@dataclass(frozen=True, slots=True)
class IndexerLayerQuantization:
    layer_id: int
    layer_name: str
    cache_quantization: str | None = None
    projection_quantization: str | None = None


@dataclass(frozen=True, slots=True)
class AscendModelFacts:
    present: bool = True
    is_moe: bool = True
    hidden_size: int = 4096
    moe_intermediate_size: int | None = 1024
    routed_expert_hidden_size: int | None = None
    intermediate_size: int | None = None
    num_experts: int = 64
    top_k: int = 2
    quantization: str | None = None
    architectures: tuple[str, ...] = ()
    model_type: str = ""
    checkpoint: str = ""
    supports_mla: bool = False
    sparse_index_topk: int | None = None
    compressed_index: bool = False
    kpool_indexer: bool = False
    kv_heads: int = 0
    kda_heads: int = 0
    gproj_head_counts: tuple[int, ...] = ()
    indexer_quantization: tuple[IndexerLayerQuantization, ...] = ()
    has_shared_expert: bool = False
    has_gated_shared_expert: bool = False
    sfa_sparse: bool | None = None
    paired_sfa: bool = False


@dataclass(frozen=True, slots=True)
class AscendSpeculativeFacts:
    method: str
    tokens: int = 0
    checkpoint: str | None = None
    model_type: str = ""
    architectures: tuple[str, ...] = ()
    enforce_eager: bool = False
    adaptive_verification: bool = False


@dataclass(frozen=True, slots=True)
class AscendTransferFacts:
    consumer: bool = False
    connectors: tuple[str, ...] = ()
    prefill_tp: ExactBuiltinConfigValue = 1
    decode_tp: ExactBuiltinConfigValue = 1
    gqa_c8_quantization: bool = False


@dataclass(frozen=True, slots=True)
class AscendConfigContext:
    hardware: Literal["a2", "a3", "a5"] = "a3"
    model: AscendModelFacts = AscendModelFacts()
    tp: int = 1
    dp: int = 1
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    expert_parallel: bool = False
    enable_eplb: bool = False
    enable_dbo: bool = False
    enable_batch_sharded_sampling: bool = False
    use_v2_model_runner: bool = True
    enforce_eager: bool = True
    sleep_mode: bool = False
    has_lora: bool = False
    generic_cpu_offload: bool = False
    load_format: str = "auto"
    compilation_mode: str = "none"
    graph_mode: str = "none"
    capture_bound: int | None = None
    capture_sizes: tuple[int, ...] = ()
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 9
    speculative: AscendSpeculativeFacts | None = None
    transfer: AscendTransferFacts | None = None
    kv_cache_dtype: str = "auto"
    indexer_kv_dtype: str = "auto"
    shutdown_timeout: int = 0
    engram_cpu_offload: bool = False
    engram_dp_shared_memory: bool = False
    supports_hierarchy: bool | None = None
    stack_revision: str = ""


@dataclass(frozen=True, slots=True)
class FinegrainedTPConfig:
    oproj_tensor_parallel_size: int = 1
    lmhead_tensor_parallel_size: int = 1
    embedding_tensor_parallel_size: int = 1
    mlp_tensor_parallel_size: int = 1
    qkv_iproj_tensor_parallel_size: int = 1
    gproj_tensor_parallel_size: int = 1
    shared_expert_tensor_parallel_size: int = 1

    @property
    def shards_body(self) -> bool:
        return max(self.oproj_tensor_parallel_size, self.mlp_tensor_parallel_size, self.gproj_tensor_parallel_size, self.shared_expert_tensor_parallel_size) > 1
    def widths(self) -> tuple[int, ...]:
        return (self.oproj_tensor_parallel_size, self.lmhead_tensor_parallel_size, self.embedding_tensor_parallel_size, self.mlp_tensor_parallel_size, self.qkv_iproj_tensor_parallel_size, self.gproj_tensor_parallel_size, self.shared_expert_tensor_parallel_size)
@dataclass(frozen=True, slots=True)
class ExpertOffloadConfig:
    enabled: bool = False
    num_device_experts: int | None = None


@dataclass(frozen=True, slots=True)
class SparseKVOffloadConfig:
    enabled: bool = False
    topk_buffer_size: int = -1
    dram_size_per_dp_GB: int = 110
    keep_device_kv_cache: bool = False
    store_port_base: int = 8500
    use_fused_overlap: bool = False
    topk: int = 0


@dataclass(frozen=True, slots=True)
class SharedEngramConfig:
    backend: str = ""
    endpoint: str = ""
    capacity: int = 65536
    library_path: str | None = None
    listen_port: int | None = None
    local_comm_res: str | None = None


@dataclass(frozen=True, slots=True)
class BatchJobScheduler:
    enabled: bool = False
    max_jobs: int = 20
    reserve_margin_blocks: int = 2
    reserve_max_blocks: int = 8
    low_available_tokens_threshold: int = 4096
    short_decode_token_threshold: int = 32


@dataclass(frozen=True, slots=True)
class ShortRequestFirst:
    enabled: bool = False
    threshold: int = 256
    long_max_wait_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class DyntraLB:
    enabled: bool = False
    enable_diagnostics: bool = False
    mode: str = "dynamic"
    start_step: int = 250
    end_step: int = -1
    bubble_threshold: float = 5.0
    long_req_block_threshold: int = 700
    dynamic_max_step: int = 256


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    enable_balance_scheduling: bool = False
    recompute_scheduler_enable: bool = False
    short_request_first_config: ShortRequestFirst = ShortRequestFirst()
    batch_job_sched_config: BatchJobScheduler = BatchJobScheduler()
    dyntra_lb_config: DyntraLB = DyntraLB()


@dataclass(frozen=True, slots=True)
class StairConfig:
    load_window_bins: int = 64
    load_risk_quantile: float = 0.75
    relative_balance_threshold: float = 0.95
    absolute_balance_threshold: float = 0.90
    rank_transfer_limit: int = -1
    cross_node_transfer_limit: int = -1
    replica_search_num_stages: int = 4
    replica_search_radius: int = 8
    replica_search_beam_size: int = 64
    placement_search_backtrack_limit: int = 32


@dataclass(frozen=True, slots=True)
class EplbConfig:
    dynamic_eplb: bool = False
    expert_map_path: str | None = None
    expert_heat_collection_interval: int = 600
    algorithm_execution_interval: int = 50
    expert_map_record_path: str | None = None
    num_redundant_experts: int = 0
    eplb_policy_type: int = 2
    eplb_heat_collection_stage: str = "all"
    load_collection_phase: str = "all"
    stair_config: StairConfig = StairConfig()


@dataclass(frozen=True, slots=True)
class CompilationConfig:
    enable_npugraph_ex: bool = True
    enable_static_kernel: bool = False
    enable_super_kernel: bool = False
    fuse_norm_quant: bool = True
    fuse_qknorm_rope: bool = True
    fuse_muls_add: bool = True


@dataclass(frozen=True, slots=True)
class FusionConfig:
    fusion_ops_gmmswigluquant: bool = True


@dataclass(frozen=True, slots=True)
class WarmupConfig:
    enable_early_kernel_warmup: bool = False
    enable_early_nz_warmup: bool = False


@dataclass(frozen=True, slots=True)
class KVTraceConfig:
    enabled: bool = False
    action: str = "log"


@dataclass(frozen=True, slots=True)
class RejectionSamplerConfig:
    enable_block_verify: bool = False
    enable_entropy_verify: bool = False
    posterior_threshold: float = 0.95
    posterior_alpha: float = 0.4


@dataclass(frozen=True, slots=True)
class RLConfig:
    enabled: bool = False
    sleep_mode_extra_cleanup: bool = False
    enable_training_consistency: bool = False
    enable_batch_invariant: bool = False


@dataclass(frozen=True, slots=True)
class QuantizedAllReduceConfig:
    enable: bool = False
    min_numel: int = 16_777_216


@dataclass(frozen=True, slots=True)
class XLiteConfig:
    enabled: bool = False
    full_mode: bool = False


@dataclass(frozen=True, slots=True)
class KVPPConfig:
    size: int = 1


@dataclass(frozen=True, slots=True)
class VllmWriteBacks:
    all2all_backend: str = "allgather_reducescatter"
    max_num_batched_tokens: int = 9
    engram_dp_shared_memory: bool = False
    disable_expandable_segments: bool = False
    server_dev_mode: bool = False
    batch_invariant: bool = False
    worker_shutdown_timeout_seconds: str | None = None


# Preserve the identity of nested records, including empty dicts.
SealedValue: TypeAlias = Union[JsonNull, bool, int, float, str, bytes, tuple["SealedValue", ...], "SealedRecord"]
AscendLogDebug = NewType("AscendLogDebug", tuple[str, ...])


@dataclass(frozen=True, slots=True)
class SealedRecord:
    items: tuple[tuple[SealedValue, SealedValue], ...] = ()


@dataclass(frozen=True, slots=True)
class RuntimeTokenRepeat:
    enabled: bool = False
    window: int = 32
    repeat_sum_threshold: int = 64
    min_tokens: int = 32
    consecutive_hits: int = 1
    ignore_token_ids: tuple[int, ...] = ()
    actions: SealedRecord = SealedRecord()


@dataclass(frozen=True, slots=True)
class RuntimeSpecAcceptance:
    enabled: bool = False
    window: int = 10
    low_threshold: float = 0.3
    len_low_threshold: float = 1.4
    high_threshold: float = 0.96
    len_high_threshold: float = 2.8
    actions: SealedRecord = SealedRecord()


@dataclass(frozen=True, slots=True)
class RuntimeLogitsFinite:
    enabled: bool = False
    item_sync: bool = False
    actions: SealedRecord = SealedRecord()


@dataclass(frozen=True, slots=True)
class RuntimeDetectors:
    token_repeat: RuntimeTokenRepeat = RuntimeTokenRepeat()
    spec_acceptance: RuntimeSpecAcceptance = RuntimeSpecAcceptance()
    logits_finite: RuntimeLogitsFinite = RuntimeLogitsFinite()
    manual_trigger: SealedRecord | None = None


@dataclass(frozen=True, slots=True)
class RuntimeStartup:
    ascend_log_debug: AscendLogDebug = AscendLogDebug(())
    ascend_log_level: str = "INFO"
    ascend_log_modules: tuple[tuple[str, str], ...] = ()
    metrics_level: str = "basic"
    dump_dir: str | None = None
    report_dir: str | None = None
    dump_auto_max_times: int = 0
    dump_auto_cooldown_seconds: int = 300
    dump_manual: bool | int = False
    report_save_sensitive_info: bool = False
    report_max_prompt_token_ids: int | None = 100000
    report_max_output_token_ids: int | None = 100000
    report_max_per_req: int | None = 1
    detectors: RuntimeDetectors = RuntimeDetectors()
    action_defaults: SealedRecord = SealedRecord((("on_trigger", ("report",)),))
    recovered_defaults: bool = False


def seal_value(value: ExactBuiltinConfigValue) -> SealedValue:
    if isinstance(value, dict):
        return SealedRecord(tuple((seal_value(k), seal_value(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(map(seal_value, value))
    return JsonNull.NULL if value is None else value


def record(value: ExactBuiltinConfigValue, name: str) -> RawConfig:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValidationError(f"{name} must be an object with string field names")
    return {key: item for key, item in value.items() if type(key) is str}


def int_value(value: ExactBuiltinConfigValue) -> int:
    match value:
        case int():
            return int(value)
        case float() if value.is_integer() and abs(value) < 2**63:
            return int(value)
        case str() | bytes():
            return _integer_text(_text(value))
    raise ValidationError("expected an integer")


def _integer_text(raw: str) -> int:
    # Pydantic accepts integral decimal forms such as 2.0 and padded digits.
    raw = raw.strip()
    if "." in raw:
        raw, fractional = raw.split(".", 1)
        if not fractional or fractional.strip("0"):
            raise ValidationError("expected an integral value")
    sign = -1 if raw.startswith("-") else 1
    digits = raw.removeprefix("+").removeprefix("-")
    if digits.isascii() and digits.isdecimal():
        return sign * int(digits.lstrip("0") or "0") if len(digits.lstrip("0")) <= 4300 else _long_decimal(raw)
    if "_" in digits and digits.replace("_", "").isascii():
        return int(raw)
    raise ValidationError("expected an integer")


def _long_decimal(raw: str) -> int:
    """Parse with small chunks, independent of the interpreter's digit limit."""
    sign = -1 if raw.startswith("-") else 1
    digits = raw[1:] if raw.startswith(("-", "+")) else raw
    result = 0
    for offset in range(0, len(digits), 9):
        chunk = digits[offset:offset + 9]
        scale: int = 10 ** len(chunk)
        result = result * scale + int(chunk)
    return sign * result


def format_config_int(value: int) -> str:
    if abs(value) <= 2**63 - 1:
        return str(value)
    parts: list[int] = []
    magnitude = abs(value)
    while magnitude:
        magnitude, remainder = divmod(magnitude, 10**9)
        parts.append(remainder)
    return ("-" if value < 0 else "") + str(parts.pop()) + "".join(
        f"{part:09d}" for part in reversed(parts)
    )


def decimal_port(text: str, runtime: RuntimeConversion) -> int:
    runtime.perform("decimal_parse", "shared_engram.endpoint", digits=len(text))
    if not text.isdecimal():
        raise ValueError("shared Engram endpoint must be host:port")
    return _long_decimal(text)


def bool_value(value: ExactBuiltinConfigValue) -> bool:
    match value:
        case int() | float() if value in (0, 1):
            return value == 1
        case str() | bytes():
            token = _text(value).lower()
            if token in {"1", "true", "t", "on", "yes", "y"}:
                return True
            if token in {"0", "false", "f", "off", "no", "n"}:
                return False
    raise ValidationError("expected a boolean")


def _text(value: ExactBuiltinConfigValue) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode()
    raise ValidationError("expected text")


_T = TypeVar("_T", bound="DataclassInstance")
_ScalarField: TypeAlias = Literal["bool", "int", "float", "text", "optional_int", "optional_text", "tuple"]
_CoercedScalar: TypeAlias = bool | int | float | str | None | tuple[SealedValue, ...]
RecordFields: TypeAlias = dict[str, _ScalarField | tuple[Callable[[], "DataclassInstance"], "RecordFields"]]

FINEGRAINED_TP_FIELDS: RecordFields = {
    "oproj_tensor_parallel_size": "int", "lmhead_tensor_parallel_size": "int", "embedding_tensor_parallel_size": "int",
    "mlp_tensor_parallel_size": "int", "qkv_iproj_tensor_parallel_size": "int", "gproj_tensor_parallel_size": "int", "shared_expert_tensor_parallel_size": "int",
}
SPARSE_OFFLOAD_FIELDS: RecordFields = {
    "enabled": "bool", "topk_buffer_size": "int", "dram_size_per_dp_GB": "int",
    "keep_device_kv_cache": "bool", "store_port_base": "int", "use_fused_overlap": "bool",
}
_ENGRAM_FIELDS: RecordFields = {
    "backend": "text", "endpoint": "text", "capacity": "int", "library_path": "optional_text",
    "listen_port": "optional_int", "local_comm_res": "optional_text",
}
_SCHEDULER_FIELDS: RecordFields = {
    "enable_balance_scheduling": "bool", "recompute_scheduler_enable": "bool",
    "short_request_first_config": (ShortRequestFirst, {"enabled": "bool", "threshold": "int", "long_max_wait_ms": "float"}),
    "batch_job_sched_config": (BatchJobScheduler, {
        "enabled": "bool", "max_jobs": "int", "reserve_margin_blocks": "int", "reserve_max_blocks": "int",
        "low_available_tokens_threshold": "int", "short_decode_token_threshold": "int",
    }),
    "dyntra_lb_config": (DyntraLB, {
        "enabled": "bool", "enable_diagnostics": "bool", "mode": "text", "start_step": "int", "end_step": "int",
        "bubble_threshold": "float", "long_req_block_threshold": "int", "dynamic_max_step": "int",
    }),
}


def _coerce(raw: ExactBuiltinConfigValue, field: _ScalarField, name: str) -> _CoercedScalar:
    match field:
        case "bool":
            return bool_value(raw)
        case "int" | "optional_int":
            return None if raw is None and field == "optional_int" else int_value(raw)
        case "text" | "optional_text":
            return None if raw is None and field == "optional_text" else _text(raw)
        case "float":
            if isinstance(raw, (int, float, bytes, str)):
                return float(raw)
            raise ValidationError("expected a number")
        case "tuple" if isinstance(raw, (list, tuple)):
            return tuple(map(seal_value, raw))
    raise ValidationError(f"invalid {name}")


def parse_record(
    constructor: Callable[[], _T], schema: RecordFields, raw: ExactBuiltinConfigValue,
    name: str, **defaults: _CoercedScalar | DataclassInstance,
) -> _T:
    """Apply the pinned lax scalar conversions at the input boundary."""
    options = record(raw, name)
    if extra := options.keys() - schema.keys():
        raise ValidationError(f"{name}.{min(extra)}: unexpected field")
    for key, field in schema.items():
        if key not in options:
            continue
        path = f"{name}.{key}"
        try:
            defaults[key] = (
                parse_record(field[0], field[1], options[key], path) if isinstance(field, tuple)
                else _coerce(options[key], field, path)
            )
        except (ValueError, OverflowError) as exc:
            raise ValidationError(f"{path}: {exc}") from exc
    return replace(constructor(), **defaults)


def condition(ok: bool, field: str, requirement: str) -> None:
    if not ok:
        raise ValidationError(f"{field} {requirement}")


def _numeric_range(runtime: RuntimeConversion, value: int, minimum: int, field: str, *, strict: bool = False) -> None:
    if value > minimum or (value == minimum and not strict):
        return
    formatted = format_config_int(value)
    try:
        runtime.perform("str_or_repr", field, digits=len(formatted.lstrip("-")))
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    bound = "positive" if strict else "non-negative"
    raise ValidationError(f"{field} must be {bound}, got {formatted}")


_LEGACY_SCHED = ("enable_balance_scheduling", "recompute_scheduler_enable",
                 "short_request_first_config", "batch_job_sched_config")


def parse_scheduler(raw: RawConfig, runtime: RuntimeConversion) -> SchedulerConfig:
    value = raw.get("scheduler_config")
    if value is not None and not isinstance(value, dict):
        raise ValueError("additional_config.scheduler_config must be a dict")
    nested = record(value, "scheduler_config") if value is not None else {}
    options = {key: raw[key] for key in _LEGACY_SCHED if key in raw}
    sched = parse_record(SchedulerConfig, _SCHEDULER_FIELDS, {**options, **nested}, "scheduler_config")
    short = sched.short_request_first_config
    _numeric_range(runtime, short.threshold, 0, "short_request_first_config.threshold")
    condition(not short.long_max_wait_ms < 0, "long_max_wait_ms", "must be >= 0")
    job = sched.batch_job_sched_config
    _numeric_range(runtime, job.max_jobs, 0, "batch_job_sched_config.max_jobs")
    _numeric_range(runtime, job.reserve_margin_blocks, 0, "batch_job_sched_config.reserve_margin_blocks")
    for value_int, name in (
        (job.reserve_max_blocks, "reserve_max_blocks"),
        (job.low_available_tokens_threshold, "low_available_tokens_threshold"),
        (job.short_decode_token_threshold, "short_decode_token_threshold"),
    ):
        _numeric_range(runtime, value_int, 0, f"batch_job_sched_config.{name}", strict=True)
    dyn = sched.dyntra_lb_config
    condition(dyn.mode in {"static", "dynamic"}, "dyntra_lb_config.mode", "must be static or dynamic")
    condition(dyn.start_step >= 0, "dyntra_lb_config.start_step", "must be >= 0")
    condition(dyn.end_step == -1 or dyn.end_step > dyn.start_step, "dyntra_lb_config.end_step", "must be -1 or > start_step")
    condition(not dyn.bubble_threshold <= 0, "dyntra_lb_config.bubble_threshold", "must be > 0")
    condition(dyn.long_req_block_threshold > 0, "dyntra_lb_config.long_req_block_threshold", "must be > 0")
    condition(dyn.dynamic_max_step > 0, "dyntra_lb_config.dynamic_max_step", "must be > 0")
    return sched


def parse_engram(raw: ExactBuiltinConfigValue, runtime: RuntimeConversion) -> SharedEngramConfig | None:
    if raw is None:
        return None
    options = record(raw, "shared_engram")
    if options.get("backend") == "a3":
        defaults = (("capacity", 65536), ("library_path", None), ("listen_port", None), ("local_comm_res", None))
        condition(all(options.get(field, default) == default for field, default in defaults),
                  "A3", "does not accept A2/A5 shared Engram options")
    cfg = parse_record(SharedEngramConfig, _ENGRAM_FIELDS, options, "shared_engram")
    condition(cfg.backend in {"a2", "a3", "a5"}, "shared_engram.backend", "must be a2, a3 or a5")
    host, sep, port = cfg.endpoint.rpartition(":")
    try:
        valid_port = bool(host and sep and port.isdigit()) and 0 < decimal_port(port, runtime) < 65536
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    condition(valid_port, "shared Engram endpoint", "must be host:port")
    condition(0 < cfg.capacity <= 262144, "shared Engram capacity", "must be in [1, 262144]")
    if cfg.listen_port is not None:
        condition(0 < cfg.listen_port < 65536, "shared Engram listen_port", "must be in [1, 65535]")
        condition(not cfg.local_comm_res, "listen_port and local_comm_res", "are mutually exclusive")
    return cfg


def validate_finegrained_sizes(cfg: FinegrainedTPConfig, runtime: RuntimeConversion) -> None:
    for field, width in zip(FINEGRAINED_TP_FIELDS, cfg.widths(), strict=True):
        _numeric_range(runtime, width, 0, f"finegrained_tp_config.{field}")


def validate_nested(
    *, kv_trace: KVTraceConfig, compilation: CompilationConfig, eplb: EplbConfig, env: AscendConfigEnvironment,
    sampler: RejectionSamplerConfig, quantized: QuantizedAllReduceConfig, offload: ExpertOffloadConfig,
) -> tuple[CompilationConfig, EplbConfig]:
    condition(kv_trace.action in {"log", "raise"}, "kv_trace.action", "must be log or raise")
    condition(not compilation.enable_static_kernel or compilation.enable_npugraph_ex, "Static kernel generation",
              "requires npugraph_ex to be enabled")
    condition(not compilation.enable_super_kernel or compilation.enable_static_kernel, "Super kernel generation",
              "requires static kernel to be enabled")

    if eplb.expert_map_path is not None:
        if not eplb.expert_map_path.endswith(".json"):
            raise TypeError("The expert_map is not json.")
        condition(eplb.expert_map_path in env.readable_expert_maps, "The expert_map", "is not exist.")
    if eplb.expert_map_record_path is not None:
        if not eplb.expert_map_record_path.endswith(".json"):
            raise TypeError("The expert_map_record_path is not json.")
        if env.expert_map_mkdir_error is not None:
            raise OSError(env.expert_map_mkdir_error)
        eplb = replace(eplb, dynamic_eplb=True)
    condition(min(eplb.expert_heat_collection_interval, eplb.algorithm_execution_interval, eplb.num_redundant_experts) >= 0,
              "EPLB intervals and redundant experts", "must be non-negative")
    condition(0 <= eplb.eplb_policy_type <= 3, "eplb_policy_type", "must be in [0, 1, 2, 3]")
    condition(not eplb.dynamic_eplb or env.DYNAMIC_EPLB.lower() in {"true", "1"} or env.EXPERT_MAP_RECORD == "true",
              "Dynamic EPLB", "requires sealed DYNAMIC_EPLB or EXPERT_MAP_RECORD")
    condition(eplb.eplb_heat_collection_stage in {"all", "prefill", "decode"},
              "eplb_heat_collection_stage", "must be all, prefill or decode")
    condition(eplb.load_collection_phase in {"all", "prefill", "decode"}, "load_collection_phase", "must be all, prefill or decode")
    stair = eplb.stair_config
    for value, lower, upper, field_name in (
        (stair.load_window_bins, 2, 256, "load_window_bins"),
        (stair.replica_search_num_stages, 1, 8, "replica_search_num_stages"),
        (stair.replica_search_radius, 0, 32, "replica_search_radius"),
        (stair.replica_search_beam_size, 1, 128, "replica_search_beam_size"),
        (stair.placement_search_backtrack_limit, 0, 64, "placement_search_backtrack_limit"),
    ):
        condition(lower <= value <= upper, f"stair_config.{field_name}", f"must be in [{lower}, {upper}]")
    condition(0.5 < stair.load_risk_quantile < 1, "stair_config.load_risk_quantile", "must be in (0.5, 1)")
    condition(0 < stair.relative_balance_threshold <= 1 and 0 < stair.absolute_balance_threshold <= 1,
              "stair_config balance thresholds", "must be in (0, 1]")
    condition(stair.rank_transfer_limit == -1 or stair.rank_transfer_limit >= 1,
              "stair_config.rank_transfer_limit", "must be -1 or positive")
    condition(stair.cross_node_transfer_limit >= -1, "stair_config.cross_node_transfer_limit", "must be >= -1")
    condition(not sampler.enable_block_verify, "rejection_sampler_config.enable_block_verify", "is no longer supported")
    condition(0 < sampler.posterior_threshold <= 1, "posterior_threshold", "must be in (0, 1]")
    condition(not sampler.posterior_alpha < 0, "posterior_alpha", "must be >= 0")
    condition(quantized.min_numel > 0, "quantized_all_reduce_config.min_numel", "must be >= 1")
    condition(offload.num_device_experts is None or offload.num_device_experts > 0, "num_device_experts", "must be positive")
    condition(not offload.enabled or offload.num_device_experts is not None, "num_device_experts", "is required when enabled")
    return compilation, eplb


def validate_sparse_offload(cfg: SparseKVOffloadConfig, ctx: AscendConfigContext) -> SparseKVOffloadConfig:
    condition(cfg.topk_buffer_size == -1 or cfg.topk_buffer_size > 0, "topk_buffer_size", "must be -1 or positive")
    condition(cfg.dram_size_per_dp_GB > 0, "dram_size_per_dp_GB", "must be positive")
    condition(1 <= cfg.store_port_base < 65536, "store_port_base", "must be a valid TCP port")
    if cfg.topk_buffer_size == -1:
        cfg = replace(cfg, topk_buffer_size=(1 + (ctx.speculative.tokens if ctx.speculative else 0)) * 2048)
    if not cfg.enabled:
        return cfg
    topk = ctx.model.sparse_index_topk
    if ctx.hardware == "a5":
        raise ValueError("Sparse KV offload is not supported on 950PR&950DT Products")
    if ctx.transfer and "PreemptOffloadConnector" in ctx.transfer.connectors:
        raise ValueError("Sparse KV offload cannot be combined with PreemptOffloadConnector")
    if ctx.model.compressed_index or topk is None:
        raise ValueError("Sparse KV offload requires uncompressed index_topk")
    if ctx.pcp > 1 or ctx.dcp > 1 or ctx.pp > 1:
        raise ValueError("Sparse KV offload requires PCP=DCP=PP=1")
    if not cfg.keep_device_kv_cache and not (ctx.transfer and ctx.transfer.consumer):
        raise AssertionError("Sparse KV offload requires a PD decode consumer")
    if ctx.speculative and ctx.speculative.method == "dspark" and not ctx.use_v2_model_runner:
        raise ValueError("Sparse KV offload with DSpark requires V2 remote prompt-context initialization")
    if cfg.topk_buffer_size < topk:
        raise ValueError("sparse_kv_offload_config.topk_buffer_size must be >= topk")
    return replace(cfg, topk=topk)


def validate_expert_offload(
    ctx: AscendConfigContext, *, level: int, mix: bool, force_eplb: bool, overlap: bool,
    shared_dp: bool, dynamic: bool, rl: bool, reference: bool,
) -> None:
    if ctx.hardware != "a5":
        raise ValueError("expert offload currently requires Ascend 950 (A5) hardware")
    if not ctx.use_v2_model_runner:
        raise ValueError("expert offload requires Model Runner V2")
    if not ctx.enforce_eager and (ctx.compilation_mode != "none" or ctx.graph_mode not in {"none", "full_decode_only"}):
        raise ValueError("expert offload graph requires compilation mode=NONE and cudagraph_mode=FULL_DECODE_ONLY")
    if ctx.sleep_mode:
        raise ValueError("expert offload has no sleep/wake protocol")
    for size, axis in ((ctx.tp, "tensor"), (ctx.dp, "data"), (ctx.pp, "pipeline"),
                       (ctx.pcp, "prefill_context"), (ctx.dcp, "decode_context")):
        if size != 1:
            raise ValueError(f"expert offload requires {axis}_parallel_size=1")
    for active, name in (
        (ctx.expert_parallel, "enable_expert_parallel"), (ctx.enable_eplb, "enable_eplb"),
        (ctx.enable_dbo, "enable_dbo"), (ctx.has_lora, "lora_config"), (ctx.transfer is not None, "kv_transfer_config"),
    ):
        if active:
            raise ValueError(f"expert offload does not support {name}")
    if spec := ctx.speculative:
        dspark = (
            spec.method == "dspark"
            and spec.model_type in EXPERT_OFFLOAD_DSPARK_MODEL_TYPES
            and spec.architectures == EXPERT_OFFLOAD_DSPARK_ARCHITECTURES
        )
        glm = (
            spec.method in {"mtp", "deepseek_mtp"}
            and ctx.model.model_type in EXPERT_OFFLOAD_GLM_TARGET_TYPES
            and spec.model_type in EXPERT_OFFLOAD_GLM_DRAFT_TYPES
            and spec.architectures == EXPERT_OFFLOAD_GLM_DRAFT_ARCHITECTURES
        )
        if spec.checkpoint != ctx.model.checkpoint or not spec.enforce_eager or spec.adaptive_verification or not (dspark or glm):
            raise ValueError("expert offload speculative_config supports only checkpoint-native DeepSeek V4 DSpark or GLM-5.3-Flash MTP")
    if ctx.generic_cpu_offload:
        raise ValueError("expert offload cannot be combined with generic CPU weight offload")
    if ctx.load_format not in {"auto", "safetensors", "pt"}:
        raise ValueError("expert offload requires per-expert checkpoint loading")
    for active, name in ((mix, "mix_placement"), (force_eplb, "enable_force_eplb"), (bool(level), "enable_fused_mc2"),
                         (overlap, "multistream_overlap_shared_expert"),
                         (shared_dp and not reference, "enable_shared_expert_dp")):
        if active:
            raise ValueError(f"expert offload has no slot/pool integration for {name}")
    if dynamic:
        raise ValueError("expert offload does not coordinate dynamic EPLB with resident slots")
    if rl:
        raise ValueError("expert offload cannot rebuild prepared host bytes and graphs during RL weight reloading")


def mega_moe_model_eligible(ctx: AscendConfigContext) -> bool:
    model = ctx.model
    if not model.present:
        return False
    width = model.hidden_size if model.routed_expert_hidden_size is None else model.routed_expert_hidden_size
    intermediate = model.moe_intermediate_size
    if intermediate is None and any(arch.startswith("MiniMaxM") for arch in model.architectures):
        intermediate = model.intermediate_size
    ep_world = ctx.tp * ctx.dp * ctx.pcp
    return (
        1024 <= width <= 8192 and width % 512 == 0
        and intermediate is not None and 256 <= intermediate <= 4096 and intermediate % 128 == 0
        and ep_world >= 2 and model.num_experts % ep_world == 0 and 1 <= model.top_k <= 16
        and (model.quantization is None
             or "mxfp" in model.quantization.lower() or "mx_fp" in model.quantization.lower()
             or model.quantization.lower() in {
                 "w8a8", "w4a8", "w8a8_dynamic", "w4a8_dynamic", "quanttype.w8a8", "quanttype.w4a8",
             })
    )


def post_finegrained_tp(cfg: FinegrainedTPConfig, ctx: AscendConfigContext, batched: int) -> FinegrainedTPConfig:
    gate_tp, qkv_tp, shared_tp = cfg.gproj_tensor_parallel_size, cfg.qkv_iproj_tensor_parallel_size, cfg.shared_expert_tensor_parallel_size
    paired_qkv = qkv_tp > 1 and ctx.model.paired_sfa and ctx.stack_revision == StackReleasePin.ASCEND_V0340RC1
    if (gate_tp > 1 or shared_tp > 1 or paired_qkv) and (ctx.tp, ctx.pcp, ctx.dcp, ctx.pp) != (1, 1, 1, 1):
        raise ValueError("Projection TP requires TP=PCP=DCP=PP=1.")
    if gate_tp > 1 and (not ctx.model.gproj_head_counts or any(heads % gate_tp for heads in ctx.model.gproj_head_counts)):
        raise ValueError("gproj_tensor_parallel_size must divide the sparse MLA and KDA head counts.")
    if qkv_tp > 1:
        if (ctx.tp, ctx.pcp, ctx.pp) != (1, 1, 1):
            raise ValueError("QKV input projection TP requires TP=1, PCP=1 and PP=1.")
        if not (ctx.transfer and ctx.transfer.consumer):
            raise ValueError("QKV input projection TP is supported only on a PD decode node.")
        if not paired_qkv and ctx.model.model_type not in QKV_IPROJ_TP_MODEL_TYPES:
            raise ValueError("QKV input projection TP currently supports GLM-5.3-Flash only.")
        if not ctx.model.kda_heads or ctx.model.kda_heads % qkv_tp:
            raise ValueError("qkv_iproj_tensor_parallel_size must divide the KDA head count.")
    if cfg.shards_body or paired_qkv:
        if (ctx.tp, ctx.pcp) != (1, 1):
            raise AssertionError("Fine-grained body TP requires tensor_parallel_size == 1 and PCP=1")
        if ctx.graph_mode == "none":
            raise AssertionError("oproj_tensor_parallel_size / mlp_tensor_parallel_size require graph mode")
        if not (ctx.transfer and ctx.transfer.consumer):
            raise AssertionError("oproj_tensor_parallel_size / mlp_tensor_parallel_size require a PD decode consumer")
        maximum = min(batched, ctx.max_num_seqs * (1 + (ctx.speculative.tokens if ctx.speculative else 0)))
        bound = ctx.capture_bound if ctx.capture_bound is not None else max(ctx.capture_sizes, default=-1)
        if bound < maximum:
            if gate_tp > 1 or paired_qkv:
                raise ValueError("Projection TP requires graph capture capacity covering every decode step.")
            cfg = replace(cfg, oproj_tensor_parallel_size=1, mlp_tensor_parallel_size=1)
    widths = tuple(width for width in cfg.widths() if width > 1)
    if widths and not ctx.model.is_moe:
        raise AssertionError("The finegrained tp sizes can be enabled only for MOE models.")
    if any(ctx.dp % width for width in widths):
        raise AssertionError("finegrained tp sizes must divide by data_parallel_size.")
    return cfg


_RUNTIME_ACTION_FIELDS = frozenset({"on_trigger", "dump_kv", "report"})

def _parse_detector(constructor: Callable[[], _T], schema: dict[str, _ScalarField], row: RawConfig) -> _T:
    actions = ((key, seal_value(value)) for key, value in row.items() if key in _RUNTIME_ACTION_FIELDS)
    options: dict[str, SealedValue] = {"actions": SealedRecord(tuple(actions))}
    if row.keys() - schema.keys() - _RUNTIME_ACTION_FIELDS:
        raise ValueError("unknown runtime detector parameter")
    for key, field in schema.items():
        value = row.get(key)
        if value is None:
            continue
        if field == "bool" and value in (0, 1):
            options[key] = bool(value)
        elif field == "int" and (type(value) is int or (type(value) is float and value.is_integer())):
            options[key] = int(value)
        elif field == "float" and (type(value) is int or type(value) is float):
            options[key] = float(value)
        elif field == "tuple" and isinstance(value, (tuple, list)) and all(type(item) is int for item in value):
            options[key] = seal_value(value)
        else:
            raise ValueError(f"invalid runtime detector parameter {key}")
    return replace(constructor(), **options)


def parse_runtime_detectors(raw: ExactBuiltinConfigValue) -> RuntimeDetectors:
    options = record(raw, "detector")
    if options.keys() - set[str](("token_repeat", "spec_acceptance", "logits_finite", "manual_trigger")):
        raise ValueError("unknown runtime detector")
    repeat = _parse_detector(RuntimeTokenRepeat, {
        "enabled": "bool", "window": "int", "repeat_sum_threshold": "int", "min_tokens": "int",
        "consecutive_hits": "int", "ignore_token_ids": "tuple",
    }, record(options.get("token_repeat", {}), "token_repeat"))
    acceptance = _parse_detector(RuntimeSpecAcceptance, {
        "enabled": "bool", "window": "int", "low_threshold": "float", "len_low_threshold": "float",
        "high_threshold": "float", "len_high_threshold": "float",
    }, record(options.get("spec_acceptance", {}), "spec_acceptance"))
    finite = _parse_detector(RuntimeLogitsFinite, {"enabled": "bool", "item_sync": "bool"},
                             record(options.get("logits_finite", {}), "logits_finite"))
    if min(repeat.window, repeat.consecutive_hits, acceptance.window) < 1:
        raise ValueError("runtime detector windows and hit counts must be positive")
    if min(repeat.repeat_sum_threshold, repeat.min_tokens, acceptance.len_low_threshold, acceptance.len_high_threshold) < 0:
        raise ValueError("runtime detector thresholds must be nonnegative")
    if not (0 <= acceptance.low_threshold <= 1 and 0 <= acceptance.high_threshold <= 1):
        raise ValueError("acceptance-rate thresholds must be in [0, 1]")
    manual_actions = None
    if "manual_trigger" in options:
        manual = record(options["manual_trigger"], "manual_trigger")
        if manual.keys() - _RUNTIME_ACTION_FIELDS:
            raise ValueError("unknown runtime manual-trigger action")
        manual_actions = SealedRecord(tuple((key, seal_value(value)) for key, value in manual.items()))
    return RuntimeDetectors(repeat, acceptance, finite, manual_actions)


def sparse_li_layers(ctx: AscendConfigContext) -> tuple[frozenset[int], frozenset[str], frozenset[int], frozenset[str]]:
    c8_types = {"INT8_DYNAMIC", "W8A8_MXFP8"}
    if ctx.hardware == "a3" and ctx.indexer_kv_dtype == "int8":
        c8_types.add("W8A8_DYNAMIC")
    c8_ids, c8_names, c4_ids, c4_names = set[int](), set[str](), set[int](), set[str]()
    for layer in ctx.model.indexer_quantization:
        types = {layer.cache_quantization}
        if ctx.hardware != "a3" or layer.cache_quantization is None:
            types.add(layer.projection_quantization)
        if types & c8_types:
            c8_ids.add(layer.layer_id)
            c8_names.add(layer.layer_name)
        if "W8A8_MXFP8" in types:
            c4_ids.add(layer.layer_id)
            c4_names.add(layer.layer_name)
    return frozenset(c8_ids), frozenset(c8_names), frozenset(c4_ids), frozenset(c4_names)
