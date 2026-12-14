# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic Ascend config admission and resolution for vLLM-Ascend 0c99d3fc."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Final, Literal, TypeAlias

import mindie_agent.sim.stacks.vllm_ascend.config_solver_rules as rules

from .capability_catalog import kv_trace_supported
from .checkpoint_registry import DENSE_FLASHCOMM1_MODEL_TYPES

AscendConfigContext = rules.AscendConfigContext
AscendConfigEnvironment = rules.AscendConfigEnvironment
AscendModelFacts = rules.AscendModelFacts
AscendSpeculativeFacts = rules.AscendSpeculativeFacts
AscendTransferFacts = rules.AscendTransferFacts
ExactBuiltinConfigValue = rules.ExactBuiltinConfigValue
_JsonVisit: TypeAlias = tuple[ExactBuiltinConfigValue, int, str]

DCP_REJECTION_REASON: Final = "dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"
_MAX_INTEGER = 2**63 - 1
_MAX_DEPTH = 64
_CANN_PACKAGE: Final = "cann_ops_transformer"
_DUMP_PATH = ".vllm_ascend/msprobe/msprobe_dump_config.json"


@dataclass(frozen=True, slots=True)
class RejectedConfigError:
    error_type: str
    stage: str
    detail: str


@dataclass(frozen=True, slots=True)
class ConfigCapabilityGap:
    package: str
    stage: str
    detail: str
    accepted_bytes: int = 0


@dataclass(frozen=True, slots=True)
class ConversionError:
    exc_type: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class RuntimeConversionEvent:
    op_kind: rules.ConversionKind
    site: str
    outcome: Literal["ok", "unobserved"] | ConversionError
    package: str = "_pylong"
    minimum_digits: int = 0


@dataclass(frozen=True, slots=True)
class RuntimeReplay:
    """Replay recorded conversion and virtual-write outcomes in call order."""

    py_recursion_budget: int = 1000
    c_recursion_headroom: int = 1000
    int_max_str_digits: int = 4300
    conversions: tuple[RuntimeConversionEvent, ...] = ()
    dump_buffer_bytes: int = 8192
    dump_open_error: str | None = None
    dump_close_error: str | None = None
    # Bytes observed at the raw stream before a recorded flush failure.
    dump_close_write_limit: int | None = None


@dataclass(frozen=True, slots=True)
class PackageEvidence:
    cann_ops_transformer: bool | ConversionError | None = None
    vllm_omni: bool | ConversionError | None = None


@dataclass(frozen=True, slots=True)
class VllmAscendResolvedConfig:
    enable_cpu_binding: bool = True
    shared_engram: rules.SharedEngramConfig | None = None
    multistream_dsv4_dsa_overlap: bool = True
    multistream_engram_overlap: bool = False
    enable_prefill_mc2: bool = False
    multistream_overlap_shared_expert: bool = False
    enable_kv_nz: bool = False
    kv_trace: rules.KVTraceConfig = rules.KVTraceConfig()
    kv_pool_range_debug: bool = False
    enable_mc2_hierarchy_comm: bool = False
    sfa_dcp_force_tmajor_restore: bool = False
    enable_force_eplb: bool = False
    enable_pcp_o_proj_weight_sharding: bool = True
    enable_pcp_embedding_lmhead_weight_sharding: bool = True
    mix_placement: bool = False
    combine_quant_mode: Literal[0, 2, 3, 4] = 0
    pa_shape_list: tuple[rules.SealedValue, ...] = ()
    mega_moe_max_tokens: int = 0
    ascend_log_path: str = "~/ascend/log/vllm_ascend"
    dump_config_path: str | None = None
    runtime_config_path: str | None = None
    runtime_config_hot_reload: bool = False
    runtime_config: rules.RuntimeStartup = rules.RuntimeStartup()
    mc2_comm_alg: rules.MC2Algorithm = ""
    enable_fused_mc2: int = 0
    megamoe_shared_expert_fusion: bool = False
    enable_mlapo: bool = True
    mlapo_keep_prefill_weights: bool = False
    msmonitor_use_daemon: bool = False
    enable_transpose_kv_cache_by_block: bool = True
    weight_nz_mode: int = 1
    ascend_compilation_config: rules.CompilationConfig = rules.CompilationConfig()
    ascend_fusion_config: rules.FusionConfig = rules.FusionConfig()
    ascend_warmup_config: rules.WarmupConfig = rules.WarmupConfig()
    eplb_config: rules.EplbConfig = rules.EplbConfig()
    rejection_sampler_config: rules.RejectionSamplerConfig = rules.RejectionSamplerConfig()
    rl_config: rules.RLConfig = rules.RLConfig()
    quantized_all_reduce_config: rules.QuantizedAllReduceConfig = rules.QuantizedAllReduceConfig()
    xlite_graph_config: rules.XLiteConfig = rules.XLiteConfig()
    finegrained_tp_config: rules.FinegrainedTPConfig = rules.FinegrainedTPConfig()
    scheduler_config: rules.SchedulerConfig = rules.SchedulerConfig()
    sparse_kv_offload_config: rules.SparseKVOffloadConfig = rules.SparseKVOffloadConfig()
    kvpp_config: rules.KVPPConfig = rules.KVPPConfig()
    expert_offload_config: rules.ExpertOffloadConfig = rules.ExpertOffloadConfig()
    gdn_internal_prefill_checkpoints: bool = False
    enable_shared_expert_dp: bool = False
    enable_sp_by_pass: bool = False
    enable_sparse_sfa_turboquant: bool = False
    enable_sparse_sfa_c8: bool = False
    enable_sparse_li_c8: bool = False
    enable_sparse_li_c4: bool = False
    pd_tp_ratio: int = 1
    pd_head_ratio: int = 1
    num_head_replica: int = 1
    _sparse_li_c8_layer_ids: frozenset[int] = frozenset()
    _sparse_li_c8_layer_names: frozenset[str] = frozenset()
    _sparse_li_c4_layer_ids: frozenset[int] = frozenset()
    _sparse_li_c4_layer_names: frozenset[str] = frozenset()
    _sparse_li_layer_filter_enabled: bool = False
    mega_moe_supported: bool = False
    vllm_write_backs: rules.VllmWriteBacks = rules.VllmWriteBacks()
    accepted_bytes: int = 0

    @property
    def mc2_optimization_level(self) -> Literal[0, 1]:
        return 1 if self.enable_fused_mc2 else 0

    @property
    def mc2_method(self) -> Literal["MC2", "FUSED_MC2"]:
        return "FUSED_MC2" if self.mc2_optimization_level else "MC2"


AscendConfigResolution: TypeAlias = VllmAscendResolvedConfig | RejectedConfigError | ConfigCapabilityGap


def _admit(value: ExactBuiltinConfigValue, *, bounded: bool) -> None:
    pending: list[tuple[ExactBuiltinConfigValue, int, bool]] = [(value, 0, False)]
    active: set[int] = set()
    while pending:
        entry, depth, leaving = pending.pop()
        if leaving:
            active.remove(id(entry))
            continue
        if depth > _MAX_DEPTH and bounded:
            raise ValueError("configuration nesting exceeds 64")
        if type(entry) is int and bounded and abs(entry) > _MAX_INTEGER:
            raise ValueError("configuration integer is outside [-2**63+1, 2**63-1]")
        if entry is None or type(entry) is int or type(entry) is bool or type(entry) is float or type(entry) is str or type(entry) is bytes:
            continue
        if type(entry) is not tuple and type(entry) is not list and type(entry) is not dict:
            raise TypeError("configuration values must have exact built-in types")
        ident = id(entry)
        if ident in active:
            raise ValueError("configuration contains a container cycle")
        active.add(ident)
        pending.append((entry, depth, True))
        children = (item for pair in entry.items() for item in pair) if type(entry) is dict else iter(entry)
        pending.extend((child, depth + 1, False) for child in children)


class _UnobservedCapabilityStop(BaseException):
    def __init__(self, gap: ConfigCapabilityGap, accepted_bytes: int) -> None:
        super().__init__(gap.detail)
        self.gap = gap
        self.accepted_bytes = accepted_bytes


_CONVERSION_EXCEPTIONS: dict[str, type[Exception]] = {
    exc.__name__: exc for exc in (
        ValueError, TypeError, OverflowError, RecursionError, ModuleNotFoundError, ImportError,
        OSError, MemoryError, RuntimeError, AssertionError, UnicodeError, rules.ValidationError,
    )
}
_CONFIG_ERRORS = (rules.ValidationError, TypeError, ValueError, KeyError, OverflowError)
_REFERENCE_ERRORS = (AssertionError, RuntimeError, OSError, LookupError, ArithmeticError, ImportError, MemoryError)


class _OtherConversionError(RuntimeError):
    def __init__(self, event: ConversionError) -> None:
        super().__init__(event.detail or event.exc_type)
        self.error_type = event.exc_type


def _raise_recorded(error: ConversionError) -> None:
    exception = _CONVERSION_EXCEPTIONS.get(error.exc_type)
    if exception is not None:
        raise exception(error.detail or error.exc_type)
    raise _OtherConversionError(error)


class _Runtime:
    def __init__(
        self, replay: RuntimeReplay, packages: PackageEvidence, dump_write: Callable[[int], None] | None,
    ) -> None:
        self.replay = replay
        self.packages = packages
        self.event_index = 0
        self.stage = "0"
        self.accepted_bytes = 0
        self.dump_write = dump_write

    def accept_dump_bytes(self, count: int) -> None:
        if count:
            self.accepted_bytes += count
            if self.dump_write is not None:
                self.dump_write(self.accepted_bytes)

    def stop(self, package: str, detail: str) -> None:
        raise _UnobservedCapabilityStop(ConfigCapabilityGap(package, self.stage, detail), self.accepted_bytes)

    def probe(self, package: Literal["cann_ops_transformer", "vllm_omni"]) -> bool:
        observed = self.packages.cann_ops_transformer if package == _CANN_PACKAGE else self.packages.vllm_omni
        if observed is None:
            self.stop(package, "package availability was not observed")
        if isinstance(observed, ConversionError):
            _raise_recorded(observed)
        return observed is True

    def perform(self, op_kind: rules.ConversionKind, site: str, *, depth: int = 0, digits: int = 0) -> None:
        if self.event_index < len(self.replay.conversions):
            event = self.replay.conversions[self.event_index]
            if event.op_kind == op_kind and event.site == site and digits >= event.minimum_digits:
                self.event_index += 1
                if event.outcome == "unobserved":
                    self.stop(event.package, f"{op_kind} at {site} was not observed")
                if isinstance(event.outcome, ConversionError):
                    _raise_recorded(event.outcome)
                return
        if depth >= min(self.replay.py_recursion_budget, self.replay.c_recursion_headroom):
            raise RecursionError(f"recursion budget at {site}")
        if self.replay.int_max_str_digits > 0 and digits > self.replay.int_max_str_digits:
            raise ValueError(f"integer string conversion limit at {site}")


class _DumpStream:
    """Virtual buffered UTF-8 sink. Only bytes accepted below the buffer count."""

    def __init__(self, runtime: _Runtime) -> None:
        self.runtime = runtime
        self.pending_bytes = 0

    def __enter__(self) -> _DumpStream:
        if self.runtime.replay.dump_open_error is not None:
            raise OSError(self.runtime.replay.dump_open_error)
        return self

    def _flush(self) -> None:
        self.runtime.accept_dump_bytes(self.pending_bytes)
        self.pending_bytes = 0

    def write(self, text: str) -> None:
        size = len(text.encode("utf-8"))
        capacity = self.runtime.replay.dump_buffer_bytes
        if self.pending_bytes + size > capacity:
            self._flush()
        if size > capacity:
            self.runtime.accept_dump_bytes(size)
        else:
            self.pending_bytes += size

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        if exc_type is _UnobservedCapabilityStop:
            return
        replay = self.runtime.replay
        if replay.dump_close_write_limit is not None:
            self.pending_bytes = min(self.pending_bytes, replay.dump_close_write_limit)
        self._flush()
        if replay.dump_close_error is not None:
            raise OSError(replay.dump_close_error) from exc


def _json_member(value: ExactBuiltinConfigValue, runtime: _Runtime, depth: int) -> str:
    text = rules.format_config_int(value) if type(value) is int else ""
    runtime.perform("json_encode", "dump_config", depth=depth, digits=len(text.lstrip("-")))
    return text if text else json.dumps(value, ensure_ascii=False)


def _json_chunks(value: ExactBuiltinConfigValue, runtime: _Runtime, depth: int) -> Iterator[str | _JsonVisit]:
    if depth >= min(runtime.replay.py_recursion_budget, runtime.replay.c_recursion_headroom):
        runtime.perform("json_encode", "dump_config", depth=depth)
    indent = "\n" + "  " * (depth + 1)
    match value:
        case dict():
            yield "{" if value else "{}"
            for index, (key, member) in enumerate(value.items()):
                if key is not None and type(key) not in (str, int, float, bool):
                    raise TypeError("dump_config JSON keys must be str, int, float, bool or None")
                key_text = key if isinstance(key, str) else _json_member(key, runtime, depth + 1)
                yield ("," if index else "") + indent
                yield json.dumps(key_text, ensure_ascii=False)
                yield ": "
                yield member, depth + 1, ""
            closing = "}"
        case list() | tuple():
            if not value:
                yield "[]"
            for index, member in enumerate(value):
                yield member, depth + 1, ("," if index else "[") + indent
            closing = "]"
        case _:
            return
    if value:
        yield "\n" + "  " * depth
        yield closing


def _json_parts(value: ExactBuiltinConfigValue, runtime: _Runtime) -> Iterator[str]:
    """Replay encoder writes with an explicit stack independent of host recursion."""
    stack: list[Iterator[str | _JsonVisit]] = [iter(((value, 0, ""),))]
    while stack:
        chunk = next(stack[-1], None)
        if chunk is None:
            stack.pop()
        elif isinstance(chunk, str):
            yield chunk
        else:
            member, depth, prefix = chunk
            if isinstance(member, (dict, list, tuple)):
                if prefix:
                    yield prefix
                stack.append(_json_chunks(member, runtime, depth))
            else:
                yield prefix + _json_member(member, runtime, depth)


def _optional_text(raw: rules.RawConfig, key: str) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"additional_config.{key} must be a string")
    return value


def _resolve_dump(raw: rules.RawConfig, runtime: _Runtime) -> str | None:
    dump = raw.get("dump_config")
    if dump is None:
        return _optional_text(raw, "dump_config_path")
    if raw.get("dump_config_path") is not None:
        raise ValueError("Only one of additional_config.dump_config_path or additional_config.dump_config can be set.")
    if not isinstance(dump, dict):
        raise ValueError("additional_config.dump_config must be a dict")
    with _DumpStream(runtime) as stream:
        for chunk in _json_parts(dump, runtime):
            stream.write(chunk)
    return _DUMP_PATH


def _runtime_repr(value: ExactBuiltinConfigValue, runtime: _Runtime, *, repr_mode: bool = False, depth: int = 0) -> str:
    site = "runtime_config.ascend_log"
    if type(value) is int:
        result = rules.format_config_int(value)
        runtime.perform("str_or_repr", site, depth=depth, digits=len(result.lstrip("-")))
        return result
    runtime.perform("str_or_repr", site, depth=depth)
    match value:
        case dict():
            members = (
                f"{_runtime_repr(key, runtime, repr_mode=True, depth=depth + 1)}: "
                f"{_runtime_repr(member, runtime, repr_mode=True, depth=depth + 1)}"
                for key, member in value.items()
            )
            return "{" + ", ".join(members) + "}"
        case list() | tuple():
            text = ", ".join(_runtime_repr(member, runtime, repr_mode=True, depth=depth + 1) for member in value)
            return "(" + text + ("," if len(value) == 1 else "") + ")" if type(value) is tuple else "[" + text + "]"
        case _:
            return repr(value) if repr_mode else str(value)


def _runtime_section(raw: rules.RawConfig, name: str, allowed: frozenset[str]) -> rules.RawConfig:
    value = raw.get(name, {})
    section = rules.record(value, name)
    if section.keys() - allowed:
        raise ValueError(f"unknown runtime_config.{name} keys")
    return section


def _runtime_integer(value: ExactBuiltinConfigValue, minimum: int) -> int:
    if type(value) is int and value >= minimum:
        return value
    if type(value) is float and value.is_integer() and value >= minimum:
        return int(value)
    raise ValueError("runtime integer is outside its range")


def _runtime_report_limit(raw: rules.RawConfig, key: str, default: int, minimum: int) -> int | None:
    value = raw.get(key, default)
    return None if value is None else _runtime_integer(value, minimum)


def _runtime_overlay(overlay: rules.RawConfig, base: rules.RuntimeStartup, runtime: _Runtime) -> rules.RuntimeStartup:
    if overlay.keys() - set[str](("ascend_log", "metrics", "dump", "report", "actions", "detector")):
        raise ValueError("unknown runtime_config key")
    log = overlay.get("ascend_log")
    metrics = overlay.get("metrics")
    log = log if isinstance(log, dict) else {}
    metrics = metrics if isinstance(metrics, dict) else {}
    ascend = _runtime_section({"ascend_log": log}, "ascend_log", frozenset({"debug", "level", "modules"}))
    metric_section = _runtime_section({"metrics": metrics}, "metrics", frozenset({"level"}))
    debug = ascend.get("debug")
    if debug is None:
        debug = []
    if isinstance(debug, str):
        debug = [debug]
    if not isinstance(debug, list):
        raise ValueError("ascend_log.debug must be a list")
    names = rules.AscendLogDebug(tuple(filter(None, (_runtime_repr(item, runtime).strip() for item in debug))))
    modules = ascend.get("modules")
    if modules is None:
        modules = {}
    if not isinstance(modules, dict):
        raise ValueError("ascend_log.modules must be an object")
    layers: dict[str, str] = {}
    for key, value in modules.items():
        name = _runtime_repr(key, runtime).strip()
        if name:
            layers[name] = _runtime_repr(value, runtime).strip().upper()
    level = ascend.get("level", "INFO")
    if not isinstance(level, str):
        raise ValueError("ascend_log.level must be text")
    metric = metric_section.get("level", "basic")
    metric_name = _runtime_repr(metric, runtime).strip().lower()
    if metric_name not in {"0", "1", "basic", "detail"}:
        raise ValueError("invalid metrics.level")
    dump = _runtime_section(overlay, "dump", frozenset({"auto_max_times", "auto_cooldown_seconds", "manual_dump", "dump_dir"}))
    report = _runtime_section(overlay, "report", frozenset({
        "save_sensitive_info", "max_prompt_token_ids", "max_output_token_ids", "max_per_req",
    }))
    manual = dump.get("manual_dump", False)
    if manual is not None and type(manual) is not bool:
        manual = _runtime_integer(manual, 0)
    auto = _runtime_integer(dump.get("auto_max_times", 0), 0)
    if auto and manual:
        raise ValueError("runtime_config dump modes are mutually exclusive")
    dump_dir = base.dump_dir or _optional_text(dump, "dump_dir")
    sensitive = report.get("save_sensitive_info", False)
    if type(sensitive) is not bool:
        if type(sensitive) is not int or sensitive not in (0, 1):
            raise ValueError("report.save_sensitive_info must be boolean")
        sensitive = bool(sensitive)
    actions = _runtime_section(overlay, "actions", frozenset({"defaults"}))
    detectors = overlay.get("detector", {})
    action_defaults: rules.RawConfig = {"on_trigger": ["report"]}
    action_defaults.update(rules.record(actions.get("defaults", {}), "actions.defaults"))
    return replace(
        base, ascend_log_debug=names, ascend_log_level=level, ascend_log_modules=tuple(layers.items()),
        metrics_level="detail" if metric_name in {"1", "detail"} else "basic",
        dump_dir=dump_dir, dump_manual=manual or False, dump_auto_max_times=auto,
        dump_auto_cooldown_seconds=_runtime_integer(dump.get("auto_cooldown_seconds", 300), 0),
        report_save_sensitive_info=sensitive,
        report_max_prompt_token_ids=_runtime_report_limit(report, "max_prompt_token_ids", 100000, 0),
        report_max_output_token_ids=_runtime_report_limit(report, "max_output_token_ids", 100000, 0),
        report_max_per_req=_runtime_report_limit(report, "max_per_req", 1, 1),
        action_defaults=rules.SealedRecord(tuple(
            (key, rules.seal_value(value)) for key, value in action_defaults.items()
        )),
        detectors=rules.parse_runtime_detectors(detectors),
    )


def _runtime_bootstrap(raw: rules.RawConfig, runtime: _Runtime) -> tuple[str | None, bool, rules.RuntimeStartup]:
    path = _optional_text(raw, "runtime_config_path")
    hot = raw.get("runtime_config_hot_reload")
    if hot is not None and type(hot) is not bool and not (type(hot) is int and hot in (0, 1)):
        raise ValueError("additional_config.runtime_config_hot_reload must be a bool")
    overlay = raw.get("runtime_config")
    if overlay is not None and not isinstance(overlay, dict):
        raise ValueError("additional_config.runtime_config must be a dict")
    report_dir = _optional_text(raw, "runtime_report_dir")
    dump_dir = _optional_text(raw, "runtime_dump_dir")
    if any(item and "\0" in item for item in (path, report_dir)):
        raise ValueError("runtime config or report path contains NUL")
    base = rules.RuntimeStartup(report_dir=report_dir, dump_dir=(dump_dir or "").strip() or None)
    if not overlay:
        return path, bool(hot), base
    try:
        return path, bool(hot), _runtime_overlay(rules.record(overlay, "runtime_config"), base, runtime)
    except (*_CONFIG_ERRORS, *_REFERENCE_ERRORS):
        # Bootstrap retries from constructor seeds when overlay normalization fails.
        return path, bool(hot), replace(base, recovered_defaults=True)


def _read_bool(value: ExactBuiltinConfigValue, field: str) -> bool:
    try:
        return rules.bool_value(value)
    except ValueError as exc:
        raise ValueError(f"additional_config.{field} must be a boolean") from exc


_FACTORY_FIELDS = frozenset({
    "refresh", "gdn_prefill_backend", "kda_prefill_backend", "enable_flashcomm1",
    "scheduler_config", "sparse_kv_offload_config", "enable_kvpp", "kvpp_config", "dump_config", "dump_config_path",
    "runtime_config", "runtime_config_path", "runtime_config_hot_reload", "runtime_report_dir", "runtime_dump_dir",
    "enable_sparse_li_c4", "enable_sparse_sfa_turboquant", "enable_sp_by_pass", "pd_tp_ratio", "pd_head_ratio",
    "num_head_replica", "enable_balance_scheduling", "recompute_scheduler_enable", "short_request_first_config",
    "batch_job_sched_config", "_sparse_li_c8_layer_ids", "_sparse_li_c8_layer_names", "_sparse_li_c4_layer_ids",
    "_sparse_li_c4_layer_names", "_sparse_li_layer_filter_enabled",
})
_STATE_FIELDS: rules.RecordFields = {
    "enable_cpu_binding": "bool", "multistream_dsv4_dsa_overlap": "bool", "multistream_engram_overlap": "bool",
    "enable_prefill_mc2": "bool", "multistream_overlap_shared_expert": "bool", "enable_kv_nz": "bool",
    "kv_trace": (rules.KVTraceConfig, {"enabled": "bool", "action": "text"}),
    "kv_pool_range_debug": "bool", "enable_mc2_hierarchy_comm": "bool", "sfa_dcp_force_tmajor_restore": "bool",
    "enable_force_eplb": "bool", "enable_pcp_o_proj_weight_sharding": "bool",
    "enable_pcp_embedding_lmhead_weight_sharding": "bool", "mix_placement": "bool", "pa_shape_list": "tuple",
    "mega_moe_max_tokens": "int", "ascend_log_path": "text", "enable_fused_mc2": "int",
    "megamoe_shared_expert_fusion": "bool", "enable_mlapo": "bool", "mlapo_keep_prefill_weights": "bool",
    "msmonitor_use_daemon": "bool", "enable_transpose_kv_cache_by_block": "bool",
    "ascend_compilation_config": (rules.CompilationConfig, {
        "enable_npugraph_ex": "bool", "enable_static_kernel": "bool", "enable_super_kernel": "bool",
        "fuse_norm_quant": "bool", "fuse_qknorm_rope": "bool", "fuse_muls_add": "bool",
    }),
    "ascend_fusion_config": (rules.FusionConfig, {"fusion_ops_gmmswigluquant": "bool"}),
    "ascend_warmup_config": (rules.WarmupConfig, {"enable_early_kernel_warmup": "bool", "enable_early_nz_warmup": "bool"}),
    "eplb_config": (rules.EplbConfig, {
        "dynamic_eplb": "bool", "expert_map_path": "optional_text", "expert_heat_collection_interval": "int",
        "algorithm_execution_interval": "int", "expert_map_record_path": "optional_text", "num_redundant_experts": "int",
        "eplb_policy_type": "int", "eplb_heat_collection_stage": "text", "load_collection_phase": "text",
        "stair_config": (rules.StairConfig, {
            "load_window_bins": "int", "load_risk_quantile": "float", "relative_balance_threshold": "float",
            "absolute_balance_threshold": "float", "rank_transfer_limit": "int", "cross_node_transfer_limit": "int",
            "replica_search_num_stages": "int", "replica_search_radius": "int",
            "replica_search_beam_size": "int", "placement_search_backtrack_limit": "int",
        }),
    }),
    "rejection_sampler_config": (rules.RejectionSamplerConfig, {
        "enable_block_verify": "bool", "enable_entropy_verify": "bool", "posterior_threshold": "float", "posterior_alpha": "float",
    }),
    "rl_config": (rules.RLConfig, {"enabled": "bool", "sleep_mode_extra_cleanup": "bool",
                             "enable_training_consistency": "bool", "enable_batch_invariant": "bool"}),
    "quantized_all_reduce_config": (rules.QuantizedAllReduceConfig, {"enable": "bool", "min_numel": "int"}),
    "xlite_graph_config": (rules.XLiteConfig, {"enabled": "bool", "full_mode": "bool"}),
    "expert_offload_config": (rules.ExpertOffloadConfig, {"enabled": "bool", "num_device_experts": "optional_int"}),
    "gdn_internal_prefill_checkpoints": "bool", "enable_shared_expert_dp": "bool",
    "enable_sparse_sfa_c8": "bool", "enable_sparse_li_c8": "bool",
}
_USER_FIELDS = _STATE_FIELDS.keys() | {
    "shared_engram", "combine_quant_mode", "mc2_comm_alg", "weight_nz_mode", "finegrained_tp_config",
}


def _combine_quant_mode(value: ExactBuiltinConfigValue) -> Literal[0, 2, 3, 4]:
    if isinstance(value, (int, float)) and value in (0, 2, 3, 4):
        match int(value):
            case (0 | 2 | 3 | 4) as mode:
                return mode
    raise rules.ValidationError("combine_quant_mode unsupported")


def _mc2_comm_alg(value: ExactBuiltinConfigValue) -> rules.MC2Algorithm:
    match value:
        case "" | "fullmesh" | "hierarchy" | "fullmesh_v2":
            return value
    raise rules.ValidationError("mc2_comm_alg unsupported")


def _stage_one(raw: rules.RawConfig, ctx: AscendConfigContext, env: AscendConfigEnvironment,
               runtime: _Runtime, *, reference: bool) -> VllmAscendResolvedConfig:
    runtime.stage = "1a-pre"
    raw_rl = raw.get("rl_config", {})
    if not _read_bool(raw.get("refresh", False), "refresh") and isinstance(raw_rl, dict):
        _read_bool(raw_rl.get("enabled", False), "rl_config.enabled")
    if not reference:
        runtime.stage = "1a"
        path, hot, startup = _runtime_bootstrap(raw, runtime)
    runtime.stage = "1b"
    scheduler = rules.parse_scheduler(raw, runtime)
    sparse_input = raw.get("sparse_kv_offload_config", {})
    if not isinstance(sparse_input, dict):
        raise ValueError("additional_config.sparse_kv_offload_config must be a dict")
    if "topk" in sparse_input:
        raise rules.ValidationError("sparse_kv_offload_config.topk is derived")
    sparse = rules.validate_sparse_offload(
        rules.parse_record(rules.SparseKVOffloadConfig, rules.SPARSE_OFFLOAD_FIELDS, sparse_input, "sparse_kv_offload_config"), ctx,
    )
    kvpp = rules.KVPPConfig(ctx.tp * ctx.pcp if _read_bool(raw.get("enable_kvpp", False), "enable_kvpp") else 1)
    dump_path = _resolve_dump(raw, runtime)
    weight_nz_mode = rules.int_value(raw.get("weight_nz_mode", 1))
    if weight_nz_mode not in (0, 1, 2):
        raise ValueError("weight_nz_mode must be one of 0, 1, or 2")
    if reference:
        runtime.stage = "1a"
        path, hot, startup = _runtime_bootstrap(raw, runtime)
    runtime.stage = "1c"
    options = {key: value for key, value in raw.items() if key not in _FACTORY_FIELDS}
    if options.keys() - _USER_FIELDS and runtime.probe("vllm_omni"):
        options = {key: value for key, value in options.items() if key in _USER_FIELDS}
    engram = options.pop("shared_engram", None)
    fine = options.pop("finegrained_tp_config", {})
    comm = _mc2_comm_alg(options.pop("mc2_comm_alg", ""))
    combine = _combine_quant_mode(options.pop("combine_quant_mode", 0))
    options.pop("weight_nz_mode", None)
    kv_trace = options.get("kv_trace")
    if "kv_trace" in options and not kv_trace_supported(ctx.stack_revision):
        raise rules.ValidationError(f"kv_trace_unsupported_release:{ctx.stack_revision}")
    if isinstance(kv_trace, dict) and "enabled" in kv_trace:
        rules.condition(type(kv_trace["enabled"]) is bool, "kv_trace.enabled", "must be a bool")
    compilation = options.get("ascend_compilation_config")
    if isinstance(compilation, dict) and "enable_static_kernel" in compilation and "enable_super_kernel" not in compilation:
        compiled: dict[ExactBuiltinConfigValue, ExactBuiltinConfigValue] = dict(compilation.items())
        compiled["enable_super_kernel"] = compilation["enable_static_kernel"]
        options["ascend_compilation_config"] = compiled
    state = rules.parse_record(
        VllmAscendResolvedConfig, _STATE_FIELDS, options, "additional_config",
        multistream_engram_overlap=ctx.hardware == "a5", weight_nz_mode=weight_nz_mode,
    )
    runtime.stage = "1d"
    shared_engram = rules.parse_engram(engram, runtime)
    validated_compilation, eplb = rules.validate_nested(
        kv_trace=state.kv_trace, compilation=state.ascend_compilation_config, eplb=state.eplb_config,
        sampler=state.rejection_sampler_config, quantized=state.quantized_all_reduce_config,
        offload=state.expert_offload_config, env=env,
    )
    finegrained = rules.parse_record(rules.FinegrainedTPConfig, rules.FINEGRAINED_TP_FIELDS, fine, "finegrained_tp_config")
    rules.validate_finegrained_sizes(finegrained, runtime)
    if state.enable_fused_mc2 not in (0, 1, 2, 3):
        raise rules.ValidationError("enable_fused_mc2 must be one of 0, 1, 2 or 3")
    return replace(
        state, shared_engram=shared_engram, finegrained_tp_config=finegrained, dump_config_path=dump_path,
        scheduler_config=scheduler, sparse_kv_offload_config=sparse, kvpp_config=kvpp,
        runtime_config_path=path, runtime_config_hot_reload=hot, runtime_config=startup,
        combine_quant_mode=combine, mc2_comm_alg="hierarchy" if state.enable_mc2_hierarchy_comm else comm,
        ascend_compilation_config=validated_compilation, eplb_config=eplb,
    )


def _batch_sampling(state: VllmAscendResolvedConfig, ctx: AscendConfigContext) -> None:
    if ctx.enable_batch_sharded_sampling and state.finegrained_tp_config.lmhead_tensor_parallel_size > 1:
        raise ValueError("enable_batch_sharded_sampling is incompatible with lmhead_tensor_parallel_size")
    if ctx.enable_batch_sharded_sampling and state.enable_pcp_embedding_lmhead_weight_sharding and ctx.pcp > 1:
        raise ValueError("batch-sharded sampling is incompatible with enable_pcp_embedding_lmhead_weight_sharding")


def _comm_guard(state: VllmAscendResolvedConfig, ctx: AscendConfigContext, *, reference: bool) -> None:
    alg = state.mc2_comm_alg
    if alg == "fullmesh_v2" and ctx.hardware != "a3":
        raise NotImplementedError("mc2_comm_alg == 'fullmesh_v2' is not supported by the current hardware profile.")
    if alg != "hierarchy":
        return
    if ctx.supports_hierarchy is False or (ctx.supports_hierarchy is None and ctx.hardware == "a5" and reference):
        raise NotImplementedError("mc2_comm_alg == 'hierarchy' is not supported by the current hardware profile.")
    if not ctx.model.present:
        raise _OtherConversionError(ConversionError("AttributeError", "model_config has no get_num_experts"))
    eplb = state.eplb_config
    total = ctx.model.num_experts + (eplb.num_redundant_experts if eplb.dynamic_eplb else 0)
    if total > 512:
        raise ValueError(f"mc2_comm_alg == 'hierarchy' supports at most 512 experts, got {total}")
    if state.enable_fused_mc2:
        raise ValueError("fused mc2 op cannot be used with hierarchy communication")


def _flashcomm(raw: rules.RawConfig, ctx: AscendConfigContext, env: AscendConfigEnvironment) -> tuple[bool, bool, bool]:
    enabled = _read_bool(raw.get("enable_flashcomm1", False), "enable_flashcomm1") or (
        env.VLLM_ASCEND_ENABLE_FLASHCOMM1.strip().lower() in {"1", "true"}
    )
    moe_sp = enabled and ctx.model.is_moe and ctx.tp > 1 and ctx.expert_parallel and ctx.pp == 1
    dense_sp = (
        enabled and not ctx.model.is_moe and ctx.tp > 1 and ctx.pp == 1
        and ctx.model.model_type in DENSE_FLASHCOMM1_MODEL_TYPES
    )
    return enabled, moe_sp, dense_sp


def _pd_geometry(ctx: AscendConfigContext) -> tuple[int, int, int]:
    transfer = ctx.transfer
    model = ctx.model
    if transfer is None or not model.present or model.supports_mla:
        return 1, 1, 1
    prefill, decode = transfer.prefill_tp, transfer.decode_tp
    if not isinstance(prefill, (int, float)) or not isinstance(decode, (int, float)):
        raise TypeError("PD TP sizes must be numbers")
    if prefill % decode:
        raise AssertionError("Prefill TP size must be divisible by Decode TP size.")
    ratio = int(prefill // decode)
    if ratio == 0:
        raise AssertionError("Only support P node tp size lagger then D node tp size")
    if ratio <= 1:
        return ratio, 1, 1
    heads = model.kv_heads
    if heads < 1:
        raise ValueError("Could not determine a positive total KV head count for PD disaggregation")
    return ratio, int(min(prefill, heads) // min(decode, heads)), max(1, int(prefill // heads))


def _derive_writebacks(
    state: VllmAscendResolvedConfig, raw: rules.RawConfig, ctx: AscendConfigContext, env: AscendConfigEnvironment,
) -> VllmAscendResolvedConfig:
    timeout = env.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
    if state.shared_engram is not None:
        if state.shared_engram.backend == "a3":
            if not ctx.use_v2_model_runner:
                raise ValueError("shared_engram requires Model Runner V2")
            if not ctx.engram_cpu_offload:
                raise ValueError("shared_engram requires Engram cpu_offload")
            if ctx.load_format == "dummy" or ctx.sleep_mode:
                raise ValueError("Shared host Engram does not support dummy loading or sleep mode")
        else:
            if ctx.shutdown_timeout <= 0:
                raise ValueError("shared_engram requires --shutdown-timeout > 0 to retire reader leases")
            if timeout is None:
                timeout = "120"
    if state.enable_force_eplb and state.eplb_config.dynamic_eplb and ctx.model.is_moe:
        raise ValueError("enable_force_eplb cannot be mixed with dynamic_eplb.")
    if ctx.transfer and ctx.transfer.gqa_c8_quantization:
        raise ValueError("MooncakeConnector does not support C8 KV cache quantization on GQA models")
    flash, moe_sp, dense_sp = _flashcomm(raw, ctx, env)
    batched = ctx.max_num_batched_tokens
    if ctx.pcp > 1 and (moe_sp or dense_sp):
        stride = ctx.tp * ctx.pcp
        batched = (batched + stride - 1) // stride * stride
    writes = rules.VllmWriteBacks(
        all2all_backend=env.all2all_backend if flash else "flashinfer_all2allv",
        max_num_batched_tokens=batched, worker_shutdown_timeout_seconds=timeout,
        engram_dp_shared_memory=ctx.engram_dp_shared_memory or (
            ctx.engram_cpu_offload and ctx.use_v2_model_runner and max(ctx.dp, ctx.pcp) > 1
        ),
    )
    return replace(
        state, vllm_write_backs=writes,
        enable_shared_expert_dp=state.enable_shared_expert_dp and ctx.expert_parallel and ctx.tp > 1,
        quantized_all_reduce_config=replace(state.quantized_all_reduce_config, enable=False)
        if moe_sp else state.quantized_all_reduce_config,
    )


def _derive_model_fields(state: VllmAscendResolvedConfig, ctx: AscendConfigContext) -> VllmAscendResolvedConfig:
    if state.mlapo_keep_prefill_weights and (not state.enable_mlapo or not ctx.model.supports_mla):
        raise ValueError("mlapo_keep_prefill_weights requires enabled MLAPO on an MLA model")
    ratio, head_ratio, replicas = _pd_geometry(ctx)
    sparse = ctx.model.sparse_index_topk is not None
    if ctx.dcp > 1 and (ctx.dcp > ctx.tp or not (ctx.model.supports_mla or ctx.model.sfa_sparse
            or (ctx.model.sfa_sparse is None and sparse and not (ctx.model.compressed_index or ctx.model.kpool_indexer)))):
        raise ValueError(DCP_REJECTION_REASON)
    if state.enable_kv_nz:
        if not ctx.model.present or not ctx.model.supports_mla or sparse:
            raise RuntimeError("enable_kv_nz is only supported for mla currently")
        if not (ctx.transfer and ctx.transfer.consumer):
            raise NotImplementedError("enable_kv_nz is only supported on PD decode nodes")
    packed_sparse = sparse or ctx.model.kpool_indexer
    c8_ids, c8_names, c4_ids, c4_names = rules.sparse_li_layers(ctx)
    return replace(
        state, pd_tp_ratio=ratio, pd_head_ratio=head_ratio, num_head_replica=replicas,
        enable_sparse_sfa_turboquant=packed_sparse and ctx.kv_cache_dtype == "turboquant_4bit_nc",
        enable_sparse_sfa_c8=packed_sparse and ctx.kv_cache_dtype in {"fp8", "int8"},
        enable_sparse_li_c8=sparse and ctx.indexer_kv_dtype in {"fp8", "int8"},
        enable_sparse_li_c4=sparse and ctx.indexer_kv_dtype == "mxfp4",
        _sparse_li_c8_layer_ids=c8_ids, _sparse_li_c8_layer_names=c8_names,
        _sparse_li_c4_layer_ids=c4_ids, _sparse_li_c4_layer_names=c4_names,
        _sparse_li_layer_filter_enabled=bool(ctx.model.indexer_quantization),
    )


def _stage_two(
    state: VllmAscendResolvedConfig, raw: rules.RawConfig, ctx: AscendConfigContext, env: AscendConfigEnvironment,
    runtime: _Runtime, *, reference: bool,
) -> VllmAscendResolvedConfig:
    request = state.enable_fused_mc2
    if not reference and (ctx.hardware not in {"a3", "a5"} or not ctx.model.is_moe or not ctx.expert_parallel):
        request = 0
    level = min(request, 1)
    support = False
    if reference and request >= 2:
        runtime.stage = "1d"
        support = runtime.probe(_CANN_PACKAGE)
    runtime.stage = "2.0"
    if state.expert_offload_config.enabled:
        rules.validate_expert_offload(
            ctx, level=level, mix=state.mix_placement, force_eplb=state.enable_force_eplb,
            overlap=state.multistream_overlap_shared_expert, shared_dp=state.enable_shared_expert_dp,
            dynamic=state.eplb_config.dynamic_eplb, rl=state.rl_config.enabled, reference=reference,
        )
    if not reference:
        _batch_sampling(state, ctx)
    runtime.stage = "2a"
    if not reference and request >= 2:
        support = runtime.probe(_CANN_PACKAGE)
    runtime.stage = "2b"
    state = _derive_writebacks(state, raw, ctx, env)
    if reference and state.finegrained_tp_config.shards_body and not state.scheduler_config.recompute_scheduler_enable:
        raise AssertionError("Graph-only fine-grained TP requires recompute_scheduler_enable=true")
    if level and not support and any(arch.startswith("MiniMaxM3") for arch in ctx.model.architectures):
        raise AssertionError("MiniMax M3 does not support enable_fused_mc2=1 (dispatch_ffn_combine)")
    runtime.stage = "2c"
    shared_fusion = request == 3 if request >= 2 else state.megamoe_shared_expert_fusion
    if not reference and request >= 2:
        shared_fusion = shared_fusion and support and ctx.model.has_shared_expert and not ctx.model.has_gated_shared_expert
    state = replace(
        state, enable_fused_mc2=0 if level and support and not rules.mega_moe_model_eligible(ctx) else level,
        mega_moe_supported=support,
        megamoe_shared_expert_fusion=shared_fusion,
        multistream_overlap_shared_expert=state.multistream_overlap_shared_expert and not level,
    )
    state = _derive_model_fields(state, ctx)
    runtime.stage = "2c-2d"
    _comm_guard(state, ctx, reference=reference)
    runtime.stage = "2e"
    if reference and state.megamoe_shared_expert_fusion and ctx.hardware != "a5":
        raise NotImplementedError("enable_fused_mc2=3 (MegaMoe shared-expert fusion) is only supported on A5")
    if state.megamoe_shared_expert_fusion and ctx.model.routed_expert_hidden_size is not None:
        raise NotImplementedError("MegaMoe shared-expert fusion does not support latent-MoE models")
    if state.mega_moe_max_tokens < 0:
        raise ValueError("mega_moe_max_tokens must be a non-negative integer")
    if reference:
        _batch_sampling(state, ctx)
    if state.mix_placement and (state.enable_shared_expert_dp or state.multistream_overlap_shared_expert):
        raise ValueError("Mix placement is not supported with shared expert DP or multistream overlap")
    if state.sparse_kv_offload_config.enabled and (state.enable_sparse_sfa_c8 or state.enable_sparse_sfa_turboquant):
        raise NotImplementedError("Sparse KV offload does not support packed SFA main caches")
    return state


def _stage_three(state: VllmAscendResolvedConfig, ctx: AscendConfigContext, runtime: _Runtime) -> VllmAscendResolvedConfig:
    runtime.stage = "3a"
    if state.quantized_all_reduce_config.enable and ctx.tp > 8:
        raise ValueError("additional_config.quantized_all_reduce_config supports tensor_parallel_size <= 8")
    runtime.stage = "3b"
    writes = state.vllm_write_backs
    if state.rl_config.enabled:
        writes = replace(writes, disable_expandable_segments=True, server_dev_mode=True,
                         batch_invariant=state.rl_config.enable_batch_invariant)
        state = replace(state, weight_nz_mode=0)
    runtime.stage = "3c"
    if state.finegrained_tp_config.shards_body and not state.scheduler_config.recompute_scheduler_enable:
        raise AssertionError("Graph-only fine-grained TP requires recompute_scheduler_enable=true")
    fine = rules.post_finegrained_tp(state.finegrained_tp_config, ctx, writes.max_num_batched_tokens)
    runtime.stage = "3d"
    if state.xlite_graph_config.enabled:
        if ctx.speculative is not None:
            method = ctx.speculative.method
            if method == "extract_hidden_states":
                raise RuntimeError("xlite graph does not support SpecDecode methods with intermediate hidden states.")
            if method not in {"mtp", "draft_model"}:
                raise RuntimeError("xlite graph only supports SpecDecode with a sequential causal chain.")
        if ctx.pp > 1:
            raise RuntimeError("xlite graph is not compatible with pipeline parallelism.")
    return replace(state, finegrained_tp_config=fine, vllm_write_backs=writes, accepted_bytes=runtime.accepted_bytes)


_DEFAULT_CONTEXT, _DEFAULT_ENVIRONMENT = AscendConfigContext(), AscendConfigEnvironment()
_DEFAULT_PACKAGES, _DEFAULT_REPLAY = PackageEvidence(), RuntimeReplay()


def resolve_vllm_ascend_config(
    additional_config: ExactBuiltinConfigValue,
    context: AscendConfigContext = _DEFAULT_CONTEXT, *,
    environment: AscendConfigEnvironment = _DEFAULT_ENVIRONMENT,
    packages: PackageEvidence = _DEFAULT_PACKAGES, replay: RuntimeReplay = _DEFAULT_REPLAY,
    reference: bool = False,
    on_dump_write: Callable[[int], None] | None = None,
) -> AscendConfigResolution:
    """Resolve config offline, optionally replaying the pinned factory's behavior."""
    runtime = _Runtime(replay, packages, on_dump_write)
    try:
        _admit(additional_config, bounded=not reference)
        if context.transfer is not None:
            _admit(context.transfer.prefill_tp, bounded=not reference)
            _admit(context.transfer.decode_tp, bounded=not reference)
        raw = rules.record({} if additional_config is None else additional_config, "additional_config")
        state = _stage_one(raw, context, environment, runtime, reference=reference)
        state = _stage_two(state, raw, context, environment, runtime, reference=reference)
        return _stage_three(state, context, runtime)
    except _UnobservedCapabilityStop as stop:
        return replace(stop.gap, accepted_bytes=stop.accepted_bytes)
    except (*_CONFIG_ERRORS, *_REFERENCE_ERRORS) as error:
        error_type = error.error_type if isinstance(error, _OtherConversionError) else type(error).__name__
        return RejectedConfigError(error_type, runtime.stage, str(error))
