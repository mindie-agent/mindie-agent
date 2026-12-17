# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Flag, environment, and nested-config codecs for zero-execution ``from_launch``.

[Role] Centralize static environment parsing, structured JSON config flags
  (``--additional-config``, ``--compilation-config``, ``--speculative-config``,
  ``--hf-overrides``, ``--kv-transfer-config``, ``--attention-config``), CLI
  flags across vLLM/vLLM-Ascend/SGLang/MindIE-Service, redaction, and explicit
  unconsumed classification (``ignored_no_timing_effect`` vs ``unmodeled_warning``).
[Invariants] Strictly L0; zero subprocess/shell eval; never drops unknown flags.
[Timeouts & Locks] Pure stdlib parsing bounded by caller input size; no locks.
[Side-Effect Policy] Mutates only caller-local ``LaunchBuildState`` instances.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, TypeGuard, TypeVar

from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.schema.json_wire import JsonTree, parse_json

from .diagnostics import invalid_value_error
from .override_codec import (
    parse_bool_token,
    parse_float_token,
    parse_graph_mode,
    parse_hccl_mode,
    parse_int_token,
    parse_json_mapping,
    parse_moe_comm,
    parse_role,
    parse_task_queue_level,
)
from .overrides import UNSET, Maybe, is_set
from .receipt import (
    FieldSourceKind,
    NormalizationEntry,
    ResolvedFieldEntry,
    UnconsumedCategory,
    UnconsumedFlagEntry,
    UnconsumedSourceKind,
)
from .types import (
    ExpertOverrides,
    HardwareTarget,
    HcclExpansionMode,
    InlineModelConfig,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SpeculationMethod,
    SpeculationSpec,
    WorkloadSpec,
)
from .validation import normalize_speculation_method

UnconsumedDisposition = Literal["ignored_no_timing_effect", "unmodeled_warning"]
StackDialect = Literal["vllm", "sglang", "mindie_service"]
UNCONSUMED_DISPOSITION_IGNORED: Final[UnconsumedDisposition] = "ignored_no_timing_effect"
UNCONSUMED_DISPOSITION_WARNING: Final[UnconsumedDisposition] = "unmodeled_warning"

_HUMAN_INT_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+(?:\.\d+)?)\s*([kKmMgGtT])$")
_HUMAN_INT_SCALES: Final[Mapping[str, int]] = MappingProxyType({
    "k": 1_000, "m": 1_000_000, "g": 1_000_000_000, "t": 1_000_000_000_000,
    "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4,
})
_DFLASH2_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[-_./])dflash2(?:$|[-_./])", re.I)
_PRIVATE_IP_RE: Final[re.Pattern[str]] = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}|[a-f\d]*:[a-f\d]+:", re.I)
_SECRET_KEY_TOKENS: Final[tuple[str, ...]] = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_SECRET_FLAGS: Final[frozenset[str]] = frozenset({"--api-key", "--hf-token", "--token"})
_PUBLIC_HOSTS: Final[frozenset[str]] = frozenset({"0.0.0.0", "127.0.0.1", "::", "::1", "localhost"})
_HCCL_ENUM_MAP: Final[Mapping[int, HcclExpansionMode]] = MappingProxyType({
    1: "HOST", 2: "AI_CPU", 3: "AIV", 4: "AIV", 5: "CCU_MS", 6: "CCU_SCHED", 7: "AI_CPU",
})
_HCCL_ALIAS_MAP: Final[Mapping[str, HcclExpansionMode]] = MappingProxyType({
    "AIV": "AIV", "AIV_ONLY": "AIV", "AI_CPU": "AI_CPU", "AICPU": "AI_CPU", "AICPU_TS": "AI_CPU",
    "HOST": "HOST", "HOST_TS": "HOST_TS", "SDMA": "SDMA",
    "CCU": "CCU_SCHED", "CCU_SCHED": "CCU_SCHED", "CCU_SCHED_ONLY": "CCU_SCHED",
    "CCU_MS": "CCU_MS", "CCU_MS_ONLY": "CCU_MS",
})
_KV_DTYPE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "c8": "int8", "int8": "int8", "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16", "auto": "auto",
})
_NON_PD_KV_CONNECTORS: Final[frozenset[str]] = frozenset({
    "offloadingconnector", "ascendoffloadingconnector", "preemptoffloadconnector", "preemptoffloadconnectorv1",
    "ascendstoreconnector", "mooncakeconnectorstorev1", "ucmconnector", "ucmconnectorv1",
    "hisparseconnector", "hisparse", "lmcacheconnector", "lmcacheconnectorv1",
})
OPERATIONAL_FLAGS: Final[frozenset[str]] = frozenset({
    "--api-key", "--disable-log-requests", "--enable-log-requests", "--uvicorn-log-level", "--profiler-config", "--disable-log-stats", "--trust-remote-code",
    "--distributed-executor-backend", "--api-server-count", "--limit-mm-per-prompt", "--load-format", "--dtype", "--tokenizer", "--revision", "--tokenizer-revision",
    "--generation-config", "--max-parallel-loading-workers", "--allowed-local-media-path", "--gpu-memory-utilization", "--seed", "--swap-space", "--enable-auto-tool-choice",
    "--tool-call-parser", "--reasoning-parser", "--safetensors-load-strategy", "--mm-processor-cache-gb", "--disable-uvicorn-access-log", "--log-level", "--show-time-cost",
    "--mem-fraction-static", "--device", "--model-impl", "--enable-metrics", "--disable-frontend-multiprocessing", "--chat-template", "--hf-token", "--token", "--download-dir", "--config",
})
ROUTING_FLAGS: Final[frozenset[str]] = frozenset({
    "--host", "--port", "--data-parallel-size-local", "--data-parallel-start-rank", "--data-parallel-address", "--data-parallel-rpc-port", "--headless",
    "--master-addr", "--master-port", "--nnodes", "--node-rank", "--dist-init-addr", "--data-parallel-hybrid-lb", "--api-server-host", "--api-server-port",
})
UNMODELED_KNOWN_FLAGS: Final[frozenset[str]] = frozenset({
    "--eplb-config", "--all2all-backend", "--enable-dbo", "--no-enable-dbo", "--enable-eplb", "--no-enable-eplb", "--enable-ep-weight-filter",
    "--kv-cache-memory-bytes", "--num-gpu-blocks-override", "--attention-backend", "--cuda-graph-max-bs", "--schedule-policy", "--schedule-conservativeness", "--max-loras", "--enable-lora", "--lora-modules",
})
BARE_BOOL_FLAGS: Final[frozenset[str]] = frozenset({
    "--enable-expert-parallel", "--no-enable-expert-parallel", "--enable-sequence-parallel", "--no-enable-sequence-parallel", "--enforce-eager", "--use-replayssm",
    "--enable-ep-weight-filter", "--enable-chunked-prefill", "--no-enable-chunked-prefill", "--async-scheduling", "--no-async-scheduling", "--enable-prefix-caching",
    "--no-enable-prefix-caching", "--enable-force-eplb", "--no-enable-force-eplb", "--enable-dbo", "--no-enable-dbo", "--enable-eplb", "--no-enable-eplb",
    "--language-model-only", "--disable-cuda-graph", "--disable-radix-cache", "--trust-remote-code", "--disable-log-requests", "--enable-log-requests",
    "--disable-log-stats", "--disable-uvicorn-access-log", "--disable-frontend-multiprocessing", "--headless", "--enable-auto-tool-choice", "--enable-metrics", "--enable-lora", "--data-parallel-hybrid-lb",
})
SHORT_FLAGS: Final[Mapping[str, str]] = MappingProxyType({
    "-m": "--model", "-q": "--quantization", "-tp": "--tensor-parallel-size", "-dp": "--data-parallel-size", "-pp": "--pipeline-parallel-size", "-pcp": "--prefill-context-parallel-size", "-dcp": "--decode-context-parallel-size",
})
FLAG_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "--quant": "--quantization", "--cache-dtype": "--kv-cache-dtype", "--pcp-size": "--prefill-context-parallel-size", "--dcp-size": "--decode-context-parallel-size",
    "--cp-size": "--decode-context-parallel-size", "--tp": "--tensor-parallel-size", "--tp-size": "--tensor-parallel-size", "--dp": "--data-parallel-size",
    "--dp-size": "--data-parallel-size", "--pp": "--pipeline-parallel-size", "--pp-size": "--pipeline-parallel-size", "--ep": "--expert-parallel-size",
    "--ep-size": "--expert-parallel-size", "--model-path": "--model", "--context-length": "--max-model-len", "--max-running-requests": "--max-num-seqs", "--page-size": "--block-size",
})
DOTTED_CONFIG_PREFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("--additional-config.", "additional_config"), ("--compilation-config.", "compilation_config"),
    ("--speculative-config.", "speculative_config"), ("--kv-transfer-config.", "kv_transfer_config"),
    ("--hf-overrides.", "hf_overrides"), ("--attention-config.", "attention_config"),
)
_OPERATIONAL_ENV_KEYS: Final[frozenset[str]] = frozenset({
    "OMP_NUM_THREADS", "OMP_PROC_BIND", "VLLM_USE_V1", "VLLM_LOGGING_LEVEL",
    "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_CONFIGURE_LOGGING", "VLLM_NO_USAGE_STATS",
    "VLLM_RPC_TIMEOUT", "VLLM_ENGINE_ITERATION_TIMEOUT_S", "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    "ASCEND_GLOBAL_LOG_LEVEL", "ASCEND_SLOG_PRINT_TO_STDOUT", "ASCEND_PROCESS_LOG_PATH",
    "ASCEND_OPP_PATH", "ASCEND_HOME_PATH", "ASCEND_AICPU_PATH", "ASCEND_TOOLKIT_HOME",
    "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT", "HCCL_WHITELIST_DISABLE", "HCCL_SECURITY_MODE",
    "TOKENIZERS_PARALLELISM", "HF_HUB_OFFLINE", "HF_ENDPOINT", "PYTHONUNBUFFERED",
    "PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "NPU_MEMORY_FRACTION", "VLLM_API_KEY",
})
_ROUTING_ENV_KEYS: Final[frozenset[str]] = frozenset({
    "HCCL_IF_BASE_PORT", "HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_IF_IP", "HCCL_SOCKET_IFNAME",
    "HCCL_RANK_TABLE_FILE", "VLLM_HOST_IP", "VLLM_DP_MASTER_IP", "MINDIE_MASTER_ADDR",
    "MINDIE_ORDERED_RANKS", "MASTER_ADDR", "MASTER_PORT", "GLOO_SOCKET_IFNAME",
})
_COMPILATION_OPERATIONAL_KEYS: Final[frozenset[str]] = frozenset({
    "debug_dump_path", "cache_dir", "compile_cache_save_format", "cudagraph_num_of_warmups", "compile_mm_encoder",
})
_KV_TRANSFER_ROUTING_KEYS: Final[frozenset[str]] = frozenset({"kv_ip", "kv_port", "kv_rank", "kv_parallel_size", "kv_buffer_device"})
_COMPILE_MODE_DISABLED: Final[frozenset[str]] = frozenset({"0", "none", "off", "false", "no_compilation"})
_COMPILE_MODE_ENABLED: Final[frozenset[str]] = frozenset({
    "1", "2", "3", "true", "on", "dynamo_trace_once", "piecewise", "vllm_compile", "stock_torch_compile",
})


_V = TypeVar("_V")


def _is_seq_items(raw: _V) -> TypeGuard[list[JsonTree] | tuple[JsonTree, ...]]:
    return isinstance(raw, (list, tuple))


def unconsumed_disposition(entry: UnconsumedFlagEntry) -> UnconsumedDisposition:
    """Classify an unconsumed entry into ``ignored_no_timing_effect`` or ``unmodeled_warning``."""
    return UNCONSUMED_DISPOSITION_IGNORED if entry.category in {"operational", "routing"} else UNCONSUMED_DISPOSITION_WARNING


def is_secret_key(key_or_flag: str) -> bool:
    return key_or_flag.strip().lower() in _SECRET_FLAGS or any(tok in key_or_flag.strip().upper() for tok in _SECRET_KEY_TOKENS)


def redact_value(key_or_flag: str, raw_value: str) -> str:
    upper = key_or_flag.strip().upper()
    if (
        is_secret_key(key_or_flag)
        or (upper.startswith("HCCL_") and (any(p in upper for p in ("HOST", "ADDR", "IP", "RANK_TABLE")) or _PRIVATE_IP_RE.search(raw_value)))
        or (upper in {"VLLM_HOST_IP", "VLLM_DP_MASTER_IP", "MINDIE_MASTER_ADDR"} and raw_value not in _PUBLIC_HOSTS)
    ):
        return "[REDACTED]"
    return raw_value


@dataclass(slots=True)
class LaunchBuildState:
    """Mutable builder state local to one ``from_launch`` invocation."""

    model: str = ""
    model_config: Maybe[InlineModelConfig] = UNSET
    hardware: HardwareTarget | None = None
    inferred_devices: int = 0
    enable_ep_flag: bool = False
    explicit_ep_disabled: bool = False
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    env: RuntimeEnv = field(default_factory=RuntimeEnv)
    opt: OptimizationSpec = field(default_factory=OptimizationSpec)
    speculation: SpeculationSpec = field(default_factory=SpeculationSpec)
    workload: WorkloadSpec = field(default_factory=WorkloadSpec)
    expert: ExpertOverrides = field(default_factory=ExpertOverrides)
    resolved: list[ResolvedFieldEntry] = field(default_factory=list)
    normalizations: list[NormalizationEntry] = field(default_factory=list)
    unconsumed: list[UnconsumedFlagEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dotted_configs: dict[str, dict[str, JsonValue]] = field(default_factory=dict)
    served_model_names: tuple[str, ...] = ()

    def record_field(self, path: str, value: _V, source: FieldSourceKind, *, source_ref: str = "", raw_value: str = "") -> None:
        self.resolved.append(ResolvedFieldEntry(field_path=path, value=str(value), source=source, source_ref=source_ref, raw_value=raw_value))

    def record_norm(self, path: str, requested: str, effective: str, reason: str, *, rule_id: str = "", source_ref: str = "") -> None:
        self.normalizations.append(NormalizationEntry(path, requested, effective, reason, rule_id=rule_id, source_ref=source_ref))

    def record_unconsumed(self, flag: str, raw_value: str, source_kind: UnconsumedSourceKind, category: UnconsumedCategory, reason: str) -> None:
        disp = UNCONSUMED_DISPOSITION_IGNORED if category in {"operational", "routing"} else UNCONSUMED_DISPOSITION_WARNING
        self.unconsumed.append(UnconsumedFlagEntry(flag, redact_value(flag, raw_value), source_kind, category, f"[{disp}] {reason}"))
        if disp == UNCONSUMED_DISPOSITION_WARNING:
            self.warnings.append(f"{UNCONSUMED_DISPOSITION_WARNING}: {source_kind}:{flag} ({reason})")


def parse_human_int_token(raw: _V, path: str) -> int:
    """Parse integer tokens including vLLM human suffixes (``32K`` -> 32768, ``128k`` -> 128000)."""
    if isinstance(raw, int) and type(raw) is int:
        return raw
    if isinstance(raw, str):
        match = _HUMAN_INT_RE.fullmatch(raw.strip().replace("_", ""))
        if match is not None:
            try:
                scaled = Decimal(match.group(1)) * _HUMAN_INT_SCALES[match.group(2)]
                if scaled == int(scaled):
                    return int(scaled)
            except (InvalidOperation, ValueError) as exc:
                raise invalid_value_error(path, raw, reason=f"Invalid human-readable integer {raw!r}.", suggested_fix=f"Pass a positive integer or K/M suffix for {path}.") from exc
    return parse_int_token(raw, path)


def normalize_kv_dtype_token(raw: str, path: str) -> tuple[str, bool]:
    token = raw.strip()
    mapped = _KV_DTYPE_ALIASES.get(token.lower())
    if mapped is not None:
        return mapped, mapped != token
    if not token:
        raise invalid_value_error(path, raw, reason="KV cache dtype cannot be empty.", suggested_fix="Use bf16, fp16, int8, fp8_e4m3, or auto.")
    return token, False


def parse_launch_hccl_mode(raw: _V, path: str) -> HcclExpansionMode | None:
    """Decode string or CANN integer ``HCCL_OP_EXPANSION_MODE``; return None for unset/0."""
    if isinstance(raw, bool):
        raise invalid_value_error(path, raw, reason="HCCL_OP_EXPANSION_MODE cannot be boolean.", suggested_fix="Use AIV, AI_CPU, CCU_SCHED, or CANN enum 1..7.")
    if isinstance(raw, int) and type(raw) is int:
        if raw == 0:
            return None
        if raw in _HCCL_ENUM_MAP:
            return _HCCL_ENUM_MAP[raw]
        raise invalid_value_error(path, raw, reason=f"Unknown CANN HCCL expansion enum {raw}.", suggested_fix="Use CANN enum 0..7 or mode name.")
    text = str(raw).strip().upper()
    if text in {"", "UNSPECIFIED", "0"}:
        return None
    if text.isascii() and text.isdecimal():
        return parse_launch_hccl_mode(int(text), path)
    return _HCCL_ALIAS_MAP[text] if text in _HCCL_ALIAS_MAP else parse_hccl_mode(text, path)


def parse_launch_spec_method(raw: str, path: str, *, draft_model: str = "") -> SpeculationMethod:
    method, _ = normalize_speculation_method(raw, path)
    return "dflash2" if (method == "dflash" and draft_model and _DFLASH2_RE.search(draft_model)) else method


def parse_capture_sizes_token(raw: _V, path: str) -> tuple[int, ...]:
    if _is_seq_items(raw):
        parts = tuple(parse_int_token(item, path) for item in raw)
    elif isinstance(raw, str):
        parts = tuple(parse_int_token(tok.strip(), path) for tok in raw.split(",") if tok.strip())
    else:
        raise invalid_value_error(path, raw, reason="Expected comma-separated ints or int list.", suggested_fix="Pass e.g. '1,4,16' or [1, 4, 16] (or [] to disable capture).")
    if any(item < 1 for item in parts):
        raise invalid_value_error(path, raw, reason=f"{path} must contain positive ints.", suggested_fix="Provide positive integer capture sizes or [] for eager mode.")
    return parts


def parse_pp_partition_token(raw: _V, path: str) -> tuple[int, ...]:
    if _is_seq_items(raw):
        parts = tuple(parse_int_token(item, path) for item in raw)
    elif isinstance(raw, str):
        parts = tuple(parse_int_token(tok.strip(), path) for tok in raw.split(",") if tok.strip())
    else:
        raise invalid_value_error(path, raw, reason="Expected comma-separated ints or int list.", suggested_fix="Pass e.g. '16,16' or [16, 16].")
    if not parts or any(item < 1 for item in parts):
        raise invalid_value_error(path, raw, reason="pp_layer_partition must contain positive ints.", suggested_fix="Provide positive stage counts.")
    return parts


def parse_hccl_algo_pairs(raw: str, path: str) -> tuple[tuple[str, str], ...]:
    pairs: dict[str, str] = {}
    for entry in raw.replace(";", ",").split(","):
        item = entry.strip()
        if not item:
            continue
        sep = "=" if "=" in item else (":" if ":" in item else "")
        if not sep:
            raise invalid_value_error(path, raw, reason=f"Malformed HCCL_ALGO entry {item!r}.", suggested_fix="Use key:value or collective=algo.")
        k, v = (part.strip().lower() for part in item.split(sep, 1))
        if not k or not v:
            raise invalid_value_error(path, raw, reason=f"Empty collective/algorithm in {item!r}.", suggested_fix="Provide non-empty pair.")
        pairs[k] = v
    return tuple(sorted(pairs.items()))


_OPT_BOOL_SETTERS: Final[Mapping[str, Callable[[OptimizationSpec, bool], OptimizationSpec]]] = MappingProxyType({
    "mlapo": lambda o, v: replace(o, mlapo=v), "prefill_mc2": lambda o, v: replace(o, prefill_mc2=v),
    "flashcomm1": lambda o, v: replace(o, flashcomm1=v), "force_eplb": lambda o, v: replace(o, force_eplb=v),
    "npugraph_ex": lambda o, v: replace(o, npugraph_ex=v), "enable_super_kernel": lambda o, v: replace(o, enable_super_kernel=v),
    "multistream_shared_expert": lambda o, v: replace(o, multistream_shared_expert=v),
    "mix_placement": lambda o, v: replace(o, mix_placement=v),
    "sfa_dcp_sharded_indexer": lambda o, v: replace(o, sfa_dcp_sharded_indexer=v),
    "engram_cpu_offload": lambda o, v: replace(o, engram_cpu_offload=v), "sparse_kv_offload": lambda o, v: replace(o, sparse_kv_offload=v),
})
_PAR_BOOL_SETTERS: Final[Mapping[str, Callable[[ParallelSpec, bool], ParallelSpec]]] = MappingProxyType({
    "sp": lambda p, v: replace(p, sp=v), "shared_expert_dp": lambda p, v: replace(p, shared_expert_dp=v),
    "pcp_o_proj_weight_sharding": lambda p, v: replace(p, pcp_o_proj_weight_sharding=v), "dcp_q_replicate": lambda p, v: replace(p, dcp_q_replicate=v),
})


def _set_opt_bool(state: LaunchBuildState, attr: str, raw: _V, source: FieldSourceKind, ref: str) -> None:
    flag = parse_bool_token(raw, f"opt.{attr}")
    state.opt = _OPT_BOOL_SETTERS[attr](state.opt, flag)
    state.record_field(f"opt.{attr}", flag, source, source_ref=ref, raw_value=str(raw))


def _set_par_bool(state: LaunchBuildState, attr: str, raw: _V, source: FieldSourceKind, ref: str) -> None:
    flag = parse_bool_token(raw, f"parallel.{attr}")
    state.parallel = _PAR_BOOL_SETTERS[attr](state.parallel, flag)
    state.record_field(f"parallel.{attr}", flag, source, source_ref=ref, raw_value=str(raw))


_ENV_OPT_BOOL: Final[Mapping[str, str]] = MappingProxyType({
    "VLLM_ASCEND_ENABLE_MLAPO": "mlapo", "VLLM_ASCEND_ENABLE_PREFILL_MC2": "prefill_mc2",
    "VLLM_ASCEND_ENABLE_FLASHCOMM1": "flashcomm1", "VLLM_ASCEND_ENABLE_FORCE_EPLB": "force_eplb",
    "VLLM_ASCEND_ENABLE_NPUGRAPH_EX": "npugraph_ex",
})
_ADD_OPT_BOOL: Final[Mapping[str, str]] = MappingProxyType({
    "enable_prefill_mc2": "prefill_mc2", "enable_flashcomm1": "flashcomm1", "enable_force_eplb": "force_eplb",
    "enable_mlapo": "mlapo", "npugraph_ex": "npugraph_ex", "enable_npugraph_ex": "npugraph_ex",
    "enable_super_kernel": "enable_super_kernel", "enable_static_kernel": "enable_super_kernel",
    "mix_placement": "mix_placement",
    "sfa_dcp_sharded_indexer": "sfa_dcp_sharded_indexer", "enable_sfa_dcp_sharded_indexer": "sfa_dcp_sharded_indexer",
    "engram_cpu_offload": "engram_cpu_offload", "sparse_kv_offload": "sparse_kv_offload",
})
_ADD_PAR_BOOL: Final[Mapping[str, str]] = MappingProxyType({
    "enable_shared_expert_dp": "shared_expert_dp", "enable_sequence_parallel": "sp",
    "pcp_o_proj_weight_sharding": "pcp_o_proj_weight_sharding",
    "enable_pcp_o_proj_weight_sharding": "pcp_o_proj_weight_sharding", "dcp_q_replicate": "dcp_q_replicate",
})


def apply_env_vars(state: LaunchBuildState, env_map: Mapping[str, str], source: FieldSourceKind) -> None:
    """Consume known launch environment variables and audit all unconsumed ones."""
    for key in sorted(env_map):
        val = str(env_map[key]).strip()
        if key in {"HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode", "hcclOpExpansionMode"}:
            mode = parse_launch_hccl_mode(val, "env.hccl_op_expansion_mode")
            if mode is None:
                state.record_norm("env.hccl_op_expansion_mode", val, "UNSET", "Skipped unspecified HCCL mode sentinel.", rule_id="LAUNCH_HCCL_MODE_UNSPECIFIED", source_ref=key)
            else:
                state.env = replace(state.env, hccl_op_expansion_mode=mode)
                state.record_field("env.hccl_op_expansion_mode", mode, source, source_ref=key, raw_value=val)
                if val.upper() != mode:
                    state.record_norm("env.hccl_op_expansion_mode", val, mode, "Normalized HCCL expansion mode alias/enum.", rule_id="LAUNCH_HCCL_MODE_ALIAS", source_ref=key)
        elif key == "HCCL_ALGO":
            algo_pairs = parse_hccl_algo_pairs(val, "env.hccl_algorithms")
            if algo_pairs:
                state.env = replace(state.env, hccl_algorithms=algo_pairs)
                state.record_field("env.hccl_algorithms", algo_pairs, source, source_ref=key, raw_value=val)
        elif key in {"HCCL_BUFFSIZE", "HCCL_BUFFSIZE_EP"}:
            target = "hccl_buffsize_mib" if key == "HCCL_BUFFSIZE" else "hccl_buffsize_ep_mib"
            mib = parse_int_token(val, f"env.{target}")
            state.env = replace(state.env, hccl_buffsize_mib=mib) if key == "HCCL_BUFFSIZE" else replace(state.env, hccl_buffsize_ep_mib=mib)
            state.record_field(f"env.{target}", mib, source, source_ref=key, raw_value=val)
        elif key in {"HCCL_INTRA_ROCE_ENABLE", "HCCL_INTRA_PCIE_ENABLE"}:
            target = "hccl_intra_roce_enable" if key == "HCCL_INTRA_ROCE_ENABLE" else "hccl_intra_pcie_enable"
            flag = parse_bool_token(val, f"env.{target}")
            state.env = replace(state.env, hccl_intra_roce_enable=flag) if key == "HCCL_INTRA_ROCE_ENABLE" else replace(state.env, hccl_intra_pcie_enable=flag)
            state.record_field(f"env.{target}", flag, source, source_ref=key, raw_value=val)
        elif key == "TASK_QUEUE_ENABLE":
            lvl = parse_task_queue_level(val, "env.task_queue_level")
            state.env = replace(state.env, task_queue_level=lvl)
            state.record_field("env.task_queue_level", lvl, source, source_ref=key, raw_value=val)
        elif key == "CANN_VERSION" and val:
            state.env = replace(state.env, cann_version=val)
            state.record_field("env.cann_version", val, source, source_ref=key, raw_value=val)
        elif key == "PYTORCH_NPU_ALLOC_CONF":
            pairs = tuple(sorted((p.split(":", 1)[0].strip(), p.split(":", 1)[1].strip()) for p in val.split(",") if ":" in p and p.split(":", 1)[0].strip()))
            if pairs:
                state.env = replace(state.env, allocator_settings=pairs)
                state.record_field("env.allocator_settings", pairs, source, source_ref=key, raw_value=val)
            else:
                state.record_unconsumed(key, val, "env", "unknown", "Malformed or empty PYTORCH_NPU_ALLOC_CONF value.")
        elif key in _ENV_OPT_BOOL:
            _set_opt_bool(state, _ENV_OPT_BOOL[key], val, source, key)
        elif key == "VLLM_ASCEND_ENABLE_FUSED_MC2":
            lvl_mc2 = parse_int_token(val, "opt.fused_mc2")
            state.opt = replace(state.opt, fused_mc2=lvl_mc2)
            state.record_field("opt.fused_mc2", lvl_mc2, source, source_ref=key, raw_value=val)
        elif key == "VLLM_PP_LAYER_PARTITION":
            partition = parse_pp_partition_token(val, "parallel.pp_layer_partition")
            state.parallel = replace(state.parallel, pp_layer_partition=partition)
            state.record_field("parallel.pp_layer_partition", partition, source, source_ref=key, raw_value=val)
        elif key == "ENABLE_SEQUENCE_PARALLEL":
            _set_par_bool(state, "sp", val, source, key)
        elif key == "MINDIE_ASYNC_SCHEDULING_ENABLE":
            flag = parse_bool_token(val, "workload.async_scheduling")
            state.workload = replace(state.workload, async_scheduling=flag)
            state.record_field("workload.async_scheduling", flag, source, source_ref=key, raw_value=val)
        elif key == "SPEC_METHOD":
            method = parse_launch_spec_method(val, "speculation.method")
            state.speculation = replace(state.speculation, method=method)
            state.record_field("speculation.method", method, source, source_ref=key, raw_value=val)
            if val.strip().lower() != method:
                state.record_norm("speculation.method", val, method, "Normalized upstream speculative method alias.", rule_id="LAUNCH_SPEC_METHOD_ALIAS", source_ref=key)
        elif key == "MTP_ACCEPTANCE_LENGTH":
            acc = parse_float_token(val, "speculation.acceptance_length")
            state.speculation = replace(state.speculation, acceptance_length=acc)
            state.record_field("speculation.acceptance_length", acc, source, source_ref=key, raw_value=val)
        elif key == "ASCEND_RT_VISIBLE_DEVICES":
            devs = [tok.strip() for tok in val.split(",") if tok.strip()]
            if devs:
                state.inferred_devices = len(devs)
                state.record_field("hardware.num_devices", len(devs), source, source_ref=key, raw_value=val)
        elif key == "WORLD_SIZE":
            ws = parse_int_token(val, "hardware.num_devices")
            if state.inferred_devices == 0 and ws > 0:
                state.inferred_devices = ws
                state.record_field("hardware.num_devices", ws, source, source_ref=key, raw_value=val)
        elif key in _ROUTING_ENV_KEYS:
            state.record_unconsumed(key, val, "env", "routing", "Network/rendezvous env var does not affect device physics.")
        elif key in _OPERATIONAL_ENV_KEYS:
            state.record_unconsumed(key, val, "env", "operational", "Operational/logging env var does not affect device physics.")
        elif key == "ASCEND_LAUNCH_BLOCKING":
            state.record_unconsumed(key, val, "env", "unsupported", "Synchronous launch blocking affects host/device overlap and is unmodeled.")
        else:
            state.record_unconsumed(key, val, "env", "unknown", "Environment variable not consumed by simulator.")


def _apply_scheduler_config(
    state: LaunchBuildState,
    raw: JsonValue,
    source: FieldSourceKind,
    src_kind: UnconsumedSourceKind,
) -> None:
    if not isinstance(raw, Mapping):
        state.record_unconsumed("additional_config.scheduler_config", str(raw), src_kind, "unknown", "Unrecognized scheduler_config value.")
        return
    for sk in sorted(raw):
        sv = raw[sk]
        if sk == "recompute_scheduler_enable":
            flag = parse_bool_token(sv, "workload.recompute_scheduler_enable")
            state.workload = replace(state.workload, recompute_scheduler_enable=flag)
            state.record_field("workload.recompute_scheduler_enable", flag, source, source_ref="additional_config.scheduler_config.recompute_scheduler_enable")
        else:
            state.record_unconsumed(f"additional_config.scheduler_config.{sk}", str(sv), src_kind, "unknown", "Unrecognized scheduler_config key.")


def apply_additional_config(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume canonical vLLM-Ascend ``--additional-config`` keys and audit unknowns."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    for key in sorted(payload):
        val = payload[key]
        if key == "multistream_overlap_shared_expert":
            _set_opt_bool(state, "multistream_shared_expert", val, source, key)
            state.record_norm("opt.multistream_shared_expert", key, "opt.multistream_shared_expert", "Normalized additional_config key to canonical spec field.", rule_id="LAUNCH_CANONICAL_NAME")
        elif key == "enable_fused_mc2":
            lvl = parse_int_token(val, "opt.fused_mc2")
            state.opt = replace(state.opt, fused_mc2=lvl)
            state.record_field("opt.fused_mc2", lvl, source, source_ref=key)
        elif key == "finegrained_tp_config" and isinstance(val, Mapping):
            pairs = tuple(sorted((str(k), parse_int_token(v, f"parallel.scoped_tp.{k}")) for k, v in val.items()))
            state.parallel = replace(state.parallel, scoped_tp=pairs)
            state.record_field("parallel.scoped_tp", pairs, source, source_ref=key)
            state.record_norm("parallel.scoped_tp", key, "parallel.scoped_tp", "Normalized finegrained_tp_config to parallel.scoped_tp.", rule_id="LAUNCH_SCOPED_TP_ALIAS")
        elif key == "moe_comm_mode":
            mode = parse_moe_comm(str(val), "opt.moe_comm_mode")
            state.opt = replace(state.opt, moe_comm_mode=mode)
            state.record_field("opt.moe_comm_mode", mode, source, source_ref=key)
        elif key == "indexer_kv_dtype":
            dtype, changed = normalize_kv_dtype_token(str(val), "opt.indexer_kv_dtype")
            state.opt = replace(state.opt, indexer_kv_dtype=dtype)
            state.record_field("opt.indexer_kv_dtype", dtype, source, source_ref=key, raw_value=str(val))
            if changed:
                state.record_norm("opt.indexer_kv_dtype", str(val), dtype, "Normalized indexer KV dtype alias.", rule_id="LAUNCH_KV_DTYPE_ALIAS")
        elif key == "redundant_experts_per_rank":
            cnt = parse_int_token(val, "parallel.redundant_experts_per_rank")
            state.parallel = replace(state.parallel, redundant_experts_per_rank=cnt)
            state.record_field("parallel.redundant_experts_per_rank", cnt, source, source_ref=key)
        elif key in _ADD_OPT_BOOL:
            _set_opt_bool(state, _ADD_OPT_BOOL[key], val, source, key)
        elif key in _ADD_PAR_BOOL:
            _set_par_bool(state, _ADD_PAR_BOOL[key], val, source, key)
        elif key == "recompute_scheduler_enable":
            flag = parse_bool_token(val, "workload.recompute_scheduler_enable")
            state.workload = replace(state.workload, recompute_scheduler_enable=flag)
            state.record_field("workload.recompute_scheduler_enable", flag, source, source_ref="additional_config.recompute_scheduler_enable")
        elif key == "scheduler_config":
            _apply_scheduler_config(state, val, source, src_kind)
        elif key == "ascend_compilation_config" and isinstance(val, Mapping):
            for sk in sorted(val):
                sv = val[sk]
                if sk in {"enable_npugraph_ex", "enable_mlapo", "enable_super_kernel", "enable_static_kernel"}:
                    attr = "npugraph_ex" if sk == "enable_npugraph_ex" else ("mlapo" if sk == "enable_mlapo" else "enable_super_kernel")
                    _set_opt_bool(state, attr, sv, source, f"ascend_compilation_config.{sk}")
                    if sk == "enable_static_kernel":
                        state.record_norm("opt.enable_super_kernel", f"ascend_compilation_config.{sk}", "opt.enable_super_kernel", "Normalized enable_static_kernel alias to opt.enable_super_kernel.", rule_id="LAUNCH_SUPER_KERNEL_ALIAS", source_ref=f"ascend_compilation_config.{sk}")
                else:
                    state.record_unconsumed(f"additional_config.ascend_compilation_config.{sk}", str(sv), src_kind, "unknown", "Unrecognized ascend_compilation_config key.")
        else:
            state.record_unconsumed(f"additional_config.{key}", str(val), src_kind, "unknown", "Unrecognized additional_config key.")


def apply_compilation_config(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume ``--compilation-config`` fields and classify unconsumed keys."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    for key in sorted(payload):
        val = payload[key]
        if key == "cudagraph_mode":
            mode = parse_graph_mode(str(val), "opt.graph_capture")
            state.opt = replace(state.opt, graph_capture=mode)
            state.record_field("opt.graph_capture", mode, source, source_ref="compilation_config.cudagraph_mode")
            if str(val).strip().lower() != mode:
                state.record_norm("opt.graph_capture", str(val), mode, "Normalized cudagraph_mode token to GraphCaptureMode.", rule_id="LAUNCH_GRAPH_MODE_ALIAS")
        elif key in {"level", "mode"}:
            tok = str(val).strip().lower()
            enabled = (
                val if isinstance(val, bool)
                else False if tok in _COMPILE_MODE_DISABLED
                else True if tok in _COMPILE_MODE_ENABLED
                else (parse_int_token(val, "opt.torch_compile") > 0 if (isinstance(val, int) or tok.isdecimal()) else parse_bool_token(val, "opt.torch_compile"))
            )
            state.opt = replace(state.opt, torch_compile=enabled)
            state.record_field("opt.torch_compile", enabled, source, source_ref=f"compilation_config.{key}")
        elif key == "use_cudagraph" and not parse_bool_token(val, "opt.graph_capture") and not is_set(state.opt.graph_capture):
            state.opt = replace(state.opt, graph_capture="eager")
            state.record_field("opt.graph_capture", "eager", source, source_ref="compilation_config.use_cudagraph")
            state.record_norm("opt.graph_capture", "use_cudagraph=false", "eager", "Normalized use_cudagraph=false to eager.", rule_id="LAUNCH_USE_CUDAGRAPH_FALSE")
        elif key == "full_cuda_graph" and parse_bool_token(val, "opt.graph_capture") and not is_set(state.opt.graph_capture):
            state.opt = replace(state.opt, graph_capture="full")
            state.record_field("opt.graph_capture", "full", source, source_ref="compilation_config.full_cuda_graph")
            state.record_norm("opt.graph_capture", "full_cuda_graph=true", "full", "Normalized full_cuda_graph=true to full.", rule_id="LAUNCH_FULL_CUDAGRAPH_ALIAS")
        elif key in {"use_cudagraph", "full_cuda_graph"}:
            continue
        elif key == "cudagraph_capture_sizes":
            sizes = parse_capture_sizes_token(val, "opt.cudagraph_capture_sizes")
            state.opt = replace(state.opt, cudagraph_capture_sizes=sizes)
            state.record_field("opt.cudagraph_capture_sizes", sizes, source, source_ref="compilation_config.cudagraph_capture_sizes")
        elif key in _COMPILATION_OPERATIONAL_KEYS:
            state.record_unconsumed(f"compilation_config.{key}", str(val), src_kind, "operational", "Compilation cache/debug option does not affect steady-step device physics.")
        else:
            state.record_unconsumed(f"compilation_config.{key}", str(val), src_kind, "unknown", "Compilation config key not modeled in launch spec.")


def apply_speculative_config(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume ``--speculative-config`` fields including draft model and eager flag."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    draft_hint = str(payload.get("model") or payload.get("draft_model") or "")
    for key in sorted(payload):
        val = payload[key]
        if key == "method":
            method = parse_launch_spec_method(str(val), "speculation.method", draft_model=draft_hint)
            state.speculation = replace(state.speculation, method=method)
            state.record_field("speculation.method", method, source, source_ref="speculative_config.method")
            if str(val).strip().lower() != method:
                state.record_norm("speculation.method", str(val), method, "Normalized upstream speculative method alias.", rule_id="LAUNCH_SPEC_METHOD_ALIAS")
        elif key in {"model", "draft_model"}:
            state.speculation = replace(state.speculation, draft_model=str(val))
            state.record_field("speculation.draft_model", str(val), source, source_ref=f"speculative_config.{key}")
        elif key == "num_speculative_tokens":
            num = parse_int_token(val, "speculation.proposal_tokens")
            state.speculation = replace(state.speculation, proposal_tokens=num)
            state.record_field("speculation.proposal_tokens", num, source, source_ref=f"speculative_config.{key}")
        elif key == "draft_max_model_len":
            mlen = parse_int_token(val, "speculation.draft_max_model_len")
            state.speculation = replace(state.speculation, draft_max_model_len=mlen)
            state.record_field("speculation.draft_max_model_len", mlen, source, source_ref=f"speculative_config.{key}")
        elif key in {"draft_enforce_eager", "enforce_eager"}:
            flag = parse_bool_token(val, "speculation.draft_enforce_eager")
            state.speculation = replace(state.speculation, draft_enforce_eager=flag)
            state.record_field("speculation.draft_enforce_eager", flag, source, source_ref=f"speculative_config.{key}")
        elif key == "recover_ssm":
            flag = parse_bool_token(val, "speculation.recover_ssm")
            state.speculation = replace(state.speculation, recover_ssm=flag)
            state.record_field("speculation.recover_ssm", flag, source, source_ref=f"speculative_config.{key}")
        elif key in {"acceptance_length", "mtp_acceptance_length"}:
            acc = parse_float_token(val, "speculation.acceptance_length")
            state.speculation = replace(state.speculation, acceptance_length=acc)
            state.record_field("speculation.acceptance_length", acc, source, source_ref=f"speculative_config.{key}")
        else:
            state.record_unconsumed(f"speculative_config.{key}", str(val), src_kind, "unknown", "Unrecognized speculative_config key.")


def apply_kv_transfer_config(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume ``--kv-transfer-config`` while preserving non-PD offload connectors."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    connector = str(payload.get("kv_connector") or "").strip()
    is_non_pd = connector.lower() in _NON_PD_KV_CONNECTORS
    for key in sorted(payload):
        val = payload[key]
        if key == "kv_connector":
            state.workload = replace(state.workload, pd_kv_transfer=str(val))
            state.record_field("workload.pd_kv_transfer", str(val), source, source_ref="kv_transfer_config.kv_connector")
        elif key == "kv_role":
            if is_non_pd:
                state.record_norm("workload.role", f"{connector}:{val}", "colocated", "Non-PD KV offload connector does not imply PD role.", rule_id="LAUNCH_NON_PD_KV_CONNECTOR")
            else:
                role = parse_role(str(val), "workload.role")
                state.workload = replace(state.workload, role=role)
                state.record_field("workload.role", role, source, source_ref="kv_transfer_config.kv_role")
        elif key in _KV_TRANSFER_ROUTING_KEYS:
            state.record_unconsumed(f"kv_transfer_config.{key}", str(val), src_kind, "routing", "KV transfer endpoint/rank routing key does not alter device physics.")
        else:
            state.record_unconsumed(f"kv_transfer_config.{key}", str(val), src_kind, "unknown", "Unmodeled kv_transfer_config key preserved for audit.")


def apply_hf_overrides(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume structural ``--hf-overrides`` keys into ``ExpertOverrides`` and audit the rest."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    for key in sorted(payload):
        val = payload[key]
        if key == "num_hidden_layers":
            layers = parse_int_token(val, "expert.layers")
            state.expert = replace(state.expert, layers=layers)
            state.record_field("expert.layers", layers, source, source_ref="hf_overrides.num_hidden_layers")
            state.record_norm("expert.layers", f"hf_overrides.num_hidden_layers={layers}", str(layers), "Mapped --hf-overrides num_hidden_layers to expert.layers.", rule_id="LAUNCH_HF_OVERRIDES_STRUCTURAL")
        elif key in {"n_routed_experts", "num_experts"}:
            n_exp = parse_int_token(val, "expert.n_routed_experts")
            state.expert = replace(state.expert, n_routed_experts=n_exp)
            state.record_field("expert.n_routed_experts", n_exp, source, source_ref=f"hf_overrides.{key}")
        elif key == "num_experts_per_tok":
            topk = parse_int_token(val, "expert.num_experts_per_tok")
            state.expert = replace(state.expert, num_experts_per_tok=topk)
            state.record_field("expert.num_experts_per_tok", topk, source, source_ref=f"hf_overrides.{key}")
        elif key == "max_position_embeddings" and not is_set(state.workload.max_model_len):
            mlen = parse_int_token(val, "workload.max_model_len")
            state.workload = replace(state.workload, max_model_len=mlen)
            state.record_field("workload.max_model_len", mlen, source, source_ref="hf_overrides.max_position_embeddings")
        elif key in {"text_config", "language_config", "llm_config"} and isinstance(val, Mapping):
            apply_hf_overrides(state, val, source)
        else:
            state.record_unconsumed(f"hf_overrides.{key}", str(val), src_kind, "unknown", "HF config override not directly modeled in L0 SimulationSpec.")


def apply_attention_config(state: LaunchBuildState, payload: Mapping[str, JsonValue], source: FieldSourceKind) -> None:
    """Consume ``--attention-config`` fields (e.g., ``indexer_kv_dtype``) and audit the rest."""
    src_kind: UnconsumedSourceKind = "json" if source == "launch_json" else "cli"
    for key in sorted(payload):
        val = payload[key]
        if key == "indexer_kv_dtype":
            dtype, changed = normalize_kv_dtype_token(str(val), "opt.indexer_kv_dtype")
            state.opt = replace(state.opt, indexer_kv_dtype=dtype)
            state.record_field("opt.indexer_kv_dtype", dtype, source, source_ref="attention_config.indexer_kv_dtype", raw_value=str(val))
            if changed:
                state.record_norm("opt.indexer_kv_dtype", str(val), dtype, "Normalized indexer KV dtype alias.", rule_id="LAUNCH_KV_DTYPE_ALIAS")
        else:
            state.record_unconsumed(f"attention_config.{key}", str(val), src_kind, "unknown", "Unmodeled attention_config key preserved for audit.")


CONFIG_HANDLERS: Final[Mapping[str, Callable[[LaunchBuildState, Mapping[str, JsonValue], FieldSourceKind], None]]] = MappingProxyType({
    "additional_config": apply_additional_config, "compilation_config": apply_compilation_config,
    "speculative_config": apply_speculative_config, "kv_transfer_config": apply_kv_transfer_config,
    "hf_overrides": apply_hf_overrides, "attention_config": apply_attention_config,
})
_JSON_CLI_FLAGS: Final[Mapping[str, str]] = MappingProxyType({
    "--additional-config": "additional_config", "--compilation-config": "compilation_config",
    "--speculative-config": "speculative_config", "--kv-transfer-config": "kv_transfer_config",
    "--hf-overrides": "hf_overrides", "--attention-config": "attention_config",
})


def parse_dotted_scalar(raw: str, flag: str) -> JsonValue:
    text = raw.strip()
    if text.startswith("{"):
        return parse_json_mapping(text, flag)
    if text.startswith("["):
        try:
            return parse_json(text)
        except ValueError as exc:
            raise invalid_value_error(flag, raw, reason=f"Invalid JSON list: {exc}", suggested_fix=f"Pass valid JSON for {flag}.") from exc
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    return int(text) if text.isascii() and text.isdecimal() else text


def set_nested_dotted_key(target: dict[str, JsonValue], dotted_key: str, value: JsonValue, flag: str) -> None:
    parts = [part for part in dotted_key.split(".") if part]
    if not parts:
        raise invalid_value_error(flag, dotted_key, reason="Empty dotted config key.", suggested_fix="Provide --<config>.<field>.")
    cursor: dict[str, JsonValue] = target
    for key in parts[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[parts[-1]] = value


def flush_dotted_configs(state: LaunchBuildState, source: FieldSourceKind) -> None:
    for cfg_name in sorted(state.dotted_configs):
        payload = state.dotted_configs[cfg_name]
        handler = CONFIG_HANDLERS.get(cfg_name)
        if payload and handler is not None:
            handler(state, payload, source)
    state.dotted_configs.clear()


_PAR_CLI_INT: Final[Mapping[str, tuple[str, Callable[[ParallelSpec, int], ParallelSpec]]]] = MappingProxyType({
    "--tensor-parallel-size": ("tp", lambda p, v: replace(p, tp=v)),
    "--data-parallel-size": ("dp", lambda p, v: replace(p, dp=v)),
    "--expert-parallel-size": ("ep", lambda p, v: replace(p, ep=v)),
    "--pipeline-parallel-size": ("pp", lambda p, v: replace(p, pp=v)),
    "--prefill-context-parallel-size": ("pcp", lambda p, v: replace(p, pcp=v)),
    "--decode-context-parallel-size": ("dcp", lambda p, v: replace(p, dcp=v)),
})
_WL_CLI_INT: Final[Mapping[str, tuple[str, bool, Callable[[WorkloadSpec, int], WorkloadSpec]]]] = MappingProxyType({
    "--block-size": ("block_size", False, lambda w, v: replace(w, block_size=v)),
    "--max-model-len": ("max_model_len", True, lambda w, v: replace(w, max_model_len=v)),
    "--max-num-seqs": ("max_num_seqs", False, lambda w, v: replace(w, max_num_seqs=v)),
    "--max-num-batched-tokens": ("max_num_batched_tokens", True, lambda w, v: replace(w, max_num_batched_tokens=v)),
})


def _consume_parallel_or_workload(state: LaunchBuildState, flag: str, val: str, raw_flag: str) -> bool:
    if flag in _PAR_CLI_INT:
        fld, p_setter = _PAR_CLI_INT[flag]
        v = parse_int_token(val, f"parallel.{fld}")
        state.parallel = p_setter(state.parallel, v)
        state.record_field(f"parallel.{fld}", v, "launch_cli", source_ref=raw_flag)
        return True
    if flag in _WL_CLI_INT:
        fld, human, w_setter = _WL_CLI_INT[flag]
        v = parse_human_int_token(val, f"workload.{fld}") if human else parse_int_token(val, f"workload.{fld}")
        state.workload = w_setter(state.workload, v)
        state.record_field(f"workload.{fld}", v, "launch_cli", source_ref=raw_flag)
        return True
    match flag:
        case "--chunked-prefill-size":
            csize = parse_human_int_token(val, "workload.max_num_batched_tokens")
            if csize <= 0:
                state.workload = replace(state.workload, chunked_prefill=False)
                state.record_field("workload.chunked_prefill", False, "launch_cli", source_ref=raw_flag)
            else:
                state.workload = replace(state.workload, chunked_prefill=True, max_num_batched_tokens=csize)
                state.record_field("workload.chunked_prefill", True, "launch_cli", source_ref=raw_flag)
                state.record_field("workload.max_num_batched_tokens", csize, "launch_cli", source_ref=raw_flag)
        case "--enable-chunked-prefill" | "--no-enable-chunked-prefill":
            en = flag == "--enable-chunked-prefill" and (not val or parse_bool_token(val, "workload.chunked_prefill"))
            state.workload = replace(state.workload, chunked_prefill=en)
            state.record_field("workload.chunked_prefill", en, "launch_cli", source_ref=raw_flag)
        case "--async-scheduling" | "--no-async-scheduling":
            en = flag == "--async-scheduling" and (not val or parse_bool_token(val, "workload.async_scheduling"))
            state.workload = replace(state.workload, async_scheduling=en)
            state.record_field("workload.async_scheduling", en, "launch_cli", source_ref=raw_flag)
        case "--enable-prefix-caching" | "--no-enable-prefix-caching" | "--disable-radix-cache":
            en = flag == "--enable-prefix-caching" and (not val or parse_bool_token(val, "workload.prefix_cache"))
            state.workload = replace(state.workload, prefix_cache=en)
            state.record_field("workload.prefix_cache", en, "launch_cli", source_ref=raw_flag)
        case "--deployment-mode":
            role = parse_role(val, "workload.role")
            state.workload = replace(state.workload, role=role)
            state.record_field("workload.role", role, "launch_cli", source_ref=raw_flag)
        case _:
            return False
    return True


def consume_cli_flag(state: LaunchBuildState, raw_flag: str, val: str, *, has_value: bool = True) -> None:
    """Consume one CLI flag across vLLM, vLLM-Ascend, SGLang, and MindIE-Service."""
    for prefix, cfg_key in DOTTED_CONFIG_PREFIXES:
        if raw_flag.startswith(prefix):
            set_nested_dotted_key(state.dotted_configs.setdefault(cfg_key, {}), raw_flag[len(prefix):], parse_dotted_scalar(val, raw_flag), raw_flag)
            return
    if raw_flag == "-ep":
        flag = "--expert-parallel-size" if (has_value and val.strip().isdecimal()) else "--enable-expert-parallel"
    else:
        mapped = s_flag if (s_flag := SHORT_FLAGS.get(raw_flag)) is not None else raw_flag
        flag = a_flag if (a_flag := FLAG_ALIASES.get(mapped)) is not None else mapped
    if _consume_parallel_or_workload(state, flag, val, raw_flag):
        return
    if flag in _JSON_CLI_FLAGS:
        CONFIG_HANDLERS[_JSON_CLI_FLAGS[flag]](state, parse_json_mapping(val, flag), "launch_cli")
        return
    if flag == "--model":
        state.model = val
        state.record_field("model", val, "launch_cli", source_ref=raw_flag)
    elif flag == "--enable-expert-parallel":
        en = parse_bool_token(val, "parallel.ep") if val else True
        state.enable_ep_flag, state.explicit_ep_disabled = en, not en
        state.record_field("parallel.ep", "auto_from_enable_expert_parallel" if en else 1, "launch_cli", source_ref=raw_flag)
    elif flag == "--no-enable-expert-parallel":
        state.enable_ep_flag, state.explicit_ep_disabled = False, True
        state.parallel = replace(state.parallel, ep=1)
        state.record_field("parallel.ep", 1, "launch_cli", source_ref=raw_flag)
    elif flag in {"--enable-sequence-parallel", "--no-enable-sequence-parallel"}:
        _set_par_bool(state, "sp", flag == "--enable-sequence-parallel" and (not val or parse_bool_token(val, "parallel.sp")), "launch_cli", raw_flag)
    elif flag == "--quantization":
        state.opt = replace(state.opt, quant=val)
        state.record_field("opt.quant", val, "launch_cli", source_ref=raw_flag)
    elif flag in {"--kv-cache-dtype", "--indexer-kv-dtype"}:
        target = "kv_cache_dtype" if flag == "--kv-cache-dtype" else "indexer_kv_dtype"
        dtype, changed = normalize_kv_dtype_token(val, f"opt.{target}")
        state.opt = replace(state.opt, kv_cache_dtype=dtype) if target == "kv_cache_dtype" else replace(state.opt, indexer_kv_dtype=dtype)
        state.record_field(f"opt.{target}", dtype, "launch_cli", source_ref=raw_flag, raw_value=val)
        if changed:
            state.record_norm(f"opt.{target}", val, dtype, "Normalized KV dtype alias.", rule_id="LAUNCH_KV_DTYPE_ALIAS")
    elif flag in {"--enforce-eager", "--disable-cuda-graph"}:
        state.opt = replace(state.opt, graph_capture="eager")
        state.record_field("opt.graph_capture", "eager", "launch_cli", source_ref=raw_flag)
        state.record_norm("opt.graph_capture", flag, "eager", f"Normalized {flag} to eager.", rule_id="LAUNCH_ENFORCE_EAGER" if flag == "--enforce-eager" else "LAUNCH_SGLANG_DISABLE_CUDAGRAPH")
    elif flag in {"--num-speculative-tokens", "--speculative-num-draft-tokens"}:
        num = parse_int_token(val, "speculation.proposal_tokens")
        state.speculation = replace(state.speculation, proposal_tokens=num)
        state.record_field("speculation.proposal_tokens", num, "launch_cli", source_ref=raw_flag)
    elif flag in {"--spec-method", "--speculative-algorithm"}:
        method = parse_launch_spec_method(val, "speculation.method")
        state.speculation = replace(state.speculation, method=method)
        state.record_field("speculation.method", method, "launch_cli", source_ref=raw_flag)
        if val.strip().lower() != method:
            state.record_norm("speculation.method", val, method, "Normalized upstream speculative method alias.", rule_id="LAUNCH_SPEC_METHOD_ALIAS", source_ref=raw_flag)
    elif flag in {"--draft-model", "--speculative-draft-model-path"}:
        state.speculation = replace(state.speculation, draft_model=val)
        state.record_field("speculation.draft_model", val, "launch_cli", source_ref=raw_flag)
    elif flag == "--use-replayssm":
        state.speculation = replace(state.speculation, recover_ssm=True)
        state.record_field("speculation.recover_ssm", True, "launch_cli", source_ref=raw_flag)
        state.record_norm("speculation.recover_ssm", "--use-replayssm", "True", "Normalized --use-replayssm to recover_ssm=True.", rule_id="LAUNCH_REPLAYSSM_ALIAS")
    elif flag in {"--enable-force-eplb", "--no-enable-force-eplb"}:
        _set_opt_bool(state, "force_eplb", flag == "--enable-force-eplb" and (not val or parse_bool_token(val, "opt.force_eplb")), "launch_cli", raw_flag)
    elif flag == "--language-model-only":
        state.expert = replace(state.expert, language_model_only=True)
        state.record_field("expert.language_model_only", True, "launch_cli", source_ref=raw_flag)
    elif flag == "--served-model-name":
        names = tuple(part.strip() for part in val.split(",") if part.strip())
        if names:
            state.served_model_names = names
            state.record_field("launch.served_model_name", names[0], "launch_cli", source_ref=raw_flag, raw_value=val)
    elif flag in OPERATIONAL_FLAGS:
        state.record_unconsumed(flag, val, "cli", "operational", "Operational serving flag does not affect device physics.")
    elif flag in ROUTING_FLAGS:
        state.record_unconsumed(flag, val, "cli", "routing", "Network/routing endpoint flag does not affect device physics.")
    elif flag in UNMODELED_KNOWN_FLAGS:
        state.record_unconsumed(flag, val, "cli", "unsupported", "Serving flag is recognized but not modeled in L0 SimulationSpec.")
    else:
        state.record_unconsumed(flag, val, "cli", "unknown", "Unrecognized CLI flag preserved for audit.")


_ASCEND_QUANT_DESC_MAP: Final[Mapping[str, str]] = MappingProxyType({
    "w8a8": "w8a8", "w8a8s": "w8a8", "w8a8c8": "w8a8", **dict.fromkeys(("w8a8_dynamic", "w8a8_pertoken"), "w8a8_dynamic"),
    "w8a8_mxfp8": "w8a8_mxfp8", "mxfp8": "w8a8_mxfp8", "w4a8": "w4a8_dynamic", "w4a8_dynamic": "w4a8_dynamic",
    "w4a8c8": "w4a8_dynamic", "w4a8_mxfp": "w4a8_mxfp", "w4a4_mxfp4": "w4a4_mxfp4", "mxfp4": "w4a4_mxfp4",
    "w4a16": "w4a16", "w8a16": "w8a16", "fp8": "fp8", "fp8_dynamic": "fp8", "fp8_block": "fp8", "float": "bf16",
})
_MAX_QUANT_DESC_BYTES: Final[int] = 8 * 1024 * 1024
_SKIP_QUANT_DESC_META: Final[frozenset[str]] = frozenset({"version", "kv_cache_type", "kv_quant_type", "fa_quant_type", "indexer_quant_type"})


def _looks_like_local_path(ref: str) -> bool:
    return ref.startswith(("/", "./", "../", "~/")) or "\\" in ref or ref.count("/") > 1


def _infer_ascend_quant_from_dir(model_path: Path) -> tuple[str | None, str | None]:
    desc_path = (model_path if model_path.is_dir() else model_path.parent) / "quant_model_description.json"
    if not desc_path.is_file():
        return None, None
    try:
        with desc_path.open("rb") as stream:
            raw = stream.read(_MAX_QUANT_DESC_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise invalid_value_error("opt.quant", str(desc_path), reason=f"Unable to read quant_model_description.json: {exc}", suggested_fix="Provide readable quant_model_description.json or explicit --quantization.") from exc
    if len(raw) > _MAX_QUANT_DESC_BYTES:
        raise invalid_value_error("opt.quant", str(desc_path), reason="quant_model_description.json exceeds 8 MiB bound.", suggested_fix="Supply a bounded quant_model_description.json.")
    try:
        parsed = parse_json(raw.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise invalid_value_error("opt.quant", str(desc_path), reason=f"Invalid quant_model_description.json: {exc}", suggested_fix="Fix JSON syntax or pass an explicit --quantization recipe.") from exc
    if not isinstance(parsed, Mapping):
        raise invalid_value_error("opt.quant", str(desc_path), reason="quant_model_description.json must decode to a JSON object.", suggested_fix="Provide a ModelSlim JSON object.")
    kv_raw, mqt_raw = str(parsed.get("kv_cache_type") or parsed.get("kv_quant_type") or "").strip().lower(), str(parsed.get("model_quant_type") or "").strip().lower()
    inferred_kv = "int8" if (kv_raw in {"c8", "int8"} or mqt_raw in {"w8a8c8", "w4a8c8"}) else None
    if mqt_raw in _ASCEND_QUANT_DESC_MAP:
        return _ASCEND_QUANT_DESC_MAP[mqt_raw], inferred_kv
    for key, val in parsed.items():
        if isinstance(val, str) and key not in _SKIP_QUANT_DESC_META and (tok := val.strip().lower()) != "float" and tok in _ASCEND_QUANT_DESC_MAP:
            return _ASCEND_QUANT_DESC_MAP[tok], inferred_kv
    return None, inferred_kv


def finalize_launch_model_and_quant(state: LaunchBuildState) -> None:
    """Resolve vLLM-Ascend ``--quantization ascend`` and missing local paths with ``--served-model-name``."""
    raw_model = state.model.strip()
    model_path = Path(raw_model).expanduser() if raw_model else Path()
    local_exists = bool(raw_model) and model_path.exists()
    if is_set(state.opt.quant) and state.opt.quant.strip().lower() == "ascend":
        inferred_q, inferred_kv = _infer_ascend_quant_from_dir(model_path) if local_exists else (None, None)
        if inferred_q is not None:
            state.opt = replace(state.opt, quant=inferred_q)
            state.record_field("opt.quant", inferred_q, "launch_cli", source_ref="quant_model_description.json", raw_value="ascend")
            state.record_norm("opt.quant", "ascend", inferred_q, "Resolved --quantization ascend from local quant_model_description.json.", rule_id="LAUNCH_ASCEND_QUANT_DESCRIPTION", source_ref="--quantization")
            if inferred_kv is not None and not is_set(state.opt.kv_cache_dtype):
                state.opt = replace(state.opt, kv_cache_dtype=inferred_kv)
                state.record_field("opt.kv_cache_dtype", inferred_kv, "launch_cli", source_ref="quant_model_description.json")
        else:
            state.opt = replace(state.opt, quant=UNSET)
            state.record_norm("opt.quant", "ascend", "model_default", "vLLM-Ascend --quantization ascend selects the backend loader; without local quant_model_description.json, normalized to model default quantization.", rule_id="LAUNCH_ASCEND_QUANT_BACKEND_DEFAULT", source_ref="--quantization")
    if raw_model and not local_exists and state.served_model_names and _looks_like_local_path(raw_model):
        served = state.served_model_names[0]
        state.model = served
        state.record_field("model", served, "launch_cli", source_ref="--served-model-name", raw_value=raw_model)
        state.record_norm("model", raw_model, served, f"Local model path {raw_model!r} does not exist; normalized model reference from --served-model-name.", rule_id="LAUNCH_MODEL_SERVED_NAME_FALLBACK", source_ref="--served-model-name")


__all__ = [
    "BARE_BOOL_FLAGS", "CONFIG_HANDLERS", "DOTTED_CONFIG_PREFIXES", "FLAG_ALIASES", "OPERATIONAL_FLAGS",
    "ROUTING_FLAGS", "SHORT_FLAGS", "UNCONSUMED_DISPOSITION_IGNORED", "UNCONSUMED_DISPOSITION_WARNING",
    "LaunchBuildState", "StackDialect", "UnconsumedDisposition", "apply_additional_config",
    "apply_attention_config", "apply_compilation_config", "apply_env_vars", "apply_hf_overrides",
    "apply_kv_transfer_config", "apply_speculative_config", "consume_cli_flag", "finalize_launch_model_and_quant",
    "flush_dotted_configs", "is_secret_key", "normalize_kv_dtype_token", "parse_capture_sizes_token",
    "parse_human_int_token", "parse_launch_hccl_mode", "parse_launch_spec_method", "parse_pp_partition_token",
    "redact_value", "unconsumed_disposition",
]
