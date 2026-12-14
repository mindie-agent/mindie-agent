# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend static launch-script codec (parse, audit, render).

[Role] Implement ``LaunchConfigCodec`` for ``vllm-ascend``:
  1. ``parse_launch_config(source)`` statically decodes shell scripts and
     JSON/YAML launch declarations into ``LaunchConfigIngress``.
  2. ``audit_launch_config(ingress, before_facts, tuned_facts)`` diagnoses ISA,
     quantization, KV cache, ACLGraph ``n*(K+1)``, draft TP, MLAPO, MC2/MSO
     mutex, A5 CCU vs A2/A3 AIV HCCL isolation, and HBM OOM bottlenecks.
  3. ``render_launch_config(tuned_facts)`` emits a clean, hardware-isolated
     ``vllm serve`` bash script that round-trips through ``parse_launch_config``.
[Invariants] Strictly static parsing (zero ``subprocess``/``eval``).
  Zero imports from ``mindie_sim.export`` or ``mindie_sim.compose`` (AG010).
  ``deployment_mode_hint`` is populated ONLY when ``--kv-transfer-config``
  (``kv_role``) or explicit ``--deployment-mode`` unambiguously declares it;
  otherwise ``None`` so Core refuses silent guessing.
[Timeouts & Locks] Bounded read (<= 8 MiB); no locks or
  network I/O.
[Side-Effect Policy] Read-only over input paths; returns immutable records and
  plain dicts/strings.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from shlex import quote
from typing import Literal, NotRequired, TypedDict

import yaml

from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.ir.capability import ResolvedDeploymentBinding
from mindie_agent.contracts.ir.types import KvTransferProtocol
from mindie_agent.sim.catalog.checkpoint_reader import (
    _cache_dtypes_from_rule,
    launch_checkpoint_inventory,
    lookup_curated_checkpoint,
    read_checkpoint_quant_map,
)
from mindie_agent.sim.catalog.draft_spec import normalize_speculative_method
from mindie_agent.sim.catalog.loading import has_builtin_model
from mindie_agent.sim.hub.hardware_env import decode_hccl_expansion_mode
from mindie_agent.sim.ir import AllocatorConfSemantics, HcclOpExpansionMode, RuntimeEnvSemantics
from mindie_agent.sim.ir.bindings import (
    DEFAULT_HCCL_BUFFSIZE_MIB,
    HcclAlgoOverride,
    ResourceKey,
    canonical_sha256,
)
from mindie_agent.sim.ir.domain_types import AxisName, ShapeDimExtent, ShapeSignatureBucket
from mindie_agent.sim.ir.feature_plan import CaptureBoundaryPolicy, CaptureBucketSet
from mindie_agent.sim.ir.stack_protocol import EMPTY_LAUNCH_RUNTIME, LaunchPlan, LaunchRuntimeByRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import CompilationDeclaration, Software, normalize_kv_cache_dtype
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, _text
from mindie_agent.sim.schema.json_wire import (
    encode_json,
    is_wire_null,
    normalize_json,
    parse_json,
    project_json,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario import DEPLOYMENT_MODES
from mindie_agent.sim.schema.stack import (
    DecodedLaunch,
    LaunchCheckpointEvidence,
    LaunchConfigIngress,
    LaunchFlag,
    StackValue,
    launch_secret_key,
    redact_launch_value,
)

from ..protocol import stack_label
from .capability_catalog import (
    DEFAULT_CAPTURE,
    STACK_ID,
    AscendDeploymentBinding,
    CaptureModes,
    capture_modes,
)
from .checkpoint_registry import recorded_companion_repo
from .profiles import (
    VLLM_ASCEND_STACK_ID,
    default_checkpoint_repo,
    normalize_canonical_model,
    normalize_hw_family,
    validate_vllm_ascend_quant_isa,
)
from .speculative import (
    FULL_GRAPH_CUDAGRAPH_MODES,
    WEIGHT_NZ_MODE_DISABLED,
    WEIGHT_NZ_MODE_QUANT,
    attach_speculative_companion,
    build_va_serving_rules,
    list_speculative_companions,
    resolve_speculative_companion,
    validate_aclgraph_capture_sizes,
)
from .wire import normalize_runtime_wire

SCRIPT_AUDIT_SCHEMA = "mindie-sim.script-audit/1"
MAX_SCRIPT_BYTES = 8 * 1024 * 1024
MAX_TOKENS = 100_000
MAX_JSON_DEPTH = 16
MAX_STATIC_SCRIPT_BYTES = MAX_SCRIPT_BYTES
LONG_CONTEXT_KV_QUANT_THRESHOLD = 32768
HIGH_TP_AUDIT_THRESHOLD = 4
DEFAULT_HCCL_EP_BUFFSIZE_MIB = 2048
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_AUDIT_MAX_MODEL_LEN = 32768
DEFAULT_AUDIT_MAX_NUM_SEQS = 64
DEFAULT_PD_KV_CONNECTOR = "MooncakeConnectorV1"
_PD_CONNECTORS = frozenset({DEFAULT_PD_KV_CONNECTOR, "MooncakeHybridConnector"})
_PROXY_ENTRYPOINT = "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
GIB_BYTES = 1024 * 1024 * 1024
US_PER_MS = 1000.0
AUDIT_MS_DECIMALS = 3
AUDIT_RATE_DECIMALS = 2

_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SHELL_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_HUMAN_INT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kKmMgGtT])$")
_HUMAN_INT_SCALES: dict[str, int] = {
    "k": 1000,
    "m": 1000 * 1000,
    "g": 1000 * 1000 * 1000,
    "t": 1000 * 1000 * 1000 * 1000,
    "K": 1024,
    "M": 1024 * 1024,
    "G": 1024 * 1024 * 1024,
    "T": 1024 * 1024 * 1024 * 1024,
}
_KNOWN_ENV_KEYS = frozenset({
    "HCCL_OP_EXPANSION_MODE",
    "VLLM_ASCEND_ENABLE_MLAPO",
    "VLLM_ASCEND_ENABLE_FUSED_MC2",
    "HCCL_BUFFSIZE",
    "HCCL_BUFFSIZE_EP",
    "HCCL_INTRA_PCIE_ENABLE",
    "HCCL_INTRA_ROCE_ENABLE",
    "OMP_NUM_THREADS",
    "OMP_PROC_BIND",
    "PYTORCH_NPU_ALLOC_CONF",
    "ASCEND_RT_VISIBLE_DEVICES",
    "VLLM_USE_V1",
    "TASK_QUEUE_ENABLE",
})
_A5_VALID_HCCL_MODES = frozenset({"CCU_SCHED", "AIV"})
_A5_DEFAULT_HCCL_MODE = "CCU_SCHED"
_A23_VALID_HCCL_MODES = frozenset({"AIV"})
_A23_DEFAULT_HCCL_MODE = "AIV"
_UNQUANTIZED_FORMATS = frozenset({"", "AUTO", "BF16", "FP16", "FLOAT", "NONE"})
_INTEGER_WEIGHT_TOKENS = ("W8A8", "W4A8", "W4A4", "INT8", "INT4")
_A5_MXFP_TOKENS = ("MXFP", "FP8", "FP4")
_FALSE_ENV_TOKENS = frozenset({"0", "false", "no", "off"})
_BooleanFlag = Literal[
    "enable_prefix_caching", "enable_chunked_prefill", "async_scheduling",
    "enable_dbo", "enable_eplb", "enable_force_eplb",
]
_BOOLEAN_SERVING_FLAGS: dict[str, _BooleanFlag] = {
    "enable-prefix-caching": "enable_prefix_caching",
    "enable-chunked-prefill": "enable_chunked_prefill",
    "async-scheduling": "async_scheduling",
    "enable-dbo": "enable_dbo",
    "enable-eplb": "enable_eplb",
    "enable-force-eplb": "enable_force_eplb",
}
_OPERATIONAL_FLAGS = frozenset({
    "--api-key", "--served-model-name", "--disable-log-requests", "--enable-log-requests",
    "--uvicorn-log-level", "--profiler-config", "--disable-log-stats", "--trust-remote-code",
    "--distributed-executor-backend", "--api-server-count", "--limit-mm-per-prompt",
    "--load-format", "--dtype", "--tokenizer", "--revision", "--tokenizer-revision",
    "--generation-config", "--max-parallel-loading-workers", "--allowed-local-media-path",
    "--eplb-config", "--all2all-backend",
})
_ROUTING_FLAGS = frozenset({
    "--host", "--port", "--data-parallel-size-local", "--data-parallel-start-rank",
    "--data-parallel-address", "--data-parallel-rpc-port", "--headless", "--master-addr", "--master-port",
})
_SHELL_DYNAMIC_RE = re.compile(r"\$(?:\(|[\w{?@#*!$-])|`")
_HEREDOC_RE = re.compile(
    r"^\s*(?P<command>(?:(?:ba)?sh|cat)\b.*?)\s*<<(?P<tabs>-?)\s*['\"]?(?P<end>[A-Za-z_][\w-]*)['\"]?\s*(?:#.*)?$"
)
_YAML_LAUNCH_RE = re.compile(r"^\s*(?:argv|model|model_ref|model-ref)\s*:", re.M)
_SHELL_CONTROL_WORDS = frozenset({
    "if", "then", "else", "elif", "fi", "case", "esac", "for", "while", "until", "select",
    "do", "done", "function", "{", "}", "!",
})


def _public_env(key: str, value: str) -> str:
    if _TEMPLATE_VAR.fullmatch(value):
        return value
    if launch_secret_key(key):
        return "<redacted>"
    if key.startswith("HCCL_") and re.search(r"(?:\d{1,3}\.){3}\d{1,3}|[a-f\d]*:[a-f\d]+:", value, re.I):
        return "<redacted>"
    if key.startswith("HCCL_") and any(part in key for part in ("HOST", "ADDR", "IP", "RANK_TABLE")):
        return "<redacted>"
    if key in {"VLLM_HOST_IP", "VLLM_DP_MASTER_IP", "MINDIE_MASTER_ADDR"} and _private_endpoint(value):
        return "<redacted>"
    sanitized = redact_launch_value(value)
    if not isinstance(sanitized, str):
        raise ModelingError("launch_env_redaction_invalid")
    return sanitized



def _bounded_source(source: Path | str) -> tuple[str, str]:
    path = source if isinstance(source, Path) else None
    if (
        path is None and isinstance(source, str) and len(source) < 4096
        and not any(char in source for char in "\n\r\x00")
        and not source.startswith(("\\\\", "//"))
        and os.path.isfile(source)
    ):
        path = Path(source)
    try:
        if path is None:
            if isinstance(source, str) and len(source) > MAX_SCRIPT_BYTES:
                raise ModelingError("launch_ingress_script_bytes_exceeded")
            raw = str(source).encode("utf-8")
        else:
            with path.open("rb") as stream:
                raw = stream.read(MAX_SCRIPT_BYTES + 1)
        if len(raw) > MAX_SCRIPT_BYTES:
            raise ModelingError("launch_ingress_script_bytes_exceeded")
        return raw.decode("utf-8-sig"), "launch_file" if path else "inline_command"
    except TimeoutError:
        raise
    except (OSError, UnicodeError):
        raise ModelingError("launch_ingress_source_unreadable") from None
_DOUBLE_QUOTE_ESCAPES = frozenset({'"', "\\", "$", "`"})
_ConfigField = Literal["additional_config", "compilation_config", "speculative_config", "kv_transfer_config"]
_DOTTED_CONFIG_PREFIXES: tuple[tuple[str, _ConfigField], ...] = (
    ("--additional-config.", "additional_config"),
    ("--compilation-config.", "compilation_config"),
    ("--speculative-config.", "speculative_config"),
    ("--kv-transfer-config.", "kv_transfer_config"),
)
_NON_PD_KV_CONNECTORS = frozenset({
    "offloadingconnector",
    "ascendoffloadingconnector",
    "preemptoffloadconnector",
    "preemptoffloadconnectorv1",
    "ascendstoreconnector",
    "mooncakeconnectorstorev1",
    "ucmconnector",
    "ucmconnectorv1",
    "hisparseconnector",
    "hisparse",
    "lmcacheconnector",
    "lmcacheconnectorv1",
})

_KV_ROLE_TO_DEPLOYMENT_MODE: dict[str, str] = {
    "kv_producer": "pd_prefill",
    "kv_consumer": "pd_decode",
    "kv_both": "pd_disaggregated",
}


def _split_shell_commands(raw_text: str) -> list[list[list[tuple[str, str]]]]:
    """Tokenize static shell text into commands of ``(segment, quote_kind)`` pieces."""
    commands: list[list[list[tuple[str, str]]]] = []
    cmd: list[list[tuple[str, str]]] = []
    tok: list[tuple[str, str]] = []
    buf: list[str] = []
    tok_started = False
    in_single = False
    in_double = False
    idx = 0
    length = len(raw_text)
    token_count = 0

    def flush_seg(quote_kind: str) -> None:
        if buf:
            tok.append(("".join(buf), quote_kind))
            buf.clear()

    def flush_tok() -> None:
        nonlocal tok_started, token_count
        flush_seg("single" if in_single else ("double" if in_double else "none"))
        if tok_started:
            token_count += 1
            if token_count > MAX_TOKENS:
                raise ModelingError("launch_ingress_tokens_exceeded")
            cmd.append(list(tok))
            tok.clear()
            tok_started = False

    def flush_cmd() -> None:
        flush_tok()
        if cmd:
            first = cmd[0]
            if len(first) == 1 and first[0][1] == "none" and first[0][0] in _SHELL_CONTROL_WORDS:
                raise ModelingError("launch_ingress_unsupported_shell_control_flow")
            commands.append(list(cmd))
            cmd.clear()

    while idx < length:
        ch = raw_text[idx]
        if in_single:
            if ch == "'":
                flush_seg("single")
                in_single = False
            else:
                buf.append(ch)
            idx += 1
            continue
        if in_double:
            if ch == '"':
                flush_seg("double")
                in_double = False
                idx += 1
            elif ch == "\\" and idx + 1 < length:
                nxt = raw_text[idx + 1]
                if nxt == "\n":
                    idx += 2
                elif nxt in _DOUBLE_QUOTE_ESCAPES:
                    if nxt in {"$", "`"}:
                        flush_seg("double")
                        tok.append((nxt, "single"))
                    else:
                        buf.append(nxt)
                    idx += 2
                else:
                    buf.append(ch)
                    idx += 1
            else:
                buf.append(ch)
                idx += 1
            continue
        if ch == "\\" and idx + 1 < length:
            nxt = raw_text[idx + 1]
            if nxt == "\n":
                idx += 2
                continue
            if nxt == "\r" and idx + 2 < length and raw_text[idx + 2] == "\n":
                idx += 3
                continue
            tok_started = True
            if nxt in {"$", "`"}:
                flush_seg("none")
                tok.append((nxt, "single"))
            else:
                buf.append(nxt)
            idx += 2
            continue
        if ch == "#" and not tok_started:
            while idx < length and raw_text[idx] != "\n":
                idx += 1
            continue
        if ch == "'":
            flush_seg("none")
            in_single = True
            tok_started = True
            idx += 1
            continue
        if ch == '"':
            flush_seg("none")
            in_double = True
            tok_started = True
            idx += 1
            continue
        if ch in {"\n", ";"}:
            flush_cmd()
            idx += 1
            continue
        if ch in {" ", "\t", "\r"}:
            flush_tok()
            idx += 1
            continue
        if ch in "&|<>()":
            if ch == "(" and buf and buf[-1] == "$":
                raise ModelingError("launch_ingress_command_substitution")
            raise ModelingError("launch_ingress_unsupported_shell_control_flow")
        tok_started = True
        buf.append(ch)
        idx += 1

    if in_single or in_double:
        raise ModelingError("launch_ingress_unterminated_quote")
    flush_cmd()
    return commands


def _expand_command_tokens(
    raw_cmd: list[list[tuple[str, str]]],
    shell_vars: Mapping[str, str],
    unresolved_vars: list[str],
) -> list[str]:
    tokens: list[str] = []
    expanded_size = 0
    for raw_tok in raw_cmd:
        pieces: list[str] = []
        all_unquoted = True
        expanded_any = False
        for seg, quote_kind in raw_tok:
            expanded_size += len(seg)
            if expanded_size > MAX_SCRIPT_BYTES:
                raise ModelingError("launch_ingress_expansion_bytes_exceeded")
            if quote_kind != "none":
                all_unquoted = False
            if quote_kind == "single":
                pieces.append(seg)
                continue
            if "$(" in seg or "`" in seg:
                raise ModelingError("launch_ingress_command_substitution")

            def _replace(match: re.Match[str]) -> str:
                nonlocal expanded_any, expanded_size
                name = match.group(1) or match.group(2) or ""
                if name in shell_vars:
                    expanded_any = True
                    expanded_size += len(shell_vars[name]) - len(match.group(0))
                    if expanded_size > MAX_SCRIPT_BYTES:
                        raise ModelingError("launch_ingress_expansion_bytes_exceeded")
                    return shell_vars[name]
                if name and name not in unresolved_vars:
                    unresolved_vars.append(name)
                return match.group(0)

            unexpanded = _SHELL_VAR_RE.sub("", seg)
            if _SHELL_DYNAMIC_RE.search(unexpanded):
                raise ModelingError("launch_ingress_unresolved_shell_expansion")
            pieces.append(_SHELL_VAR_RE.sub(_replace, seg))
        joined = "".join(pieces)
        if all_unquoted and expanded_any:
            tokens.extend(joined.split())
        else:
            tokens.append(joined)
    return tokens


def _parse_dotted_scalar(raw: str) -> JsonValue:
    text = str(raw).strip()
    try:
        value = parse_json(text)
    except (ValueError, RecursionError):
        if text.startswith(("{", "[")):
            raise ModelingError("launch_ingress_json_invalid:dotted_config") from None
        return text
    _check_json_shape(value)
    return value


def _check_json_shape(value: JsonValue) -> None:
    pending = [(value, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > MAX_TOKENS:
            raise ModelingError("launch_ingress_tokens_exceeded")
        if isinstance(node, (dict, list)):
            if depth >= MAX_JSON_DEPTH:
                raise ModelingError("launch_ingress_json_depth_exceeded")
            values = node.values() if isinstance(node, dict) else node
            pending.extend((item, depth + 1) for item in values)


def _set_nested_config(target: JsonObject, dotted_key: str, value: JsonValue) -> None:
    parts = [part for part in dotted_key.split(".") if part]
    if not parts:
        raise ModelingError("launch_ingress_config_key_invalid")
    if len(parts) > MAX_JSON_DEPTH:
        raise ModelingError("launch_ingress_json_depth_exceeded")
    cursor = target
    for key in parts[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[parts[-1]] = value


def _parse_json_object(flag: str, raw: str) -> JsonObject:
    try:
        parsed = parse_json(raw)
    except RecursionError:
        raise ModelingError("launch_ingress_json_depth_exceeded") from None
    except ValueError:
        raise ModelingError(f"launch_ingress_json_invalid:{flag}") from None
    if not isinstance(parsed, dict):
        raise ModelingError(f"launch_ingress_json_object_required:{flag}")
    _check_json_shape(parsed)
    return parsed


def _parse_positive_int(flag: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise ModelingError(f"launch_ingress_positive_integer_required:{flag}") from None
    if value <= 0 or not re.fullmatch(r"[+]?[0-9]+", raw):
        raise ModelingError(f"launch_ingress_positive_integer_required:{flag}")
    return value


def _wire_default(value: JsonValue, fallback: JsonValue) -> JsonValue:
    return fallback if not value or is_wire_null(value) else value


def _safe_int(raw: JsonValue, default: int = 0) -> int:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _parse_human_int(raw: JsonValue, default: int = 0) -> int:
    """Parse decimal ints and vLLM human-readable suffixes (``K``=1024, ``k``=1000, etc.)."""
    if isinstance(raw, bool):
        return default
    text = ("" if is_wire_null(raw) else str(raw)).strip().replace("_", "")
    match = _HUMAN_INT_RE.fullmatch(text)
    if match is None:
        return _safe_int(text, default)
    num_text, suffix = match.group(1), match.group(2)
    scale = _HUMAN_INT_SCALES[suffix]
    try:
        return int(Decimal(num_text) * scale)
    except (InvalidOperation, ValueError):
        return default


def _safe_float(raw: JsonValue, default: float = 0.0) -> float:
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _canonical_quant_from_qmap(qmap: CheckpointQuantMap) -> tuple[str, str]:
    raw_type = qmap.model_quant_type.strip()
    if not raw_type:
        return "", ""
    upper = raw_type.upper()
    rule_tags = {r.raw_tag.upper() for r in qmap.rules}
    if upper == "NVFP4" or "NVFP4" in rule_tags:
        return "nvfp4", raw_type
    if "FLATQUANT" in upper or any("FLATQUANT" in tag for tag in rule_tags):
        return "w4a4", raw_type
    if "MXFP4" in upper or any("MXFP4" in t for t in rule_tags):
        if upper == "W4A4_MXFP4" or ("W4A4_MXFP4" in rule_tags and not any("MXFP8" in t or "FP8" in t for t in rule_tags)):
            return "w4a4_mxfp4", raw_type
        return "mxfp8_mxfp4", raw_type
    if "W4A8_MXFP" in upper or any("W4A8_MXFP" in t for t in rule_tags):
        return "mxfp8_mxfp4", raw_type
    if "MXFP8" in upper or any("MXFP8" in t for t in rule_tags):
        return "mxfp8", raw_type
    if "FP8" in upper or any("FP8" in t for t in rule_tags):
        return "fp8", raw_type
    if "W4A8" in upper or any("W4A8" in t for t in rule_tags):
        return "w4a8", raw_type
    if upper == "W8A8C8" or ("W8A8" in upper and qmap.cache_rule.kv_tag == "C8"):
        return "w8a8c8", raw_type
    if upper == "W8A8_DYNAMIC":
        return "w8a8_dynamic", raw_type
    if "W8A8" in upper or any("W8A8" in t for t in rule_tags):
        return "w8a8", raw_type
    if upper in {"FLOAT", "BF16", "FP16"}:
        return qmap.native_float_dtype, raw_type
    return raw_type.lower(), raw_type


_PUBLIC_MODEL_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_TEMPLATE_VAR = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
_JSON_PARAMETER = re.compile(r'"\$\{([A-Z][A-Z0-9_]*_JSON)\}"')
_TEMPLATE_GUARD = re.compile(r'^: "\$\{([A-Z][A-Z0-9_]*):\?[^"\n]*\}"$', re.M)
_PRIVATE_VALUE = re.compile(r"""(?:^|["'=,\s])(?:[A-Za-z]:[\\/]|[~/])[^"' ,}]+""")
_ASCEND_QUANT_BACKEND = "ascend"
_WEIGHT_DTYPES = {
    "bf16": frozenset({"BF16"}), "fp16": frozenset({"F16"}), "fp32": frozenset({"F32"}),
    "int8": frozenset({"I8", "U8"}), "int4": frozenset({"I8", "U8", "I32"}),
    "fp8_e4m3": frozenset({"F8_E4M3", "F8_E4M3FN"}),
    "mxfp8": frozenset({"F8_E4M3", "F8_E4M3FN"}),
}


def _private_value(value: str) -> bool:
    return bool(
        redact_launch_value(value) != value or _PRIVATE_VALUE.search(value)
        or "<redacted>" in value
    )


def _public_model(model: str) -> bool:
    return bool(_PUBLIC_MODEL_REF.fullmatch(model) and not _private_value(model))


def _checkpoint_quant_map(model: str, location: Slot[Path]) -> Slot[CheckpointQuantMap]:
    if not location.present:
        return lookup_curated_checkpoint(model)
    local = location.value
    root = local if local.is_dir() else local.parent
    if not (root / "config.json").is_file() and not any(root.glob("quant_model_description*.json")):
        return EMPTY_SLOT
    try:
        return Slot.of(read_checkpoint_quant_map(local, checkpoint_id="local/checkpoint"))
    except TimeoutError:
        raise
    except (ModelingError, OSError) as exc:
        if str(exc).startswith("checkpoint_quantization_unresolved:"):
            raise ModelingError("launch_checkpoint_quantization_unresolved:ascend_recipe_required") from exc
        raise ModelingError("launch_checkpoint_metadata_invalid") from exc


def _launch_checkpoint(
    model: str, declaration: str, *, inspect_inventory: bool, required_kv: str = "",
) -> tuple[LaunchCheckpointEvidence, Slot[CheckpointQuantMap], Slot[Path]]:
    location: Slot[Path] = EMPTY_SLOT
    if not model.startswith(("\\\\", "//", "${")):
        candidate = Path(model).expanduser()
        if candidate.exists():
            location = Slot.of(candidate)
    quant = _checkpoint_quant_map(model, location)
    if not location.present:
        if quant.present:
            return LaunchCheckpointEvidence(quant.value.checkpoint_id, "catalog"), quant, location
        if _public_model(model) and has_builtin_model(normalize_canonical_model(model)):
            return LaunchCheckpointEvidence(normalize_canonical_model(model), "catalog"), quant, location
        return LaunchCheckpointEvidence("", "unresolved"), quant, location
    local = location.value
    root = local if local.is_dir() else local.parent
    config = root / "config.json"
    if not config.is_file():
        return LaunchCheckpointEvidence("", "unresolved"), quant, location
    try:
        with config.open("rb") as stream:
            config_bytes = stream.read(MAX_SCRIPT_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError("launch_checkpoint_config_unreadable") from exc
    if len(config_bytes) > MAX_SCRIPT_BYTES:
        raise ModelingError("launch_checkpoint_config_exceeds_limit")
    digest = hashlib.sha256(config_bytes)
    if quant.present:
        qmap = quant.value
        digest.update(qmap.provenance.source_sha256.encode("ascii"))
    identity = digest.hexdigest()
    representation: tuple[frozenset[str], ...] = ()
    compatible = quant.present
    if quant.present:
        qmap = quant.value
        quantized = qmap.source_format != "unquantized_native"
        recipe, _ = _canonical_quant_from_qmap(qmap)
        if declaration == "ascend":
            compatible = quantized
        elif declaration not in {"", "none", "auto"}:
            backend = next(
                (value for key, value in qmap.hf_quant_config if key == "quant_method" and isinstance(value, str)),
                "",
            )
            compatible = declaration in {backend, recipe, qmap.model_quant_type.lower()} or (
                declaration == "w8a8" and recipe in {"w8a8_dynamic", "w8a8c8"}
            )
        if required_kv == "int8" or declaration == "w8a8c8":
            compatible = compatible and _cache_dtypes_from_rule(qmap.cache_rule)[0] == "int8"
        declared_formats = {rule.weight_dtype for rule in qmap.rules} - {"bf16", "fp16", "fp32"}
        formats = declared_formats or {qmap.native_float_dtype}
        representation = tuple(_WEIGHT_DTYPES.get(fmt, frozenset()) for fmt in sorted(formats))
    status, inventory_digest = (
        launch_checkpoint_inventory(local, required_weight_dtypes=representation)
        if inspect_inventory and compatible and representation else ("checkpoint_inventory_unqualified", "")
    )
    verified = status == "verified"
    return LaunchCheckpointEvidence(
        f"sha256:{identity}", "local_inventory" if verified else "local_config", verified, inventory_digest,
        "" if verified else status,
    ), quant, location


def _template_value(name: str) -> str:
    return "${" + name + "}"


def _template_shell_vars(script: str) -> tuple[str, dict[str, str]]:
    variables: dict[str, str] = {}
    for match in _TEMPLATE_GUARD.finditer(script):
        name: str = match.group(1)
        value = _template_value(name)
        variables[name] = encode_json(value, ensure_ascii=True) if name.endswith("_JSON") else value
    return _TEMPLATE_GUARD.sub("", script), variables


def _required_parameter(name: str, purpose: str) -> str:
    if name == "MODEL_DIR":
        return ': "${MODEL_DIR:?}"'
    return ': "${' + name + ':?Set ' + name + ' to ' + purpose + '}"'


def _render_shell_argument(value: str) -> str:
    if match := _TEMPLATE_VAR.fullmatch(value):
        return '"$' + match[1] + '"'
    if _JSON_PARAMETER.search(value):
        parts = _JSON_PARAMETER.split(value)
        return "".join(
            ('"$' + part + '"') if index % 2 else quote(part)
            for index, part in enumerate(parts)
        )
    return quote(value)


def _private_endpoint(host: str) -> bool:
    return host not in {"0.0.0.0", "127.0.0.1", "::", "::1", "localhost"}


def _bundle_model_arg(ref: str) -> str:
    return ref if _public_model(ref) or _TEMPLATE_VAR.fullmatch(ref) else _template_value("MODEL_DIR")


def _bundle_host_arg(host: str, role: str) -> str:
    if _TEMPLATE_VAR.fullmatch(host) or not _private_endpoint(host):
        return host
    name = {"pd_prefill": "PREFILL_HOST", "pd_decode": "DECODE_HOST", "data_parallel": "DATA_PARALLEL_ADDRESS"}.get(role, "HOST")
    return _template_value(name)


_STRUCTURED_FLAGS = frozenset({
    "--additional-config", "--compilation-config", "--kv-transfer-config", "--speculative-config",
    "--profiler-config", "--limit-mm-per-prompt", "--eplb-config",
})

# Constructor fields shared by the pinned vLLM 0.11.0 and 0.11.2 schemas,
# plus version-specific fields used by their respective compilation dialects.
_COMPILATION_KEYS = frozenset({
    "level", "mode", "debug_dump_path", "cache_dir", "compile_cache_save_format", "backend",
    "custom_ops", "splitting_ops", "compile_mm_encoder", "use_inductor", "compile_sizes",
    "inductor_compile_config", "inductor_passes", "cudagraph_mode", "use_cudagraph",
    "cudagraph_num_of_warmups", "cudagraph_capture_sizes", "cudagraph_copy_inputs",
    "cudagraph_specialize_lora", "full_cuda_graph", "use_inductor_graph_partition",
    "max_cudagraph_capture_size", "pass_config",
})
_COMPILATION_PASS_KEYS = frozenset({
    "enable_fusion", "enable_attn_fusion", "enable_noop", "enable_sequence_parallelism",
    "enable_async_tp", "enable_fi_allreduce_fusion", "fi_allreduce_fusion_max_token_num",
    "fi_allreduce_fusion_max_size_mb", "enable_qk_norm_rope_fusion",
})
_MODERN_COMPILATION_KEYS = frozenset({
    "mode", "compile_cache_save_format", "compile_mm_encoder", "cudagraph_specialize_lora",
    "max_cudagraph_capture_size",
})
_LEGACY_COMPILATION_KEYS = frozenset({"use_cudagraph", "full_cuda_graph"})
_MODERN_COMPILATION_PASS_KEYS = frozenset({"fi_allreduce_fusion_max_size_mb", "enable_qk_norm_rope_fusion"})
_LEGACY_COMPILATION_PASS_KEYS = frozenset({"fi_allreduce_fusion_max_token_num"})


def _serving_compilation(config: Mapping[str, JsonValue]) -> JsonObject:
    passes = config.get("pass_config")
    modern = bool(config.keys() & _MODERN_COMPILATION_KEYS) or (
        isinstance(passes, dict) and bool(passes.keys() & _MODERN_COMPILATION_PASS_KEYS)
    )
    keys = _COMPILATION_KEYS - _LEGACY_COMPILATION_KEYS if modern else _COMPILATION_KEYS
    allowed = {key: value for key, value in config.items() if key in keys and key != "pass_config"}
    if "cudagraph_capture_sizes" not in allowed and "capture_sizes" in config:
        allowed["cudagraph_capture_sizes"] = config["capture_sizes"]
    if isinstance(passes, dict):
        pass_keys = _COMPILATION_PASS_KEYS - _LEGACY_COMPILATION_PASS_KEYS if modern else _COMPILATION_PASS_KEYS
        filtered = {key: value for key, value in passes.items() if key in pass_keys}
        if filtered or not passes:
            allowed["pass_config"] = filtered
    return allowed


def _serving_compilation_flag(item: LaunchFlag) -> Slot[LaunchFlag]:
    prefix = "--compilation-config."
    if item.name.startswith(prefix):
        field = item.name.removeprefix(prefix)
        key, _, subkey = field.partition(".")
        if key == "capture_sizes" and not subkey:
            return Slot.of(replace(item, name=prefix + "cudagraph_capture_sizes"))
        if key not in _COMPILATION_KEYS or (key == "pass_config" and subkey and subkey not in _COMPILATION_PASS_KEYS):
            return EMPTY_SLOT
        if field == "pass_config" and item.values:
            passes = _parse_json_object(item.name, item.values[0])
            filtered = _serving_compilation({"pass_config": passes})
            if filtered.get("pass_config") != passes:
                return Slot.of(replace(item, values=(encode_json(filtered["pass_config"], compact=False, ensure_ascii=True),))) if filtered else EMPTY_SLOT
    if item.name == "--compilation-config" and item.values:
        config = _parse_json_object(item.name, item.values[0])
        filtered = _serving_compilation(config)
        if filtered != config:
            return Slot.of(_public_launch_flag(
                item.name, (encode_json(filtered, compact=True, ensure_ascii=True),), supported=True,
            )) if filtered else EMPTY_SLOT
    return Slot.of(item)


def _dflash2_locator(value: str) -> bool:
    return bool(re.search(r"(?:^|[-_./])dflash2(?:$|[-_./])", value, re.I))


def _json_template(value: JsonValue, prefix: str, *, secret: bool = False, endpoint: bool = False) -> JsonValue:
    if secret:
        return _template_value(prefix + "_JSON")
    match value:
        case dict():
            dflash2 = prefix == "SPECULATIVE_CONFIG" and (
                value.get("method") == "dflash2"
                or value.get("method") == "dflash" and _dflash2_locator(str(value.get("model", "")))
            )
            return {
                key: _json_template(
                    field, prefix + "_" + ("DFLASH2_MODEL" if dflash2 and key == "model"
                                           else re.sub(r"[^A-Z0-9_]", "_", key.upper())),
                    secret=launch_secret_key(key), endpoint=key in {"host", "ip", "ip_address", "address"},
                )
                for key, field in value.items()
            }
        case list():
            return [_json_template(field, f"{prefix}_{index}") for index, field in enumerate(value)]
        case str() if _private_value(value) or endpoint and _private_endpoint(value):
            return value if _TEMPLATE_VAR.fullmatch(value) else _template_value(prefix + "_JSON")
        case _:
            return value


def _public_launch_flag(flag: str, values: tuple[str, ...], *, supported: bool) -> LaunchFlag:
    if not re.fullmatch(r"--?[a-zA-Z][a-zA-Z0-9_.+-]*", flag):
        return LaunchFlag("<redacted>", disposition="unsupported")
    if not supported or flag == "--deployment-mode":
        return LaunchFlag(flag, disposition="unsupported")
    parameter = re.sub(r"[^A-Z0-9_]", "_", flag.lstrip("-").upper())
    if flag in _STRUCTURED_FLAGS and values and values[0].lstrip().startswith("{"):
        config = _parse_json_object(flag, values[0])
        json_value = encode_json(_json_template(config, parameter), compact=True, ensure_ascii=True)
        disposition: Literal["preserved", "parameterized"] = "parameterized" if _JSON_PARAMETER.search(json_value) else "preserved"
        return LaunchFlag(flag, (json_value,), disposition)
    if len(values) == 1 and (match := _TEMPLATE_VAR.fullmatch(values[0])):
        return LaunchFlag(flag, disposition="parameterized", parameter=match[1])
    if any(_TEMPLATE_VAR.fullmatch(value) for value in values):
        return LaunchFlag(flag, values, "parameterized")
    if launch_secret_key(flag) or any(_private_value(value) for value in values) or (
        flag in {"--host", "--data-parallel-address", "--master-addr"} and values and _private_endpoint(values[0])
    ):
        return LaunchFlag(flag, disposition="parameterized", parameter=parameter)
    return LaunchFlag(flag, values)


def _public_served_names(
    values: tuple[str, ...], private_labels: tuple[str, ...], tokens: list[str],
) -> tuple[str, ...]:
    private_values = tuple(token for token in tokens if _private_value(token))
    names = []
    for index, name in enumerate(values, 1):
        component = re.compile(r"[/\\_-]" + re.escape(name) + r"(?:[/\\_.-]|$)")
        private = name in private_labels or any(component.search(raw) for raw in private_values)
        names.append(_template_value(f"SERVED_MODEL_NAME_{index}") if private else name)
    return tuple(names)


class _LaunchAccounting(TypedDict):
    applied: list[str]
    neutral_operational: list[str]
    unmodeled_or_unsupported: list[str]


class _LaunchState(TypedDict):
    model_arg: str
    quantization_flag: str
    kv_cache_dtype: str
    indexer_kv_dtype: str
    launch_flags: list[LaunchFlag]
    tp: int
    dp: int
    pp: int
    ep_enabled: bool
    dcp: int
    pcp: int
    nnodes: int
    node_rank: int
    has_parallel_flags: bool
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    block_size: int
    gpu_memory_utilization: float
    enforce_eager: bool
    use_replayssm: bool
    enable_ep_weight_filter: bool
    enable_prefix_caching: bool
    safetensors_load_strategy: str
    mm_processor_cache_gb: Slot[int]
    explicit_deployment_mode: str
    compilation_config: JsonObject
    speculative_config: JsonObject
    additional_config: JsonObject
    kv_transfer_config: JsonObject
    routing: JsonObject
    flag_accounting: _LaunchAccounting
    enable_chunked_prefill: NotRequired[bool]
    async_scheduling: NotRequired[bool]
    enable_dbo: NotRequired[bool]
    enable_eplb: NotRequired[bool]
    enable_force_eplb: NotRequired[bool]


def _parse_vllm_tokens(
    tokens: list[str], state: _LaunchState, origins: dict[str, str], private_labels: tuple[str, ...],
) -> None:
    """[Cohesive-Pipeline] Consume launch tokens while recording flag provenance and public replay arguments."""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "serve" and idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
            state["model_arg"] = tokens[idx + 1]
            origins["model_ref"] = "launch_script"
            idx += 2
            continue
        if "=" in tok and tok.startswith("-"):
            flag, nxt, step = (*tok.split("=", 1), 1)
        else:
            flag, nxt, step = tok, (tokens[idx + 1] if idx + 1 < len(tokens) else ""), 2

        accounting = state["flag_accounting"]
        if _TEMPLATE_VAR.fullmatch(nxt) and flag not in {"--model", "-m", "--served-model-name"}:
            state["launch_flags"].append(_public_launch_flag(flag, (nxt,), supported=True))
            accounting["applied"].append(flag)
            if flag in _ROUTING_FLAGS:
                state["routing"][flag] = nxt
            idx += step
            continue
        dotted_handled = False
        for prefix, cfg_key in _DOTTED_CONFIG_PREFIXES:
            if flag.startswith(prefix):
                sub_key = flag[len(prefix):]
                parsed = _parse_dotted_scalar(nxt)
                _set_nested_config(state[cfg_key], sub_key, parsed)
                origins[cfg_key] = "launch_script"
                accounting["applied"].append(flag)
                state["launch_flags"].append(_public_launch_flag(flag, (nxt,), supported=True))
                dotted_handled = True
                break
        if dotted_handled:
            idx += step
            continue

        if flag in {"--model", "-m"}:
            state["model_arg"] = nxt
            origins["model_ref"] = "launch_script"
        elif flag == "--config":
            accounting["applied"].append(flag)
            state["launch_flags"].append(LaunchFlag(flag, disposition="changed"))
            idx += 1
            continue
        elif flag in {"-tp", "--tensor-parallel-size"}:
            state["tp"] = _parse_positive_int(flag, nxt)
            state["has_parallel_flags"] = True
            origins["parallel.tp"] = "launch_script"
        elif flag in {"-dp", "--data-parallel-size"}:
            state["dp"] = _parse_positive_int(flag, nxt)
            state["has_parallel_flags"] = True
            origins["parallel.dp"] = "launch_script"
        elif flag in {"-pp", "--pipeline-parallel-size"}:
            state["pp"] = _parse_positive_int(flag, nxt)
            state["has_parallel_flags"] = True
            origins["parallel.pp"] = "launch_script"
        elif flag in {"-dcp", "--dcp-size", "--cp-size", "--decode-context-parallel-size"}:
            state["dcp"] = _parse_positive_int(flag, nxt)
            state["has_parallel_flags"] = True
            origins["parallel.cp"] = "launch_script"
        elif flag in {"-pcp", "--pcp-size", "--prefill-context-parallel-size"}:
            state["pcp"] = _parse_positive_int(flag, nxt)
            state["has_parallel_flags"] = True
            origins["parallel.pcp"] = "launch_script"
        elif flag == "--nnodes":
            state["nnodes"] = _parse_positive_int(flag, nxt)
            origins["runtime_limits.nnodes"] = "launch_script"
        elif flag == "--node-rank":
            state["node_rank"] = max(0, _safe_int(nxt, 0))
        elif flag in {"-ep", "--enable-expert-parallel"}:
            state["ep_enabled"] = (nxt.strip().lower() not in _FALSE_ENV_TOKENS) if "=" in tok else True
            step = 1
            state["has_parallel_flags"] = True
            origins["parallel.ep"] = "launch_script"
        elif flag == "--no-enable-expert-parallel":
            state["ep_enabled"], step = False, 1
            state["has_parallel_flags"] = True
            origins["parallel.ep"] = "launch_script"
        elif flag == "--enforce-eager":
            state["enforce_eager"], step = True, 1
            origins["enforce_eager"] = "launch_script"
        elif flag == "--use-replayssm":
            state["use_replayssm"], step = True, 1
            origins["use_replayssm"] = "launch_script"
        elif flag == "--enable-ep-weight-filter":
            state["enable_ep_weight_filter"], step = True, 1
        elif flag.removeprefix("--").removeprefix("no-") in _BOOLEAN_SERVING_FLAGS:
            key = _BOOLEAN_SERVING_FLAGS[flag.removeprefix("--").removeprefix("no-")]
            state[key] = not flag.startswith("--no-") and (
                "=" not in tok or nxt.strip().lower() not in _FALSE_ENV_TOKENS
            )
            origins[key] = "launch_script"
            step = 1
        elif flag == "--max-model-len":
            state["max_model_len"] = _parse_human_int(nxt, 0)
            if state["max_model_len"] <= 0:
                raise ModelingError("launch_ingress_invalid_max_model_len")
            origins["runtime_limits.max_model_len"] = "launch_script"
        elif flag == "--max-num-seqs":
            state["max_num_seqs"] = _parse_positive_int(flag, nxt)
            origins["runtime_limits.max_num_seqs"] = "launch_script"
        elif flag == "--max-num-batched-tokens":
            state["max_num_batched_tokens"] = _parse_human_int(nxt, 0)
            if state["max_num_batched_tokens"] < 1:
                raise ModelingError("launch_ingress_invalid_max_num_batched_tokens")
            origins["runtime_limits.max_num_batched_tokens"] = "launch_script"
        elif flag == "--block-size":
            state["block_size"] = _parse_positive_int(flag, nxt)
            origins["runtime_limits.block_size"] = "launch_script"
        elif flag == "--gpu-memory-utilization":
            state["gpu_memory_utilization"] = _safe_float(nxt, 0.0)
            if not 0 < state["gpu_memory_utilization"] <= 1:
                raise ModelingError("launch_ingress_invalid_gpu_memory_utilization")
            origins["runtime_limits.gpu_memory_utilization"] = "launch_script"
        elif flag in {"-q", "--quantization", "--quant"}:
            state["quantization_flag"] = nxt
            origins["quantization"] = "launch_script"
        elif flag in {"--kv-cache-dtype", "--cache-dtype"}:
            state["kv_cache_dtype"] = normalize_kv_cache_dtype(nxt)
            origins["kv_cache_dtype"] = "launch_script"
        elif flag == "--indexer-kv-dtype":
            state["indexer_kv_dtype"] = normalize_kv_cache_dtype(nxt)
        elif flag == "--spec-method":
            state["speculative_config"]["method"] = nxt
        elif flag == "--safetensors-load-strategy":
            state["safetensors_load_strategy"] = nxt
        elif flag == "--mm-processor-cache-gb":
            state["mm_processor_cache_gb"] = Slot.of(_safe_int(nxt, 0))
        elif flag == "--deployment-mode":
            state["explicit_deployment_mode"] = str(nxt).strip().lower()
            origins["deployment_mode"] = "launch_script"
        elif flag == "--compilation-config":
            state["compilation_config"].update(_parse_json_object(flag, nxt))
            origins["compilation_config"] = "launch_script"
        elif flag == "--speculative-config":
            state["speculative_config"].update(_parse_json_object(flag, nxt))
            origins["speculative_config"] = "launch_script"
        elif flag == "--additional-config":
            state["additional_config"].update(_parse_json_object(flag, nxt))
            origins["additional_config"] = "launch_script"
        elif flag == "--kv-transfer-config":
            state["kv_transfer_config"].update(_parse_json_object(flag, nxt))
            origins["kv_transfer_config"] = "launch_script"
        elif flag in _ROUTING_FLAGS:
            state["routing"][flag] = True if flag == "--headless" else nxt
            if flag == "--headless":
                step = 1
        elif flag in _OPERATIONAL_FLAGS:
            accounting["neutral_operational"].append(flag)
            if flag.startswith(("--disable-", "--enable-", "--trust-")):
                step = 1
            elif flag == "--served-model-name" and "=" not in tok:
                end = idx + 1
                while end < len(tokens) and not tokens[end].startswith("-"):
                    end += 1
                step = end - idx
            values = (nxt,) if "=" in tok else tuple(tokens[idx + 1:idx + step])
            if flag == "--served-model-name":
                values = _public_served_names(values, private_labels, tokens)
            state["launch_flags"].append(_public_launch_flag(flag, values, supported=True))
            idx += step
            continue
        else:
            argument = _public_launch_flag(flag, (), supported=False)
            state["launch_flags"].append(argument)
            accounting["unmodeled_or_unsupported"].append(argument.name)
            idx += step if flag.startswith("-") and nxt and not nxt.startswith("-") else 1
            continue
        accounting["applied"].append(flag)
        if flag not in {"--model", "-m"}:
            values = (nxt,) if "=" in tok else tuple(tokens[idx + 1:idx + step])
            state["launch_flags"].append(_public_launch_flag(flag, values, supported=True))
        idx += step


def _argv_tokens(document: JsonValue) -> list[str]:
    if isinstance(document, dict) and document.keys() != {"argv"}:
        raise ModelingError("launch_ingress_argv_object_requires_argv_only")
    argv = document["argv"] if isinstance(document, dict) else document
    if not isinstance(argv, list) or not argv:
        raise ModelingError("launch_ingress_argv_requires_strings")
    if len(argv) > MAX_TOKENS:
        raise ModelingError("launch_ingress_tokens_exceeded")
    tokens: list[str] = []
    for token in argv:
        if not isinstance(token, str) or "\x00" in token:
            raise ModelingError("launch_ingress_argv_requires_strings")
        tokens.append(token)
    return tokens


def _yaml_launch_tokens(raw_text: str, *, model_required: bool = True) -> list[str]:
    try:
        depth = 0
        for index, event in enumerate(yaml.parse(raw_text), 1):
            if index > MAX_TOKENS:
                raise ModelingError("launch_ingress_tokens_exceeded")
            if isinstance(event, yaml.events.AliasEvent) or (
                isinstance(event, (yaml.events.ScalarEvent, yaml.events.MappingStartEvent, yaml.events.SequenceStartEvent))
                and event.anchor
            ):
                raise ModelingError("launch_ingress_yaml_alias_invalid")
            if isinstance(event, (yaml.events.MappingStartEvent, yaml.events.SequenceStartEvent)):
                depth += 1
                if depth > MAX_JSON_DEPTH:
                    raise ModelingError("launch_ingress_json_depth_exceeded")
            elif isinstance(event, (yaml.events.MappingEndEvent, yaml.events.SequenceEndEvent)):
                depth -= 1
        document = normalize_json(yaml.safe_load(raw_text))
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        if isinstance(exc, ModelingError):
            raise
        raise ModelingError("launch_ingress_yaml_invalid") from None
    if model_required and isinstance(document, list):
        return _argv_tokens(document)
    if not isinstance(document, dict):
        raise ModelingError("launch_ingress_yaml_object_required")
    if model_required and "argv" in document:
        return _argv_tokens(document)
    _check_json_shape(document)
    model = next((document.pop(key) for key in ("model", "model_ref", "model-ref") if key in document), "")
    if model_required and (not isinstance(model, str) or not model):
        raise ModelingError("launch_ingress_model_required")
    result = ["serve", model] if isinstance(model, str) and model else []
    for key, value in document.items():
        flag = key.replace("_", "-")
        if not re.fullmatch(r"[a-z][a-z0-9-]*", flag):
            raise ModelingError("launch_ingress_config_key_invalid")
        if isinstance(value, bool):
            result.append(f"--{flag}" if value else f"--no-{flag}")
        elif not is_wire_null(value):
            result.append(f"--{flag}=" + (value if isinstance(value, str) else encode_json(value, compact=False, ensure_ascii=True)))
    if any(_SHELL_DYNAMIC_RE.search(token) for token in result):
        raise ModelingError("launch_ingress_unresolved_shell_expansion")
    return result


def _shell_heredocs(raw_text: str) -> tuple[str, dict[str, str]]:
    lines = iter(raw_text.splitlines(keepends=True))
    script: list[str] = []
    configs: dict[str, str] = {}
    for line in lines:
        match = _HEREDOC_RE.fullmatch(line.rstrip("\r\n"))
        if match is None:
            script.append(line)
            continue
        body: list[str] = []
        for content in lines:
            if match["tabs"]:
                content = content.lstrip("\t")
            if content.rstrip("\r\n") == match["end"]:
                break
            body.append(content)
        else:
            raise ModelingError("launch_ingress_unterminated_heredoc")
        command_text: str = match.group("command")
        command = command_text.split()
        if command == ["bash"] or command == ["sh"]:
            script.extend(body)
            script.append("\n")
        elif command[:2] == ["cat", ">"] and len(command) == 3:
            configs[command[2].strip("'\"")] = "".join(body)
        else:
            raise ModelingError("launch_ingress_unsupported_shell_control_flow")
    return "".join(script), configs


def _unwrap_launch(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    env: dict[str, str] = {}
    if tokens[:2] == ["ray", "job"] and tokens[2:3] == ["submit"]:
        return (tokens[tokens.index("--") + 1:] if "--" in tokens else []), env
    if tokens[:2] != ["docker", "run"]:
        return tokens, env
    values = {"-e", "--env", "-v", "--volume", "-p", "--publish", "--name", "--net",
              "--network", "--device", "--ipc", "--shm-size", "--workdir", "-w", "--entrypoint",
              "--cap-add", "--security-opt", "--group-add", "--user", "-u", "--hostname"}
    switches = {"--rm", "--privileged", "--init", "-i", "-t", "-d", "-it", "-dit", "--tty", "--detach"}
    pos = 2
    while pos < len(tokens) and tokens[pos].startswith("-"):
        name, sep, value = tokens[pos].partition("=")
        pos += 1
        if name in values and not sep:
            if pos == len(tokens):
                raise ModelingError("launch_ingress_wrapper_option_value_required")
            value, pos = tokens[pos], pos + 1
        elif name not in values | switches:
            raise ModelingError("launch_ingress_wrapper_option_unsupported")
        if name == "--entrypoint":
            raise ModelingError("launch_ingress_wrapper_entrypoint_unsupported")
        if name in {"-e", "--env"}:
            key, assigned, env_value = value.partition("=")
            if not assigned:
                raise ModelingError("launch_ingress_unresolved_shell_expansion")
            env[key] = env_value
    return tokens[pos + 1:], env


def _server_flags(tokens: list[str]) -> list[str]:
    if tokens[:2] == ["vllm", "serve"]:
        return tokens[1:]
    if tokens[:1] == ["serve"]:
        return tokens
    if tokens and tokens[0] in {"python", "python3"} and tokens[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]:
        return tokens[3:]
    return []


def _launch_commands(raw_text: str) -> tuple[tuple[list[str], dict[str, str]], ...]:
    if "{{" in raw_text or "{%" in raw_text:
        raise ModelingError("launch_ingress_unresolved_template")
    source = raw_text.lstrip()
    if source.startswith(("[", "{")):
        try:
            document = parse_json(source)
        except RecursionError:
            raise ModelingError("launch_ingress_json_depth_exceeded") from None
        except ValueError:
            raise ModelingError("launch_ingress_json_invalid:argv") from None
        tokens, env = _unwrap_launch(_argv_tokens(document))
        return ((flags, env),) if (flags := _server_flags(tokens)) else ()
    if source.startswith(("- ", "---\n")) or (
        _YAML_LAUNCH_RE.search(source) and ":" in source.splitlines()[0]
    ):
        tokens, env = _unwrap_launch(_yaml_launch_tokens(raw_text))
        return ((flags, env),) if (flags := _server_flags(tokens)) else ()
    script, configs = _shell_heredocs(raw_text)
    script, shell_vars = _template_shell_vars(script)
    exported: dict[str, str] = {}
    launches = []
    count = 0
    for command in _split_shell_commands(script):
        unresolved: list[str] = []
        tokens = _expand_command_tokens(command, shell_vars, unresolved)
        count += len(tokens)
        if count > MAX_TOKENS:
            raise ModelingError("launch_ingress_tokens_exceeded")
        if unresolved:
            raise ModelingError("launch_ingress_unresolved_shell_expansion")
        pos = 1 if tokens and tokens[0] == "export" else 0
        assignments = {}
        while pos < len(tokens) and (assignment := _ENV_ASSIGN_RE.fullmatch(tokens[pos])):
            key, value = assignment.groups()
            assignments[key] = value
            pos += 1
        if pos == len(tokens):
            shell_vars.update(assignments)
            if tokens and tokens[0] == "export":
                exported.update(assignments)
            continue
        command_tokens, container_env = _unwrap_launch(tokens[pos:])
        if not (flags := _server_flags(command_tokens)):
            continue
        if "--config" in flags:
            index = flags.index("--config")
            config_key = flags[index + 1] if index + 1 < len(flags) else ""
            if config_key not in configs:
                raise ModelingError("launch_ingress_config_reference_unresolved")
            flags = _yaml_launch_tokens(configs[config_key], model_required=False) + [
                *flags[:index], "--config", *flags[index + 2:],
            ]
        launches.append((flags, {**exported, **assignments, **container_env}))
    return tuple(launches)


def _detect_explicit_deployment_mode(state: _LaunchState) -> Slot[str]:
    """Resolve explicit deployment and connector role declarations together."""
    explicit = state["explicit_deployment_mode"]
    if explicit and explicit not in DEPLOYMENT_MODES:
        raise ModelingError("launch_ingress_deployment_mode_invalid")
    kv_xfer = state["kv_transfer_config"]
    connector = str(kv_xfer.get("kv_connector") or "").strip().lower()
    kv_role = str(kv_xfer.get("kv_role") or "").strip().lower()
    declared_role = None if connector in _NON_PD_KV_CONNECTORS else _KV_ROLE_TO_DEPLOYMENT_MODE.get(kv_role)
    if explicit and declared_role and explicit != declared_role:
        raise ModelingError("launch_ingress_deployment_mode_conflict")
    label = explicit or declared_role
    return Slot.of(label) if label else EMPTY_SLOT


def _is_integer_quant(weight_fmt: str) -> bool:
    return any(tok in str(weight_fmt or "").upper() for tok in _INTEGER_WEIGHT_TOKENS)


def _is_mxfp_or_fp8(weight_fmt: str) -> bool:
    return any(tok in str(weight_fmt or "").upper() for tok in _A5_MXFP_TOKENS)


def _extract_declared_hccl_mode(facts: Mapping[str, JsonValue]) -> str | int | None:
    top_keys = ("hccl_op_expansion_mode", "hcclOpExpansionMode")
    env_keys = ("HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode", "hcclOpExpansionMode")
    for env_key in ("", "va_env", "env_vars", "runtime_env", "hccl_comm_config"):
        target = facts if not env_key else facts.get(env_key)
        match target:
            case Mapping() as mapping:
                for key in top_keys if not env_key else env_keys:
                    match mapping.get(key):
                        case bool():
                            continue
                        case str() | int() as raw if str(raw).strip():
                            return raw
    return None


def _target_hccl_mode(hw_fam: str, tuned_facts: Mapping[str, JsonValue]) -> str:
    raw = _extract_declared_hccl_mode(tuned_facts)
    declared = ""
    if raw is not None and str(raw).strip().upper() not in {"", "UNSPECIFIED", "0"}:
        if hw_fam in {"a2", "a3", "a5"}:
            declared, _forced = decode_hccl_expansion_mode(raw, hw_fam)
        else:
            declared = str(raw).strip().upper()
    if hw_fam == "a5":
        return declared if declared in _A5_VALID_HCCL_MODES else _A5_DEFAULT_HCCL_MODE
    if hw_fam in {"a3", "a2"}:
        return _A23_DEFAULT_HCCL_MODE
    return declared


def _make_issue(
    issue_id: str, severity: str, title: str, current: str, recommended: str, impact: str,
) -> JsonObject:
    return {
        "issue_id": issue_id,
        "severity": severity,
        "title": title,
        "current": current,
        "recommended": recommended,
        "impact": impact,
    }


def _unfreeze_nested(value: StackValue) -> JsonValue:
    if isinstance(value, tuple):
        pairs: list[tuple[str, JsonValue]] = []
        for item in value:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
                break
            pairs.append((item[0], _unfreeze_nested(item[1])))
        if pairs and len(pairs) == len(value):
            return dict(pairs)
        return [_unfreeze_nested(item) for item in value]
    return project_json(value)


def _record(value: JsonValue, name: str) -> JsonObject:
    return {} if not value or is_wire_null(value) else wire_mapping(value, name)


def _text_record(value: JsonValue, name: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, item in _record(value, name).items():
        if not isinstance(item, str):
            raise ModelingError(f"launch_record_text_required:{name}:{key}")
        result[key] = item
    return result


def _int_array(value: JsonValue, name: str) -> tuple[int, ...]:
    normalized = project_json(value)
    if not isinstance(normalized, list):
        raise ModelingError(name)
    result: list[int] = []
    for item in normalized:
        if type(item) is not int:
            raise ModelingError(name)
        result.append(item)
    return tuple(result)


def _string_array(value: JsonValue, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ModelingError(name)
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ModelingError(name)
        result.append(item)
    return tuple(result)


def parse_pp_layer_partition(raw: str, *, pipeline_size: int) -> tuple[int, ...]:
    """Parse the vLLM stage widths before model-specific layer validation."""
    pieces = tuple(part.strip() for part in raw.split(","))
    if len(pieces) != pipeline_size or any(not part.isdecimal() for part in pieces):
        raise ModelingError(f"pp_layer_partition_mismatch:pp={pipeline_size}")
    return tuple(map(int, pieces))


_NATIVE_CAPTURE_MODES: dict[str, CaptureModes] = {
    "NONE": (("prefill", "eager"), ("decode", "eager")),
    "FULL_DECODE_ONLY": DEFAULT_CAPTURE,
    "FULL": (("prefill", "full"), ("decode", "full")),
    "PIECEWISE": (("prefill", "piecewise"), ("decode", "piecewise")),
    "FULL_AND_PIECEWISE": (("prefill", "piecewise"), ("decode", "full")),
}


def encode_capture_policy(policy: CaptureBoundaryPolicy, *, role: str = "colocated") -> JsonObject:
    modes = dict(capture_modes(policy))
    if set(modes) != {"prefill", "decode"}:
        raise ModelingError("launch_capture_phase_unsupported")
    if role in {"pd_prefill", "pd_decode"}:
        active = modes["prefill" if role == "pd_prefill" else "decode"]
        native = {"eager": "NONE", "full": "FULL", "piecewise": "PIECEWISE"}.get(active)
        if role == "pd_decode" and active == "full":
            native = "FULL_DECODE_ONLY"
    else:
        native = next((name for name, phases in _NATIVE_CAPTURE_MODES.items() if dict(phases) == modes), None)
    if native is None:
        raise ModelingError("launch_capture_mode_unrepresentable")
    sizes: set[tuple[int, ...]] = set()
    for bucket in policy.bucket_sets:
        if (role == "pd_prefill" and bucket.domain != "prefill_tokens") or (
            role == "pd_decode" and bucket.domain == "prefill_tokens"
        ):
            continue
        if (bucket.shape_signature_buckets or bucket.domain not in {"prefill_tokens", "decode_requests", "verify_slots"}
                or bucket.verify_stride < 1 or any(size <= 0 for size in bucket.buckets)):
            raise ModelingError("launch_capture_bucket_unrepresentable")
        sizes.add(tuple(size * bucket.verify_stride if bucket.units == "requests" else size for size in bucket.buckets))
    if len(sizes) > 1 or (native == "NONE" and sizes):
        raise ModelingError("launch_capture_bucket_unrepresentable")
    config: JsonObject = {"cudagraph_mode": native}
    if sizes:
        config["cudagraph_capture_sizes"] = list(sizes.pop())
    return config


def decode_capture_policy(
    config: Mapping[str, JsonValue], *, verify_stride: int = 1, enforce_eager: bool = False,
    role: str = "colocated", verify_slots: bool = False,
) -> CaptureBoundaryPolicy:
    native = "NONE" if enforce_eager else str(config.get("cudagraph_mode", "FULL_DECODE_ONLY")).upper()
    modes = _NATIVE_CAPTURE_MODES.get(native)
    if modes is None or verify_stride < 1:
        raise ModelingError("launch_capture_mode_invalid")
    if role in {"pd_prefill", "pd_decode"}:
        active_phase = role.removeprefix("pd_")
        modes = tuple((phase, mode if phase == active_phase else "eager") for phase, mode in modes)
    raw = _int_array(config.get("cudagraph_capture_sizes", []), "launch_capture_sizes_invalid")
    if any(size < 1 for size in raw):
        raise ModelingError("launch_capture_sizes_invalid")
    buckets: list[CaptureBucketSet] = []
    for phase, mode in modes:
        if mode == "eager" or not raw:
            continue
        if phase == "prefill":
            buckets.append(CaptureBucketSet("prefill_tokens", "tokens", tuple(raw)))
        else:
            if any(size % verify_stride for size in raw):
                raise ModelingError("launch_capture_verify_stride_mismatch")
            buckets.append(CaptureBucketSet("verify_slots", "verify_slots", tuple(raw), verify_stride=verify_stride)
                           if verify_slots else CaptureBucketSet(
                               "decode_requests", "requests", tuple(size // verify_stride for size in raw),
                               verify_stride=verify_stride,
                           ))
    return CaptureBoundaryPolicy(mode_by_phase=modes, bucket_sets=tuple(buckets), max_concurrent_graphs=6)


def parse_runtime_env_semantics(
    env: Mapping[str, str], *, soc_arch: str, pipeline_size: int = 1,
    stack_id: str = VLLM_ASCEND_STACK_ID, cann_version: str = "9.3",
) -> RuntimeEnvSemantics:
    """Decode the physics-affecting subset of launch environment assignments."""
    a5 = normalize_hw_family(soc_arch) == "a5"
    raw_mode = env.get("HCCL_OP_EXPANSION_MODE") or env.get("hcclOpExpansionMode")
    explicit = bool(raw_mode and raw_mode.strip().upper() not in {"UNSPECIFIED", "0"})
    allowed_modes: frozenset[HcclOpExpansionMode] = frozenset({"AIV", "AI_CPU", "HOST", "SDMA", "CCU_MS", "CCU_SCHED"})
    if explicit and raw_mode is not None:
        try:
            mode, _forced = decode_hccl_expansion_mode(raw_mode, soc_arch)
        except ModelingError as exc:
            raise ModelingError(f"hccl_expansion_mode_unsupported:{soc_arch}:{raw_mode}") from exc
    else:
        mode = "CCU_SCHED" if a5 else "AIV"
    if mode not in allowed_modes or (mode.startswith("CCU") and not a5):
        raise ModelingError(f"hccl_expansion_mode_unsupported:{soc_arch}:{mode}")

    def positive_int(key: str) -> Slot[int]:
        raw = env.get(key)
        if raw is None:
            return EMPTY_SLOT
        value = int(raw)
        if value <= 0:
            raise ModelingError(f"runtime_env_integer_must_be_positive:{key}:{raw}")
        return Slot.of(value)

    task_queue: Literal[0, 1, 2]
    match int(env.get("TASK_QUEUE_ENABLE", "2")):
        case 0 | 1 | 2 as level:
            task_queue = level
        case level:
            raise ModelingError(f"task_queue_level_invalid:{level}")
    roce = env.get("HCCL_INTRA_ROCE_ENABLE", "0") == "1"
    pcie = env.get("HCCL_INTRA_PCIE_ENABLE", "0") == "1"
    if (a5 and (roce or pcie)) or (roce and pcie):
        raise ModelingError(f"hccl_intra_fabric_override_unsupported:{soc_arch}")
    allocator = dict(
        (key.strip(), value.strip())
        for item in env.get("PYTORCH_NPU_ALLOC_CONF", "").split(",")
        if (pair := item.partition(":"))[1]
        for key, _, value in (pair,)
    )
    partition = env.get("VLLM_PP_LAYER_PARTITION")
    overrides = tuple(sorted(
        (collective.strip().lower(), algorithm.strip().lower())
        for item in env.get("HCCL_ALGO", "").split(",")
        if (pair := item.partition(":"))[1]
        for collective, _, algorithm in (pair,)
    ))
    return RuntimeEnvSemantics(
        cann_version=parse_cann_version(env.get("CANN_VERSION", cann_version)),
        hccl_op_expansion_mode=stack_label(mode, allowed_modes, "HCCL_OP_EXPANSION_MODE"),
        hccl_op_expansion_origin="env_explicit" if explicit else "arch_default",
        hccl_buffsize_mib=positive_int("HCCL_BUFFSIZE").value_or(DEFAULT_HCCL_BUFFSIZE_MIB),
        hccl_buffsize_ep_mib=positive_int("HCCL_BUFFSIZE_EP"),
        hccl_intra_roce_enable=roce,
        hccl_intra_pcie_enable=pcie,
        hccl_algo_entries=tuple(HcclAlgoOverride(ResourceKey(key), ResourceKey(value)) for key, value in overrides),
        task_queue_level=task_queue,
        allocator_conf=AllocatorConfSemantics(
            expandable_segments=allocator.get("expandable_segments", "true").lower() == "true",
            max_split_size_mb=Slot.of(int(allocator["max_split_size_mb"])) if "max_split_size_mb" in allocator else Slot(),
            garbage_collection_threshold=Slot.of(float(allocator["garbage_collection_threshold"])) if "garbage_collection_threshold" in allocator else Slot(),
        ),
        pp_layer_partition=Slot.of(parse_pp_layer_partition(partition, pipeline_size=pipeline_size)) if partition is not None else Slot(),
    )


@dataclass(frozen=True, slots=True)
class _RoleLaunch:
    binding: AscendDeploymentBinding
    model_ref: str
    host: str
    port: int
    connector: str
    compilation: JsonObject


_SCRIPT_BY_ROLE = {"colocated": "launch_colocated.sh", "pd_prefill": "launch_prefill.sh", "pd_decode": "launch_decode.sh"}
_PORT_BY_ROLE = {"colocated": 8000, "pd_prefill": 8001, "pd_decode": 8002}


def _bundle_roles(plan: LaunchPlan, binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...]) -> tuple[_RoleLaunch, ...]:
    bindings = binding if isinstance(binding, tuple) else (binding,)
    roles = tuple(item.role for item in bindings)
    if roles not in {("colocated",), ("pd_prefill", "pd_decode")}:
        raise ModelingError("launch_bundle_requires_colocated_or_ordered_pd_bindings")
    plan_digest = (
        plan.get("resolved_deployment_sha256") if isinstance(plan, Mapping) else plan.resolved_deployment_sha256
    )
    digest = bindings[0].binding_sha256 if len(bindings) == 1 else canonical_sha256(
        tuple(item.binding_sha256 for item in bindings),
    )
    if plan_digest and plan_digest != digest:
        raise ModelingError("launch_bundle_plan_binding_mismatch")
    launches = []
    for item in bindings:
        if not isinstance(item, AscendDeploymentBinding) or item.stack_id != STACK_ID:
            raise ModelingError("launch_bundle_invalid_binding")
        if item.binding_sha256 != canonical_sha256(replace(item, binding_sha256="")):
            raise ModelingError("launch_bundle_binding_digest_mismatch")
        if item.max_model_len < 1 or not 0 <= item.port <= 65535:
            raise ModelingError("launch_bundle_invalid_limits")
        pd = item.role != "colocated"
        connector = item.kv_connector or (DEFAULT_PD_KV_CONNECTOR if pd else "")
        if pd and (connector not in _PD_CONNECTORS or item.kv_transfer_protocol not in {
            KvTransferProtocol.HCCS_DIRECT, KvTransferProtocol.ROCE_RDMA,
        } or item.proxy_router_affinity != "round_robin"):
            raise ModelingError("launch_bundle_invalid_pd_routing")
        if not pd and (connector or item.kv_transfer_protocol != KvTransferProtocol.NONE):
            raise ModelingError("launch_bundle_unexpected_kv_transfer")
        axes = dict(item.mesh_axis_sizes)
        parallel = ParallelSpec(tp=axes.get("tp", 1), dp=axes.get("dp", 1), pp=axes.get("pp", 1),
                                ep=axes.get("ep", 1), cp=Slot.of(axes.get("dcp", 1)), pcp=axes.get("pcp", 1))
        if len(set(item.ordered_ranks)) != parallel.world_size or len(item.ordered_ranks) != parallel.world_size:
            raise ModelingError("launch_bundle_invalid_rank_order")
        policy = CaptureBoundaryPolicy(mode_by_phase=item.capture_mode_by_phase, bucket_sets=tuple(
            CaptureBucketSet(domain.domain, domain.units, domain.buckets,
                             tuple(ShapeSignatureBucket(tuple(ShapeDimExtent(AxisName(axis), size) for axis, size in shape))
                                   for shape in domain.shape_signature_buckets),
                             verify_stride=domain.verify_stride) for domain in item.capture_domains
        ))
        compilation = encode_capture_policy(policy, role=item.role)
        phase = "prefill" if item.role == "pd_prefill" else "decode"
        stride = item.verify_stride
        if (phase, "full") in item.capture_mode_by_phase and phase == "decode" and (
            item.operating_batch_size * stride not in _int_array(compilation.get("cudagraph_capture_sizes", []), "launch_capture_sizes_invalid")
        ):
            raise ModelingError("launch_bundle_operating_batch_uncovered")
        hw = item.hw_arch.lower()
        kv = _binding_kv_flag(item)
        if hw not in {"a2", "a3", "a5"} or validate_vllm_ascend_quant_isa(item.weight_format, hw, kv_cache_dtype=kv):
            raise ModelingError("launch_bundle_quant_isa_incompatible")
        allowed_bundle_modes = _A5_VALID_HCCL_MODES if hw == "a5" else _A23_VALID_HCCL_MODES
        if (
            len(item.hccl_expansion_by_comm) != 1
            or item.hccl_expansion_by_comm[0][0] != "process"
            or item.hccl_expansion_by_comm[0][1] not in allowed_bundle_modes
        ):
            raise ModelingError("launch_bundle_hccl_mode_unrepresentable")
        launches.append(_RoleLaunch(item, item.checkpoint_ref or "/weights/<CHECKPOINT>",
                                    item.host or (f"<{phase.upper()}_HOST>" if pd else "0.0.0.0"),
                                    item.port or _PORT_BY_ROLE[item.role], connector, compilation))
    if len(launches) == 2:
        prefill, decode = launches
        if (prefill.connector != decode.connector or
                prefill.binding.kv_transfer_protocol != decode.binding.kv_transfer_protocol or
                (prefill.host, prefill.port) == (decode.host, decode.port)):
            raise ModelingError("launch_bundle_pd_roles_incompatible")
    return tuple(launches)


def _binding_kv_flag(binding: AscendDeploymentBinding) -> str:
    tag = binding.kv_quant_format_id.strip().lower()
    aliases = {"bf16": "auto", "auto": "auto", "fp16": "auto", "int8": "int8", "c8": "int8",
               "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "float8_e4m3fn": "fp8_e4m3",
               "fp8_kv": "fp8_e4m3", "mxfp8": "mxfp8"}
    if tag not in aliases:
        raise ModelingError("launch_bundle_kv_dtype_unrepresentable")
    return aliases[tag]


def _binding_speculative_config(binding: AscendDeploymentBinding) -> dict[str, str | int]:
    if binding.speculative_tokens == 0:
        return {}
    config: dict[str, str | int] = {
        "method": binding.speculative_method, "num_speculative_tokens": binding.speculative_tokens,
    }
    if binding.draft_checkpoint_ref:
        config["model"] = binding.draft_checkpoint_ref
    return config


def _visible_devices(runtime: Mapping[str, JsonValue]) -> Slot[str]:
    devices = runtime.get("visible_devices", runtime.get("ascend_rt_visible_devices", JsonNull.NULL))
    if is_wire_null(devices):
        return EMPTY_SLOT
    if isinstance(devices, (tuple, list)):
        devices = ",".join(map(str, devices))
    if not isinstance(devices, str) or any(
        not item.isascii() or not item.isdecimal() for item in devices.split(",")
    ):
        raise ModelingError("launch_visible_devices_invalid")
    return Slot.of(devices)


def _proxy_args(prefill: _RoleLaunch, decode: _RoleLaunch) -> dict[str, str]:
    return {"--host": "0.0.0.0", "--port": "8000", "--prefiller-hosts": _bundle_host_arg(prefill.host, "pd_prefill"),
            "--prefiller-ports": str(prefill.port), "--decoder-hosts": _bundle_host_arg(decode.host, "pd_decode"),
            "--decoder-ports": str(decode.port)}


def _decode_proxy(script: str) -> dict[str, str]:
    raw, _ = _bounded_source(script)
    script, variables = _template_shell_vars(raw)
    commands = _split_shell_commands(script)
    if len(commands) != 1:
        raise ModelingError("launch_bundle_proxy_command_count")
    unresolved: list[str] = []
    tokens = _expand_command_tokens(commands[0], variables, unresolved)
    if unresolved or len(tokens) > MAX_TOKENS or tokens[:2] != ["python3", _PROXY_ENTRYPOINT] or len(tokens[2:]) % 2:
        raise ModelingError("launch_bundle_proxy_command_invalid")
    flags = dict(zip(tokens[2::2], tokens[3::2], strict=True))
    if len(flags) * 2 != len(tokens) - 2:
        raise ModelingError("launch_bundle_proxy_duplicate_flag")
    return flags


class VllmAscendLaunchCodec:
    """Static ``LaunchConfigCodec`` implementation for ``vllm-ascend``."""

    @staticmethod
    def supports_dynamic_moe_comm(stack_id: str) -> bool:
        return stack_id.strip().lower().replace("_", "-") == VLLM_ASCEND_STACK_ID

    def emit_launch_bundle(
        self, plan: LaunchPlan, binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
        *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME,
    ) -> dict[str, str]:
        launches = _bundle_roles(plan, binding)
        scripts = {}
        for launch in launches:
            item = launch.binding
            facts: JsonObject = {**dict(item.mesh_axis_sizes), "model_ref": _bundle_model_arg(launch.model_ref), "role": item.role,
                     "hardware_sku": item.hw_arch, "weight_format": item.weight_format,
                     "kv_cache_dtype": _binding_kv_flag(item), "max_model_len": item.max_model_len,
                     "max_num_seqs": item.operating_batch_size, "compilation_config": launch.compilation,
                     "cudagraph_mode": launch.compilation["cudagraph_mode"], "kv_connector": launch.connector,
                     "enable_eplb": item.eplb, "enable_force_eplb": item.force_eplb,
                     "sequence_parallel": item.sequence_parallel, "spec_proposals": item.speculative_tokens,
                     "spec_method": item.speculative_method,
                     "resolved_speculative_config": project_json(_binding_speculative_config(item)),
                     "weight_nz_mode": 1 if item.hw_arch in {"A2", "A3"} and _is_integer_quant(item.weight_format) else 0}
            scripts[_SCRIPT_BY_ROLE[item.role]] = self.render_launch_config(facts, runtime_binding=Slot.of({
                "host": _bundle_host_arg(launch.host, item.role), "port": launch.port, "ordered_ranks": list(item.ordered_ranks),
                "visible_devices": _visible_devices_slot.value if (_visible_devices_slot := _visible_devices(runtime_by_role.get(item.role, {}))).present else JsonNull.NULL,
            }))
        if len(launches) == 2:
            routing = _proxy_args(*launches)
            guards = [_required_parameter(match[1], "the serving endpoint")
                      for value in routing.values() if (match := _TEMPLATE_VAR.fullmatch(value))]
            args = " ".join(f"{flag} {_render_shell_argument(value)}" for flag, value in routing.items())
            scripts["launch_proxy.sh"] = "\n".join(["#!/usr/bin/env bash", *guards, f"python3 {_PROXY_ENTRYPOINT} {args}", ""])
        self.verify_launch_bundle(scripts, plan, binding, runtime_by_role=runtime_by_role)
        return scripts

    def verify_launch_bundle(self, bundle: Mapping[str, str], plan: LaunchPlan,
                             binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
                             *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME) -> JsonObject:
        launches = _bundle_roles(plan, binding)
        names = {_SCRIPT_BY_ROLE[launch.binding.role] for launch in launches}
        if len(launches) == 2:
            names.add("launch_proxy.sh")
        if set(bundle) != names:
            raise ModelingError("launch_bundle_artifact_set_mismatch")
        for launch in launches:
            role = launch.binding.role
            self._verify_role_launch(
                bundle[_SCRIPT_BY_ROLE[role]], launch,
                visible_devices=_visible_devices(runtime_by_role.get(role, {})),
            )
        if len(launches) == 2 and _decode_proxy(bundle["launch_proxy.sh"]) != _proxy_args(*launches):
            raise ModelingError("launch_bundle_proxy_routing_mismatch")
        evidence = tuple(_launch_checkpoint(
            launch.model_ref, "ascend" if _is_integer_quant(launch.binding.weight_format) else "", inspect_inventory=True,
        )[0] for launch in launches)
        verified = all(item.weight_inventory_verified for item in evidence)
        template = not verified or any(
            _TEMPLATE_VAR.fullmatch(_bundle_model_arg(launch.model_ref))
            or _TEMPLATE_VAR.fullmatch(_bundle_host_arg(launch.host, launch.binding.role))
            for launch in launches
        )
        return {"launch_status": "template" if template else "verified", "checkpoint_verified": verified,
                "serving_execution": "unmeasured"}

    def _verify_role_launch(self, script: str, launch: _RoleLaunch, *, visible_devices: Slot[str] = EMPTY_SLOT) -> None:
        item = launch.binding
        launches = self._decode_launches(script, redact_routing=False, inspect_inventory=False)
        if len(launches) != 1:
            raise ModelingError("launch_ingress_multiple_launches")
        ingress = launches[0].ingress
        flags = {key: _unfreeze_nested(value) for key, value in ingress.raw_stack_flags}
        for key in ("additional_config", "kv_transfer_config", "speculative_config", "env_vars", "routing"):
            flags[key] = flags[key] or {}
        limits = dict(ingress.runtime_limits)
        env = _text_record(flags["env_vars"], "env_vars")
        extra = _record(flags["additional_config"], "additional_config")
        accounting = _record(flags["flag_accounting"], "flag_accounting")
        actual_parallel = {
            "tp": ingress.parallel.tp, "dp": ingress.parallel.dp, "ep": ingress.parallel.ep,
            "pp": ingress.parallel.pp, "pcp": ingress.parallel.pcp, "dcp": ingress.parallel.cp,
        }
        axes = dict(item.mesh_axis_sizes)
        quantized = item.weight_format.upper() not in _UNQUANTIZED_FORMATS
        nz = item.hw_arch in {"A2", "A3"} and _is_integer_quant(item.weight_format)
        expected_role = {"pd_prefill": "kv_producer", "pd_decode": "kv_consumer"}.get(item.role)
        speculative = flags["speculative_config"]
        checks = (
            ("checkpoint", ingress.model_ref == _bundle_model_arg(launch.model_ref)),
            ("role", ingress.deployment_mode_hint == (Slot.of(item.role) if expected_role else Slot())),
            ("parallel", all(value == axes.get(axis, 1) for axis, value in actual_parallel.items())),
            ("rank_order", env.get("MINDIE_ORDERED_RANKS") == ",".join(map(str, item.ordered_ranks))),
            ("visible_devices", env.get("ASCEND_RT_VISIBLE_DEVICES") == (visible_devices.value if visible_devices.present else None)),
            ("hccl_mode", env.get("HCCL_OP_EXPANSION_MODE") == dict(item.hccl_expansion_by_comm)["process"]),
            ("capture", flags["compilation_config"] == launch.compilation and not flags["enforce_eager"]),
            ("kv_transfer", flags["kv_transfer_config"] == (
                {"kv_connector": launch.connector, "kv_role": expected_role} if expected_role else {}
            )),
            ("routing", flags["routing"] == {"--host": _bundle_host_arg(launch.host, item.role), "--port": str(launch.port)}),
            ("quantization", flags["quantization"] == ("ascend" if quantized else "") and
             flags["kv_cache_dtype"] == _binding_kv_flag(item)),
            ("weight_nz_mode", type(extra.get("weight_nz_mode")) is int and extra["weight_nz_mode"] == 1
             if nz else "weight_nz_mode" not in extra),
            ("max_model_len", limits.get("max_model_len") == item.max_model_len),
            ("operating_batch", limits.get("max_num_seqs") == item.operating_batch_size),
            ("sequence_parallel", (env.get("VLLM_ASCEND_ENABLE_FLASHCOMM1") == "1") == item.sequence_parallel),
            ("eplb", flags.get("enable_eplb", False) == item.eplb and
             bool(extra.get("enable_force_eplb", False)) == item.force_eplb),
            ("speculative", speculative == _binding_speculative_config(item)),
            ("flags", not accounting["unmodeled_or_unsupported"] and
             "--deployment-mode" not in _string_array(accounting["applied"], "applied launch flags")),
        )
        for name, valid in checks:
            if not valid:
                raise ModelingError(f"launch_bundle_role_mismatch:{item.role}:{name}")

    def parse_launch_config(self, source: Path | str) -> LaunchConfigIngress:
        return self.read_recorded_launch(source).ingress

    def read_recorded_launch(
        self, source: Path | str, *, source_label: str = "", private_labels: tuple[str, ...] = (),
    ) -> DecodedLaunch:
        launches = self._decode_launches(source, redact_routing=True, private_labels=private_labels)
        if len(launches) != 1:
            raise ModelingError("launch_ingress_multiple_launches")
        launch = launches[0]
        if source_label:
            launch = replace(launch, ingress=replace(launch.ingress, source_label=source_label))
        return launch

    def inspect_checkpoint(self, path: Path, backend: str, *, kv_dtype: str = "") -> LaunchCheckpointEvidence:
        return _launch_checkpoint(str(path), backend, inspect_inventory=True, required_kv=kv_dtype)[0]

    def bind_recorded_companion(
        self, model: ModelSpec, *, method: Slot[str], draft: str, proposals: int,
        hardware: str, tp: int, kv_dtype: Slot[str],
    ) -> ModelSpec:
        selected = normalize_speculative_method(method.value if method.present else JsonNull.NULL)
        if not proposals or not draft or not selected.present:
            return model
        candidates = tuple(dict.fromkeys(
            (companion.draft_model_for_hw(hardware) for companion in list_speculative_companions(model.name)), True
        ))
        repo = recorded_companion_repo(model.name, draft, candidates)
        try:
            binding = resolve_speculative_companion(
                model.name, target_tp=tp, target_kv_dtype=kv_dtype.value_or("") or model.quant.value.kv_dtype, hw_family=hardware,
                method=selected, num_speculative_tokens=Slot.of(proposals), draft_model=Slot.of(repo), model_spec=Slot.of(model),
            )
            bound = attach_speculative_companion(model, binding)
        except ModelingError as exc:
            raise ModelingError(f"launch_speculative_companion_unresolved:{selected.value}") from exc
        if bound is model:
            raise ModelingError(f"launch_speculative_companion_unresolved:{selected.value}")
        return bound

    def decode_launch_config(self, source: Path | str) -> tuple[LaunchConfigIngress, ...]:
        return tuple(launch.ingress for launch in self._decode_launches(source, redact_routing=True))

    def _decode_launches(
        self, source: Path | str, *, redact_routing: bool, inspect_inventory: bool = True,
        private_labels: tuple[str, ...] = (),
    ) -> tuple[DecodedLaunch, ...]:
        raw_text, label = _bounded_source(source)
        commands = _launch_commands(raw_text)
        if not commands:
            raise ModelingError("launch_ingress_no_launch_commands")
        return tuple(self._decode_command(
            tokens, env, label, redact_routing=redact_routing, inspect_inventory=inspect_inventory,
            private_labels=private_labels,
        ) for tokens, env in commands)

    def _decode_command(
        self, tokens: list[str], env: dict[str, str], src_label: str, *,
        redact_routing: bool, inspect_inventory: bool, private_labels: tuple[str, ...],
    ) -> DecodedLaunch:
        env_vars = {
            key: _public_env(key, val) for key, val in env.items()
            if key in _KNOWN_ENV_KEYS or key.startswith(("HCCL_", "VLLM_", "ASCEND_", "OMP_", "PYTORCH_NPU", "MINDIE_"))
        }
        origins: dict[str, str] = {}
        state: _LaunchState = {
            "model_arg": "",
            "quantization_flag": "",
            "kv_cache_dtype": "",
            "indexer_kv_dtype": "",
            "launch_flags": [],
            "tp": 1,
            "dp": 1,
            "pp": 1,
            "ep_enabled": False,
            "dcp": 1,
            "pcp": 1,
            "nnodes": 1,
            "node_rank": 0,
            "has_parallel_flags": False,
            "max_model_len": 0,
            "max_num_seqs": 0,
            "max_num_batched_tokens": 0,
            "block_size": 0,
            "gpu_memory_utilization": 0.0,
            "enforce_eager": False,
            "use_replayssm": False,
            "enable_ep_weight_filter": False,
            "enable_prefix_caching": True,
            "safetensors_load_strategy": "",
            "mm_processor_cache_gb": EMPTY_SLOT,
            "explicit_deployment_mode": "",
            "compilation_config": {},
            "speculative_config": {},
            "additional_config": {},
            "kv_transfer_config": {},
            "routing": {},
            "flag_accounting": {"applied": [], "neutral_operational": [], "unmodeled_or_unsupported": []},
        }
        origins.update((f"env.{key}", "launch_script") for key in env_vars)
        _parse_vllm_tokens(tokens, state, origins, private_labels)
        for key in ("compilation_config", "speculative_config", "additional_config", "kv_transfer_config"):
            _check_json_shape(state[key])

        tp, dp, pp, dcp, pcp = (
            int(state["tp"]),
            int(state["dp"]),
            int(state["pp"]),
            int(state["dcp"]),
            int(state["pcp"]),
        )
        ep_size = (dp * tp * pcp) if state["ep_enabled"] else 1
        parallel = ParallelSpec(dp=dp, tp=tp, pp=pp, ep=ep_size, cp=Slot.of(dcp), pcp=pcp)
        model_arg = str(state["model_arg"])
        if not model_arg:
            raise ModelingError("launch_ingress_model_required")
        quant_declaration = state["quantization_flag"].strip().lower()
        checkpoint, quant, local_model = _launch_checkpoint(
            model_arg, quant_declaration, inspect_inventory=inspect_inventory, required_kv=state["kv_cache_dtype"],
        )
        quant_hint, ckpt_quant_type, checkpoint_kv, checkpoint_index = "", "", "", ""
        if quant.present:
            qmap = quant.value
            metadata_quant, ckpt_quant_type = _canonical_quant_from_qmap(qmap)
            if qmap.source_format != "unquantized_native":
                quant_hint = metadata_quant
            checkpoint_kv, checkpoint_index, _ = _cache_dtypes_from_rule(qmap.cache_rule)
            checkpoint_index = checkpoint_index or qmap.native_float_dtype
        if quant_declaration not in {"", "auto", "none", _ASCEND_QUANT_BACKEND}:
            quant_hint = quant_declaration
        kv_dtype = state["kv_cache_dtype"]
        effective_kv = kv_dtype if kv_dtype not in {"", "auto"} else (
            checkpoint_kv or ("int8" if quant_hint == "w8a8c8" else "")
        )
        kv_scale = quant.value.cache_rule.kv_scale_dtype if quant.present else ""
        kv_offset = quant.value.cache_rule.kv_offset_dtype if quant.present else ""
        if quant_declaration == "w8a8c8" and effective_kv == "int8" and not checkpoint_kv:
            kv_scale, kv_offset = "fp32", "int8"
        model_var = _TEMPLATE_VAR.fullmatch(model_arg)
        private_model = local_model.present or not _public_model(model_arg)
        model_ref = "<redacted>" if private_model and redact_routing else model_arg
        catalog_model = "<redacted>" if private_model else normalize_canonical_model(model_arg)
        compilation = CompilationDeclaration.from_mapping(
            _record(normalize_runtime_wire({"compilation_config": state["compilation_config"]})["compilation_config"], "compilation_config")
        )
        spec_config = state["speculative_config"]
        draft_model = str(spec_config.get("model") or "")
        raw_method = spec_config.get("method")
        spec_method = method_slot.value if (method_slot := normalize_speculative_method(JsonNull.NULL if raw_method is None else raw_method)).present else None
        if spec_method == "dflash" and _dflash2_locator(draft_model):
            spec_method = "dflash2"
        spec_tokens = spec_config.get("num_speculative_tokens")
        if spec_tokens is not None and not is_wire_null(spec_tokens) and (type(spec_tokens) is not int or spec_tokens < 0):
            raise ModelingError("launch_ingress_speculative_tokens_invalid")
        deploy_hint = _detect_explicit_deployment_mode(state)
        if deploy_hint.present:
            origins["deployment_mode_hint"] = "launch_script"
        elif (tokens[0] == "serve" and not state["kv_transfer_config"] and state["nnodes"] == 1
              and not state["routing"].keys() & (_ROUTING_FLAGS - {"--host", "--port"})):
            origins["single_process_launch"] = "launch_script"

        vis = env_vars.get("ASCEND_RT_VISIBLE_DEVICES", "")
        local_vis = len([x for x in vis.split(",") if x.strip()]) if vis else 0
        nnodes = max(1, int(state["nnodes"]))
        world_size = parallel.world_size
        runtime_limits: list[tuple[str, StackValue]] = [
            ("inferred_num_devices", world_size),
        ]
        if local_vis > 0:
            runtime_limits.append(("local_visible_devices", local_vis))
        if nnodes > 1:
            runtime_limits.append(("nnodes", nnodes))
        for limit_key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "block_size"):
            if int(state[limit_key]) > 0:
                runtime_limits.append((limit_key, int(state[limit_key])))
        if float(state["gpu_memory_utilization"]) > 0.0:
            runtime_limits.append(("gpu_memory_utilization", float(state["gpu_memory_utilization"])))

        raw_flags: list[tuple[str, StackValue]] = [
            ("inferred_catalog_model", catalog_model),
            ("inferred_quant", quant_hint),
            ("quantization", quant_declaration),
            ("quantization_source", "checkpoint_metadata" if quant.present
             and quant.value.source_format != "unquantized_native" and quant_declaration in {"", "auto", "none", "ascend"}
             else "explicit_preset" if quant_hint else "unresolved" if quant_declaration == "ascend" else "native"),
            ("checkpoint_quantization_unresolved", quant_declaration == "ascend" and not quant_hint),
            ("kv_cache_dtype", kv_dtype),
            ("effective_kv_cache_dtype", effective_kv),
            ("indexer_kv_dtype", state["indexer_kv_dtype"] or checkpoint_index),
            ("checkpoint_kv_scale_dtype", kv_scale),
            ("checkpoint_kv_offset_dtype", kv_offset),
            ("requested_spec_method", spec_method if spec_method is not None else JsonNull.NULL),
            ("compilation_dialect", compilation.dialect),
            ("compilation_mode", compilation.mode.value if compilation.mode.present else JsonNull.NULL),
            ("compilation_modeling_limitations", tuple(
                name for name in ("mode", "level", "pass_config", "custom_ops", "compile_sizes", "capture_sizes")
                if name in state["compilation_config"]
            )),
            ("enforce_eager", bool(state["enforce_eager"])),
            ("use_replayssm", bool(state["use_replayssm"])),
            ("enable_ep_weight_filter", bool(state["enable_ep_weight_filter"])),
            ("enable_prefix_caching", bool(state["enable_prefix_caching"])),
            ("safetensors_load_strategy", str(state["safetensors_load_strategy"])),
            ("env_vars", {key: value for key, value in env_vars.items()}),
            ("compilation_config", redact_launch_value(state["compilation_config"])),
            ("speculative_config", redact_launch_value(state["speculative_config"])),
            ("additional_config", redact_launch_value(state["additional_config"])),
            ("kv_transfer_config", redact_launch_value(state["kv_transfer_config"])),
            ("routing", {
                key: "<redacted>" if key in {"--host", "--data-parallel-address", "--master-addr"}
                and isinstance(value, str) and _private_endpoint(value) else project_json(redact_launch_value(value))
                for key, value in state["routing"].items()
            } if redact_routing else state["routing"]),
            ("flag_accounting", project_json(state["flag_accounting"])),
        ]
        if state["mm_processor_cache_gb"].present:
            raw_flags.append(("mm_processor_cache_gb", state["mm_processor_cache_gb"].value))
        raw_flags.extend(
            (key, state[key]) for key in _BOOLEAN_SERVING_FLAGS.values()
            if key != "enable_prefix_caching" and key in state
        )
        if "VLLM_PP_LAYER_PARTITION" in env_vars:
            raw_flags.append(("pp_layer_partition", parse_pp_layer_partition(
                env_vars["VLLM_PP_LAYER_PARTITION"], pipeline_size=pp,
            )))
            origins["pp_layer_partition"] = "launch_script"
        force_eplb = state["additional_config"].get("enable_force_eplb")
        if "enable_force_eplb" in state["additional_config"]:
            if not isinstance(force_eplb, bool):
                raise ModelingError("enable_force_eplb_requires_bool")
            if "enable_force_eplb" in state and state["enable_force_eplb"] != force_eplb:
                raise ModelingError("launch_ingress_conflicting_enable_force_eplb")
        if ckpt_quant_type:
            raw_flags.append(("checkpoint_quant_type", ckpt_quant_type))
        ingress = LaunchConfigIngress(
            stack_id=VLLM_ASCEND_STACK_ID,
            source_label=src_label,
            model_ref=model_ref,
            checkpoint_hint=quant_hint or ckpt_quant_type,
            parallel=parallel,
            deployment_mode_hint=deploy_hint,
            runtime_limits=tuple(runtime_limits),
            raw_stack_flags=tuple(raw_flags),
            field_origins=tuple(sorted(origins.items())),
            checkpoint=Slot.of(checkpoint),
            launch_flags=tuple(state["launch_flags"]),
            model_parameter=model_var[1] if model_var else "MODEL_DIR" if private_model else "",
        )
        return DecodedLaunch(ingress, local_model, draft_model)

    def render_recorded_launch(
        self, ingress: LaunchConfigIngress, *, updates: Slot[Mapping[str, tuple[str, ...]]] = EMPTY_SLOT,
        replace_checkpoint: bool = False,
    ) -> tuple[str, tuple[dict[str, str], ...]]:
        """Render approved flag edits over a static launch and reparse it."""
        flags = []
        ledger = []
        changes = updates.value_or({})
        remaining = dict(changes)
        model_parameter = ingress.model_parameter or ("MODEL_DIR" if replace_checkpoint else "")
        parameters = {}
        source_flags = {key: _unfreeze_nested(value) for key, value in ingress.raw_stack_flags}
        accounting = _record(source_flags["flag_accounting"], "flag_accounting")
        for model_flag in ("--model", "-m"):
            if model_flag in _string_array(accounting["applied"], "applied launch flags"):
                ledger.append({
                    "flag": model_flag, "disposition": "parameterized" if model_parameter else "changed",
                    "reason": "Render the model as the vLLM serve positional argument",
                })
        if model_parameter:
            parameters[model_parameter] = "the matching checkpoint directory"
        zero_draft = _record(source_flags["speculative_config"], "speculative_config").get("num_speculative_tokens") == 0
        selected_method = source_flags["requested_spec_method"]
        for item in ingress.launch_flags:
            if item.name == "--spec-method":
                ledger.append({"flag": item.name, "disposition": "changed",
                               "reason": "Use the native --speculative-config method field"})
                continue
            if item.disposition == "changed":
                ledger.append({"flag": item.name, "disposition": "changed",
                               "reason": "Expand the static configuration into serving arguments"})
                continue
            if item.disposition == "unsupported":
                ledger.append({"flag": item.name, "disposition": "unsupported",
                               "reason": "No direct vLLM serving argument is available for this declaration"})
                continue
            if zero_draft and item.name.startswith(("--speculative-config", "--spec-method")) and item.name not in remaining:
                ledger.append({"flag": item.name, "disposition": "changed", "reason": "Zero proposals disable the draft"})
                continue
            values = remaining.pop(item.name, item.values)
            if item.name in changes:
                ledger.append({"flag": item.name, "disposition": "changed", "reason": "Apply the reviewed report configuration"})
                if not values:
                    continue
                item = _public_launch_flag(item.name, values, supported=True)
            else:
                ledger.append({"flag": item.name, "disposition": item.disposition})
            flags.append(item)
        for name, values in remaining.items():
            if values:
                item = _public_launch_flag(name, values, supported=True)
                flags.append(item)
                ledger.append({"flag": name, "disposition": "changed", "reason": "Apply the reviewed report configuration"})

        # A reviewed override may remove speculation or supply a new method.
        if (not zero_draft and "--speculative-config" not in changes
                and any(item.name == "--spec-method" for item in ingress.launch_flags)):
            config: JsonObject = {}
            prefix = "--speculative-config."
            spec_flags = []
            for item in flags:
                if item.name == "--speculative-config" and item.values:
                    config.update(_parse_json_object(item.name, item.values[0]))
                elif item.name.startswith(prefix) and item.values:
                    _set_nested_config(config, item.name.removeprefix(prefix), _parse_dotted_scalar(item.values[0]))
                else:
                    spec_flags.append(item)
            config["method"] = "dflash" if selected_method == "dflash2" else selected_method
            flags = [*spec_flags, _public_launch_flag(
                "--speculative-config", (encode_json(config, compact=True, ensure_ascii=True),), supported=True,
            )]
        serving_flags = []
        for item in flags:
            if item.name == "--spec-method":
                continue
            serving = _serving_compilation_flag(item)
            if not serving.present or serving.value != item:
                for entry in ledger:
                    if entry["flag"] == item.name:
                        entry.update(disposition="changed", reason="Keep only supported vLLM compilation declarations")
            if serving.present:
                serving_flags.append(serving.value)
        flags = serving_flags

        for item in flags:
            if item.parameter:
                parameters[item.parameter] = f"the value for {item.name}"
            for value in item.values:
                if match := _TEMPLATE_VAR.fullmatch(value):
                    parameters[match[1]] = f"the value for {item.name}"
                for match in _JSON_PARAMETER.finditer(value):
                    parameters[match.group(1)] = f"a JSON-quoted value for {item.name}"
        env = _text_record(source_flags["env_vars"], "env_vars")
        env_lines = []
        for key, value in env.items():
            if _private_value(value) or (launch_secret_key(key) and not _TEMPLATE_VAR.fullmatch(value)):
                parameters[key] = f"the value for {key}"
                value = _template_value(key)
            env_lines.append(f"export {key}={_render_shell_argument(value)}")
        ref = _template_value(model_parameter) if model_parameter else ingress.model_ref
        command = "vllm serve " + _render_shell_argument(ref)
        rendered_flags = [
            item.name + "=" + _render_shell_argument(item.values[0])
            if item.values and (item.name == "--enable-expert-parallel"
                                or item.name.removeprefix("--").removeprefix("no-") in _BOOLEAN_SERVING_FLAGS)
            else " ".join([item.name, *map(_render_shell_argument, (
                (_template_value(item.parameter),) if item.parameter else item.values
            ))])
            for item in flags
        ]
        script = "\n".join([
            "#!/usr/bin/env bash", "set -euo pipefail",
            *(_required_parameter(name, purpose) for name, purpose in parameters.items()),
            *env_lines,
            (" " + chr(92) + "\n  ").join([command, *rendered_flags]),
            "",
        ])
        reparsed = self._decode_launches(script, redact_routing=True, inspect_inventory=False)[0].ingress
        if reparsed.launch_flags != tuple(flags) or reparsed.model_parameter != model_parameter or (
            not model_parameter and reparsed.model_ref != ingress.model_ref
        ):
            raise ModelingError("launch_recorded_roundtrip_mismatch")
        return script, tuple(ledger)

    def _audit_isa_and_spec_rules(
        self,
        *,
        issues: list[JsonValue],
        ingress: LaunchConfigIngress,
        flags: Mapping[str, JsonValue],
        comp_cfg: Mapping[str, JsonValue],
        spec_cfg: Mapping[str, JsonValue],
        hw_fam: str,
        model_name: str,
        w_fmt: str,
        tuned_kv: str,
        original_kv: str,
    ) -> str:
        if hw_fam in {"a2", "a3", "a5"}:
            isa_warns = validate_vllm_ascend_quant_isa(
                str(flags.get("inferred_quant") or flags.get("quantization") or ""),
                hw_fam,
                kv_cache_dtype=original_kv or "auto",
            )
            if isa_warns:
                issues.append(_make_issue(
                    "hw_isa_quant_incompatible", "CRITICAL",
                    f"Hardware ISA does not support selected quant/KV ({hw_fam.upper()})",
                    f"quant={flags.get('inferred_quant')}, kv={flags.get('kv_cache_dtype') or 'auto'}",
                    w_fmt or tuned_kv, "; ".join(isa_warns),
                ))

        orig_spec_k = _safe_int(spec_cfg.get("num_speculative_tokens", JsonNull.NULL), 0)
        raw_cap = comp_cfg.get("cudagraph_capture_sizes")
        cg_mode = str(comp_cfg.get("cudagraph_mode") or "FULL_DECODE_ONLY").upper()
        if isinstance(raw_cap, list) and orig_spec_k > 0:
            capture_sizes = [size for size in raw_cap if isinstance(size, int)]
            cap_warns = validate_aclgraph_capture_sizes(
                capture_sizes,
                num_speculative_tokens=orig_spec_k,
                cudagraph_mode=cg_mode,
            )
            if cap_warns:
                issues.append(_make_issue(
                    "aclgraph_capture_size_not_k_plus_1", "HIGH",
                    f"ACLGraph capture sizes are not multiples of (K+1)={orig_spec_k + 1}",
                    str(raw_cap), "--compilation-config " + quote(encode_json({
                        **comp_cfg, "cudagraph_capture_sizes": project_json(sorted({
                            ((size + orig_spec_k) // (orig_spec_k + 1)) * (orig_spec_k + 1)
                            for size in capture_sizes
                        })),
                    }, ensure_ascii=True)), cap_warns[0],
                ))

        if hw_fam in {"a2", "a3", "a5"} and spec_cfg and orig_spec_k > 0:
            if hw_fam in {"a2", "a3"} and original_kv in {"fp8", "fp8_e4m3", "mxfp8"}:
                return cg_mode
            if original_kv in {"", "auto"}:
                raise ModelingError("launch_audit_original_kv_cache_dtype_required_for_speculation")
            orig_limits = {k: _unfreeze_nested(v) for k, v in ingress.runtime_limits}
            orig_max_seqs = max(1, _safe_int(orig_limits.get("max_num_seqs", JsonNull.NULL), DEFAULT_AUDIT_MAX_NUM_SEQS))
            va_rules = build_va_serving_rules(
                model_name, hw_family=hw_fam,
                tp=max(1, ingress.parallel.tp),
                dp=max(1, ingress.parallel.dp),
                ep=max(1, ingress.parallel.ep),
                pp=max(1, ingress.parallel.pp),
                dcp=max(1, ingress.parallel.cp),
                pcp=max(1, ingress.parallel.pcp),
                target_kv_dtype=original_kv, enable_speculative=True,
                spec_method=normalize_speculative_method(normalize_json(spec_cfg.get("method"))),
                num_speculative_tokens=Slot.of(orig_spec_k),
                draft_model=Slot.of(str(spec_cfg["model"])) if spec_cfg.get("model") else Slot.empty(),
                max_num_seqs=orig_max_seqs,
            )
            if va_rules.resolved_speculative.present:
                req_dtp = va_rules.resolved_speculative.value.draft_tensor_parallel_size
                got_dtp = spec_cfg.get("draft_tensor_parallel_size", JsonNull.NULL)
                if req_dtp.present and not is_wire_null(got_dtp) and wire_integer(got_dtp, "draft_tensor_parallel_size") != req_dtp.value:
                    issues.append(_make_issue(
                        "draft_tp_policy_mismatch", "HIGH",
                        f"draft_tensor_parallel_size conflicts with {va_rules.resolved_speculative.value.method} rule",
                        f"draft_tensor_parallel_size={got_dtp}", f"draft_tensor_parallel_size={req_dtp.value}",
                        f"vLLM-Ascend requires draft_tp={req_dtp.value}",
                    ))
        return cg_mode

    def audit_launch_config(
        self,
        ingress: LaunchConfigIngress,
        before_facts: Mapping[str, JsonValue],
        tuned_facts: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]:
        """Audit decoded launch ingress against before/tuned runtime facts."""
        flags = {k: _unfreeze_nested(v) for k, v in ingress.raw_stack_flags}
        limits = {k: _unfreeze_nested(v) for k, v in ingress.runtime_limits}
        env_vars = _text_record(flags.get("env_vars", JsonNull.NULL), "env_vars")
        comp_cfg = _record(flags.get("compilation_config", JsonNull.NULL), "compilation_config")
        spec_cfg = _record(flags.get("speculative_config", JsonNull.NULL), "speculative_config")
        add_cfg = _record(flags.get("additional_config", JsonNull.NULL), "additional_config")

        hw_fam = normalize_hw_family(str(tuned_facts.get("hw_family") or tuned_facts.get("hardware_sku") or "a5"))
        model_name = str(tuned_facts.get("model_name") or flags.get("inferred_catalog_model") or ingress.model_ref)
        phase = str(tuned_facts.get("phase") or "decode").strip().lower()
        w_fmt = str(tuned_facts.get("weight_format") or "")
        tuned_kv = _text(tuned_facts.get("kv_cache_dtype", JsonNull.NULL), "launch_audit_tuned_kv_cache_dtype_required")
        original_kv = str(flags.get("kv_cache_dtype") or "").strip().lower()
        if original_kv in {"", "auto"}:
            original_kv = str(before_facts.get("kv_cache_dtype") or "").strip().lower()
        issues: list[JsonValue] = []

        cg_mode = self._audit_isa_and_spec_rules(
            issues=issues, ingress=ingress, flags=flags, comp_cfg=comp_cfg,
            spec_cfg=spec_cfg, hw_fam=hw_fam, model_name=model_name,
            w_fmt=w_fmt, tuned_kv=tuned_kv, original_kv=original_kv,
        )

        if (
            not flags.get("quantization")
            and str(flags.get("inferred_quant") or "").strip().upper() in _UNQUANTIZED_FORMATS
            and w_fmt.upper() not in _UNQUANTIZED_FORMATS
        ):
            ckpt = default_checkpoint_repo(model_name, hw_fam)
            hint = f" ({ckpt.value})" if ckpt.found else ""
            issues.append(_make_issue(
                "missing_quantization_bf16", "HIGH",
                "Production quantization disabled (native checkpoint weights)",
                "unset (--quantization)", f"--quantization ascend{hint}",
                f"Tuned config uses {w_fmt} weights for HBM and bandwidth reduction",
            ))

        ctx = max(_safe_int(limits.get("max_model_len", JsonNull.NULL), 0), _safe_int(before_facts.get("context_tokens", JsonNull.NULL), 0))
        if (
            tuned_kv.upper() not in _UNQUANTIZED_FORMATS
            and str(flags.get("kv_cache_dtype") or "").strip().upper() in _UNQUANTIZED_FORMATS
            and (ctx >= LONG_CONTEXT_KV_QUANT_THRESHOLD or tuned_kv.upper() in {"FP8", "FP8_E4M3", "C8", "INT8"})
        ):
            rec_kv = "--kv-cache-dtype fp8_e4m3" if hw_fam == "a5" else "--kv-cache-dtype int8"
            issues.append(_make_issue(
                "missing_kv_quant", "HIGH", "KV cache quantization disabled",
                str(flags.get("kv_cache_dtype") or "auto"), rec_kv,
                f"Tuned config uses {tuned_kv} KV cache",
            ))

        if phase == "decode" and (bool(flags.get("enforce_eager")) or cg_mode not in FULL_GRAPH_CUDAGRAPH_MODES):
            issues.append(_make_issue(
                "missing_aclgraph_full_decode", "HIGH",
                "ACLGraph full decode capture not enabled",
                "--enforce-eager" if flags.get("enforce_eager") else str(comp_cfg or "unset"),
                "--compilation-config " + quote(encode_json({**comp_cfg, "cudagraph_mode": "FULL_DECODE_ONLY"}, ensure_ascii=True)),
                "Enable FULL_DECODE_ONLY or FULL_AND_PIECEWISE to eliminate decode launch bubbles",
            ))

        if bool(tuned_facts.get("has_mla")) and add_cfg.get("enable_mlapo") is False:
            issues.append(_make_issue(
                "missing_mlapo", "MEDIUM", "MLAPO explicitly disabled on MLA model",
                "enable_mlapo=false",
                '--additional-config \'{"enable_mlapo": true}\'',
                "Restore default MLA Prolog fusion",
            ))

        self._audit_overlap_and_hw_isolation(
            issues=issues, env_vars=env_vars, add_cfg=add_cfg, hw_fam=hw_fam,
            phase=phase, w_fmt=w_fmt, tuned_facts=tuned_facts,
        )

        tuned_tp = max(1, _safe_int(tuned_facts.get("tp", JsonNull.NULL), ingress.parallel.tp))
        if ingress.parallel.tp >= HIGH_TP_AUDIT_THRESHOLD and ingress.parallel.tp > tuned_tp:
            issues.append(_make_issue(
                "suboptimal_high_tp", "MEDIUM", "Excessive TP increases cross-die small collectives",
                f"DP={ingress.parallel.dp}, TP={ingress.parallel.tp}",
                f"DP={tuned_facts.get('dp', ingress.parallel.dp)}, TP={tuned_tp}",
                "Lower TP and widen DP/EP to reduce collective overhead",
            ))

        orig_fits = bool(before_facts.get("fits_hbm", True))
        if not orig_fits:
            issues.append(_make_issue(
                "hbm_oom_in_original_script", "CRITICAL", "Original launch script exceeds usable HBM",
                f"Peak={_safe_float(before_facts.get('peak_hbm_bytes', JsonNull.NULL)) / GIB_BYTES:.1f} GiB",
                f"Tuned Fit={bool(tuned_facts.get('fits_hbm', True))}",
                "Apply quantization and feasible parallel sharding to eliminate HBM OOM",
            ))

        b_step = _safe_float(before_facts.get("step_span_us", JsonNull.NULL)) / US_PER_MS
        t_step = _safe_float(tuned_facts.get("step_span_us", JsonNull.NULL)) / US_PER_MS
        saved = round(b_step - t_step, AUDIT_MS_DECIMALS) if (orig_fits and t_step > 0.0) else JsonNull.NULL
        return {
            "schema": SCRIPT_AUDIT_SCHEMA,
            "stack_id": VLLM_ASCEND_STACK_ID,
            "source_script": ingress.source_label,
            "deployment_mode_hint": ingress.deployment_mode_hint.value if ingress.deployment_mode_hint.present else JsonNull.NULL,
            "issues_found": issues,
            "two_step_gain": {
                "step1_immediate_zero_code": {
                    "original_fits_hbm": orig_fits,
                    "before_step_ms": round(b_step, AUDIT_MS_DECIMALS),
                    "tuned_step_ms": round(t_step, AUDIT_MS_DECIMALS) if t_step > 0.0 else JsonNull.NULL,
                    "saved_ms": saved,
                    "issues_fixed_count": len(issues),
                },
            },
        }

    def _audit_overlap_and_hw_isolation(
        self,
        *,
        issues: list[JsonValue],
        env_vars: Mapping[str, str],
        add_cfg: Mapping[str, JsonValue],
        hw_fam: str,
        phase: str,
        w_fmt: str,
        tuned_facts: Mapping[str, JsonValue],
    ) -> None:
        user_mc2 = add_cfg.get("enable_fused_mc2")
        has_mc2 = isinstance(user_mc2, int) and not isinstance(user_mc2, bool) and user_mc2 > 0
        has_mso = bool(add_cfg.get("multistream_overlap_shared_expert"))
        if has_mc2 and has_mso:
            issues.append(_make_issue(
                "mc2_mso_mutex_conflict", "HIGH",
                "enable_fused_mc2 and multistream_overlap_shared_expert are mutually exclusive",
                f"enable_fused_mc2={user_mc2}, multistream_overlap_shared_expert=true",
                "Select either enable_fused_mc2 OR multistream_overlap_shared_expert",
                "Upstream vLLM-Ascend forbids combining fused MC2 and MSO shared-expert overlap",
            ))

        hccl_mode = str(env_vars.get("HCCL_OP_EXPANSION_MODE") or "").strip().upper()
        target_hccl = _target_hccl_mode(hw_fam, tuned_facts)
        if hw_fam == "a5":
            if hccl_mode not in _A5_VALID_HCCL_MODES:
                issues.append(_make_issue(
                    "hccl_expansion_mode_suboptimal", "HIGH",
                    "A5 collective expansion mode is neither hardware CCU nor AIV",
                    hccl_mode or "unset", f'HCCL_OP_EXPANSION_MODE="{target_hccl}"',
                    "Enable CCU_SCHED or AIV scheduling on A5 UB-Direct collectives",
                ))
            legacy = [k for k in ("HCCL_INTRA_PCIE_ENABLE", "HCCL_INTRA_ROCE_ENABLE") if k in env_vars]
            if legacy:
                issues.append(_make_issue(
                    "a5_legacy_transport_override", "MEDIUM",
                    "A5 script includes legacy PCIe/RoCE env overrides",
                    ", ".join(legacy), "Remove legacy PCIe/RoCE env vars",
                    "A5 uses native UB-Direct interconnect",
                ))
            nz_val = add_cfg.get("weight_nz_mode")
            if _is_mxfp_or_fp8(w_fmt) and (
                add_cfg.get("enable_weight_nz_layout")
                or (nz_val is not None and nz_val != WEIGHT_NZ_MODE_DISABLED)
            ):
                issues.append(_make_issue(
                    "a5_mxfp_nz_layout_incompatible", "MEDIUM",
                    "A5 MXFP/FP8 weights should not force global NZ layout",
                    f"weight_nz_mode={nz_val}" if nz_val is not None else "enable_weight_nz_layout=true",
                    "Remove weight_nz_mode override on A5",
                    "MXFP layouts are operator-ABI driven on A5",
                ))
        elif hw_fam in {"a3", "a2"}:
            if (hw_fam == "a2" or phase == "decode") and hccl_mode not in _A23_VALID_HCCL_MODES:
                issues.append(_make_issue(
                    "hccl_expansion_mode_suboptimal", "HIGH",
                    f"{hw_fam.upper()} collective expansion mode is not AIV",
                    hccl_mode or "unset", f'HCCL_OP_EXPANSION_MODE="{target_hccl}"',
                    "A2/A3 HCCS requires AIV expansion (never CCU)",
                ))
            if _is_integer_quant(w_fmt) and (
                add_cfg.get("weight_nz_mode") == WEIGHT_NZ_MODE_DISABLED
                or add_cfg.get("enable_weight_nz_layout") is False
            ):
                issues.append(_make_issue(
                    "missing_nz_layout_a23", "MEDIUM",
                    f"{hw_fam.upper()} integer quantization disables FRACTAL_NZ layout",
                    "weight_nz_mode=0",
                    f'--additional-config \'{{"weight_nz_mode": {WEIGHT_NZ_MODE_QUANT}}}\'',
                    "Enable FRACTAL_NZ weight layout for A2/A3 INT8/INT4 GEMMs",
                ))

    def _resolve_pd_transfer_config(
        self, role: str, phase: str, tuned_facts: Mapping[str, JsonValue],
    ) -> Slot[JsonObject]:
        if role == "pd_prefill":
            kv_role = "kv_producer"
        elif role == "pd_decode":
            kv_role = "kv_consumer"
        elif role == "pd_disaggregated":
            kv_role = "kv_producer" if phase == "prefill" else "kv_consumer"
        else:
            return EMPTY_SLOT
        raw_xfer = tuned_facts.get("kv_transfer_config")
        kv_xfer: JsonObject = dict(raw_xfer) if isinstance(raw_xfer, dict) else {}
        connector = str(kv_xfer.get("kv_connector") or tuned_facts.get("kv_connector") or "").strip()
        if not connector or connector == "AscendHcclConnector":
            connector = DEFAULT_PD_KV_CONNECTOR
        kv_xfer["kv_connector"] = connector
        kv_xfer["kv_role"] = kv_role
        return Slot.of(kv_xfer)

    def render_launch_config(
        self, tuned_facts: Mapping[str, JsonValue], *, runtime_binding: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
        model: Slot[ModelSpec] = EMPTY_SLOT,
    ) -> str:
        """Render a clean, hardware-isolated ``vllm serve`` bash script.

        [Cohesive-Pipeline] Linear CLI/env script assembly from resolved launch facts and hardware isolation flags.
        """
        model_name = str(tuned_facts.get("model_name") or tuned_facts.get("model_ref") or (model.value.name if model.present else "model"))
        model_target = _bundle_model_arg(str(tuned_facts.get("model_ref") or f"/weights/{model_name}"))
        hw_sku = str(tuned_facts.get("hardware_sku") or tuned_facts.get("hw_family") or "a5")
        hw_fam = normalize_hw_family(hw_sku)
        role = str(tuned_facts.get("role") or tuned_facts.get("deployment_mode") or "colocated").strip().lower()
        phase = str(tuned_facts.get("phase") or ("prefill" if role == "pd_prefill" else "decode")).strip().lower()

        tp = max(1, _safe_int(tuned_facts.get("tp", JsonNull.NULL), 1))
        dp = max(1, _safe_int(tuned_facts.get("dp", JsonNull.NULL), 1))
        pp = max(1, _safe_int(tuned_facts.get("pp", JsonNull.NULL), 1))
        ep = max(1, _safe_int(tuned_facts.get("ep", JsonNull.NULL), 1))
        dcp = max(1, _safe_int(_wire_default(tuned_facts.get("dcp", JsonNull.NULL), tuned_facts.get("cp", JsonNull.NULL)), 1))
        pcp = max(1, _safe_int(tuned_facts.get("pcp", JsonNull.NULL), 1))
        full_ep = dp * tp * pcp
        raw_etp = tuned_facts.get("expert_tp")
        if raw_etp is None:
            raw_etp = tuned_facts.get("etp")
        if raw_etp is not None:
            eff_etp = -1 if isinstance(raw_etp, bool) else _safe_int(raw_etp, -1)
        else:
            eff_etp = ParallelSpec(dp=dp, tp=tp, pp=pp, ep=ep, cp=Slot.of(dcp), pcp=pcp).etp
        expected_etp = tp if ep == 1 else 1
        if (ep != 1 and ep != full_ep) or eff_etp != expected_etp:
            raise ModelingError(
                f"vllm_ascend_partial_ep_unrepresentable_in_cli:"
                f"ep={ep},etp={eff_etp},dp={dp},tp={tp},pcp={pcp},"
                f"supported_ep=(1,{full_ep}),expected_etp={expected_etp}"
            )
        max_len = max(1, _parse_human_int(_wire_default(tuned_facts.get("max_model_len", JsonNull.NULL), tuned_facts.get("seq_len", JsonNull.NULL)), DEFAULT_AUDIT_MAX_MODEL_LEN))
        max_seqs = max(1, _safe_int(_wire_default(tuned_facts.get("max_num_seqs", JsonNull.NULL), tuned_facts.get("concurrency", JsonNull.NULL)), DEFAULT_AUDIT_MAX_NUM_SEQS))
        max_batched = _parse_human_int(tuned_facts.get("max_num_batched_tokens", JsonNull.NULL), 0)
        block_size = _safe_int(_wire_default(tuned_facts.get("block_size", JsonNull.NULL), tuned_facts.get("kv_block_size", JsonNull.NULL)), 0)
        enforce_eager = bool(tuned_facts.get("enforce_eager", False))
        use_replayssm = bool(tuned_facts.get("use_replayssm", False))
        gpu_util = _safe_float(tuned_facts.get("gpu_memory_utilization", JsonNull.NULL), DEFAULT_GPU_MEMORY_UTILIZATION)
        if gpu_util <= 0.0:
            gpu_util = DEFAULT_GPU_MEMORY_UTILIZATION

        w_fmt = str(tuned_facts.get("weight_format") or "")
        kv_raw = str(tuned_facts.get("kv_cache_dtype") or "auto").strip().lower()
        spec_k = _safe_int(tuned_facts.get("spec_proposals", JsonNull.NULL), 0)
        resolved_spec = tuned_facts.get("resolved_speculative_config", JsonNull.NULL)
        cg_mode = "NONE" if enforce_eager else str(tuned_facts.get("cudagraph_mode") or "FULL_DECODE_ONLY").upper()
        is_pd = role in {"pd_prefill", "pd_decode", "pd_disaggregated"}
        va_pd_role = ("prefill" if phase == "prefill" else "decode") if role == "pd_disaggregated" else role
        explicit_nz_mode = tuned_facts.get("weight_nz_mode", JsonNull.NULL)
        va_rules = (
            build_va_serving_rules(
                model_name, hw_family=hw_fam, tp=tp, dp=dp, ep=ep, pp=pp, dcp=dcp, pcp=pcp,
                target_kv_dtype=kv_raw, enable_speculative=(spec_k > 0 and is_wire_null(resolved_spec)),
                spec_method=normalize_speculative_method(normalize_json(tuned_facts.get("spec_method"))),
                num_speculative_tokens=Slot.of(spec_k) if spec_k > 0 else Slot.empty(),
                draft_model=Slot.of(str(tuned_facts["draft_model"])) if tuned_facts.get("draft_model") else Slot.empty(),
                cudagraph_mode=cg_mode, max_num_seqs=max_seqs,
                pd_disaggregated=is_pd, pd_role=va_pd_role,
                weight_nz_mode=Slot.of(wire_integer(explicit_nz_mode, "weight_nz_mode")) if not is_wire_null(explicit_nz_mode) else EMPTY_SLOT,
                enable_replayssm=use_replayssm,
                model_spec=model,
                is_multimodal=Slot.of(multimodal) if isinstance(multimodal := tuned_facts.get("is_multimodal"), bool) else EMPTY_SLOT,
            ) if hw_fam in {"a2", "a3", "a5"} else None
        )

        eff_kv = va_rules.effective_kv_cache_dtype if va_rules is not None else kv_raw
        if hw_fam == "a5":
            if eff_kv == "mxfp8":
                kv_flag = "mxfp8"
            elif eff_kv in {"fp8", "fp8_e4m3"}:
                kv_flag = "fp8_e4m3"
            else:
                kv_flag = "auto"
        elif hw_fam in {"a2", "a3"}:
            kv_flag = "int8" if eff_kv in {"c8", "int8"} else "auto"
        else:
            kv_flag = eff_kv or "auto"

        add_cfg: JsonObject = dict(va_rules.stack_extra_config) if va_rules is not None else {}
        add_cfg.pop("enable_weight_nz_layout", None)
        if "enable_force_eplb" in tuned_facts:
            force_eplb = tuned_facts["enable_force_eplb"]
            if not isinstance(force_eplb, bool):
                raise ModelingError(f"enable_force_eplb_requires_bool:{force_eplb!r}")
            add_cfg["enable_force_eplb"] = force_eplb
        mc2_level = _safe_int(tuned_facts.get("enable_fused_mc2", JsonNull.NULL), 0)
        mso_on = bool(tuned_facts.get("multistream_overlap_shared_expert", False)) and mc2_level <= 0
        if mc2_level > 0:
            add_cfg["enable_fused_mc2"] = mc2_level
        elif mso_on:
            add_cfg["multistream_overlap_shared_expert"] = True
        if not is_wire_null(resolved_spec) and explicit_nz_mode == 0:
            add_cfg.pop("weight_nz_mode", None)
        elif is_wire_null(explicit_nz_mode):
            if hw_fam in {"a2", "a3"} and _is_integer_quant(w_fmt):
                add_cfg["weight_nz_mode"] = WEIGHT_NZ_MODE_QUANT
            elif hw_fam == "a5":
                add_cfg.pop("weight_nz_mode", None)
        if bool(tuned_facts.get("has_mla")):
            add_cfg["enable_mlapo"] = (role != "pd_prefill")

        comp_cfg = {"cudagraph_mode": "NONE"} if enforce_eager else (
            dict(va_rules.compilation_config) if va_rules is not None else {"cudagraph_mode": cg_mode}
        )
        if (explicit := tuned_facts.get("compilation_config", JsonNull.NULL)) and not is_wire_null(explicit):
            comp_cfg = _record(explicit, "compilation_config")
        if role == "pd_prefill" and cg_mode == "FULL_DECODE_ONLY" and not tuned_facts.get("compilation_config"):
            comp_cfg = {"cudagraph_mode": "NONE"}
        comp_cfg = _serving_compilation(comp_cfg)
        hccl_mode = _target_hccl_mode(hw_fam, tuned_facts)
        buffer_fields = (
            "va_env", "env_vars", "runtime_env", "HCCL_BUFFSIZE", "HCCL_BUFFSIZE_EP",
            "hccl_buffsize_mib", "hccl_buffsize_ep_mib",
        )
        environment = Software.from_mapping({
            "metadata": {key: tuned_facts[key] for key in buffer_fields if key in tuned_facts},
        }).environment_declaration

        lines = [
            "#!/usr/bin/env bash",
            "# Auto-generated by mindie-sim vllm-ascend launch codec",
            f"# Parallel: DP={dp}, TP={tp}, EP={ep}, PP={pp}, DCP={dcp}, PCP={pcp}",
            "set -euo pipefail",
            "",
        ]
        binding: JsonObject = dict(runtime_binding.value) if runtime_binding.present else {}
        if match := _TEMPLATE_VAR.fullmatch(model_target):
            lines.append(_required_parameter(match[1], "the matching checkpoint directory"))
        if host := binding.get("host"):
            binding["host"] = _bundle_host_arg(str(host), role)
        if address := binding.get("master_addr"):
            binding["master_addr"] = _bundle_host_arg(str(address), "data_parallel")
        if (profiler := binding.get("profiler_dir")) and _private_value(str(profiler)):
            binding["profiler_dir"] = _template_value("PROFILER_DIR_JSON")
            lines.append(_required_parameter("PROFILER_DIR_JSON", "the JSON-quoted profiler directory"))
        for key in ("host", "master_addr"):
            if match := _TEMPLATE_VAR.fullmatch(str(binding.get(key, ""))):
                lines.append(_required_parameter(match[1], "the serving endpoint"))
        if binding.get("source_cann_env"):
            lines.append('source "/usr/local/Ascend/ascend-toolkit/set_env.sh"')
        devices = binding.get("visible_devices")
        if isinstance(devices, Sequence) and not isinstance(devices, str):
            devices = ",".join(map(str, devices))
        if devices is not None and not is_wire_null(devices):
            lines.append(f"export ASCEND_RT_VISIBLE_DEVICES={_runtime_shell_string(devices)}")
        if nic := binding.get("nic_ifname"):
            for name in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
                lines.append(f"export {name}={_runtime_shell_string(nic)}")
        if hccl_mode and hw_fam in {"a5", "a2", "a3"}:
            lines.append(f'export HCCL_OP_EXPANSION_MODE="{hccl_mode}"')
        if isinstance(ranks := binding.get("ordered_ranks"), (list, tuple)) and ranks:
            lines.append(f"export MINDIE_ORDERED_RANKS={quote(','.join(map(str, ranks)))}")
        if tuned_facts.get("sequence_parallel"):
            lines.append("export VLLM_ASCEND_ENABLE_FLASHCOMM1=1")
        lines.extend([
            f"export HCCL_BUFFSIZE={environment.hccl_buffsize_mib}",
            f"export HCCL_BUFFSIZE_EP={environment.hccl_buffsize_ep_mib.value_or(DEFAULT_HCCL_EP_BUFFSIZE_MIB)}",
            'export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"',
            "",
            f"vllm serve {_runtime_shell_string(model_target)} \\",
            f"  --tensor-parallel-size {tp} \\",
            f"  --data-parallel-size {dp} \\",
        ])
        runtime_flags = _runtime_flags(binding, dp=dp, replica_ranks=tp * pp * pcp)
        lines.extend(f"  {flag} \\" for flag in runtime_flags)
        if pp > 1:
            lines.append(f"  --pipeline-parallel-size {pp} \\")
        if ep > 1:
            lines.append("  --enable-expert-parallel \\")
        if dcp > 1:
            lines.append(f"  --decode-context-parallel-size {dcp} \\")
        if pcp > 1:
            lines.append(f"  --prefill-context-parallel-size {pcp} \\")
        kv_xfer = self._resolve_pd_transfer_config(role, phase, tuned_facts)
        if kv_xfer.present:
            lines.append(f"  --kv-transfer-config {quote(encode_json(kv_xfer.value, compact=True, ensure_ascii=True))} \\")
        spec_cfg = resolved_spec if not is_wire_null(resolved_spec) else (
            va_rules.speculative_config if va_rules is not None and va_rules.speculative_enabled else {}
        )
        if spec_cfg:
            lines.append(f"  --speculative-config {quote(encode_json(spec_cfg, compact=True, ensure_ascii=True))} \\")
        no_prefix = (
            tuned_facts.get("enable_prefix_caching") is False
            or (va_rules is not None and "--no-enable-prefix-caching" in va_rules.cli_flags)
        )
        if no_prefix:
            lines.append("  --no-enable-prefix-caching \\")
        if va_rules is not None and va_rules.mm_processor_cache_gb.present:
            mm_cache_flag = f"--mm-processor-cache-gb {va_rules.mm_processor_cache_gb.value}"
            lines.append(f"  {mm_cache_flag} \\")
        if use_replayssm:
            lines.append("  --use-replayssm \\")
        if enforce_eager:
            lines.append("  --enforce-eager \\")
        if tuned_facts.get("enable_chunked_prefill") is True:
            lines.append("  --enable-chunked-prefill \\")
        if tuned_facts.get("enable_eplb") is True:
            lines.append("  --enable-eplb \\")
        if w_fmt.upper() not in _UNQUANTIZED_FORMATS:
            method = str(tuned_facts.get("quant_method") or "").strip().lower()
            if tuned_facts.get("quant_source_format") != "hf_quantization_config":
                method = "ascend"
            elif method not in {"ascend", "fp8", "compressed-tensors", "awq", "gptq", "quark", "mxfp8", "mxfp4"}:
                raise ModelingError(f"launch_checkpoint_quantization_unresolved:{model_name}:{method}")
            lines.append(f"  --quantization {method} \\")
        lines.extend([
            f"  --kv-cache-dtype {kv_flag} \\",
            f"  --max-model-len {max_len} \\",
            f"  --max-num-seqs {max_seqs} \\",
        ])
        if max_batched > 0:
            lines.append(f"  --max-num-batched-tokens {max_batched} \\")
        if block_size > 0:
            lines.append(f"  --block-size {block_size} \\")
        lines.extend([
            f"  --gpu-memory-utilization {gpu_util:g} \\",
            f"  --compilation-config {quote(encode_json(comp_cfg, compact=True, ensure_ascii=True))} \\",
            f"  --additional-config {quote(encode_json(add_cfg, compact=True, ensure_ascii=True))}",
            "",
        ])
        return "\n".join(lines)


def _runtime_shell_string(value: JsonValue) -> str:
    if _TEMPLATE_VAR.fullmatch(str(value)):
        return _render_shell_argument(str(value))
    escaped = re.sub(r'([\\$"\x60])', r'\\\1', str(value))
    return f'"{escaped}"'


def _runtime_flags(binding: Mapping[str, JsonValue], *, dp: int, replica_ranks: int) -> list[str]:
    flags = []
    if host := binding.get("host"):
        flags.append(f"--host {_runtime_shell_string(host)}")
    if not is_wire_null(binding.get("port", JsonNull.NULL)):
        flags.append(f"--port {wire_integer(binding['port'], 'port')}")
    nnodes = wire_integer(binding.get("nnodes", 1), "nnodes")
    node_rank = wire_integer(binding.get("node_rank", 0), "node_rank")
    if nnodes < 1 or not 0 <= node_rank < nnodes:
        raise ModelingError("vllm_ascend_runtime_binding_invalid_node_rank")
    if nnodes > 1:
        local_dp, remainder = divmod(dp, nnodes)
        ranks_per_node = wire_integer(binding.get("ranks_per_node", local_dp * replica_ranks), "ranks_per_node")
        if remainder or local_dp < 1 or ranks_per_node != local_dp * replica_ranks:
            raise ModelingError("vllm_ascend_runtime_binding_inconsistent_local_dp")
        flags.append(f"--data-parallel-size-local {local_dp}")
        if node_rank:
            flags.extend((f"--data-parallel-start-rank {node_rank * local_dp}", "--headless"))
    if address := binding.get("master_addr"):
        flags.append(f"--data-parallel-address {_runtime_shell_string(address)}")
    if not is_wire_null(binding.get("data_parallel_rpc_port", JsonNull.NULL)):
        flags.append(f"--data-parallel-rpc-port {wire_integer(binding['data_parallel_rpc_port'], 'data_parallel_rpc_port')}")
    if profiler_dir := binding.get("profiler_dir"):
        config = encode_json({"profiler": "torch", "torch_profiler_dir": str(profiler_dir)}, ensure_ascii=True)
        flags.append(f"--profiler-config {_render_shell_argument(config)}")
    return flags


__all__ = [
    "SCRIPT_AUDIT_SCHEMA",
    "VllmAscendLaunchCodec",
]
