# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified 6-in-1 zero-execution launch importer producing ``(SimulationSpec, CompositionReceipt)``.

[Role] Single source of truth statically decoding ``vllm serve`` / ``vllm-ascend``,
  ``sglang``, ``mindie-service`` (shell and JSON/YAML ``config.json``), shell
  scripts (``serve.sh``), argv sequences, JSON/YAML launch declarations, and
  Profiler ``capture_meta`` payloads into an immutable L0 ``SimulationSpec``
  paired with a complete ``CompositionReceipt``.
[Invariants] Strictly zero-execution (zero subprocess, zero shell eval, zero
  network I/O). Rejects shell command substitution, pipelines, redirections,
  control flow, arbitrary commands, and YAML alias bombs. Never silently drops
  unconsumed flags: every unconsumed flag/env/key is explicitly classified as
  ``ignored_no_timing_effect`` or ``unmodeled_warning``.
[Timeouts & Locks] Bounded read (<= 8 MiB, <= 100k tokens, depth <= 16); no locks.
[Side-Effect Policy] Read-only over optional local launch file paths.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

import yaml

from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    encode_json,
    parse_json,
    plain_json_value,
)

from . import launch_flags as _lf
from .diagnostics import (
    DiagnosticValue,
    SimDiagnosticError,
    invalid_value_error,
    validate_allowed_keys,
)
from .launch_flags import (
    UNCONSUMED_DISPOSITION_IGNORED,
    UNCONSUMED_DISPOSITION_WARNING,
    LaunchBuildState,
    StackDialect,
    UnconsumedDisposition,
    unconsumed_disposition,
)
from .override_codec import (
    SECTION_VALID_KEYS,
    apply_spec_overrides,
    parse_bool_token,
    parse_graph_mode,
    parse_int_token,
    parse_json_mapping,
)
from .overrides import UNSET, Maybe, UnsetType, is_set
from .receipt import CompositionReceipt, FieldSourceKind, UnconsumedCategory
from .types import (
    AdmissionTier,
    HardwareTarget,
    InlineModelConfig,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from .validation import canonical_quant_token_for_spec, coerce_quant_spec

LaunchSource: TypeAlias = str | Path | Sequence[str] | Mapping[str, JsonTree]

_DEFAULT_LAUNCH_SKU: Final[str] = "Ascend910_9362"
_MAX_SCRIPT_BYTES: Final[int] = 8 * 1024 * 1024
_MAX_TOKENS: Final[int] = 100_000
_MAX_TREE_DEPTH: Final[int] = 16
_MIN_PYTHON_MODULE_ARGV_LEN: Final[int] = 3

_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SHELL_EXEC_RE: Final[re.Pattern[str]] = re.compile(r"\$\(|`|\$\(\(")
_SHELL_VAR_RE: Final[re.Pattern[str]] = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|([A-Za-z_][A-Za-z0-9_]*))")
_TEMPLATE_GUARD_RE: Final[re.Pattern[str]] = re.compile(r'^:\s*"\$\{([A-Za-z_][A-Za-z0-9_]*):\?[^"\n]*\}"\s*$', re.M)
_HEREDOC_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?P<command>(?:(?:ba)?sh|cat)\b.*?)\s*<<(?P<tabs>-?)\s*['\"]?(?P<end>[A-Za-z_][\w-]*)['\"]?\s*(?:#.*)?$"
)
_DOUBLE_QUOTE_ESCAPES: Final[frozenset[str]] = frozenset({'"', "\\", "$", "`"})
_SHELL_CONTROL_WORDS: Final[frozenset[str]] = frozenset({
    "if", "then", "else", "elif", "fi", "case", "esac", "for", "while", "until",
    "select", "do", "done", "function", "{", "}", "!", "eval", "exec", "source", ".",
})
_BENIGN_SCRIPT_BUILTINS: Final[frozenset[str]] = frozenset({"set", ":", "unset", "ulimit"})
_DOCKER_VALUE_OPTS: Final[frozenset[str]] = frozenset({"-e", "--env", "-v", "--volume", "-p", "--publish", "--name", "--net", "--network", "--device", "--ipc", "--shm-size", "--workdir", "-w", "--cap-add", "--security-opt", "--group-add", "--user", "-u", "--hostname"})
_DOCKER_SWITCH_OPTS: Final[frozenset[str]] = frozenset({"--rm", "--privileged", "--init", "-i", "-t", "-d", "-it", "-dit", "--tty", "--detach"})
_ALLOWED_PYTHON_MODULES: Final[Mapping[str, StackDialect]] = MappingProxyType({"vllm.entrypoints.openai.api_server": "vllm", "vllm.entrypoints.api_server": "vllm", "vllm.entrypoints.cli.main": "vllm", "sglang.launch_server": "sglang"})
_MINDIE_CMD_NAMES: Final[frozenset[str]] = frozenset({"mindie-service", "mindieservice_daemon", "mindieserv_daemon", "mindie"})
_YAML_LAUNCH_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(?:argv|serve_argv|model|model_ref|model-ref|ServerConfig|BackendConfig|kind)\s*:", re.M)
_FLAT_JSON_TO_CLI: Final[Mapping[str, str]] = MappingProxyType({
    "model": "--model", "model_key": "--model", "model_ref": "--model", "model_path": "--model",
    "tensor_parallel_size": "--tensor-parallel-size", "data_parallel_size": "--data-parallel-size",
    "expert_parallel_size": "--expert-parallel-size", "pipeline_parallel_size": "--pipeline-parallel-size",
    "prefill_context_parallel_size": "--prefill-context-parallel-size", "decode_context_parallel_size": "--decode-context-parallel-size",
    "quantization": "--quantization", "quant": "--quantization", "kv_cache_dtype": "--kv-cache-dtype",
    "kv_dtype": "--kv-cache-dtype", "indexer_kv_dtype": "--indexer-kv-dtype", "block_size": "--block-size",
    "max_model_len": "--max-model-len", "max_num_seqs": "--max-num-seqs",
    "max_num_batched_tokens": "--max-num-batched-tokens", "deployment_mode": "--deployment-mode", "role": "--deployment-mode",
    "served_model_name": "--served-model-name", "served-model-name": "--served-model-name",
})
_CAPTURE_OPERATIONAL_KEYS: Final[frozenset[str]] = frozenset({
    "case_id", "pool_entry_id", "host_alias", "image_digest", "driver_version", "vllm_ascend_git_sha", "schema", "weights_mode", "runner_rc", "witness_verified", "provenance_verified", "config_sha256",
    "model_config_sha256", "capture_id", "run_id", "label", "tag", "profiled_phase", "binding_log_excerpt", "server_log_highlights", "tier", "image_track", "release_track", "coupling_id", "status", "passed",
    "rank", "rank_source", "effective_quant_verified", "quant_requested", "kv_dtype_requested", "parallel_strategy", "effective_bs_alert", "effective_bs_per_dp", "bs_per_dp", "receipt_timing", "scaling", "speculative", "deploy_offload", "graph_fusion",
})
_CAPTURE_UNMODELED_KEYS: Final[frozenset[str]] = frozenset({"memory_profile", "gpu_memory_utilization", "kv_cache_memory_bytes", "num_gpu_blocks_override", "kv_pool_storage"})


def _dynamic_shell_error(
    offending: DiagnosticValue, reason: str, *, fix: str = "Supply static literal launch arguments without shell execution.",
) -> SimDiagnosticError:
    return invalid_value_error("launch.source", offending, reason=reason, suggested_fix=fix, code="SIM_LAUNCH_DYNAMIC_SHELL_FORBIDDEN")


def _as_obj_map(val: JsonTree) -> dict[str, JsonTree] | None:
    return {str(k): v for k, v in val.items()} if isinstance(val, Mapping) else None


def _as_obj_list(val: JsonTree) -> list[JsonTree] | None:
    return list(val) if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else None


def _extract_heredocs(raw_text: str) -> tuple[str, dict[str, str]]:
    lines = iter(raw_text.splitlines(keepends=True))
    script: list[str] = []
    configs: dict[str, str] = {}
    for line in lines:
        match = _HEREDOC_RE.fullmatch(line.rstrip("\r\n"))
        if match is None:
            script.append(line)
            continue
        cmd_parts, strip_tabs, end_marker = str(match.group("command")).split(), bool(match.group("tabs")), str(match.group("end"))
        body: list[str] = []
        for content in lines:
            row = content.lstrip("\t") if strip_tabs else content
            if row.rstrip("\r\n") == end_marker:
                break
            body.append(row)
        else:
            raise _dynamic_shell_error(line, "Unterminated heredoc in launch script.")
        if cmd_parts in (["bash"], ["sh"]):
            script.extend((*body, "\n"))
        elif cmd_parts[:2] == ["cat", ">"] and len(cmd_parts) == 3:
            configs[cmd_parts[2].strip("'\"")] = "".join(body)
        else:
            raise _dynamic_shell_error(line, "Unsupported heredoc redirection in zero-execution mode.")
    return "".join(script), configs


def _split_shell_commands(raw_text: str) -> list[list[list[tuple[str, str]]]]:
    commands: list[list[list[tuple[str, str]]]] = []
    cmd: list[list[tuple[str, str]]] = []
    tok: list[tuple[str, str]] = []
    buf: list[str] = []
    tok_started = in_single = in_double = False
    idx, length, token_count = 0, len(raw_text), 0

    def flush_seg(quote_kind: str) -> None:
        if buf:
            tok.append(("".join(buf), quote_kind))
            buf.clear()

    def flush_tok() -> None:
        nonlocal tok_started, token_count
        flush_seg("single" if in_single else ("double" if in_double else "none"))
        if tok_started:
            token_count += 1
            if token_count > _MAX_TOKENS:
                raise invalid_value_error("launch.source", token_count, reason="Launch script exceeds 100k token bound.", suggested_fix="Provide a concise script.")
            cmd.append(list(tok))
            tok.clear()
            tok_started = False

    def flush_cmd() -> None:
        flush_tok()
        if cmd:
            first = cmd[0]
            if len(first) == 1 and first[0][1] == "none" and first[0][0] in _SHELL_CONTROL_WORDS:
                raise _dynamic_shell_error(first[0][0], f"Shell keyword {first[0][0]!r} is forbidden in zero-execution mode.")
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
        elif in_double:
            if ch == '"':
                flush_seg("double")
                in_double = False
                idx += 1
            elif ch == "\\" and idx + 1 < length and (nxt := raw_text[idx + 1]) in (_DOUBLE_QUOTE_ESCAPES | {"\n"}):
                if nxt in {"$", "`"}:
                    flush_seg("double")
                    tok.append((nxt, "single"))
                elif nxt != "\n":
                    buf.append(nxt)
                idx += 2
            else:
                buf.append(ch)
                idx += 1
        elif ch == "\\" and idx + 1 < length:
            nxt = raw_text[idx + 1]
            if nxt == "\n":
                idx += 2
            elif nxt == "\r" and idx + 2 < length and raw_text[idx + 2] == "\n":
                idx += 3
            else:
                tok_started = True
                if nxt in {"$", "`"}:
                    flush_seg("none")
                    tok.append((nxt, "single"))
                else:
                    buf.append(nxt)
                idx += 2
        elif ch == "#" and not tok_started:
            while idx < length and raw_text[idx] != "\n":
                idx += 1
        elif ch in {"'", '"', "\n", ";", " ", "\t", "\r"}:
            if ch in {"'", '"'}:
                flush_seg("none")
                in_single, in_double, tok_started = (ch == "'"), (ch == '"'), True
            elif ch in {"\n", ";"}:
                flush_cmd()
            else:
                flush_tok()
            idx += 1
        elif ch in "&|<>()":
            raise _dynamic_shell_error(ch, f"Shell operator {ch!r} is forbidden in zero-execution mode.")
        else:
            tok_started = True
            buf.append(ch)
            idx += 1

    if in_single or in_double:
        raise invalid_value_error("launch.source", raw_text[:120], reason="Malformed shell quoting: unterminated quote.", suggested_fix="Fix unbalanced quotes.")
    flush_cmd()
    return commands


def _expand_static_command(raw_cmd: list[list[tuple[str, str]]], shell_vars: Mapping[str, str], state: LaunchBuildState) -> list[str]:
    tokens: list[str] = []
    expanded_bytes = 0
    for raw_tok in raw_cmd:
        pieces: list[str] = []
        all_unquoted, expanded_any = True, False
        for seg, quote_kind in raw_tok:
            expanded_bytes += len(seg)
            if expanded_bytes > _MAX_SCRIPT_BYTES:
                raise invalid_value_error("launch.source", expanded_bytes, reason="Expanded launch exceeds 8 MiB bound.", suggested_fix="Reduce variable size.")
            if quote_kind != "none":
                all_unquoted = False
            if quote_kind == "single":
                pieces.append(seg)
                continue
            if _SHELL_EXEC_RE.search(seg):
                raise _dynamic_shell_error(seg, "Dynamic shell command/arithmetic substitution is forbidden.")

            def _replace(match: re.Match[str]) -> str:
                nonlocal expanded_any, expanded_bytes
                name, default_val = match.group(1) or match.group(3) or "", match.group(2)
                if name in shell_vars:
                    expanded_any = True
                    val = shell_vars[name]
                    expanded_bytes += len(val) - len(match.group(0))
                    if expanded_bytes > _MAX_SCRIPT_BYTES:
                        raise invalid_value_error("launch.source", expanded_bytes, reason="Expanded launch exceeds 8 MiB bound.", suggested_fix="Reduce variable size.")
                    return val
                if default_val is not None:
                    expanded_any = True
                    state.record_norm(f"shell_var.{name}", match.group(0), default_val, f"Resolved static default for ${{{name}:-...}}.", rule_id="LAUNCH_SHELL_VAR_DEFAULT")
                    return default_val
                raise _dynamic_shell_error(match.group(0), f"Unresolved shell variable {match.group(0)!r} is forbidden.", fix="Assign literal value or provide ${VAR:-default}.")

            pieces.append(_SHELL_VAR_RE.sub(_replace, seg))
        joined = "".join(pieces)
        tokens.extend(joined.split()) if (all_unquoted and expanded_any) else tokens.append(joined)
    return tokens


def _unwrap_launcher_wrappers(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    env: dict[str, str] = {}
    cur = list(tokens)
    while cur and cur[0] in {"nohup", "env"}:
        if cur[0] == "env":
            pos = 1
            while pos < len(cur) and (env_m := _ENV_ASSIGN_RE.fullmatch(cur[pos])) is not None:
                env[env_m.group(1)] = env_m.group(2)
                pos += 1
            cur = cur[pos:]
        else:
            cur = cur[1:]
    if cur[:3] == ["ray", "job", "submit"]:
        return (cur[cur.index("--") + 1:] if "--" in cur else []), env
    if cur[:2] != ["docker", "run"]:
        return cur, env
    pos = 2
    while pos < len(cur) and cur[pos].startswith("-"):
        name, sep, value = cur[pos].partition("=")
        pos += 1
        if name in _DOCKER_VALUE_OPTS and not sep:
            if pos >= len(cur):
                raise invalid_value_error("launch.source", name, reason="Missing docker option value.", suggested_fix="Supply option value.")
            value, pos = cur[pos], pos + 1
        elif name not in (_DOCKER_VALUE_OPTS | _DOCKER_SWITCH_OPTS):
            raise _dynamic_shell_error(name, f"Unsupported docker run option {name!r}.")
        if name in {"-e", "--env"}:
            key, assigned, env_val = value.partition("=")
            if not assigned:
                raise _dynamic_shell_error(value, "Docker -e without literal value is forbidden.")
            env[key] = env_val
    return cur[pos + 1:], env


def _classify_launcher(tokens: Sequence[str]) -> tuple[StackDialect | None, list[str]]:
    items = list(tokens)
    if not items:
        return None, []
    head = Path(items[0]).name
    if head in {"vllm", "vllm-ascend"}:
        rest = items[1:]
        return "vllm", (rest[1:] if rest and rest[0] in {"serve", "bench"} else rest)
    if head == "serve":
        return "vllm", items[1:]
    if head == "sglang":
        rest = items[1:]
        return "sglang", (rest[1:] if rest and rest[0] == "serve" else rest)
    if head in _MINDIE_CMD_NAMES:
        rest = items[1:]
        return "mindie_service", (rest[1:] if rest and rest[0] == "serve" else rest)
    if head in {"python", "python3"} and len(items) >= _MIN_PYTHON_MODULE_ARGV_LEN and items[1] == "-m":
        mod = items[2]
        if mod in _ALLOWED_PYTHON_MODULES:
            return _ALLOWED_PYTHON_MODULES[mod], items[_MIN_PYTHON_MODULE_ARGV_LEN:]
        if mod.startswith("vllm."):
            return "vllm", items[_MIN_PYTHON_MODULE_ARGV_LEN:]
        if mod.startswith("sglang."):
            return "sglang", items[_MIN_PYTHON_MODULE_ARGV_LEN:]
    return None, []


def _tokenize_shell(text: str, state: LaunchBuildState) -> tuple[dict[str, str], list[str], StackDialect | None, dict[str, str]]:
    if "{{" in text or "{%" in text:
        raise _dynamic_shell_error(text[:80], "Unresolved template markers ({{ / {%) are forbidden.")
    if _SHELL_EXEC_RE.search(text):
        raise _dynamic_shell_error(text[:120], "Dynamic shell command substitution ($(...) or backticks) is forbidden.")
    script, heredoc_configs = _extract_heredocs(text)
    shell_vars: dict[str, str] = {}
    for guard_match in _TEMPLATE_GUARD_RE.finditer(script):
        gname = str(guard_match.group(1))
        shell_vars[gname] = encode_json(f"${{{gname}}}", ensure_ascii=True) if gname.endswith("_JSON") else f"${{{gname}}}"
    script = _TEMPLATE_GUARD_RE.sub("", script)

    env_map: dict[str, str] = {}
    argv_tokens: list[str] = []
    dialect: StackDialect | None = None
    for raw_cmd in _split_shell_commands(script):
        tokens = _expand_static_command(raw_cmd, shell_vars, state)
        if not tokens:
            continue
        if tokens[0] in _BENIGN_SCRIPT_BUILTINS:
            if tokens[0] == "unset":
                for name in tokens[1:]:
                    shell_vars.pop(name, None)
                    env_map.pop(name, None)
            continue
        if tokens[0] == "export":
            for item in tokens[1:]:
                if (exp_m := _ENV_ASSIGN_RE.match(item)) is not None:
                    shell_vars[exp_m.group(1)] = env_map[exp_m.group(1)] = exp_m.group(2)
            continue
        idx, cmd_env = 0, {}
        while idx < len(tokens) and (env_m := _ENV_ASSIGN_RE.match(tokens[idx])) is not None:
            cmd_env[env_m.group(1)] = env_m.group(2)
            idx += 1
        if idx == len(tokens):
            shell_vars.update(cmd_env)
            env_map.update(cmd_env)
            continue
        unwrapped, wrap_env = _unwrap_launcher_wrappers(tokens[idx:])
        found_dialect, stripped = _classify_launcher(unwrapped)
        if found_dialect is None:
            bad = unwrapped[0] if unwrapped else tokens[idx]
            raise _dynamic_shell_error(bad, f"Unrecognized or non-launcher shell command {bad!r} is forbidden.")
        env_map.update(cmd_env)
        env_map.update(wrap_env)
        dialect, argv_tokens = found_dialect, stripped
    return env_map, argv_tokens, dialect, heredoc_configs


def _parse_argv(state: LaunchBuildState, argv: Sequence[str], *, strip_prefix: bool = True) -> None:
    if strip_prefix:
        dialect, stripped = _classify_launcher(argv)
        if dialect is not None and dialect != "vllm" and not is_set(state.env.stack):
            state.env = replace(state.env, stack=dialect)
            state.record_field("env.stack", dialect, "launch_cli", source_ref="argv[launcher]")
        tokens = stripped if dialect is not None else list(argv)
    else:
        tokens = list(argv)

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if not tok.startswith("-"):
            if not state.model:
                state.model = tok
                state.record_field("model", tok, "launch_cli", source_ref="argv[model]")
            else:
                state.record_unconsumed(tok, "", "cli", "unknown", "Extra positional argument not consumed.")
            continue
        flag, sep, val = tok.partition("=")
        has_val = bool(sep)
        if not sep:
            if flag == "-ep":
                if idx < len(tokens) and tokens[idx].isdecimal():
                    val, idx, has_val = tokens[idx], idx + 1, True
            elif flag == "--served-model-name":
                names: list[str] = []
                while idx < len(tokens) and not tokens[idx].startswith("-"):
                    names.append(tokens[idx])
                    idx += 1
                val, has_val = ",".join(names), bool(names)
            elif flag not in _lf.BARE_BOOL_FLAGS and idx < len(tokens) and not tokens[idx].startswith("-"):
                val, idx, has_val = tokens[idx], idx + 1, True
        _lf.consume_cli_flag(state, flag, val, has_value=has_val)
    _lf.flush_dotted_configs(state, "launch_cli")


def _safe_yaml_load(raw_text: str) -> JsonTree:
    if "{{" in raw_text or "{%" in raw_text:
        raise _dynamic_shell_error("jinja_template", "Template expressions are forbidden in zero-execution mode.")
    try:
        depth = 0
        for index, event in enumerate(yaml.parse(raw_text), 1):
            if index > _MAX_TOKENS:
                raise invalid_value_error("launch.source", index, reason="YAML exceeds token bound.", suggested_fix="Provide compact YAML.")
            match event:
                case yaml.events.AliasEvent():
                    raise _dynamic_shell_error("yaml_alias", "YAML aliases are forbidden in zero-execution mode.")
                case yaml.events.MappingStartEvent() | yaml.events.SequenceStartEvent():
                    if event.anchor:
                        raise _dynamic_shell_error("yaml_anchor", "YAML anchors are forbidden in zero-execution mode.")
                    depth += 1
                    if depth > _MAX_TREE_DEPTH:
                        raise invalid_value_error("launch.source", depth, reason="YAML nesting depth exceeds bound.", suggested_fix="Flatten YAML.")
                case yaml.events.ScalarEvent() if event.anchor:
                    raise _dynamic_shell_error("yaml_anchor", "YAML anchors are forbidden in zero-execution mode.")
                case yaml.events.MappingEndEvent() | yaml.events.SequenceEndEvent():
                    depth -= 1
        loaded: JsonTree = yaml.safe_load(raw_text)
        return loaded
    except yaml.YAMLError as exc:
        raise invalid_value_error("launch.source", raw_text[:120], reason=f"Invalid YAML launch declaration: {exc}", suggested_fix="Provide valid YAML.") from exc


def _parse_mindie_service_mapping(state: LaunchBuildState, raw: Mapping[str, JsonTree]) -> None:
    if not is_set(state.env.stack):
        state.env = replace(state.env, stack="mindie_service")
        state.record_field("env.stack", "mindie_service", "launch_json", source_ref="ServerConfig")
    if (server := _as_obj_map(raw.get("ServerConfig"))) is not None:
        for key in sorted(server):
            cat: UnconsumedCategory = "routing" if key in {"ipAddress", "managementIpAddress", "port", "managementPort", "metricsPort"} else "operational"
            state.record_unconsumed(f"ServerConfig.{key}", str(server[key]), "json", cat, "MindIE-Service server config.")
    if (backend := _as_obj_map(raw.get("BackendConfig"))) is None:
        return
    if (dev_ids := _as_obj_list(backend.get("npuDeviceIds"))):
        flat: list[JsonTree] = [x for g in dev_ids for x in (_as_obj_list(g) or [g])]
        if flat:
            state.inferred_devices = len(flat)
            state.record_field("hardware.num_devices", len(flat), "launch_json", source_ref="BackendConfig.npuDeviceIds")
    if (deploy := _as_obj_map(backend.get("ModelDeployConfig"))) is not None:
        if "maxSeqLen" in deploy:
            v = _lf.parse_human_int_token(deploy["maxSeqLen"], "workload.max_model_len")
            state.workload = replace(state.workload, max_model_len=v)
            state.record_field("workload.max_model_len", v, "launch_json", source_ref="ModelDeployConfig.maxSeqLen")
        if "maxInputTokenLen" in deploy:
            v = _lf.parse_human_int_token(deploy["maxInputTokenLen"], "workload.prompt_tokens")
            state.workload = replace(state.workload, prompt_tokens=v)
            state.record_field("workload.prompt_tokens", v, "launch_json", source_ref="ModelDeployConfig.maxInputTokenLen")
        models = _as_obj_list(deploy.get("ModelConfig"))
        if (first := _as_obj_map(models[0]) if models else None) is not None:
            if isinstance(mname := first.get("modelName") or first.get("modelWeightPath"), str) and mname.strip():
                state.model = mname.strip()
                state.record_field("model", state.model, "launch_json", source_ref="ModelConfig[0]")
            if "worldSize" in first:
                ws = parse_int_token(first["worldSize"], "parallel.tp")
                state.parallel, state.inferred_devices = replace(state.parallel, tp=ws), max(state.inferred_devices, ws)
                state.record_field("parallel.tp", ws, "launch_json", source_ref="ModelConfig[0].worldSize")
            if par_sub := {str(k): first[k] for k in ("tp", "dp", "ep", "pp") if k in first}:
                _apply_parallel_mapping(state, par_sub, "launch_json")
            if isinstance(qtype := first.get("quantType"), str) and qtype.strip():
                state.opt = replace(state.opt, quant=qtype.strip())
                state.record_field("opt.quant", qtype.strip(), "launch_json", source_ref="ModelConfig[0].quantType")
            if isinstance(praw := first.get("plugin_params"), str) and praw.strip().startswith("{"):
                pmap = parse_json_mapping(praw, "ModelConfig.plugin_params")
                if pmap.get("plugin_type") == "mtp" and "num_speculative_tokens" in pmap:
                    _lf.apply_speculative_config(state, {"method": "mtp", "num_speculative_tokens": pmap["num_speculative_tokens"]}, "launch_json")
    if (sched := _as_obj_map(backend.get("ScheduleConfig"))) is not None:
        sched_map: dict[str, tuple[str, Callable[[WorkloadSpec, int], WorkloadSpec]]] = {"maxBatchSize": ("max_num_seqs", lambda w, v: replace(w, max_num_seqs=v)), "cacheBlockSize": ("block_size", lambda w, v: replace(w, block_size=v)), "maxPrefillTokens": ("max_num_batched_tokens", lambda w, v: replace(w, max_num_batched_tokens=v))}
        for key in sorted(sched):
            val = sched[key]
            if key in sched_map:
                fld, setter = sched_map[key]
                v = _lf.parse_human_int_token(val, f"workload.{fld}")
                state.workload = setter(state.workload, v)
                state.record_field(f"workload.{fld}", v, "launch_json", source_ref=f"ScheduleConfig.{key}")
            else:
                cat_s: UnconsumedCategory = "operational" if key == "supportSelectBatch" else "unknown"
                state.record_unconsumed(f"ScheduleConfig.{key}", str(val), "json", cat_s, "MindIE-Service ScheduleConfig key.")


_PAR_INT_SETTERS: Final[Mapping[str, tuple[str, Callable[[ParallelSpec], Maybe[int]], Callable[[ParallelSpec, int], ParallelSpec]]]] = MappingProxyType({
    "tp": ("tp", lambda p: p.tp, lambda p, v: replace(p, tp=v)),
    "dp": ("dp", lambda p: p.dp, lambda p, v: replace(p, dp=v)),
    "pp": ("pp", lambda p: p.pp, lambda p, v: replace(p, pp=v)),
    "pcp": ("pcp", lambda p: p.pcp, lambda p, v: replace(p, pcp=v)),
    "dcp": ("dcp", lambda p: p.dcp, lambda p, v: replace(p, dcp=v)),
    "cp": ("dcp", lambda p: p.dcp, lambda p, v: replace(p, dcp=v)),
    "ep_size": ("ep", lambda p: p.ep, lambda p, v: replace(p, ep=v)),
})
_WL_INT_SPECS: Final[tuple[tuple[str, tuple[str, ...], Callable[[WorkloadSpec], Maybe[int]], Callable[[WorkloadSpec, int], WorkloadSpec]], ...]] = (
    ("concurrency", ("concurrency", "conc", "batch_size"), lambda w: w.concurrency, lambda w, v: replace(w, concurrency=v)),
    ("prompt_tokens", ("prompt_tokens", "prompt_tokens_req", "context_len"), lambda w: w.prompt_tokens, lambda w, v: replace(w, prompt_tokens=v)),
    ("output_tokens", ("output_tokens", "max_tokens"), lambda w: w.output_tokens, lambda w, v: replace(w, output_tokens=v)),
    ("prefix_tokens", ("prefix_tokens",), lambda w: w.prefix_tokens, lambda w, v: replace(w, prefix_tokens=v)),
    ("block_size", ("block_size",), lambda w: w.block_size, lambda w, v: replace(w, block_size=v)),
    ("max_model_len", ("max_model_len",), lambda w: w.max_model_len, lambda w, v: replace(w, max_model_len=v)),
    ("max_num_seqs", ("max_num_seqs",), lambda w: w.max_num_seqs, lambda w, v: replace(w, max_num_seqs=v)),
    ("max_num_batched_tokens", ("max_num_batched_tokens",), lambda w: w.max_num_batched_tokens, lambda w, v: replace(w, max_num_batched_tokens=v)),
)


def _apply_parallel_mapping(state: LaunchBuildState, payload: Mapping[str, JsonTree], source: FieldSourceKind) -> None:
    for key in sorted(payload):
        val = payload[key]
        if val is None:
            continue
        if key in _PAR_INT_SETTERS:
            target, getter, setter = _PAR_INT_SETTERS[key]
            if not is_set(getter(state.parallel)):
                v = parse_int_token(val, f"parallel.{target}")
                state.parallel = setter(state.parallel, v)
                state.record_field(f"parallel.{target}", v, source, source_ref=f"parallel.{key}")
        elif key == "ep":
            if type(val) is bool:
                if val:
                    state.enable_ep_flag = True
                elif not is_set(state.parallel.ep):
                    state.parallel = replace(state.parallel, ep=1)
            elif not is_set(state.parallel.ep):
                v = parse_int_token(val, "parallel.ep")
                state.parallel = replace(state.parallel, ep=v)
                state.record_field("parallel.ep", v, source, source_ref="parallel.ep")
        elif key == "sp" and not is_set(state.parallel.sp):
            sp = parse_bool_token(val, "parallel.sp")
            state.parallel = replace(state.parallel, sp=sp)
            state.record_field("parallel.sp", sp, source, source_ref="parallel.sp")


def _apply_workload_mapping(state: LaunchBuildState, payload: Mapping[str, JsonTree], source: FieldSourceKind) -> None:
    for target, keys, getter, setter in _WL_INT_SPECS:
        if is_set(getter(state.workload)):
            continue
        for key in keys:
            if payload.get(key) is not None:
                v = _lf.parse_human_int_token(payload[key], f"workload.{target}")
                state.workload = setter(state.workload, v)
                state.record_field(f"workload.{target}", v, source, source_ref=f"workload.{key}")
                break


def _apply_scaling_receipt(state: LaunchBuildState, payload: Mapping[str, JsonTree]) -> None:
    if (v := payload.get("scaled_experts")) is not None:
        n = parse_int_token(v, "expert.n_routed_experts")
        state.expert = replace(state.expert, n_routed_experts=n)
        state.record_field("expert.n_routed_experts", n, "launch_json", source_ref="scaling_receipt.scaled_experts")
    if (v := payload.get("top_k_preserved")) is not None:
        k = parse_int_token(v, "expert.num_experts_per_tok")
        state.expert = replace(state.expert, num_experts_per_tok=k)
        state.record_field("expert.num_experts_per_tok", k, "launch_json", source_ref="scaling_receipt.top_k_preserved")
    if (v := payload.get("ep_size")) is not None and not is_set(state.parallel.ep):
        ep = parse_int_token(v, "parallel.ep")
        state.parallel = replace(state.parallel, ep=ep)
        state.record_field("parallel.ep", ep, "launch_json", source_ref="scaling_receipt.ep_size")
    if (v := payload.get("pp_layer_partition")) is not None:
        part = _lf.parse_pp_partition_token(v, "parallel.pp_layer_partition")
        state.parallel = replace(state.parallel, pp_layer_partition=part)
        state.record_field("parallel.pp_layer_partition", part, "launch_json", source_ref="scaling_receipt.pp_layer_partition")
    if (v := payload.get("scaled_layers")) is not None and not is_set(state.expert.layers):
        layers = parse_int_token(v, "expert.layers")
        state.expert = replace(state.expert, layers=layers)
        state.record_field("expert.layers", layers, "launch_json", source_ref="scaling_receipt.scaled_layers")


def _apply_hardware_mapping(state: LaunchBuildState, hw_map: Mapping[str, JsonTree]) -> None:
    validate_allowed_keys(hw_map, SECTION_VALID_KEYS["hardware"], section="hardware")
    sku = str(hw_map["sku"]) if "sku" in hw_map else _DEFAULT_LAUNCH_SKU
    num_dev = parse_int_token(hw_map["num_devices"], "hardware.num_devices") if "num_devices" in hw_map else 1
    rpn: Maybe[int] = parse_int_token(hw_map["ranks_per_node"], "hardware.ranks_per_node") if "ranks_per_node" in hw_map else UNSET
    preset: Maybe[str] = str(hw_map["topology_preset"]) if "topology_preset" in hw_map else UNSET
    spod: Maybe[int] = parse_int_token(hw_map["superpod_size"], "hardware.superpod_size") if "superpod_size" in hw_map else UNSET
    state.hardware = HardwareTarget(sku=sku, num_devices=num_dev, ranks_per_node=rpn, topology_preset=preset, superpod_size=spod)
    state.record_field("hardware.sku", sku, "launch_json", source_ref="hardware.sku")


def _apply_env_dicts(state: LaunchBuildState, container: Mapping[str, JsonTree]) -> None:
    for env_key in ("env", "launch_env", "env_vars", "hccl_comm_config"):
        if (sub_env := _as_obj_map(container.get(env_key))) is not None:
            _lf.apply_env_vars(state, {k: str(v) for k, v in sub_env.items()}, "launch_json")


def _apply_mapping_key(state: LaunchBuildState, key: str, val: JsonTree) -> None:
    if key == "hardware" and (hw_map := _as_obj_map(val)) is not None:
        _apply_hardware_mapping(state, hw_map)
    elif key in {"hw_sku", "chip", "npu_type"} and state.hardware is None and str(val).strip():
        sku = str(val).strip()
        state.hardware = HardwareTarget(sku=sku, num_devices=max(1, state.inferred_devices))
        state.record_field("hardware.sku", sku, "launch_json", source_ref=key)
    elif key in {"devices", "devices_used"} and (dev_list := _as_obj_list(val)):
        state.inferred_devices = max(state.inferred_devices, len(dev_list))
        state.record_field("hardware.num_devices", len(dev_list), "launch_json", source_ref=key)
    elif key in _lf.CONFIG_HANDLERS:
        _lf.CONFIG_HANDLERS[key](state, parse_json_mapping(val, key), "launch_json")
    elif key == "scaling_receipt" and (sc_map := _as_obj_map(val)) is not None:
        _apply_scaling_receipt(state, sc_map)
    elif key in {"parallel", "d_parallel"} and (p_map := _as_obj_map(val)) is not None:
        _apply_parallel_mapping(state, p_map, "launch_json")
    elif key in {"workload", "sweep_point"} and (w_map := _as_obj_map(val)) is not None:
        _apply_workload_mapping(state, w_map, "launch_json")
    elif key in {"HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode", "hcclOpExpansionMode"}:
        if (mode := _lf.parse_launch_hccl_mode(val, "env.hccl_op_expansion_mode")) is not None:
            state.env = replace(state.env, hccl_op_expansion_mode=mode)
            state.record_field("env.hccl_op_expansion_mode", mode, "launch_json", source_ref=key)
    elif key in {"cann_version", "stack_pin", "stack_version", "stack"} and str(val).strip():
        text = str(val).strip()
        fld = "cann_version" if key == "cann_version" else ("stack" if key == "stack" else "stack_pin")
        state.env = replace(state.env, cann_version=text) if fld == "cann_version" else (replace(state.env, stack=text) if fld == "stack" else replace(state.env, stack_pin=text))
        state.record_field(f"env.{fld}", text, "launch_json", source_ref=key)
    elif key == "cudagraph_mode" and not is_set(state.opt.graph_capture):
        gm = parse_graph_mode(str(val), "opt.graph_capture")
        state.opt = replace(state.opt, graph_capture=gm)
        state.record_field("opt.graph_capture", gm, "launch_json", source_ref=key)
    elif key == "cudagraph_capture_sizes" and not is_set(state.opt.cudagraph_capture_sizes):
        sizes = _lf.parse_capture_sizes_token(val, "opt.cudagraph_capture_sizes")
        state.opt = replace(state.opt, cudagraph_capture_sizes=sizes)
        state.record_field("opt.cudagraph_capture_sizes", sizes, "launch_json", source_ref=key)
    elif key in {"enable_super_kernel", "enable_static_kernel"} and not is_set(state.opt.enable_super_kernel):
        flag = parse_bool_token(val, "opt.enable_super_kernel")
        state.opt = replace(state.opt, enable_super_kernel=flag)
        state.record_field("opt.enable_super_kernel", flag, "launch_json", source_ref=key)
        if key == "enable_static_kernel":
            state.record_norm("opt.enable_super_kernel", key, "opt.enable_super_kernel", "Normalized enable_static_kernel alias to opt.enable_super_kernel.", rule_id="LAUNCH_SUPER_KERNEL_ALIAS", source_ref=key)
    elif key in {"mix_placement", "enable_force_eplb"}:
        is_mix = key == "mix_placement"
        fld = "mix_placement" if is_mix else "force_eplb"
        if not is_set(state.opt.mix_placement if is_mix else state.opt.force_eplb):
            flag = parse_bool_token(val, f"opt.{fld}")
            state.opt = replace(state.opt, mix_placement=flag) if is_mix else replace(state.opt, force_eplb=flag)
            state.record_field(f"opt.{fld}", flag, "launch_json", source_ref=key)
    elif key in {"verified_layer_count", "layers"} and not is_set(state.expert.layers):
        layers = parse_int_token(val, "expert.layers")
        state.expert = replace(state.expert, layers=layers)
        state.record_field("expert.layers", layers, "launch_json", source_ref=key)
    elif key == "enable_expert_parallel" and parse_bool_token(val, "parallel.ep"):
        state.enable_ep_flag = True
        state.record_field("parallel.ep", "auto_from_enable_expert_parallel", "launch_json", source_ref=key)
    elif key == "enforce_eager" and parse_bool_token(val, "opt.graph_capture"):
        state.opt = replace(state.opt, graph_capture="eager")
        state.record_field("opt.graph_capture", "eager", "launch_json", source_ref=key)
        state.record_norm("opt.graph_capture", "enforce_eager=true", "eager", "Normalized enforce_eager=true to eager.", rule_id="LAUNCH_ENFORCE_EAGER")
    elif key == "recompute_scheduler_enable":
        flag = parse_bool_token(val, "workload.recompute_scheduler_enable")
        state.workload = replace(state.workload, recompute_scheduler_enable=flag)
        state.record_field("workload.recompute_scheduler_enable", flag, "launch_json", source_ref=key)
    elif key == "scheduler_config" and (s_map := _as_obj_map(val)) is not None:
        if "recompute_scheduler_enable" in s_map and s_map["recompute_scheduler_enable"] is not None:
            flag = parse_bool_token(s_map["recompute_scheduler_enable"], "workload.recompute_scheduler_enable")
            state.workload = replace(state.workload, recompute_scheduler_enable=flag)
            state.record_field("workload.recompute_scheduler_enable", flag, "launch_json", source_ref="scheduler_config.recompute_scheduler_enable")
    elif key in {"enable_chunked_prefill", "async_scheduling", "enable_prefix_caching"}:
        flag = parse_bool_token(val, f"workload.{key}")
        fld = "chunked_prefill" if key == "enable_chunked_prefill" else ("async_scheduling" if key == "async_scheduling" else "prefix_cache")
        state.workload = replace(state.workload, chunked_prefill=flag) if fld == "chunked_prefill" else (replace(state.workload, async_scheduling=flag) if fld == "async_scheduling" else replace(state.workload, prefix_cache=flag))
        state.record_field(f"workload.{fld}", flag, "launch_json", source_ref=key)
    elif key in _FLAT_JSON_TO_CLI:
        if key in {"model", "model_key", "model_ref", "model_path"} and isinstance(val, Mapping) and not state.model:
            cfg = InlineModelConfig.from_mapping(val, path="model")
            state.model, state.model_config = cfg.name, cfg
            state.record_field("model", cfg.name, "launch_json", source_ref=key)
        elif key in {"quant", "quantization"} and isinstance(val, Mapping):
            qspec = coerce_quant_spec(val, "opt.quant")
            qtok = canonical_quant_token_for_spec(qspec)
            state.opt = replace(state.opt, quant=qtok, quant_spec=qspec)
            state.record_field("opt.quant", qtok, "launch_json", source_ref=key)
        elif key not in {"model", "model_key", "model_ref", "model_path"} or not state.model:
            _lf.consume_cli_flag(state, _FLAT_JSON_TO_CLI[key], str(val))
    elif key in _CAPTURE_OPERATIONAL_KEYS:
        state.record_unconsumed(key, str(val), "json", "operational", "Capture provenance/metadata key does not affect device physics.")
    elif key in _CAPTURE_UNMODELED_KEYS:
        state.record_unconsumed(key, str(val), "json", "unsupported", "Capture runtime key is not directly modeled in L0 SimulationSpec.")
    else:
        state.record_unconsumed(key, str(val), "json", "unknown", "Unrecognized JSON launch key preserved for audit.")


def _parse_mapping_launch(state: LaunchBuildState, raw: Mapping[str, JsonTree]) -> None:
    if "ServerConfig" in raw or "BackendConfig" in raw:
        _parse_mindie_service_mapping(state, raw)
        return
    if (erc := _as_obj_map(raw.get("effective_runtime_config"))) is not None:
        _apply_env_dicts(state, erc)
        for par_key in ("parallel", "d_parallel"):
            if (sub_par := _as_obj_map(erc.get(par_key))) is not None:
                _apply_parallel_mapping(state, sub_par, "launch_json")
        if (sub_wl := _as_obj_map(erc.get("workload"))) is not None:
            _apply_workload_mapping(state, sub_wl, "launch_json")
        if "cudagraph_capture_sizes" in erc and erc["cudagraph_capture_sizes"] is not None and not is_set(state.opt.cudagraph_capture_sizes):
            sizes = _lf.parse_capture_sizes_token(erc["cudagraph_capture_sizes"], "opt.cudagraph_capture_sizes")
            state.opt = replace(state.opt, cudagraph_capture_sizes=sizes)
            state.record_field("opt.cudagraph_capture_sizes", sizes, "launch_json", source_ref="effective_runtime_config.cudagraph_capture_sizes")
        if (erc_argv := _as_obj_list(erc.get("serve_argv") or erc.get("d_argv") or erc.get("argv"))) and "serve_argv" not in raw and "d_argv" not in raw:
            _parse_argv(state, [str(tok) for tok in erc_argv])
    _apply_env_dicts(state, raw)
    for cmd_key in ("launch_command", "command"):
        cmd_val = raw.get(cmd_key)
        if isinstance(cmd_val, str) and cmd_val.strip():
            sh_env, sh_argv, sh_dialect, _ = _tokenize_shell(cmd_val, state)
            _lf.apply_env_vars(state, sh_env, "launch_env")
            if sh_dialect and sh_dialect != "vllm" and not is_set(state.env.stack):
                state.env = replace(state.env, stack=sh_dialect)
            _parse_argv(state, sh_argv, strip_prefix=False)
    for argv_key in ("serve_argv", "d_argv", "argv", "launch_argv"):
        if (argv_val := _as_obj_list(raw.get(argv_key))):
            _parse_argv(state, [str(tok) for tok in argv_val])
            break
    for key in sorted(raw):
        if key not in {"effective_runtime_config", "env", "launch_env", "env_vars", "hccl_comm_config", "launch_command", "command", "serve_argv", "d_argv", "argv", "launch_argv"} and raw[key] is not None and raw[key] is not JsonNull.NULL:
            _apply_mapping_key(state, key, raw[key])


def _read_bounded_text(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_SCRIPT_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise invalid_value_error("launch.source", str(path), reason=f"Unable to read launch file: {exc}", suggested_fix="Provide a readable launch file.") from exc
    if len(raw) > _MAX_SCRIPT_BYTES:
        raise invalid_value_error("launch.source", str(path), reason="Launch file exceeds 8 MiB bound.", suggested_fix="Supply a smaller file.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeError as exc:
        raise invalid_value_error("launch.source", str(path), reason=f"Launch file is not valid UTF-8: {exc}", suggested_fix="Encode as UTF-8.") from exc


def _extract_k8s_args(doc: Mapping[str, JsonTree]) -> list[str] | None:
    spec = _as_obj_map(doc.get("spec"))
    template = _as_obj_map(spec.get("template")) if spec is not None else None
    pod_spec = _as_obj_map(template.get("spec")) if template is not None else spec
    containers = _as_obj_list(pod_spec.get("containers")) if pod_spec is not None else None
    first = _as_obj_map(containers[0]) if containers else None
    if first is None:
        return None
    tokens = [str(item) for fn in ("command", "args") if (seq := _as_obj_list(first.get(fn))) is not None for item in seq]
    return tokens or None


def _dispatch_structured_doc(state: LaunchBuildState, doc: JsonTree, label: str, snippet: str) -> None:
    if (doc_list := _as_obj_list(doc)) is not None and all(isinstance(item, str) for item in doc_list):
        _parse_argv(state, [str(item) for item in doc_list])
        return
    if (doc_map := _as_obj_map(doc)) is not None:
        _parse_argv(state, k8s) if (doc_map.get("kind") == "Deployment" and (k8s := _extract_k8s_args(doc_map))) else _parse_mapping_launch(state, doc_map)
        return
    raise invalid_value_error("launch.source", snippet, reason=f"{label} launch must decode to a mapping or argv list.", suggested_fix=f"Provide {label} object or string array.")


def _parse_text_source(state: LaunchBuildState, raw_text: str) -> None:
    if len(raw_text.encode("utf-8")) > _MAX_SCRIPT_BYTES:
        raise invalid_value_error("launch.source", len(raw_text), reason="Launch text exceeds 8 MiB bound.", suggested_fix="Supply smaller launch text.")
    stripped = raw_text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            parsed: JsonTree = plain_json_value(parse_json(stripped))
        except ValueError as exc:
            raise invalid_value_error("launch.source", stripped[:120], reason=f"Invalid JSON launch declaration: {exc}", suggested_fix="Supply valid JSON.") from exc
        _dispatch_structured_doc(state, parsed, "JSON", stripped[:120])
        return
    first_line = next((ln for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
    if stripped.startswith(("---\n", "---\r\n", "- ")) or (bool(_YAML_LAUNCH_KEY_RE.search(stripped)) and ":" in first_line and not first_line.lstrip().startswith(("export ", "set ", ":"))):
        _dispatch_structured_doc(state, _safe_yaml_load(raw_text), "YAML", stripped[:120])
        return
    shell_env, argv, dialect, heredoc_configs = _tokenize_shell(raw_text, state)
    _lf.apply_env_vars(state, shell_env, "launch_env")
    if dialect is not None and dialect != "vllm" and not is_set(state.env.stack):
        state.env = replace(state.env, stack=dialect)
        state.record_field("env.stack", dialect, "launch_cli", source_ref="shell[launcher]")
    if "--config" in argv and heredoc_configs:
        cfg_idx = argv.index("--config")
        if cfg_idx + 1 < len(argv) and argv[cfg_idx + 1] in heredoc_configs and (cfg_map := _as_obj_map(_safe_yaml_load(heredoc_configs[argv[cfg_idx + 1]]))) is not None:
            _parse_mapping_launch(state, cfg_map)
    _parse_argv(state, argv, strip_prefix=False)


def _ingest_source(state: LaunchBuildState, source: LaunchSource) -> None:
    match source:
        case Path():
            _parse_text_source(state, _read_bounded_text(source))
        case str():
            is_path = 0 < len(source) < 4096 and not any(ch in source for ch in "\n\r\x00 \t`$|&;<>()") and not source.startswith(("\\\\", "//")) and os.path.isfile(source)
            _parse_text_source(state, _read_bounded_text(Path(source)) if is_path else source)
        case Mapping():
            _parse_mapping_launch(state, {str(k): v for k, v in source.items()})
        case _:
            _parse_argv(state, source)


def from_launch(
    source: LaunchSource, *, hardware: HardwareTarget | str | UnsetType = UNSET,
    env: RuntimeEnv | Mapping[str, str] | UnsetType = UNSET, overrides: Mapping[str, JsonTree] | UnsetType = UNSET,
    admission_tier: AdmissionTier = "certified_shipping",
) -> tuple[SimulationSpec, CompositionReceipt]:
    """Zero-execution 6-in-1 parser converting launch script/argv/JSON/YAML/capture_meta to ``SimulationSpec``."""
    state = LaunchBuildState()
    _ingest_source(state, source)
    match env:
        case Mapping():
            _lf.apply_env_vars(state, {str(k): str(v) for k, v in env.items()}, "explicit_caller")
        case RuntimeEnv():
            state.env = env
            state.record_field("env", "explicit_runtime_env", "explicit_caller")

    tp, dp = (state.parallel.tp if is_set(state.parallel.tp) else 1), (state.parallel.dp if is_set(state.parallel.dp) else 1)
    pp, pcp = (state.parallel.pp if is_set(state.parallel.pp) else 1), (state.parallel.pcp if is_set(state.parallel.pcp) else 1)
    if state.enable_ep_flag and not state.explicit_ep_disabled and not is_set(state.parallel.ep):
        derived_ep = tp * dp * pcp
        state.parallel = replace(state.parallel, ep=derived_ep)
        state.record_norm("parallel.ep", "--enable-expert-parallel", str(derived_ep), f"Derived ep={derived_ep} from tp*dp*pcp ({tp}*{dp}*{pcp}).", rule_id="LAUNCH_DERIVE_EP")
    if not state.model and is_set(overrides) and "model" in overrides:
        ov_model = overrides["model"]
        if isinstance(ov_model, str):
            state.model = ov_model
            state.record_field("model", state.model, "explicit_caller", source_ref="overrides.model")
        elif isinstance(ov_model, Mapping):
            cfg = InlineModelConfig.from_mapping(ov_model, path="model")
            state.model, state.model_config = cfg.name, cfg
            state.record_field("model", cfg.name, "explicit_caller", source_ref="overrides.model")
    if not state.model:
        raise invalid_value_error("model", source, reason="Launch declaration does not specify a target model.", suggested_fix="Provide model as positional argument, --model <name>, or overrides={'model': ...}.", code="SIM_LAUNCH_MISSING_MODEL")
    _lf.finalize_launch_model_and_quant(state)
    derived_world = max(1, tp * dp * pp * pcp, state.inferred_devices)
    match hardware:
        case HardwareTarget():
            hw_target = hardware
            state.record_field("hardware.sku", hw_target.sku, "explicit_caller")
        case str():
            hw_target = HardwareTarget(sku=hardware, num_devices=derived_world)
            state.record_field("hardware.sku", hardware, "explicit_caller")
        case _:
            hw_target = replace(state.hardware, num_devices=max(state.hardware.num_devices, derived_world)) if state.hardware is not None else HardwareTarget(sku=_DEFAULT_LAUNCH_SKU, num_devices=derived_world)
            if state.hardware is None:
                state.record_field("hardware.sku", _DEFAULT_LAUNCH_SKU, "default", source_ref="launch_default")

    spec = SimulationSpec(
        model=state.model, hardware=hw_target, parallel=state.parallel, env=state.env, opt=state.opt,
        speculation=state.speculation, workload=state.workload, expert=state.expert,
        admission_tier=admission_tier, model_config=state.model_config,
    )
    if is_set(overrides):
        spec = apply_spec_overrides(spec, overrides, state.resolved)
    receipt = CompositionReceipt(
        resolved_fields=tuple(state.resolved), normalizations=tuple(state.normalizations),
        unconsumed_flags=tuple(state.unconsumed), spec_digest=spec.spec_digest,
        admission_tier=spec.admission_tier, warnings=tuple(state.warnings),
    )
    return spec, receipt


__all__ = [
    "UNCONSUMED_DISPOSITION_IGNORED", "UNCONSUMED_DISPOSITION_WARNING",
    "LaunchSource", "UnconsumedDisposition", "from_launch", "unconsumed_disposition",
]
