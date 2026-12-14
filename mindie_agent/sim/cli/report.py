# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Turnkey ``mindie sim report`` and ``mindie sim quickstart`` CLI commands.

[Role] Deliver zero-boilerplate, Agent-first evaluation via:
  (1) ``mindie sim report``: enforces explicit ``--deployment-mode``
      (``{colocated, pd_disaggregated, pd_prefill, pd_decode}`` or unambiguous
      ``--from-script`` hint; zero silent ``auto`` guessing and zero ``5000.0``
      TTFT coercion), performs domain-aware ``RuntimeStackAdapter`` routing via
      domain-aware stack resolution (defaulting LLM/VLM to
      ``vllm-ascend`` and Diffusion/DiT to ``diffusion-native``), parses
      ``--from-script <serve.sh>`` statically through ``adapter.launch_codec``,
      resolves checkpoints once without bare-string re-expansion, accepts
      ``--mode {modeling,simulation}`` and optional execution attribution,
      and writes ``*_comparison.xlsx``, ``*_trace_view.json``, ``< 8 KB``
      ``*_agent_brief.json``, optional ``*_optimized_serve.sh`` (strictly when
      ``--from-script`` is supplied), and a stdout Markdown digest;
  (2) ``mindie sim quickstart [--json]``: prints golden commands, aliases, and
      the 2-pass Agent co-design loop.
[Invariants] Never executes user launch scripts; never duplicates
  ``catalog.quant.resolve_auto_va_quant`` or re-expands curated checkpoints via
  bare strings; never coerces ``ttft_slo_ms=None`` to ``5000.0``; script-free
  mode passes ``script_audit=None`` and ``serve_script_supplied=False`` with
  zero ``optimized_serve.sh``; always re-raises ``TimeoutError`` before
  ``OSError``.
[Timeouts & Locks] Bounded 50 MiB metadata reads and single-pass O(Archetypes)
  export delegation; no locks or device contexts.
[Side-Effect Policy] Writes artifacts only into caller-specified ``--out-dir``
  (and optional ``--receipt`` path).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from dataclasses import replace as dc_replace
from functools import partial
from math import lcm, prod
from pathlib import Path
from shlex import quote
from time import monotonic
from typing import (
    BinaryIO,
    Literal,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    Unpack,
    runtime_checkable,
)

from mindie_agent.contracts.ascend_identity import ascend_sku_aliases, resolve_ascend_sku
from mindie_agent.contracts.ir.types import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.result import InputRepairHint
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.catalog.loading import public_checkpoint_model_name
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.bindings import _arch_key
from mindie_agent.sim.compose.inputs import (
    _QUANT_ALIASES,
    _resolve_hardware,
    _resolve_model_spec,
    default_work_unit_for_domain,
    infer_workload_domain,
)
from mindie_agent.sim.export import (
    AGENT_BRIEF_SCHEMA,
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEPLOYMENT_MODE_LABELS,
    MODE_MODELING,
    US_PER_MS,
    align_before_after_operators,
    build_default_comparison_request,
    compose_export_case,
    export_agent_brief,
    format_executive_digest_markdown,
    project_two_step_gain,
    sanitize_public_text,
)
from mindie_agent.sim.export.action_plan import ComparisonPlan, build_comparison_plan
from mindie_agent.sim.export.bundle import ExportBundle as DeliveredExportBundle
from mindie_agent.sim.export.public_view import (
    AGENT_BRIEF_V2_SCHEMA,
    ExportContractError,
    project_agent_brief_mapping,
    project_export_surface,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.network.sla import _prefill_chunk_schedule
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO, check_active_deadline
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.reporting import (
    _evaluate_step_via_spine,
    build_export_bundle,
    evaluate_origin,
    export_msprof_trace,
)
from mindie_agent.sim.public.workflow_launch import (
    apply_launch_runtime_constraints,
    report_launch_deployment_hint,
)
from mindie_agent.sim.schema.case import (
    _compilation_fields,
    normalize_kv_cache_dtype,
    validate_speculative_acceptance,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    normalize_json,
    normalize_json_object,
    plain_json_value,
    project_json,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.report import (
    NS_PER_MS,
    ComparisonRequest,
    ExportBundle,
    InfeasibleDiagnosticReceipt,
    OriginReceipt,
    XlsxExportSummary,
    bundle_step_int_ns,
)
from mindie_agent.sim.schema.scenario import DeploymentMode, validate_deployment_mode
from mindie_agent.sim.schema.stack import (
    STACK_HOOKS,
    STACK_TRACKS,
    LaunchCheckpointEvidence,
    LaunchConfigCodec,
    LaunchConfigIngress,
    RecordedLaunchCodec,
    StackValue,
    redact_launch_value,
)
from mindie_agent.sim.schema.step import ReplayOptions, StepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView

from .options import explicit_budget
from .report_arguments import (
    REPORT_BOOLEAN_FLAGS,
    REPORT_COMMANDS,
    add_report_commands,
    parse_token_shorthand,
)

MAX_SCRIPT_BYTES = 50 * 1024 * 1024
DEFAULT_REPORT_PROMPT_TOKENS = 32768
AUTO_SIZING_WEIGHT_FRACTION = 0.65
STEP_MS_ROUND_DIGITS = 3
TPS_ROUND_DIGITS = 2
SPEEDUP_ROUND_DIGITS = 2
SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._-]+")
_URL_PREFIXES = ("http://", "https://")
_PARALLEL_AXES: tuple[_Axis, ...] = ("dp", "tp", "ep", "pp", "dcp", "pcp")
_PHYSICAL_PARALLEL_AXES = ("dp", "tp", "pp", "pcp")


_WireValue: TypeAlias = JsonTree
_WireRecord: TypeAlias = dict[str, _WireValue]
_ModelInput: TypeAlias = ModelSpec | str | Path
_QuantInput: TypeAlias = QuantSpec | str | None
_Axis: TypeAlias = Literal["dp", "tp", "ep", "pp", "dcp", "pcp"]
_WorkbookLanguage: TypeAlias = Literal["both", "en", "zh"]


class _ReportArgs(Protocol):
    """Values populated by the report argument parser."""

    def __contains__(self, name: str, /) -> bool: ...

    accept_len: float | None
    admission_mode: SimulationAdmissionMode
    cache_dtype: str | None
    compare_track: str
    concurrency: int | None
    dcp: int | None
    deployment_mode: str | None
    dp: int | None
    emit_json: bool
    engram_offload: bool | None
    ep: int | None
    from_script: str | None
    hardware: str
    include_counters: bool
    include_overlap: bool
    include_pipe_lanes: bool
    include_submission: bool
    kv_pooling: str | bool | None
    lang: _WorkbookLanguage
    mode: str | None
    model: str | Path | None
    no_trace: bool
    no_xlsx: bool
    num_devices: int | None
    observations: str | Path | None
    out_dir: str
    output_tokens: int | None
    pcp: int | None
    phase: Phase | None
    pp: int | None
    prefix: str | None
    prompt_tokens: int | None
    spec_method: str | None
    spec_tokens: int | None
    stack: str | None
    stdout_only: bool
    target_track: str
    topology_preset: str | None
    tp: int | None
    tpot_ms: float | None
    trace_side: Literal["before", "after", "both"]
    ttft_ms: float | None
    weight_quant: str | None


class _QuantPolicy(TypedDict):
    model_spec: ModelSpec
    sku: str
    backend: str
    arch: str
    topology_preset: str | None
    weight_quant: str | None
    compose_quant: str | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    policy_source: str
    quarot_guidance: str


class _Parallel(TypedDict):
    dp: int
    tp: int
    ep: int
    pp: int
    dcp: int
    pcp: int


class _ScriptInfo(_Parallel):
    ingress: LaunchConfigIngress
    codec: LaunchConfigCodec
    draft_model: str
    deployment_mode_hint: str | None
    model: str | Path | None
    weight_quant: str | None
    cache_dtype: str | None
    indexer_kv_dtype: str | None
    spec_method: str | None
    num_devices: int
    max_model_len: int | None
    concurrency: int | None
    spec_tokens: int | None
    enforce_eager: bool
    flags: _WireRecord
    limits: _WireRecord
    recipe_source: NotRequired[str]
    workload_checkpoint: NotRequired[LaunchCheckpointEvidence]
    tuned_draft: NotRequired[str]


class _VendorScriptInfo(TypedDict):
    vendor_audit: Mapping[str, JsonValue]


def _is_vendor_script(info: _ScriptInfo | _VendorScriptInfo) -> TypeGuard[_VendorScriptInfo]:
    return "vendor_audit" in info


def _is_launch_script(info: _ScriptInfo | _VendorScriptInfo) -> TypeGuard[_ScriptInfo]:
    return "ingress" in info


def _is_moe_model(model_spec: ModelSpec) -> bool:
    return model_spec.num_experts > 1 or any(plan.ffn == "moe" for plan in model_spec.layer_plans)


class _CheckpointFinder(Protocol):
    def __call__(
        self, model: str, /, *, arch: str, quant: str | None,
    ) -> Mapping[str, _WireValue] | str | None: ...


@runtime_checkable
class _RecommendsCheckpoint(Protocol):
    @property
    def recommend_npu_checkpoint(self) -> _CheckpointFinder | None: ...


@runtime_checkable
class _HasRecommendedCheckpoint(Protocol):
    @property
    def get_recommended_checkpoint(self) -> _CheckpointFinder | None: ...


def _quarot_checkpoint_guidance(model_name: str, arch: str, weight_quant: str | None) -> str:
    try:
        from mindie_agent.sim.catalog import npu_checkpoints

        finder = npu_checkpoints.recommend_npu_checkpoint if isinstance(npu_checkpoints, _RecommendsCheckpoint) else None
        if not finder and isinstance(npu_checkpoints, _HasRecommendedCheckpoint):
            finder = npu_checkpoints.get_recommended_checkpoint
        if callable(finder):
            recommendation = finder(model_name, arch=arch, quant=weight_quant)
            if isinstance(recommendation, Mapping) and recommendation.get("checkpoint"):
                return str(recommendation["checkpoint"])
            if isinstance(recommendation, str) and recommendation:
                return recommendation
    except ModuleNotFoundError:
        pass
    return (
        "Prefer QuaRot-calibrated MXFP8+MXFP4 checkpoint on A5 (keep norm/router/embed/lm_head BF16)"
        if arch == "a5" else "Prefer *-QuaRot Eco-Tech checkpoint when available (or quantize via msmodelslim QuaRot)"
    )


def _normalize_model_argument(model_arg: str) -> str:
    raw = str(model_arg or "").strip()
    if raw.lower().startswith(_URL_PREFIXES):
        from mindie_agent.sim.model_catalog import CATALOG, MODEL_ALIASES
        tail = raw.rstrip("/").rsplit("/", 1)[-1].lower()
        for key in sorted(set(CATALOG) | set(MODEL_ALIASES), key=len, reverse=True):
            if key in tail:
                return MODEL_ALIASES.get(key, key)
        raise ModelingError("report_model_url_requires_local_config_json:pass_local_config_with_--model")
    return raw


def _ingress_pair(value: StackValue) -> TypeGuard[tuple[str, StackValue]]:
    return isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)


def _unfreeze_ingress_value(value: StackValue) -> _WireValue:
    if value is JsonNull.NULL:
        return None
    if isinstance(value, tuple):
        pairs = [item for item in value if _ingress_pair(item)]
        if pairs and len(pairs) == len(value):
            return {key: _unfreeze_ingress_value(item) for key, item in pairs}
        return [_unfreeze_ingress_value(item) for item in value]
    return value


def _text(value: _WireValue) -> str | None:
    return value if isinstance(value, str) and value else None


def _record(value: _WireValue, field: str) -> _WireRecord:
    if _is_record(value):
        return value
    raise ModelingError(f"report_expected_record:{field}")


def _is_record(value: _WireValue) -> TypeGuard[_WireRecord]:
    return isinstance(value, dict)


def _record_field(record: Mapping[str, _WireValue], key: str) -> _WireRecord:
    return _record(record[key], key)


def _mapping_or_empty(value: _WireValue) -> Mapping[str, _WireValue]:
    if isinstance(value, Mapping):
        return value
    if value is None or value is JsonNull.NULL or (isinstance(value, (list, tuple)) and not value):
        return {}
    raise ModelingError("report_expected_optional_mapping")


def _integer(value: _WireValue) -> int:
    if isinstance(value, (str, int, float)):
        return int(value)
    raise ModelingError("report_expected_integer")


def _number(value: _WireValue) -> float:
    if isinstance(value, (str, int, float)):
        return float(value)
    raise ModelingError("report_expected_number")


def _resolve_launch_codec(requested_stack: str | None, hardware: str) -> LaunchConfigCodec:
    sku, backend, _ = _resolve_hardware(hardware)
    hw_sel = sku if backend == "ascend" else backend
    adapter = STACK_HOOKS.get().resolve_adapter(
        requested_stack=Slot.of(requested_stack) if requested_stack is not None else Slot(),
        workload_domain="llm",
        work_unit=Slot.of("prefill_decode_step"),
        hardware_family=Slot.of(hw_sel),
    )
    codec = adapter.launch_codec
    if not codec.present:
        raise ModelingError(
            f"launch_script_codec_unsupported_by_stack:{adapter.capabilities().stack_id}"
        )
    return codec.value


def resolve_auto_va_policy(
    model: _ModelInput | Mapping[str, JsonValue], hardware: str, *,
    context_tokens: int = DEFAULT_REPORT_PROMPT_TOKENS,
    weight_quant: str | None = "auto_va", cache_dtype: str | None = None,
) -> _QuantPolicy:
    """Resolve chip-matched Ascend production quantization via single SSOT without re-expansion."""
    from mindie_agent.sim.catalog.quant import resolve_auto_va_quant

    model_spec = _resolve_model_spec(model)
    sku, backend, preset = _resolve_hardware(hardware)
    arch = _arch_key(sku)
    raw_q = (str(weight_quant).strip().lower() if weight_quant is not None else "auto_va")
    explicit_cache = normalize_kv_cache_dtype(cache_dtype) if cache_dtype and cache_dtype != "auto" else None

    if raw_q in {"checkpoint", "native"}:
        q_val, compose_q, kv_val, idx_val, source = None, None, explicit_cache, None, "checkpoint_native"
    elif raw_q in {"", "auto", "auto_va"}:
        q_val, hook_kv, idx_val = resolve_auto_va_quant(model_spec, sku, context_tokens=int(context_tokens))
        compose_q, kv_val, source = "auto_va", (explicit_cache or hook_kv), "auto_va_production"
    else:
        norm_q = _QUANT_ALIASES.get(raw_q, raw_q)
        q_val, compose_q, kv_val, idx_val, source = (
            norm_q, "w8a8" if norm_q == "w8a8c8" else norm_q,
            explicit_cache or ("int8" if norm_q == "w8a8c8" else None), None, "explicit_flag",
        )

    return {
        "model_spec": model_spec, "sku": sku, "backend": backend, "arch": arch,
        "topology_preset": preset or None,
        "weight_quant": q_val, "compose_quant": compose_q,
        "kv_cache_dtype": kv_val, "indexer_kv_dtype": idx_val,
        "policy_source": source, "quarot_guidance": _quarot_checkpoint_guidance(model_spec.name, arch, q_val),
    }


def parse_script_for_report(
    path: str | Path,
    *,
    codec: LaunchConfigCodec | None = None,
    requested_stack: str | None = None,
    hardware: str = "a3",
) -> _ScriptInfo | _VendorScriptInfo:
    """Statically parse a launch script through ``adapter.launch_codec``."""
    target = Path(path).expanduser()
    try:
        if path == "-":
            stdin: BinaryIO = sys.stdin.buffer
            raw = stdin.read(MAX_SCRIPT_BYTES + 1)
        else:
            with target.open("rb") as stream:
                raw = stream.read(MAX_SCRIPT_BYTES + 1)
        if len(raw) > MAX_SCRIPT_BYTES:
            raise ModelingError("launch_script_exceeds_50_mib_limit")
        source = raw.decode("utf-8-sig")
    except TimeoutError:
        raise
    except (OSError, UnicodeError) as exc:
        raise ModelingError("launch_ingress_source_unreadable") from exc
    if codec is None:
        vendor_audit = STACK_HOOKS.get().inspect_vendor_launch(
            source, Slot.of(requested_stack) if requested_stack is not None else Slot(),
        )
        if vendor_audit.present:
            return {"vendor_audit": vendor_audit.value}
    active_codec = codec if codec is not None else _resolve_launch_codec(requested_stack, hardware)
    draft_model = ""
    if isinstance(active_codec, RecordedLaunchCodec):
        launch = active_codec.read_recorded_launch(
            source, source_label="launch_file" if path != "-" else "stdin",
            private_labels=(target.stem, target.parent.name) if path != "-" else (),
        )
        ingress, draft_model = launch.ingress, launch.draft_model
        local_model = launch.local_model.value if launch.local_model.present else None
    else:
        ingress = active_codec.parse_launch_config(source)
        local_model = None
    flags = {k: _unfreeze_ingress_value(v) for k, v in ingress.raw_stack_flags}
    limits = {k: _unfreeze_ingress_value(v) for k, v in ingress.runtime_limits}
    spec_cfg = flags.get("speculative_config")
    spec_k = spec_cfg.get("num_speculative_tokens") if isinstance(spec_cfg, Mapping) else None
    spec_method = spec_cfg.get("method") if isinstance(spec_cfg, Mapping) else None
    model_ref = str(ingress.model_ref or "")
    par = ingress.parallel
    inferred_devs = _integer(limits.get("inferred_num_devices") or max(1, par.dp * par.tp * par.pp * par.pcp))
    return {
        "ingress": ingress, "codec": active_codec, "draft_model": draft_model,
        "deployment_mode_hint": report_launch_deployment_hint(ingress),
        "model": local_model or _text(flags.get("inferred_catalog_model")) or model_ref or None,
        "weight_quant": _text(flags.get("inferred_quant")),
        "cache_dtype": _text(flags.get("effective_kv_cache_dtype")),
        "indexer_kv_dtype": _text(flags.get("indexer_kv_dtype")),
        "spec_method": _text(flags.get("requested_spec_method")) or _text(spec_method),
        "dp": int(par.dp), "tp": int(par.tp), "ep": int(par.ep),
        "pp": int(par.pp), "dcp": int(par.cp), "pcp": int(par.pcp),
        "num_devices": inferred_devs,
        "max_model_len": _integer(limits["max_model_len"]) if limits.get("max_model_len") else None,
        "concurrency": _integer(limits["max_num_seqs"]) if limits.get("max_num_seqs") else None,
        "spec_tokens": int(spec_k) if isinstance(spec_k, int) and spec_k >= 0 else None,
        "enforce_eager": bool(flags.get("enforce_eager")),
        "flags": flags, "limits": limits,
    }


def _launch_wire_record(value: JsonValue, field: str) -> JsonObject:
    # Frozen launch records use an empty pair sequence for an empty mapping.
    if isinstance(value, list) and not value:
        return {}
    return wire_mapping(value, field)


def _apply_env_vars_to_environment(runtime: _WireRecord, env_vars: Mapping[str, JsonValue]) -> None:
    if not env_vars or not isinstance(runtime.get("environment"), Mapping):
        return
    env_dict = _record(runtime["environment"], "environment")
    for key, target in (
        ("HCCL_OP_EXPANSION_MODE", "expansion_mode"),
        ("hccl_op_expansion_mode", "expansion_mode"),
        ("PYTORCH_NPU_ALLOC_CONF", "allocator_settings"),
        ("cann_version", "cann_version"),
    ):
        if key in env_vars:
            raw_str = env_vars[key]
            if isinstance(raw_str, str) and raw_str.strip():
                env_dict[target] = raw_str.strip()
    if "HCCL_ALGO" in env_vars:
        raw_algo = env_vars["HCCL_ALGO"]
        if isinstance(raw_algo, str):
            env_dict["hccl_algorithms"] = raw_algo
    for key, target in (
        ("TASK_QUEUE_ENABLE", "task_queue_level"),
        ("task_queue_level", "task_queue_level"),
        ("HCCL_BUFFSIZE", "hccl_buffsize_mib"),
        ("hccl_buffsize_mib", "hccl_buffsize_mib"),
        ("HCCL_BUFFSIZE_EP", "hccl_buffsize_ep_mib"),
        ("hccl_buffsize_ep_mib", "hccl_buffsize_ep_mib"),
    ):
        if key in env_vars:
            raw_num = env_vars[key]
            if isinstance(raw_num, (int, float, str)) and not isinstance(raw_num, bool):
                val = int(raw_num)
                env_dict[target] = val
                if target == "hccl_buffsize_mib":
                    env_dict["configured_hccl_buffsize_mib"] = val
    for key, target in (
        ("HCCL_INTRA_ROCE_ENABLE", "hccl_intra_roce_enable"),
        ("hccl_intra_roce_enable", "hccl_intra_roce_enable"),
        ("HCCL_INTRA_PCIE_ENABLE", "hccl_intra_pcie_enable"),
        ("hccl_intra_pcie_enable", "hccl_intra_pcie_enable"),
    ):
        if key in env_vars:
            raw_flag = env_vars[key]
            env_dict[target] = (
                raw_flag if isinstance(raw_flag, bool)
                else str(raw_flag).strip().lower() in {"1", "true", "yes", "on"}
            )


def _apply_script_overrides_to_case(raw_case: _WireRecord, script_info: _ScriptInfo) -> _WireRecord:
    runtime = _record_field(raw_case, "runtime")
    spine_contract = runtime.get("spine_contract")
    options: _WireRecord | None = (
        _record_field(_record(spine_contract, "spine_contract"), "requested_options")
        if isinstance(spine_contract, Mapping) else None
    )
    # JSON wire input for Software.from_mapping.
    raw_legacy_meta = runtime.get("metadata")
    legacy_meta: _WireRecord | None = _record(raw_legacy_meta, "metadata") if isinstance(raw_legacy_meta, Mapping) else None
    legacy_options: _WireRecord | None = None
    if legacy_meta is not None and isinstance(legacy_meta.get("single_spine"), Mapping):
        legacy_inputs = _record_field(_record(legacy_meta["single_spine"], "single_spine"), "contract_inputs")
        legacy_options = _record_field(legacy_inputs, "requested_options")
    flags = STACK_HOOKS.get().normalize_wire(normalize_json_object(script_info["flags"]))
    limits = script_info["limits"]
    compilation = _launch_wire_record(flags["compilation_config"], "report_invalid_compilation_config")
    if options is not None:
        options.update(flags)
    if legacy_options is not None:
        legacy_options.update(flags)
    env_vars = dict(_launch_wire_record(flags["env_vars"], "report_invalid_env_vars"))
    _apply_env_vars_to_environment(runtime, env_vars)
    if legacy_meta is not None:
        legacy_meta["env_vars"] = env_vars
    if compilation:
        if capture_mode := compilation.get("cudagraph_mode"):
            if options is not None:
                options["cudagraph_mode"] = capture_mode
            if legacy_options is not None:
                legacy_options["cudagraph_mode"] = capture_mode
        capture_extensions: JsonObject = {}
        compiled = _compilation_fields(
            {"compilation_config": compilation}, capture_extensions, str(runtime["graph_capture_mode"]),
        )
        if capture_extensions:
            if "captured_execution_mode" in capture_extensions and isinstance(runtime.get("stack_context"), Mapping):
                stack_ctx = _record(runtime["stack_context"], "stack_context")
                stack_ctx["captured_execution_mode"] = capture_extensions["captured_execution_mode"]
            if legacy_meta is not None:
                legacy_meta.update(capture_extensions)
        runtime.pop("compilation_config", None)
        runtime.update(compiled)
        if options is not None:
            options.update(compiled)
        if legacy_options is not None:
            legacy_options.update(compiled)
    for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if key in limits:
            runtime[key] = limits[key]
    if "block_size" in limits:
        runtime["kv_block_size"] = limits["block_size"]
    for key in ("enable_chunked_prefill", "async_scheduling", "pp_layer_partition"):
        if key in flags:
            runtime[key] = flags[key]
    if flags["enforce_eager"]:
        stack_ctx = _record(runtime.setdefault("stack_context", {}), "stack_context")
        stack_ctx["captured_execution_mode"] = "NONE"
        if legacy_meta is not None:
            legacy_meta["enforce_eager"] = True
            legacy_meta["captured_execution_mode"] = "NONE"
        runtime.pop("compilation_config", None)
        runtime.update(graph_capture_mode="none", enable_torch_compile=False, enable_npugraph_ex=False)
        if options is not None:
            options.update(graph_capture_mode="none", cudagraph_mode="NONE", enable_torch_compile=False)
        if legacy_options is not None:
            legacy_options.update(graph_capture_mode="none", cudagraph_mode="NONE", enable_torch_compile=False)
    return raw_case


def _estimate_auto_num_devices(model_spec: ModelSpec, sku: str, weight_quant: _QuantInput) -> int:
    from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
    from mindie_agent.sim.catalog.quant import QUANTIZATION_PRESETS, quant_preset
    from mindie_agent.sim.catalog.weights import sharded_weight_bytes
    from mindie_agent.sim.schema.parallel import ParallelSpec

    derived = DERIVED_ASCEND_SKUS.get(sku)
    entry = ascend_profiles().get(sku)
    raw_mem: _WireValue = derived["memory_bytes"] if derived is not None else None
    if derived is None and entry is not None:
        raw_mem = entry.get("memory_bytes") or _mapping_or_empty(entry.get("device")).get("memory_bytes")
    if not raw_mem or _number(raw_mem) <= 0.0:
        raise ModelingError(f"missing_device_memory_bytes:{sku}")
    mem_b = _number(raw_mem)
    eff_spec = model_spec
    if isinstance(weight_quant, QuantSpec):
        eff_spec = dc_replace(model_spec, quant=Slot.of(weight_quant), quantization=str(weight_quant.name))
    elif isinstance(weight_quant, str):
        qkey = _QUANT_ALIASES.get(weight_quant.strip().lower(), weight_quant.strip().lower())
        if qkey in QUANTIZATION_PRESETS:
            qspec = quant_preset(qkey, model=Slot.of(model_spec))
            eff_spec = dc_replace(model_spec, quant=Slot.of(qspec), quantization=str(qspec.name))
    total_w = float(sharded_weight_bytes(eff_spec, ParallelSpec()))
    target_per_die = max(1.0, mem_b * AUTO_SIZING_WEIGHT_FRACTION)
    min_dies = max(1, int((total_w + target_per_die - 1.0) // target_per_die))
    count = 1
    while count < min_dies:
        count *= 2
    return count


class _InfeasibleOutcome(TypedDict):
    status: str
    deployment_mode: str
    limiting_constraint: str
    physical_b_vram_max: int
    feasible_b_per_dp: int
    requested_concurrency: int | None
    error_code: NotRequired[str]
    evaluation_errors: NotRequired[int]
    capability_gaps: NotRequired[int]


class _Layout(_Parallel):
    concurrency: int
    spec_tokens: int
    deployment_mode: DeploymentMode
    solver_feasible: bool
    infeasible_outcome: _InfeasibleOutcome | None
    solved: _WireRecord


class _SolveOptions(TypedDict):
    admission_mode: SimulationAdmissionMode
    num_devices: int
    prompt_tokens: int
    output_tokens: int
    ttft_sla_ms: float | None
    tpot_sla_ms: float | None
    deployment: str
    pd_transfer_mode: str | None
    quant: _QuantInput
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    topology_preset: str | None
    allow_unconstrained_ttft: bool
    runtime_stack: str | None
    feature_track: str | None
    mtp_proposal_tokens: int | None
    mtp_acceptance_length: float | None
    apply_target_envelope: bool
    allow_unbound_formula: bool
    deadline_monotonic: float | None
    compose_overrides: NotRequired[Mapping[str, str]]
    pinned_parallel: NotRequired[Mapping[str, int]]
    max_sequences_per_dp: NotRequired[int]


class _TextDeploymentSolver(Protocol):
    def __call__(self, model: str, hardware: str) -> _WireRecord: ...


class _ReportDeploymentSolver(Protocol):
    def __call__(self, model: _ModelInput, /, **options: Unpack[_SolveOptions]) -> _WireRecord: ...


def _candidate_rows(value: _WireValue) -> tuple[Mapping[str, _WireValue], ...]:
    if isinstance(value, (list, tuple)):
        rows: Sequence[_WireValue] = value
        return tuple(row for row in rows if isinstance(row, Mapping))
    if value is None or value is JsonNull.NULL:
        return ()
    raise ModelingError("report_invalid_candidate_rows")


def _extract_infeasible_details(
    solved: Mapping[str, _WireValue],
    *,
    deployment_mode: DeploymentMode,
    requested_concurrency: int | None,
) -> _InfeasibleOutcome:
    """Extract honest infeasible outcome & limiting constraint without fabricating B=1."""
    outcome = _mapping_or_empty(solved.get("deployment_outcome"))
    raw_cands = _candidate_rows(solved.get("candidates"))
    max_b_vram = max(
        (_integer(c.get("b_vram_max") or c.get("b_vram") or 0) for c in raw_cands),
        default=0,
    )
    physical_max = outcome.get("physical_b_vram_max")
    if isinstance(physical_max, int) and not isinstance(physical_max, bool):
        max_b_vram = max(max_b_vram, physical_max)
    reason = ""
    for candidate_val in (
        outcome.get("limiting_constraint"),
        solved.get("limiting_constraint"),
        solved.get("infeasible_reason"),
    ):
        if isinstance(candidate_val, str) and candidate_val.strip():
            reason = sanitize_public_text(candidate_val)
            break
    if not reason:
        for cand in raw_cands:
            for key in ("limiting_constraint", "infeasible_reason", "infeasible", "dcp_codomain_reason"):
                val = cand.get(key)
                if isinstance(val, str) and val.strip():
                    reason = sanitize_public_text(val)
                    break
            if reason:
                break
    if not reason:
        reason = "no_feasible_configuration"
    status = sanitize_public_text(outcome.get("status") or "infeasible") or "infeasible"
    return {
        "status": status,
        "deployment_mode": deployment_mode,
        "limiting_constraint": reason,
        "physical_b_vram_max": int(max_b_vram),
        "feasible_b_per_dp": 0,
        "requested_concurrency": (int(requested_concurrency) if requested_concurrency is not None else None),
    }


def _auto_solve_report_layout(
    *, model: _ModelInput, sku: str, topology_preset: str | None, num_devices: int,
    prompt_tokens: int, output_tokens: int, tpot_slo_ms: float | None, ttft_slo_ms: float | None,
    quant: _QuantInput, kv_cache_dtype: str | None, indexer_kv_dtype: str | None,
    deployment_mode: str, kv_pooling: str | bool | None = None,
    runtime_stack: str | None = None, feature_track: str | None = None,
    mtp_proposal_tokens: int | None = None, mtp_acceptance_length: float | None = None,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True, phase: str = "decode",
    pinned_parallel: Mapping[str, int] | None = None, max_sequences_per_dp: int | None = None,
    spec_method: str | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _Layout:
    """Auto-solve HBM-safe parallelism + concurrency via ``solve_optimal_deployment``."""
    from mindie_agent.sim.solve import _resolve_kv_pooling_mode
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment

    validated_mode = validate_deployment_mode(deployment_mode)
    if validated_mode == "pd_disaggregated" and int(num_devices) < 2:
        raise _report_input_error(
            "pd_disaggregated_requires_at_least_two_devices", "--num-devices",
            "Disaggregated deployment needs separate prefill and decode devices.",
            "At least 2 devices", "Supply --num-devices 2 or a larger device budget.",
        )
    dep_for_solver = "pd_disaggregated" if validated_mode == "pd_disaggregated" else "colocated"
    compose_overrides: dict[str, str] = {}
    if spec_method and mtp_proposal_tokens != 0:
        compose_overrides["spec_method"] = spec_method
    if validated_mode in {"pd_prefill", "pd_decode"}:
        compose_overrides["role"] = validated_mode
    eff_ttft = None if validated_mode == "pd_decode" else ttft_slo_ms
    active_deadline = ACTIVE_DEADLINE_MONO.get()
    solve_kw = _SolveOptions(
        admission_mode=admission_mode,
        num_devices=int(num_devices), prompt_tokens=int(prompt_tokens), output_tokens=int(output_tokens),
        ttft_sla_ms=eff_ttft,
        tpot_sla_ms=(float(tpot_slo_ms) if tpot_slo_ms is not None else None),
        deployment=dep_for_solver,
        pd_transfer_mode=_resolve_kv_pooling_mode(kv_pooling) if validated_mode == "pd_disaggregated" else None,
        quant=quant, kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        topology_preset=topology_preset, allow_unconstrained_ttft=(eff_ttft is None),
        runtime_stack=runtime_stack, feature_track=feature_track,
        mtp_proposal_tokens=mtp_proposal_tokens, mtp_acceptance_length=mtp_acceptance_length,
        apply_target_envelope=apply_target_envelope,
        allow_unbound_formula=allow_unbound_formula,
        deadline_monotonic=active_deadline.value if active_deadline.present else None,
    )
    if compose_overrides:
        solve_kw["compose_overrides"] = compose_overrides
    if pinned_parallel:
        solve_kw["pinned_parallel"] = dict(pinned_parallel)
    if max_sequences_per_dp is not None:
        solve_kw["max_sequences_per_dp"] = int(max_sequences_per_dp)
    # The sweep accepts resolved model specs, paths, and quant specs at runtime.
    sweep: _TextDeploymentSolver = solve_optimal_deployment
    solve_deployment: _ReportDeploymentSolver = partial(sweep, hardware=sku)
    solved = solve_deployment(model, **solve_kw)
    coverage = _mapping_or_empty(solved.get("search_coverage"))
    evaluation_errors = _integer(coverage.get("evaluation_errors", 0))
    capability_gaps = _integer(coverage.get("capability_gaps", 0))
    failed_evaluations = evaluation_errors + capability_gaps
    # Failed evaluations have a disposition, even when the solver's replay
    # counter excludes them from completed_candidates.
    unresolved = _integer(solved.get("unresolved_candidates", coverage.get("unresolved_candidates", 0)))
    if solved.get("budget_exceeded") and solved.get("best_configuration") is None and (
        unresolved > failed_evaluations or not failed_evaluations
    ):
        raise ReportSolvePartial(coverage)
    if solved.get("feasible") and not solved.get("recommended_case"):
        raise ModelingError("report_solver_receipt_missing_winner")
    best_configuration = solved.get("best_configuration")
    is_feasible = bool(solved.get("feasible", False)) and isinstance(best_configuration, Mapping)
    best = _mapping_or_empty(best_configuration) if is_feasible else {}
    infeasible_outcome = (
        None if is_feasible else _extract_infeasible_details(
            solved, deployment_mode=validated_mode, requested_concurrency=max_sequences_per_dp,
        )
    )
    if infeasible_outcome is not None and failed_evaluations and not coverage.get("exact_evaluated"):
        error_code = _text(solved.get("error_code"))
        for row in _candidate_rows(solved.get("candidates")):
            if row.get("capability_gap"):
                gap = _mapping_or_empty(row["capability_gap"])
                error_code = _text(gap["code"])
                infeasible_outcome["limiting_constraint"] = sanitize_public_text(gap["message"])
                break
        infeasible_outcome["status"] = "infeasible"
        infeasible_outcome["error_code"] = (
            error_code if error_code and error_code != "SIM_BUDGET_EXHAUSTED" else "SIM_NO_FEASIBLE_CANDIDATE"
        )
        infeasible_outcome["evaluation_errors"] = evaluation_errors
        infeasible_outcome["capability_gaps"] = capability_gaps
    par = _mapping_or_empty(best.get("prefill_parallel" if phase == "prefill" else "decode_parallel") or best.get("parallel"))
    if is_feasible and not par.get("tp"):
        raise ModelingError("solver_best_configuration_missing_explicit_tp")
    tp_val = _integer(par["tp"]) if is_feasible else 0
    dp_val = _integer(par.get("dp", 1) or 1) if is_feasible else 0
    return {
        "dp": dp_val, "tp": tp_val,
        "ep": _integer(par.get("ep", dp_val * tp_val) or 1) if is_feasible else 0,
        "pp": _integer(par.get("pp", 1) or 1) if is_feasible else 0,
        "dcp": _integer(par.get("cp", par.get("dcp", 1)) or 1) if is_feasible else 0,
        "pcp": _integer(par.get("pcp", 1) or 1) if is_feasible else 0,
        "concurrency": (max(1, _integer(best.get("b_feasible") or 1)) if is_feasible else 0),
        "spec_tokens": _integer(best.get("mtp_proposal_tokens", 0) or 0),
        "deployment_mode": validated_mode,
        "solver_feasible": is_feasible,
        "infeasible_outcome": infeasible_outcome,
        "solved": solved,
    }


class _ColumnOptions(TypedDict):
    admission_mode: SimulationAdmissionMode
    topology_preset: str | None
    prompt_tokens: int
    output_tokens: int
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    mtp_proposal_tokens: int
    mtp_acceptance_length: float
    engram_cpu_offload: bool | None
    deployment_mode: DeploymentMode
    runtime_stack: str | None


class _LaunchComposeOptions(TypedDict, total=False):
    max_num_batched_tokens: _WireValue
    max_num_seqs: _WireValue
    max_model_len: _WireValue
    block_size: _WireValue
    enable_chunked_prefill: _WireValue
    async_scheduling: _WireValue
    pp_layer_partition: _WireValue


class _CaseComposeOptions(_ColumnOptions, _Parallel, _LaunchComposeOptions):
    feature_track: str
    concurrency: int
    quant: _QuantInput
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    spec_method: str | None
    _stack_phase: Phase
    role: str | None


class _ExportComposeOptions(_ColumnOptions, _Parallel):
    feature_track: str
    concurrency: int
    quant: _QuantInput
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    phase: Phase


class _TextCaseComposer(Protocol):
    def __call__(self, model: str, hardware: str) -> _WireRecord: ...


class _ReportCaseComposer(Protocol):
    def __call__(self, model: _ModelInput, /, **options: Unpack[_CaseComposeOptions]) -> _WireRecord: ...


class _TextExportComposer(Protocol):
    def __call__(self, model: str, hardware: str) -> tuple[_WireRecord, StepRequest]: ...


class _ReportExportComposer(Protocol):
    def __call__(
        self, model: _ModelInput, /, **options: Unpack[_ExportComposeOptions],
    ) -> tuple[_WireRecord, StepRequest]: ...


class _EvaluationEvidence(TypedDict, total=False):
    handoff_tpot_ms: float
    deployment_total_dies: int
    pd_pool_summary: Mapping[str, _WireValue] | None


def _parallel_values(values: _Parallel) -> dict[str, int]:
    return dict(dp=values["dp"], tp=values["tp"], ep=values["ep"], pp=values["pp"],
                     dcp=values["dcp"], pcp=values["pcp"])


def _report_column(
    layout: _Layout | None, *, model: _ModelInput, sku: str, phase: Phase, track: str,
    quant: _QuantInput, kv: str | None, idx_kv: str | None, par: Mapping[str, int],
    conc: int, common_kw: _ColumnOptions,
    spec_tokens: int | None = None, accept_len: float | None = None,
    spec_method: str | None = None, script_info: _ScriptInfo | None = None,
    launch_ingress: LaunchConfigIngress | None = None,
) -> tuple[_WireRecord, StepRequest, _EvaluationEvidence]:
    solved = layout.get("solved") if layout is not None and layout.get("solver_feasible", True) else None
    if solved is not None and phase in {"prefill", "decode"}:
        # The sweep returns role cases. The report evaluates them through evaluate_origin.
        winner = solved.get(f"{phase}_case")
        if winner is None and solved.get("winner_mode") != "pd_disaggregated":
            winner = solved.get("recommended_case")
        if winner is None:
            raise ModelingError(f"report_solver_receipt_missing_winner_phase:{phase}")
        raw_case = _record(winner, f"{phase}_case")
        best = _record_field(solved, "best_configuration")
        prompt_tokens = common_kw["prompt_tokens"]
        if phase == "prefill":
            from mindie_agent.sim.solve import _resolve_prefill_tokens_and_context

            tokens, context = _resolve_prefill_tokens_and_context(solved, parse_case(raw_case), prompt_tokens)
            request = StepRequest(phase=phase, tokens=tokens, context=context, sequences=conc, scope="model",
                                  admission_mode=common_kw["admission_mode"])
        else:
            request = StepRequest(
                phase=phase, tokens=1 + _integer(best.get("mtp_proposal_tokens") or 0),
                context=prompt_tokens, sequences=conc, scope="model", admission_mode=common_kw["admission_mode"],
            )
        pd_pool_summary = solved.get("pd_pool_summary")
        if launch_ingress is not None:
            apply_launch_runtime_constraints(raw_case, launch_ingress)
        handoff = best.get("handoff_tpot_ms")
        return dict(raw_case), request, _EvaluationEvidence(
            handoff_tpot_ms=_number(handoff) if phase == "decode" and handoff else 0.0,
            deployment_total_dies=_integer(best.get("used_dies") or 0),
            pd_pool_summary=pd_pool_summary if isinstance(pd_pool_summary, Mapping) else None,
        )
    col_kw = common_kw.copy()
    parallel = _Parallel(dp=par["dp"], tp=par["tp"], ep=par["ep"], pp=par["pp"], dcp=par["dcp"], pcp=par["pcp"])
    track = _report_execution_track(track)
    if spec_tokens is not None:
        col_kw["mtp_proposal_tokens"] = int(spec_tokens)
    if accept_len is not None:
        col_kw["mtp_acceptance_length"] = float(accept_len)
    if script_info is not None or spec_method is not None:
        launch_kw: _LaunchComposeOptions = {"max_num_seqs": conc}
        if script_info is not None:
            limits, flags = script_info["limits"], script_info["flags"]
            if "max_num_seqs" in limits:
                launch_kw["max_num_seqs"] = limits["max_num_seqs"]
            if "max_num_batched_tokens" in limits:
                launch_kw["max_num_batched_tokens"] = limits["max_num_batched_tokens"]
            if "max_model_len" in limits:
                launch_kw["max_model_len"] = limits["max_model_len"]
            if "block_size" in limits:
                launch_kw["block_size"] = limits["block_size"]
            if "enable_chunked_prefill" in flags:
                launch_kw["enable_chunked_prefill"] = flags["enable_chunked_prefill"]
            if "async_scheduling" in flags:
                launch_kw["async_scheduling"] = flags["async_scheduling"]
            if "pp_layer_partition" in flags:
                launch_kw["pp_layer_partition"] = flags["pp_layer_partition"]
        role = col_kw["deployment_mode"]
        proposals = col_kw["mtp_proposal_tokens"]
        # Composition also accepts resolved model and quant specs for recorded launches.
        compose: _TextCaseComposer = compose_case
        compose_report_case: _ReportCaseComposer = partial(compose, hardware=sku)
        raw = compose_report_case(
            model, feature_track=track, concurrency=conc, quant=quant, kv_cache_dtype=kv,
            indexer_kv_dtype=idx_kv, spec_method=spec_method if proposals else None, _stack_phase=phase,
            role=role if role in {"pd_prefill", "pd_decode"} else None, **parallel, **col_kw, **launch_kw,
        )
        raw_runtime = _record_field(raw, "runtime")
        # JSON wire input for Software.from_mapping.
        raw_legacy_meta = raw_runtime.get("metadata")
        if isinstance(raw_legacy_meta, Mapping):
            legacy_meta = _record(raw_legacy_meta, "metadata")
            if spec_method:
                legacy_meta["requested_spec_method"] = spec_method
            if role == "pd_decode":
                legacy_meta["ready_state_assumption"] = {
                    "source": "pre_populated_hbm", "context_tokens": col_kw["prompt_tokens"], "layout": "paged_kv",
                }
        prompt = col_kw["prompt_tokens"]
        request = StepRequest(
            phase=phase, tokens=prompt if phase == "prefill" else 1 + proposals,
            context=0 if phase == "prefill" else prompt, sequences=conc, scope="model",
            admission_mode=col_kw["admission_mode"],
        )
        if launch_ingress is not None:
            apply_launch_runtime_constraints(raw, launch_ingress)
        return raw, request, {}
    compose_export: _TextExportComposer = compose_export_case
    compose_export_column: _ReportExportComposer = partial(compose_export, hardware=sku)
    raw, req = compose_export_column(
        model, feature_track=track, concurrency=max(1, int(conc)),
        quant=quant, kv_cache_dtype=kv, indexer_kv_dtype=idx_kv, phase=phase, **parallel, **col_kw,
    )
    if launch_ingress is not None:
        apply_launch_runtime_constraints(raw, launch_ingress)
    return raw, req, {}


def _attach_bundle_context(
    bundle: ExportBundle, *, serve_script_supplied: bool, solver_feasible: bool | None = None,
) -> ExportBundle:
    eff = dict(bundle.effective_config)
    if solver_feasible is not None:
        eff["solver_feasible"] = bool(solver_feasible)
    return dc_replace(bundle, serve_script_supplied=bool(serve_script_supplied), effective_config=eff)


class _LaunchFacts(TypedDict):
    model_name: str
    model_ref: str
    hardware_sku: str
    hw_family: JsonValue
    role: str
    deployment_mode: str
    phase: Phase
    dp: int
    tp: int
    ep: int
    pp: int
    dcp: int
    pcp: int
    concurrency: int
    max_num_seqs: int
    seq_len: int
    max_model_len: int
    context_tokens: int
    weight_format: str
    kv_cache_dtype: str
    spec_proposals: int
    spec_method: str
    has_mla: bool
    fits_hbm: bool
    peak_hbm_bytes: float
    step_span_us: float
    multistream_overlap_shared_expert: bool
    enable_fused_mc2: int


def _codec_wire(facts: _LaunchFacts) -> JsonObject:
    return normalize_json_object(facts)


def _bundle_facts_for_codec(
    bundle: ExportBundle, *, ingress: LaunchConfigIngress | None = None, role: str = "colocated",
) -> _LaunchFacts:
    mem = bundle.memory_ledger
    eff = bundle.effective_config
    raw_role = str(role or "colocated").strip().lower()
    codec_role = raw_role
    if raw_role == "pd_disaggregated":
        codec_role = "pd_prefill" if bundle.phase == "prefill" else "pd_decode"
    return {
        "model_name": bundle.model_name,
        "model_ref": (ingress.model_ref if ingress is not None and ingress.model_ref else f"/weights/{bundle.model_name}"),
        "hardware_sku": bundle.hardware_sku,
        "hw_family": eff.get("arch_family") or bundle.hardware_sku,
        "role": codec_role,
        "deployment_mode": raw_role,
        "phase": bundle.phase,
        "dp": mem.dp, "tp": mem.tp, "ep": mem.ep, "pp": mem.pp,
        "dcp": mem.dcp, "pcp": mem.pcp,
        "concurrency": mem.concurrency,
        "max_num_seqs": mem.concurrency,
        "seq_len": bundle.prompt_tokens + bundle.output_tokens,
        "max_model_len": bundle.prompt_tokens + bundle.output_tokens,
        "context_tokens": bundle.prompt_tokens,
        "weight_format": mem.weight_quant,
        "kv_cache_dtype": mem.cache_dtype,
        "spec_proposals": bundle.spec_proposals,
        "spec_method": bundle.spec_method,
        "has_mla": bool(eff.get("has_mla", False)),
        "fits_hbm": bool(mem.fits_hbm),
        "peak_hbm_bytes": float(mem.max_stage_hbm_bytes),
        "step_span_us": float(bundle.step_span_us),
        "multistream_overlap_shared_expert": bool(eff.get("multistream_overlap_shared_expert", False)),
        "enable_fused_mc2": wire_integer(eff.get("enable_fused_mc2") or 0, "report_invalid_enable_fused_mc2"),
    }


def _enrich_two_step_gain(
    audit_dict: _WireRecord,
    *,
    before_bundle: ExportBundle,
    tuned_bundle: ExportBundle | None,
    after_bundle: ExportBundle,
) -> _WireRecord:
    two_step = dict(_mapping_or_empty(audit_dict.get("two_step_gain")))
    orig_fits = bool(before_bundle.memory_ledger.fits_hbm)
    b_step = float(before_bundle.step_span_us) / US_PER_MS
    a_step = float(after_bundle.step_span_us) / US_PER_MS
    t_step = (float(tuned_bundle.step_span_us) / US_PER_MS) if tuned_bundle is not None else None
    a_acc = max(1.0, float(after_bundle.avg_accepted_tokens))
    a_tpot = (
        (a_step / a_acc) + after_bundle.handoff_tpot_ms
        if after_bundle.phase == "decode" else a_step
    )
    two_step["step2_deep_kernel_and_framework"] = {
        "label": "Step 2: Deep Kernel & Framework Optimization",
        "original_fits_hbm": orig_fits,
        "before_step_ms": round(b_step, STEP_MS_ROUND_DIGITS),
        "after_step_ms": round(a_step, STEP_MS_ROUND_DIGITS),
        "saved_ms": (round(b_step - a_step, STEP_MS_ROUND_DIGITS) if orig_fits else None),
        "saved_from_tuned_ms": (
            round(t_step - a_step, STEP_MS_ROUND_DIGITS)
            if (t_step is not None and t_step > 0.0) else None
        ),
        "after_effective_tpot_ms": round(a_tpot, STEP_MS_ROUND_DIGITS),
        "after_single_die_tps": round(float(after_bundle.throughput_per_die_tokens_per_s), TPS_ROUND_DIGITS),
        "speedup_vs_original": (
            round(b_step / a_step, SPEEDUP_ROUND_DIGITS) if (orig_fits and a_step > 0.0) else None
        ),
    }
    gain: _WireRecord = {**project_two_step_gain(two_step)}
    audit_dict["two_step_gain"] = gain
    return audit_dict


class _WorkbookOptions(TypedDict, total=False):
    after_bundle: ExportBundle | None
    comparison_request: ComparisonRequest | None
    artifact_names: Mapping[str, str] | None
    script_audit: Mapping[str, _WireValue] | None
    comparison_plan: ComparisonPlan | None


def write_cli_workbook(
    before_bundle: ExportBundle, output: str | Path, *,
    lang: _WorkbookLanguage = "both", **kwargs: Unpack[_WorkbookOptions],
) -> XlsxExportSummary:
    from mindie_agent.sim.export.xlsx_exporter import (
        export_comparison_xlsx,
        prepare_comparison_xlsx,
    )

    projection = prepare_comparison_xlsx(before_bundle, **kwargs)
    return export_comparison_xlsx(projection, output, lang=lang)


_RENDER_PARALLEL_FLAGS: dict[Literal["tp", "dp", "pp", "dcp", "pcp"], tuple[str, ...]] = {
    "tp": ("--tensor-parallel-size", "-tp"), "dp": ("--data-parallel-size", "-dp"),
    "pp": ("--pipeline-parallel-size", "-pp"),
    "dcp": ("--decode-context-parallel-size", "-dcp", "--dcp-size", "--cp-size"),
    "pcp": ("--prefill-context-parallel-size", "-pcp", "--pcp-size"),
}


def _recorded_launch_edits(
    ingress: LaunchConfigIngress, tuned: _LaunchFacts, before: _LaunchFacts,
    script_info: _ScriptInfo, args: _ReportArgs,
) -> dict[str, tuple[str, ...]]:
    present = {item.name for item in ingress.launch_flags}
    updates: dict[str, tuple[str, ...]] = {}
    for axis, (canonical, *aliases) in _RENDER_PARALLEL_FLAGS.items():
        if tuned[axis] != before[axis]:
            updates.update((alias, ()) for alias in aliases if alias in present)
            updates[canonical] = (str(tuned[axis]),)
    if (tuned["ep"] > 1) != (before["ep"] > 1):
        updates.update((name, ()) for name in {"-ep", "--no-enable-expert-parallel"} & present)
        updates["--enable-expert-parallel"] = ("true",) if tuned["ep"] > 1 else ()
    if args.cache_dtype is not None or (
        script_info["cache_dtype"] == "int8" and not script_info["flags"]["kv_cache_dtype"]
    ):
        updates["--kv-cache-dtype"] = (args.cache_dtype or "int8",)
        if "--cache-dtype" in present:
            updates["--cache-dtype"] = ()
    declaration = _text(script_info["flags"]["quantization"])
    if declaration in {"w8a8", "w8a8c8", "w8a8_dynamic", "w4a8"} or tuned["weight_format"] != before["weight_format"]:
        updates.update((name, ()) for name in {"-q", "--quant"} & present)
        quantized = tuned["weight_format"].lower() not in {"bf16", "fp16", "fp32"}
        updates["--quantization"] = ("ascend",) if quantized else ()
    if args.spec_tokens is not None or args.spec_method is not None:
        k, method = tuned["spec_proposals"], tuned["spec_method"]
        if (k, method) != (script_info["spec_tokens"], script_info["spec_method"]):
            updates.update((flag, ()) for flag in present if flag.startswith("--speculative-config."))
            config: _WireRecord = {}
            if k:
                if method == script_info["spec_method"]:
                    config.update(_mapping_or_empty(script_info["flags"]["speculative_config"]))
                config.update(method="dflash" if method == "dflash2" else method, num_speculative_tokens=k)
                if script_info.get("tuned_draft"):
                    config["model"] = script_info["tuned_draft"]
            updates["--speculative-config"] = (json.dumps(config, separators=(",", ":")),) if config else ()
    return updates


def _report_column_workload(bundle: ExportBundle) -> _WireRecord:
    memory = bundle.memory_ledger
    kpi = bundle.kpi_receipt.value if bundle.kpi_receipt.present else None
    sequences = memory.dp * memory.concurrency
    return {
        "active_sequences": sequences,
        "prompt_tokens": bundle.prompt_tokens,
        "output_tokens": bundle.output_tokens,
        "generated_tokens_per_step": sequences * bundle.avg_accepted_tokens if bundle.phase == "decode" else None,
        "prompt_requests_per_second": (kpi.qps.value if kpi.qps.status == "present" else None) if kpi is not None and bundle.phase == "prefill" else None,
        "used_dies": kpi.used_dies if kpi is not None else None,
        "allocated_dies": kpi.allocated_dies if kpi is not None else None,
        "tail_status": kpi.tail_status if kpi is not None else "not_applicable",
    }


class _BriefOptions(TypedDict, total=False):
    generated_files: Mapping[str, str]
    script_audit: _WireRecord | None
    comparison_request: ComparisonRequest
    lang: Literal["en", "zh"]


def _build_report_brief(
    before: ExportBundle, after: ExportBundle, *,
    comparison_plan: ComparisonPlan, **options: Unpack[_BriefOptions],
) -> _WireRecord:
    from mindie_agent.sim.export.agent_brief import (
        _REQUIRED_FIELDS_EXCEED_BUDGET,
        build_agent_brief,
    )

    try:
        brief: _WireRecord = {**build_agent_brief(before, after, comparison_plan=comparison_plan, **options)}
        return brief
    except ExportContractError as exc:
        if str(exc) != _REQUIRED_FIELDS_EXCEED_BUDGET:
            raise
        # The workbook and report retain all replayed candidates.
        brief = {**build_agent_brief(
            before, dc_replace(after, co_design_opportunities=(), modeling_report=EMPTY_SLOT), **options,
        )}
        counts = _record_field(_record_field(brief, "compaction_receipt"), "omitted_counts")
        counts["codesign_opportunities"] = len(after.co_design_opportunities)
        counts["kernel_actions"] = len(comparison_plan.pending_items[:5])
        record_degraded("SIM_REPORT_BRIEF_COMPACTED", str(exc), component="sim.report",
                        fallback_used="compact_brief")
        return brief


def _emit_report_artifacts(
    *, before_bundle: ExportBundle, after_bundle: ExportBundle, tuned_bundle: ExportBundle | None,
    args: _ReportArgs, script_info: _ScriptInfo | None,
    dep_mode: str,
) -> tuple[_WireRecord, _WireRecord, str]:
    out_dir = None if "stdout_only" in args and args.stdout_only else Path(args.out_dir).expanduser().resolve()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    raw_prefix = args.prefix or f"{after_bundle.model_name}_{after_bundle.hardware_sku}_{after_bundle.phase}"
    prefix = SAFE_PREFIX_RE.sub("_", raw_prefix).strip("_") or "mindie_sim_report"

    generated: dict[str, str] = {}
    summary: _WireRecord = {}
    audit_dict: _WireRecord | None = None
    launch_audit: _WireRecord | None = None
    if script_info is not None:
        codec = script_info["codec"]
        ingress = script_info["ingress"]
        before_facts = _bundle_facts_for_codec(before_bundle, ingress=ingress, role=dep_mode)
        tuned_facts = _bundle_facts_for_codec(tuned_bundle or after_bundle, ingress=ingress, role=dep_mode)
        if isinstance(codec, RecordedLaunchCodec):
            changes = _recorded_launch_edits(ingress, tuned_facts, before_facts, script_info, args)
            weights_changed = tuned_facts["weight_format"] != before_facts["weight_format"]
            script, ledger = codec.render_recorded_launch(ingress, updates=Slot.of(changes), replace_checkpoint=weights_changed)
            checkpoint = ingress.checkpoint.value if ingress.checkpoint.present else None
            verified = bool(checkpoint and checkpoint.weight_inventory_verified and not weights_changed)
            template = not verified or bool(ingress.model_parameter) or any(
                item.disposition == "parameterized" or item.name == "--load-format" and "dummy" in item.values
                for item in ingress.launch_flags
            )
            compilation = dict(_mapping_or_empty(script_info["flags"]["compilation_config"]))
            checkpoint_fields: _WireRecord | None = None
            if checkpoint is not None:
                checkpoint_fields = asdict(checkpoint)
            workload_checkpoint: _WireRecord | None = None
            if "workload_checkpoint" in script_info:
                workload_checkpoint = asdict(script_info["workload_checkpoint"])
            # The bounded CLI preview keeps the first 16 fields. Keep the actual
            # workload and effective speculation visible even for large launches.
            launch_audit = {
                "stack_id": ingress.stack_id, "source": ingress.source_label,
                "active_sequences": before_facts["dp"] * before_facts["concurrency"],
                "sequences_per_replica": {"before": before_facts["concurrency"], "tuned": tuned_facts["concurrency"],
                                          "after": after_bundle.memory_ledger.concurrency},
                "speculative": {"requested_method": args.spec_method or script_info["spec_method"],
                                "effective_method": tuned_facts["spec_method"] if tuned_facts["spec_proposals"] else None,
                                "proposal_tokens": tuned_facts["spec_proposals"],
                                "draft_checkpoint": script_info.get("tuned_draft") or None},
                "checkpoint": checkpoint_fields,
                "workload_checkpoint": workload_checkpoint,
                "launch_status": "template" if template else "verified",
                "checkpoint_verified": verified,
                "codec_verified": True, "shell_syntax_verified": None,
                "serving_execution": "unmeasured", "hbm_evidence": "nominal_model",
                "quantization_backend": script_info["flags"]["quantization"],
                "recipe_source": script_info["recipe_source"],
                "kv_cache_dtype": normalize_kv_cache_dtype(tuned_facts["kv_cache_dtype"]),
                "indexer_kv_dtype": script_info["indexer_kv_dtype"],
                "checkpoint_kv_scale_dtype": script_info["flags"]["checkpoint_kv_scale_dtype"] or None,
                "checkpoint_kv_offset_dtype": script_info["flags"]["checkpoint_kv_offset_dtype"] or None,
                "compilation": compilation,
                "compilation_dialect": script_info["flags"]["compilation_dialect"],
                "compilation_modeling_limitations": script_info["flags"]["compilation_modeling_limitations"],
                "flag_dispositions": ledger,
                "model_parameterized": bool(ingress.model_parameter) or weights_changed,
                "comparison_workload": {
                    "before": _report_column_workload(before_bundle), "after": _report_column_workload(after_bundle),
                },
            }
            origins = dict(ingress.field_origins)
            runtime_options = {
                key: {"value": value, "source": origins[origin]}
                for key, value, origin in (
                    ("gpu_memory_utilization", script_info["limits"].get("gpu_memory_utilization"),
                     "runtime_limits.gpu_memory_utilization"),
                    ("enable_prefix_caching", script_info["flags"].get("enable_prefix_caching"),
                     "enable_prefix_caching"),
                ) if origin in origins
            }
            if runtime_options:
                launch_audit["runtime_options"] = runtime_options
            summary["launch_audit"] = launch_audit
        else:
            script = codec.render_launch_config(_codec_wire(tuned_facts))
        audit_dict = dict(codec.audit_launch_config(ingress, _codec_wire(before_facts), _codec_wire(tuned_facts)))
        if launch_audit is not None:
            launch_audit["issues_found"] = audit_dict["issues_found"]
        if out_dir is not None:
            opt_sh_path = out_dir / f"{prefix}_optimized_serve.sh"
            atomic_write_bytes(opt_sh_path, script.replace("\r\n", "\n").encode("utf-8"), mode=0o755)
            generated["optimized_serve_sh"] = opt_sh_path.name
            audit_dict["optimized_script_path"] = opt_sh_path.name
            if launch_audit is not None:
                launch_audit["repro_command"] = "bash " + quote(opt_sh_path.name)
        audit_dict = _enrich_two_step_gain(
            audit_dict, before_bundle=before_bundle, tuned_bundle=tuned_bundle, after_bundle=after_bundle,
        )

    aligned = align_before_after_operators(before_bundle, after_bundle)
    matched = before_bundle.origin_receipt_sha256 and (
        after_bundle.effective_config.get("comparison_baseline_origin_sha256") == before_bundle.origin_receipt_sha256
    )
    cmp_req = build_default_comparison_request(
        before_bundle, after_bundle,
        comparison_policy="monotonic_optimization" if matched else "signed_comparison",
    )
    shared_plan = build_comparison_plan(
        before_bundle, after_bundle, aligned, script_audit=audit_dict, comparison_request=cmp_req,
    )

    from mindie_agent.sim.export.agent_brief import encode_agent_brief

    lang: Literal["en", "zh"] = "zh" if args.lang == "zh" else "en"
    if out_dir is None:

        brief = _build_report_brief(
            before_bundle, after_bundle, script_audit=audit_dict, comparison_plan=shared_plan, comparison_request=cmp_req, lang=lang,
        )
        return summary, brief, format_executive_digest_markdown(brief)
    if not ("no_xlsx" in args and args.no_xlsx):
        xlsx_path = out_dir / f"{prefix}_comparison.xlsx"
        summary["xlsx"] = write_cli_workbook(
            before_bundle, xlsx_path, after_bundle=after_bundle,
            comparison_request=cmp_req,
            comparison_plan=shared_plan,
            script_audit=audit_dict, lang=args.lang if "lang" in args else "both",
        ).to_dict()
        generated["comparison_xlsx"] = xlsx_path.name
    if not ("no_trace" in args and args.no_trace):
        trace_side = args.trace_side
        sides = {"before": before_bundle, "after": after_bundle}
        for side in sides if trace_side == "both" else (trace_side,):
            suffix = f"_{side}" if trace_side == "both" else ""
            trace_path = out_dir / f"{prefix}{suffix}_trace_view.json"
            if not sides[side].memory_ledger.fits_hbm:
                summary[f"trace{suffix}"] = {"side": side, "status": "unavailable", "reason": "hbm_capacity_oom"}
                continue
            trace = export_msprof_trace(
                sides[side], trace_path,
                include_pipe_lanes=args.include_pipe_lanes,
                include_counters=args.include_counters,
                include_overlap=args.include_overlap,
            ).to_dict()
            summary[f"trace{suffix}"] = {**trace, "side": side}
            generated[f"trace_view{suffix}_json"] = trace_path.name

    brief_path = out_dir / f"{prefix}_agent_brief.json"
    generated["agent_brief_json"] = brief_path.name
    brief_dict = _build_report_brief(
        before_bundle, after_bundle, generated_files=generated, script_audit=audit_dict,
        comparison_plan=shared_plan, comparison_request=cmp_req, lang=lang,
    )
    atomic_write_bytes(brief_path, encode_agent_brief(brief_dict))
    return summary, brief_dict, format_executive_digest_markdown(brief_dict)


def _report_tracks(*, compare_track: str, target_track: str, enforce_eager: bool) -> tuple[str, str]:
    raw_before = str(compare_track or "").strip().lower()
    raw_after = str(target_track or "").strip().lower()
    if raw_before not in STACK_TRACKS:
        raise ModelingError(f"invalid_stack_track:{raw_before!r}")
    if raw_after not in STACK_TRACKS:
        raise ModelingError(f"invalid_stack_track:{raw_after!r}")
    return "eager" if enforce_eager else raw_before, raw_after


def _report_execution_track(track: str) -> str:
    # Target gains enter through verified replay on top of the proposed stack.
    return "proposed" if track == "target" else track


def _accept_len_for(spec_tokens: int, explicit_accept: float | None) -> float:
    return validate_speculative_acceptance(spec_tokens, explicit_accept if spec_tokens and explicit_accept is not None else 1.0)


def _report_input_error(code: str, field: str, problem: str, expected: str, suggestion: str) -> InputPayloadError:
    return InputPayloadError(
        f"{code}: {problem}", error_code=code.upper(), remediation=suggestion,
        input_repair=(InputRepairHint(field, problem, expected, suggestion),),
    )


def _resolve_report_mode_and_phase(
    args: _ReportArgs, script_info: _ScriptInfo | None,
) -> tuple[DeploymentMode, Phase, float | None]:
    raw_dep = args.deployment_mode or (script_info.get("deployment_mode_hint") if script_info else None)
    dep_mode = validate_deployment_mode(raw_dep if raw_dep is not None else JsonNull.NULL)
    recorded_mode = script_info["ingress"].deployment_mode_hint if script_info is not None else EMPTY_SLOT
    if recorded_mode.present and dep_mode != recorded_mode.value:
        raise _report_input_error(
            "launch_ingress_deployment_mode_conflict", "--deployment-mode",
            f"The launch declares {recorded_mode.value}, but the report requests {dep_mode}.",
            recorded_mode.value, f"Use --deployment-mode {recorded_mode.value} or select a matching launch file.",
        )
    if dep_mode == "pd_decode" and args.ttft_ms is not None:
        raise ModelingError(
            "pd_decode_ttft_unavailable: --ttft-ms is unavailable in pd_decode mode (must be None)"
        )
    req_phase = args.phase if "phase" in args else None
    if dep_mode == "pd_decode" and req_phase == "prefill":
        raise ModelingError("pd_decode_incompatible_with_prefill_phase")
    if dep_mode == "pd_prefill":
        if req_phase == "decode":
            raise ModelingError("pd_prefill_incompatible_with_decode_phase")
        if args.tpot_ms is not None:
            raise ModelingError("pd_prefill_tpot_unavailable: --tpot-ms is unavailable in pd_prefill mode")
    required_sla = {"pd_prefill": ("ttft", args.ttft_ms), "pd_decode": ("tpot", args.tpot_ms)}
    if dep_mode in required_sla:
        metric, value = required_sla[dep_mode]
        if value is None:
            raise _report_input_error(
                f"{dep_mode}_requires_{metric}_slo_ms", f"--{metric}-ms",
                f"{dep_mode} requires a {metric.upper()} SLA.",
                "Positive milliseconds", f"Supply --{metric}-ms with your {metric.upper()} SLA.",
            )
    eff_phase: Phase = req_phase if req_phase else ("prefill" if dep_mode == "pd_prefill" else "decode")
    eff_ttft = None if (dep_mode == "pd_decode" or args.ttft_ms is None) else float(args.ttft_ms)
    return dep_mode, eff_phase, eff_ttft


class _SolveColumnOptions(TypedDict):
    admission_mode: SimulationAdmissionMode
    model: _ModelInput
    sku: str
    topology_preset: str | None
    num_devices: int
    prompt_tokens: int
    output_tokens: int
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    deployment_mode: DeploymentMode
    kv_pooling: str | bool | None
    runtime_stack: str | None
    mtp_proposal_tokens: int
    mtp_acceptance_length: float | None
    phase: Phase
    spec_method: str | None
    pinned_parallel: Mapping[str, int] | None
    max_sequences_per_dp: int | None


class _ReportColumns(TypedDict):
    layout_before: _Layout | None
    layout_tuned: _Layout | None
    layout_after: _Layout | None
    before_par: dict[str, int]
    before_conc: int
    before_spec: int
    tuned_par: dict[str, int]
    tuned_conc: int
    after_par: dict[str, int]
    conc: int
    after_spec: int
    explicit_accept: float | None
    has_target_after: bool


def _solve_report_columns(
    *, args: _ReportArgs, model_arg: _ModelInput, policy: _QuantPolicy,
    script_info: _ScriptInfo | None, dep_mode: DeploymentMode, eff_phase: Phase,
    eff_ttft: float | None, mode: str, topo_preset: str | None,
    prompt_tokens: int, output_tokens: int, before_track: str, after_track: str,
    before_quant: _QuantInput, before_kv: str | None,
    after_quant: _QuantInput, after_kv: str | None, after_idx_kv: str | None,
    after_method: str | None = None,
) -> _ReportColumns:
    requested_parallel = {
        "dp": args.dp if "dp" in args else None,
        "tp": args.tp if "tp" in args else None,
        "ep": args.ep if "ep" in args else None,
        "pp": args.pp if "pp" in args else None,
        "dcp": args.dcp if "dcp" in args else None,
        "pcp": args.pcp if "pcp" in args else None,
    }
    pinned_parallel = {axis: int(width) for axis, width in requested_parallel.items() if width is not None}
    if any(width < 1 for width in pinned_parallel.values()):
        raise ModelingError("pinned parallelism degrees must be positive")
    min_devices = max(prod(pinned_parallel.get(axis, 1) for axis in _PHYSICAL_PARALLEL_AXES),
                      pinned_parallel.get("ep", 1) * pinned_parallel.get("pp", 1))
    if args.num_devices is not None and args.num_devices < min_devices:
        raise ModelingError(f"--num-devices {args.num_devices} is below the pinned parallelism requirement ({min_devices})")
    full_explicit = (
        dep_mode != "pd_disaggregated"
        and args.num_devices in (None, min_devices) and args.dp is not None and args.tp is not None
        and args.concurrency is not None and (args.ep is not None or not _is_moe_model(policy["model_spec"]))
    )
    has_target_after = after_track == "target"
    explicit_spec = args.spec_tokens
    if explicit_spec is None and script_info is not None:
        explicit_spec = script_info["spec_tokens"]
    if explicit_spec is None and after_method is not None:
        explicit_spec = 1 if after_method == "mtp" else None
        if explicit_spec is None:
            raise ModelingError("report_speculative_tokens_required")
    explicit_accept = args.accept_len
    recorded_spec = (script_info["spec_tokens"] or 0) if script_info is not None else 0
    if explicit_spec is None and explicit_accept is not None:
        raise ModelingError("report_speculative_tokens_required")
    explicit_spec = explicit_spec if explicit_spec is not None else 0
    if explicit_accept is None and max(recorded_spec, explicit_spec) > 0:
        raise _report_input_error(
            "report_speculative_acceptance_required", "--accept-len",
            "Speculative decoding requires the mean committed tokens per verification step.",
            "Finite number from 1 through K+1, including the base token",
            "Supply --accept-len from your acceptance measurements, or use a launch with speculation disabled.",
        )
    if explicit_spec == 0 and not recorded_spec and explicit_accept is not None:
        validate_speculative_acceptance(explicit_spec, explicit_accept)
    _accept_len_for(explicit_spec, explicit_accept)
    if recorded_spec != explicit_spec:
        _accept_len_for(recorded_spec, explicit_accept)
    layout_before: _Layout | None = None
    layout_tuned: _Layout | None = None
    layout_after: _Layout | None = None

    if full_explicit and args.concurrency is not None:
        after_par: dict[str, int] = {axis: max(1, int(pinned_parallel.get(axis, 1))) for axis in _PARALLEL_AXES}
        conc = max(1, int(args.concurrency))
        after_spec = explicit_spec
        if script_info:
            before_par = {axis: max(1, width) for axis, width in _parallel_values(script_info).items()}
            before_conc = conc
            before_spec = int(script_info["spec_tokens"] or 0)
            tuned_par, tuned_conc = dict(after_par), conc
        else:
            before_par, before_conc, before_spec = dict(after_par), conc, after_spec
            tuned_par, tuned_conc = dict(after_par), conc
    else:
        n_dev = args.num_devices
        if n_dev is None:
            inferred = script_info["num_devices"] if script_info is not None else None
            if inferred is None:
                inferred = _estimate_auto_num_devices(policy["model_spec"], policy["sku"], policy["weight_quant"])
            n_dev = max(min_devices, int(inferred))
        common_solve = _SolveColumnOptions(
            admission_mode=args.admission_mode,
            model=model_arg, sku=policy["sku"], topology_preset=topo_preset, num_devices=n_dev,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            tpot_slo_ms=(float(args.tpot_ms) if args.tpot_ms is not None else None),
            ttft_slo_ms=eff_ttft, deployment_mode=dep_mode, kv_pooling=args.kv_pooling if "kv_pooling" in args else None,
            runtime_stack=args.stack if "stack" in args else None, mtp_proposal_tokens=explicit_spec,
            mtp_acceptance_length=explicit_accept, phase=eff_phase, spec_method=after_method,
            pinned_parallel=pinned_parallel or None,
            max_sequences_per_dp=int(args.concurrency) if args.concurrency is not None else None,
        )
        layout_after = _auto_solve_report_layout(
            **common_solve, quant=after_quant, kv_cache_dtype=after_kv, indexer_kv_dtype=after_idx_kv,
            feature_track=_report_execution_track(after_track),
            # The report verifies and times synthesis at the selected workload.
            # Per-probe synthesis repeats full model work across the sizing ramp.
            apply_target_envelope=False,
            allow_unbound_formula=(mode == MODE_MODELING),
        )
        after_par = _parallel_values(layout_after)
        conc = int(layout_after["concurrency"])
        after_spec = explicit_spec

        if not layout_after["solver_feasible"]:
            before_par, before_conc, before_spec = dict(after_par), 0, after_spec
            tuned_par, tuned_conc = dict(after_par), 0
        elif script_info:
            layout_tuned = _auto_solve_report_layout(
                **common_solve, quant=after_quant, kv_cache_dtype=after_kv, indexer_kv_dtype=after_idx_kv,
                feature_track="shipping", apply_target_envelope=False, allow_unbound_formula=False,
            )
            tuned_par, tuned_conc = _parallel_values(layout_tuned), int(layout_tuned["concurrency"])
            before_par = _parallel_values(script_info)
            before_conc = conc
            before_spec = int(script_info["spec_tokens"] or 0)
        elif has_target_after or (before_track, before_quant, before_kv) != (after_track, after_quant, after_kv):
            layout_before = _auto_solve_report_layout(
                **common_solve, quant=before_quant, kv_cache_dtype=before_kv, indexer_kv_dtype=policy["indexer_kv_dtype"],
                feature_track=_report_execution_track(before_track),
                apply_target_envelope=False, allow_unbound_formula=False,
            )
            before_par = _parallel_values(layout_before)
            before_conc = int(layout_before["concurrency"])
            before_spec = explicit_spec
            tuned_par, tuned_conc = dict(before_par), before_conc
        else:
            before_par, before_conc, before_spec = dict(after_par), conc, after_spec
            tuned_par, tuned_conc, layout_before = dict(after_par), conc, layout_after
    if conc and (layout_tuned is None or layout_tuned["solver_feasible"]) and (
        layout_before is None or layout_before["solver_feasible"]
    ):
        widths = (before_par["dp"], tuned_par["dp"], after_par["dp"])
        upper = script_info["concurrency"] if script_info is not None else None
        before_capacity = upper or (before_conc if layout_before is not None else conc * after_par["dp"])
        capacity = min(before_capacity * widths[0], tuned_conc * widths[1], conc * widths[2])
        # In auto mode --concurrency caps the solve; use the largest workload
        # admitted by all columns and divisible across their replica counts.
        total = (
            args.concurrency * widths[2] if full_explicit and args.concurrency is not None else capacity - capacity % lcm(*widths)
        )
        if total < 1 or total > capacity or any(total % width for width in widths):
            raise ModelingError("report_equal_active_workload_unavailable")
        before_conc, tuned_conc, conc = (total // width for width in widths)
    return {
        "layout_before": layout_before, "layout_tuned": layout_tuned, "layout_after": layout_after,
        "before_par": before_par, "before_conc": before_conc, "before_spec": before_spec,
        "tuned_par": tuned_par, "tuned_conc": tuned_conc,
        "after_par": after_par, "conc": conc, "after_spec": after_spec,
        "explicit_accept": explicit_accept, "has_target_after": has_target_after,
    }


def _build_infeasible_report_result(
    *,
    args: _ReportArgs,
    policy: _QuantPolicy,
    layout: _Layout,
    side: str,
    dep_mode: str,
    eff_phase: str,
    eff_ttft: float | None,
    mode: str,
    resolved_stack_id: str,
    prompt_tokens: int,
    output_tokens: int,
) -> _WireRecord:
    """Emit honest infeasible ``agent_brief.json``, digest, and receipt (zero fake B=1)."""
    infeasible: _InfeasibleOutcome = layout["infeasible_outcome"] or {
        "status": "infeasible",
        "deployment_mode": dep_mode,
        "limiting_constraint": "no_feasible_configuration",
        "physical_b_vram_max": 0,
        "feasible_b_per_dp": 0,
        "requested_concurrency": (int(args.concurrency) if args.concurrency is not None else None),
    }
    out_dir = None if "stdout_only" in args and args.stdout_only else Path(args.out_dir).expanduser().resolve()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    model_name = str(policy["model_spec"].name)
    sku = str(policy["sku"])
    raw_prefix = args.prefix or f"{model_name}_{sku}_{eff_phase}"
    prefix = SAFE_PREFIX_RE.sub("_", raw_prefix).strip("_") or "mindie_sim_report"
    brief_path = out_dir / f"{prefix}_agent_brief.json" if out_dir is not None else None
    raw_brief: _WireRecord = {
        "schema": AGENT_BRIEF_V2_SCHEMA,
        "status": "infeasible",
        "domain_outcome": "infeasible",
        "repro_cmd": "",
        "repro_status": "template",
        "kpis": None,
        "top_bottlenecks": [],
        "unavailable_reason": "pre_eval_infeasible",
        "scenario": {
            "model": model_name,
            "hardware_sku": sku,
            "topology_preset": str(args.topology_preset or policy.get("topology_preset") or ""),
            "phase": eff_phase,
            "deployment_mode": DEPLOYMENT_MODE_LABELS.get(dep_mode, dep_mode),
            "prompt_tokens": int(prompt_tokens),
            "output_tokens": int(output_tokens),
            "tpot_slo_ms": (float(args.tpot_ms) if args.tpot_ms is not None else None),
            "ttft_slo_ms": eff_ttft,
            "concurrency_per_dp": 0,
            "cluster_concurrency": 0,
            "physical_b_vram_max": int(infeasible["physical_b_vram_max"]),
            "requested_concurrency": infeasible.get("requested_concurrency"),
            "limiting_constraint": infeasible["limiting_constraint"],
            "outcome_status": infeasible["status"],
            "fits_hbm": bool(infeasible["physical_b_vram_max"] > 0),
        },
        "infeasible_receipt": plain_json_value(project_json(InfeasibleDiagnosticReceipt(
            reason=infeasible["limiting_constraint"], tried_dies=(), required_hbm_gib=EMPTY_SLOT,
            usable_hbm_gib=EMPTY_SLOT, min_feasible_dies=EMPTY_SLOT, suggested_cmd="",
        ))),
        "generated_files": {"agent_brief_json": brief_path.name} if brief_path is not None else {},
    }
    projected_brief: _WireRecord
    if brief_path is not None:
        export_agent_brief(raw_brief, brief_path)
        projected_brief = json.loads(brief_path.read_text(encoding="utf-8-sig"))
    else:
        projected_brief = {**project_agent_brief_mapping(raw_brief)}
    digest_md = format_executive_digest_markdown(projected_brief)
    receipt: _WireRecord = {
        "ok": True,
        "feasible": False,
        "status": infeasible["status"],
        "limiting_constraint": infeasible["limiting_constraint"],
        "physical_b_vram_max": int(infeasible["physical_b_vram_max"]),
        "feasible_b_per_dp": 0,
        "requested_concurrency": infeasible.get("requested_concurrency"),
        "command": "report",
        "admission_mode": args.admission_mode.value,
        "mode": mode,
        "stack_id": resolved_stack_id,
        "deployment_mode": dep_mode,
        "ttft_slo_ms": eff_ttft,
        "model_name": model_name,
        "hardware_sku": sku,
        "phase": eff_phase,
        "agent_brief": projected_brief,
    }
    reason = infeasible["limiting_constraint"]
    hbm_oom = "hbm" in reason.lower() or "oom" in reason.lower()
    receipt.update(
        domain_outcome="infeasible",
        error_code=infeasible.get("error_code", "SIM_INFEASIBLE_HBM_OOM" if hbm_oom else "SIM_NO_ADMISSIBLE_PLACEMENT"),
        message=reason,
        infeasible_receipt={"side": side, "reason": reason, **_record(plain_json_value(project_json(infeasible)), "infeasible")},
    )
    if "error_code" in infeasible:
        receipt.update(budget_exceeded=False, search_coverage=layout["solved"]["search_coverage"])
    if not ("emit_json" in args and args.emit_json):
        receipt["_stdout_markdown"] = digest_md
    return receipt


def _colocated_prefill_requests(
    raw_case: Mapping[str, _WireValue], request: StepRequest,
) -> tuple[StepRequest, ...]:
    """Expand a chunked prefill request into ordered legal chunk ``StepRequest``s."""
    parsed = parse_case(raw_case)
    chunks = _prefill_chunk_schedule(
        parsed, phase="prefill", context=int(request.context), q_tokens=int(request.tokens),
    )
    if len(chunks) <= 1:
        return (request,)
    last_idx = len(chunks) - 1
    out: list[StepRequest] = []
    for idx, (chunk_ctx, chunk_tok) in enumerate(chunks):
        view = RequestView.create(
            request_id="prefill_ttft",
            q_len=chunk_tok,
            context=chunk_ctx,
            phase="prefill",
            samples=(idx == last_idx),
        )
        out.append(StepRequest(
            phase="prefill", tokens=chunk_tok, context=chunk_ctx,
            sequences=1, scope=request.scope, requests=(view,), admission_mode=request.admission_mode,
        ))
    return tuple(out)


class _PrefillEvaluationOptions(_EvaluationEvidence):
    replay: ReplayOptions
    cache_dtype: str | None
    engram_host_offload: bool | None
    apply_target_envelope: bool
    target_synthesis: bool
    allow_unbound_formula: bool


class _OriginEvaluationOptions(_EvaluationEvidence, total=False):
    step_eval: StepEvaluation | None
    replay: ReplayOptions
    observations_path: str | Path | None
    cache_dtype: str | None
    engram_host_offload: bool | None
    apply_target_envelope: bool
    target_synthesis: bool
    comparison_baseline: StepEvaluation | None
    allow_unbound_formula: bool


class _JsonOriginEvaluator(Protocol):
    def __call__(self, case: JsonObject, *, request: StepRequest) -> OriginReceipt: ...


class _ReportOriginEvaluator(Protocol):
    def __call__(self, case: Mapping[str, _WireValue], /, **options: Unpack[_OriginEvaluationOptions]) -> OriginReceipt: ...


def _evaluate_report_origin(
    raw_case: Mapping[str, _WireValue], *, request: StepRequest, **options: Unpack[_OriginEvaluationOptions],
) -> OriginReceipt:
    # The evaluator decodes the original Python case wire, including legacy tuples and None.
    evaluate: _JsonOriginEvaluator = evaluate_origin
    evaluate_case: _ReportOriginEvaluator = partial(evaluate, request=request)
    return evaluate_case(raw_case, **options)


def _evaluate_prefill_case_bundles(
    raw_case: Mapping[str, _WireValue],
    request: StepRequest,
    build_kwargs: _PrefillEvaluationOptions,
) -> tuple[ExportBundle, ...]:
    """Evaluate one prefill case across all legal prefill chunks."""
    reqs = _colocated_prefill_requests(raw_case, request)
    return tuple(build_export_bundle(_evaluate_report_origin(raw_case, request=req, **build_kwargs)) for req in reqs)


def _delivery_bundle(bundle: ExportBundle) -> DeliveredExportBundle:
    return bundle if isinstance(bundle, DeliveredExportBundle) else project_export_surface(bundle)


def _assemble_report_receipt(
    *,
    args: _ReportArgs,
    before_bundle: ExportBundle,
    after_bundle: ExportBundle,
    summary: _WireRecord,
    brief_dict: _WireRecord,
    digest_md: str,
    mode: str,
    resolved_stack_id: str,
    dep_mode: str,
    prefill_bundles: Sequence[ExportBundle] = (),
) -> _WireRecord:
    """Compute canonical SLA/HBM feasibility and assemble the CLI report receipt."""
    is_decode = after_bundle.phase == "decode"
    after_step_ms = float(bundle_step_int_ns(after_bundle)) / float(NS_PER_MS)
    acc = float(after_bundle.avg_accepted_tokens)
    eff_tpot_ms = (
        ((after_step_ms / acc) if acc > 0.0 else after_step_ms)
        + after_bundle.handoff_tpot_ms
        if is_decode else after_step_ms
    )
    tpot_slot = after_bundle.tpot_slo_ms
    ttft_slot = after_bundle.ttft_slo_ms
    tpot_slo = tpot_slot.value if is_decode and tpot_slot.present else None
    ttft_slo = (
        ttft_slot.value if ttft_slot.present and (after_bundle.phase == "prefill" or dep_mode == "colocated") else None
    )
    evaluated_prefill = prefill_bundles or ((after_bundle,) if after_bundle.phase == "prefill" else ())
    prefill_ttft_ms = (sum(bundle_step_int_ns(bundle) for bundle in evaluated_prefill) / NS_PER_MS
                       if evaluated_prefill else None)
    prefill_fits_hbm = all(bundle.memory_ledger.fits_hbm for bundle in evaluated_prefill)
    tpot_met = (tpot_slo is None) or (eff_tpot_ms <= float(tpot_slo))
    ttft_met = (ttft_slo is None) or (prefill_ttft_ms is not None and prefill_ttft_ms <= float(ttft_slo))
    point_slas_met = bool(
        tpot_met
        and ttft_met
        and str(after_bundle.sla_regime or "").upper() != "SLA_VIOLATED"
    )
    kpi = after_bundle.kpi_receipt.value if after_bundle.kpi_receipt.present else None
    tail_status = kpi.tail_status if kpi is not None else "not_applicable"
    all_slas_met = (
        point_slas_met and tail_status != "unresolved_tail" if tpot_slo is not None or ttft_slo is not None else None
    )
    hbm_feasible = bool(before_bundle.memory_ledger.fits_hbm and after_bundle.memory_ledger.fits_hbm and prefill_fits_hbm)
    feasible = point_slas_met and hbm_feasible
    receipt: _WireRecord = {
        "ok": True,
        "feasible": feasible,
        "status": "feasible" if feasible else "infeasible",
        "all_slas_met": all_slas_met,
        "point_slas_met": point_slas_met,
        "tail_status": tail_status,
        "ttft_met": ttft_met if ttft_slo is not None else None,
        "tpot_met": tpot_met if tpot_slo is not None else None,
        "hbm_feasible": hbm_feasible,
        "sla_regime": after_bundle.sla_regime,
        "command": "report",
        "admission_mode": args.admission_mode.value,
        "mode": mode,
        "stack_id": resolved_stack_id,
        "deployment_mode": dep_mode,
        "ttft_slo_ms": ttft_slo,
        "model_name": after_bundle.model_name,
        "hardware_sku": after_bundle.hardware_sku,
        "phase": after_bundle.phase,
        "spec_method": after_bundle.spec_method if after_bundle.spec_proposals else None,
        "requested_spec_method": args.spec_method,
        "kv_cache_dtype": normalize_kv_cache_dtype(after_bundle.memory_ledger.cache_dtype),
        "speculative_tokens": after_bundle.spec_proposals,
        "agent_brief": brief_dict,
        "before_origin_sha256": before_bundle.origin_receipt_sha256,
        "after_origin_sha256": after_bundle.origin_receipt_sha256,
        **summary,
    }
    if not hbm_feasible:
        from mindie_agent.sim.export.public_view import project_export_summary

        before_summary: _WireRecord = {**project_export_summary(_delivery_bundle(before_bundle))}
        after_summary: _WireRecord = {**project_export_summary(_delivery_bundle(after_bundle))}
        sides = {"before": before_summary, "after": after_summary}
        rejected = [side for side in sides.values() if side["hbm_feasible"] is False]
        failures = tuple(failure for side in rejected for failure in _candidate_rows(side["capacity_failures"]))
        for bundle in prefill_bundles:
            if not bundle.memory_ledger.fits_hbm:
                prefill_summary: _WireRecord = {**project_export_summary(_delivery_bundle(bundle))}
                failures += _candidate_rows(prefill_summary["capacity_failures"])
        components: list[_WireRecord] = []
        for side, bundle in (("before", before_bundle), ("after", after_bundle),
                             *(("prefill", bundle) for bundle in prefill_bundles)):
            ledger = bundle.resident_memory_ledger if isinstance(bundle, DeliveredExportBundle) else None
            if not bundle.memory_ledger.fits_hbm and ledger is not None:
                die = ledger.bottleneck_die
                components.append({
                    "side": side, "phase": bundle.phase, "rank": die.rank, "stage": die.stage,
                    "required_hbm_bytes": max(die.total_used_bytes, die.load_peak_bytes),
                    "available_hbm_bytes": die.usable_hbm_budget_bytes,
                    "persistent_buffers_bytes": die.persistent_buffers.total_bytes,
                    "transient_workspace_bytes": die.transient_workspace.peak_hbm_bytes,
                    "peak_source_op_ids": die.transient_workspace.peak_source_op_ids,
                })
        receipt.update(
            ok=False, domain_outcome="infeasible", error_code="SIM_INFEASIBLE_HBM_OOM", sides=sides,
            infeasible_receipt={
                "reason": "hbm_capacity_oom", "capacity_failures": failures, "components_at_peak": components,
            },
        )
    if after_bundle.modeling_report.present:
        from mindie_agent.sim.export.modeling import modeling_payload

        modeled = after_bundle.modeling_report.value
        receipt["modeling"] = modeling_payload(modeled)
        receipt["coverage_receipt"] = {
            "fusion_candidates": modeled.fusion_candidates,
            "fusion_evaluated": modeled.fusion_evaluated,
            "optimization_candidates": modeled.optimization_candidates,
            "optimization_evaluated": modeled.optimization_evaluated,
        }
    if prefill_ttft_ms is not None:
        receipt["prefill_ttft_ms"] = round(prefill_ttft_ms, STEP_MS_ROUND_DIGITS)
    if args.concurrency is not None:
        receipt["requested_concurrency"] = int(args.concurrency)
    if not ("emit_json" in args and args.emit_json):
        receipt["_stdout_markdown"] = digest_md
    return receipt


def _redact_text(value: str) -> str:
    redacted = redact_launch_value(value)
    if isinstance(redacted, str):
        return redacted
    raise ModelingError("report_invalid_redacted_text")


def _redact_model_fields(values: Mapping[str, JsonValue]) -> tuple[tuple[str, JsonValue], ...]:
    return tuple((key, normalize_json(redact_launch_value(value))) for key, value in sorted(values.items()))


def _public_recorded_model(model: ModelSpec, identity: str) -> ModelSpec:
    name = public_checkpoint_model_name(model, identity)
    quant_source = {**dict(model.quant.value.source), "checkpoint": identity}
    redacted_repo = _redact_text(model.checkpoint_repo_id) if model.checkpoint_repo_id else ""
    return dc_replace(
        model,
        name=name,
        checkpoint_repo_id=redacted_repo,
        catalog_facts=_redact_model_fields(dict(model.catalog_facts)),
        quant=Slot.of(dc_replace(model.quant.value, source=tuple(
            (key, _redact_text(value)) for key, value in sorted(quant_source.items())
        ))),
    )

class ReportSolvePartial(ModelingError):
    def __init__(self, coverage: Mapping[str, _WireValue]) -> None:
        super().__init__("SIM_BUDGET_EXHAUSTED")
        self.payload: _WireRecord = {
            "domain_outcome": "partial", "error_code": "SIM_BUDGET_EXHAUSTED",
            "status": "partial_budget_exceeded", "budget_exceeded": True,
            "coverage_receipt": dict(coverage),
        }


def run_report_command(args: argparse.Namespace) -> _WireRecord:
    budget = explicit_budget(args)
    started = monotonic()
    active = ACTIVE_DEADLINE_MONO
    active_deadline = active.get()
    previous = active_deadline.value if active_deadline.present else None
    deadline = previous
    if budget is not None:
        wall = Deadline(started + budget)
        work_deadline = wall.deadline_monotonic - min(wall.cleanup_grace_s, budget / 2)
        deadline = work_deadline if previous is None else min(previous, work_deadline)
    token = active.set(Slot.of(deadline) if deadline is not None else EMPTY_SLOT)
    try:
        return _run_report_command(args)
    except ReportSolvePartial as exc:
        return {"command": "report", **exc.payload}
    except TimeoutError as exc:
        if deadline is None or monotonic() < deadline:
            raise
        record_degraded("SIM_REPORT_DEADLINE", str(exc), component="sim.report", fallback_used="partial_receipt")
        return {"command": "report", **ReportSolvePartial({
            "budget_s": budget, "elapsed_s": monotonic() - started, "completed_candidates": 0,
        }).payload}
    finally:
        active.reset(token)


@runtime_checkable
class _PositionLimitedModel(Protocol):
    @property
    def max_position_embeddings(self) -> int: ...


class _ColumnContext(TypedDict):
    sku: str
    phase: Phase
    common_kw: _ColumnOptions
    launch_ingress: LaunchConfigIngress | None


def _run_report_command(args: _ReportArgs) -> _WireRecord:
    """Execute ``mindie sim report`` with explicit deployment-mode, domain stack routing, and zero TTFT coercion.

    [Cohesive-Pipeline] End-to-end turnkey report orchestration from CLI args through solve, export, and receipt emission.
    """
    check_active_deadline()
    stack_arg = args.stack if "stack" in args else None
    from_script = args.from_script if "from_script" in args else None
    parsed_script = (
        parse_script_for_report(from_script, requested_stack=stack_arg, hardware=args.hardware)
        if from_script else None
    )
    if parsed_script is not None and _is_vendor_script(parsed_script):
        vendor = parsed_script["vendor_audit"]
        receipt: _WireRecord = {"ok": True, "command": "report", "stack_id": vendor["stack_id"],
                   "status": "inspection_only", "launch_audit": vendor}
        if not args.emit_json:
            receipt["_stdout_markdown"] = (
                f"## {vendor['stack_id']} launch inspection\n\n"
                "Stack-specific execution binding is unavailable.\n\n"
                + "\n".join(f"- {key} = {value}" for key, value in wire_mapping(vendor["declared"], "report_invalid_vendor_declaration").items())
            )
        return receipt
    script_info = parsed_script if parsed_script is not None and _is_launch_script(parsed_script) else None
    dep_mode, eff_phase, eff_ttft = _resolve_report_mode_and_phase(args, script_info)
    raw_model = args.model or (script_info.get("model") if script_info else None)
    if not raw_model:
        raise ModelingError("report_requires_model — pass --model <catalog|config.json|hf_dir> or --from-script <serve.sh>")
    if not args.model and raw_model == "<redacted>":
        if script_info is not None and script_info["flags"].get("checkpoint_quantization_unresolved"):
            raise ModelingError("launch_checkpoint_quantization_unresolved:provide_checkpoint_metadata_or_explicit_recipe")
        raise ModelingError("unknown_model:<redacted>")
    model_ref = raw_model if isinstance(raw_model, Path) else _normalize_model_argument(str(raw_model))
    mode = str((args.mode if "mode" in args else None) or MODE_MODELING).strip().lower()
    output_tokens = int(args.output_tokens or DEFAULT_SCENARIO_OUTPUT_TOKENS)
    script_max_len = script_info["max_model_len"] if script_info is not None else None
    if args.prompt_tokens is not None:
        prompt_tokens = int(args.prompt_tokens)
    elif script_max_len:
        prompt_tokens = max(1, int(script_max_len) - output_tokens)
    else:
        prompt_tokens = DEFAULT_REPORT_PROMPT_TOKENS
    report_quant = args.weight_quant
    if report_quant is not None and report_quant.lower() == "ascend":
        raise ModelingError("report_quant_requires_recipe:ascend_is_the_serving_backend")
    flags = script_info["flags"] if script_info is not None else {}
    recorded_quant = script_info["weight_quant"] if script_info is not None else None
    recorded_cache = script_info["cache_dtype"] if script_info is not None else None
    recorded_index = script_info["indexer_kv_dtype"] if script_info is not None else None
    launch_method = script_info["spec_method"] if script_info is not None else None
    after_method = args.spec_method or launch_method
    model_path = Path(model_ref).expanduser()
    supplied_local = model_path.exists()
    model_evidence: LaunchCheckpointEvidence | None = None
    launch_codec = script_info["codec"] if script_info is not None else None
    if script_info is not None and supplied_local and isinstance(launch_codec, RecordedLaunchCodec):
        launch_checkpoint = script_info["ingress"].checkpoint
        launch_evidence = launch_checkpoint.value if launch_checkpoint.present else None
        if isinstance(script_info["model"], Path) and not args.model:
            model_evidence = launch_evidence
        else:
            model_evidence = launch_codec.inspect_checkpoint(
                model_path, _text(flags.get("quantization")) or "", kv_dtype=recorded_cache or "",
            )
            if (launch_evidence is not None and launch_evidence.source.startswith("local_")
                    and launch_evidence.identity != model_evidence.identity):
                raise ModelingError("report_launch_checkpoint_identity_mismatch")
            if (launch_evidence is not None and launch_evidence.content_digest and model_evidence.content_digest
                    and launch_evidence.content_digest != model_evidence.content_digest):
                raise ModelingError("report_launch_checkpoint_inventory_mismatch")
    try:
        model_spec = _resolve_model_spec(model_ref)
    except (ModelingError, FileNotFoundError) as exc:
        if script_info is None or (not supplied_local and model_ref != "<redacted>"):
            raise
        raise ModelingError("launch_checkpoint_model_configuration_unresolved") from exc
    has_quant_metadata = model_spec.checkpoint_quant_declared and (
        supplied_local or flags.get("quantization_source") == "checkpoint_metadata"
    )
    if flags.get("checkpoint_quantization_unresolved") and not (
        has_quant_metadata or report_quant and report_quant.lower() not in {"auto", "auto_va", "native", "checkpoint"}
    ):
        raise ModelingError("launch_checkpoint_quantization_unresolved:provide_checkpoint_metadata_or_explicit_recipe")
    if model_evidence is not None:
        model_spec = _public_recorded_model(model_spec, model_evidence.identity)
    recorded_recipe = "checkpoint" if has_quant_metadata and (
        flags.get("quantization_source") == "checkpoint_metadata" or flags.get("checkpoint_quantization_unresolved")
    ) else recorded_quant or (
        report_quant if flags.get("checkpoint_quantization_unresolved") else "checkpoint"
    )
    after_quant_arg = report_quant or (recorded_recipe if script_info is not None else "auto_va")
    after_cache_arg = args.cache_dtype if args.cache_dtype is not None else recorded_cache
    policy = resolve_auto_va_policy(
        model_spec, args.hardware, context_tokens=prompt_tokens,
        weight_quant=after_quant_arg, cache_dtype=after_cache_arg,
    )
    if script_info is not None:
        script_info["recipe_source"] = (
            "checkpoint_metadata" if recorded_recipe == "checkpoint" and has_quant_metadata
            else "checkpoint_native" if recorded_recipe == "checkpoint" else "explicit_preset"
        )
        if model_evidence is not None:
            script_info["workload_checkpoint"] = model_evidence
    model_arg: _ModelInput = model_spec if script_info is not None else model_ref
    workload_domain = infer_workload_domain(policy["model_spec"])
    work_unit = default_work_unit_for_domain(workload_domain)
    hw_sel = policy["sku"] if policy["backend"] == "ascend" else policy["backend"]
    adapter = STACK_HOOKS.get().resolve_adapter(
        requested_stack=Slot.of(stack_arg) if stack_arg is not None else Slot(),
        workload_domain=workload_domain,
        work_unit=Slot.of(work_unit),
        hardware_family=Slot.of(hw_sel),
    )
    resolved_stack_id = adapter.capabilities().stack_id

    max_pos = int(model_spec.max_position_embeddings or 0) if isinstance(model_spec, _PositionLimitedModel) else 0
    if args.prompt_tokens is None and max_pos > output_tokens and (prompt_tokens + output_tokens) > max_pos:
        prompt_tokens = max(1, max_pos - output_tokens)
    topo_preset = args.topology_preset or policy["topology_preset"]
    before_track, after_track = _report_tracks(
        compare_track=str(args.compare_track), target_track=str(args.target_track),
        enforce_eager=bool(script_info and script_info.get("enforce_eager")),
    )
    before_quant = (
        ((model_spec.quant.value if model_spec.quant.present else None) if has_quant_metadata else model_spec.quant.value.native_format)
        if recorded_recipe == "checkpoint" else recorded_recipe
    ) if script_info is not None else policy["compose_quant"]
    before_kv = recorded_cache
    if before_quant == "w8a8c8":
        before_quant, before_kv = "w8a8", recorded_cache or "int8"
    if script_info is None:
        before_kv = policy["kv_cache_dtype"]
    before_index = recorded_index or (model_spec.quant.value.index_dtype if script_info is not None else policy["indexer_kv_dtype"])
    after_quant: _QuantInput = policy["compose_quant"]
    after_kv, after_idx_kv = policy["kv_cache_dtype"], recorded_index or policy["indexer_kv_dtype"]
    if script_info is not None and after_quant_arg in {"checkpoint", "native"}:
        after_quant = (model_spec.quant.value if model_spec.quant.present else None) if has_quant_metadata else model_spec.quant.value.native_format
    before_model = model_arg
    if script_info is not None and script_info["draft_model"]:
        if not isinstance(launch_codec, RecordedLaunchCodec):
            raise ModelingError("report_recorded_companion_requires_recorded_codec")
        before_model = launch_codec.bind_recorded_companion(
            model_spec, method=Slot.of(launch_method) if launch_method is not None else Slot(), draft=script_info["draft_model"],
            proposals=script_info["spec_tokens"] or 0, hardware=policy["arch"],
            tp=script_info["tp"], kv_dtype=Slot.of(before_kv) if before_kv is not None else Slot(),
        )
        if after_method == launch_method and args.spec_tokens != 0:
            model_arg = before_model

    cols = _solve_report_columns(
        args=args, model_arg=model_arg, policy=policy, script_info=script_info,
        dep_mode=dep_mode, eff_phase=eff_phase, eff_ttft=eff_ttft,
        mode=mode, topo_preset=topo_preset,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        before_track=before_track, after_track=after_track,
        before_quant=before_quant, before_kv=before_kv,
        after_quant=after_quant, after_kv=after_kv, after_idx_kv=after_idx_kv, after_method=after_method,
    )
    for side, layout in (
        ("after", cols["layout_after"]), ("before", cols["layout_before"]), ("tuned", cols["layout_tuned"]),
    ):
        if layout is not None and not layout["solver_feasible"]:
            return _build_infeasible_report_result(
                args=args, policy=policy, layout=layout, side=side, dep_mode=dep_mode,
                eff_phase=eff_phase, eff_ttft=eff_ttft, mode=mode,
                resolved_stack_id=resolved_stack_id,
                prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            )
    replay = ReplayOptions(
        include_submission="include_submission" in args and bool(args.include_submission),
        deadline_mono=ACTIVE_DEADLINE_MONO.get(),
    )
    common_kw = _ColumnOptions(
        admission_mode=args.admission_mode,
        topology_preset=topo_preset, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        tpot_slo_ms=(float(args.tpot_ms) if args.tpot_ms is not None else None),
        ttft_slo_ms=eff_ttft,
        mtp_proposal_tokens=cols["after_spec"],
        mtp_acceptance_length=_accept_len_for(cols["after_spec"], cols["explicit_accept"]),
        engram_cpu_offload=args.engram_offload, deployment_mode=dep_mode,
        runtime_stack=stack_arg,
    )
    launch_ingress = script_info["ingress"] if script_info is not None else None
    column_kw = _ColumnContext(sku=policy["sku"], phase=eff_phase, common_kw=common_kw, launch_ingress=launch_ingress)
    raw_before, step_b, meta_b = _report_column(
        cols["layout_before"], track=before_track, quant=before_quant, kv=before_kv,
        model=before_model, idx_kv=before_index, par=cols["before_par"], conc=cols["before_conc"],
        spec_tokens=cols["before_spec"], accept_len=_accept_len_for(cols["before_spec"], cols["explicit_accept"]),
        spec_method=launch_method if script_info is not None else after_method, script_info=script_info, **column_kw,
    )
    if script_info is not None:
        raw_before = _apply_script_overrides_to_case(raw_before, script_info)
    raw_after, step_a, meta_a = _report_column(
        cols["layout_after"], track=after_track, quant=after_quant, kv=after_kv,
        model=model_arg, idx_kv=after_idx_kv, par=cols["after_par"], conc=cols["conc"],
        spec_method=after_method, **column_kw,
    )
    script_supplied = script_info is not None
    before_eval = None
    if cols["has_target_after"] and before_track != "target":
        step_eval, _, _, _, _ = _evaluate_step_via_spine(
            parse_case(raw_before), step_b, replay=replay, primitive_table=None, streams=(),
        )
        before_eval = step_eval
    before_bundle = _attach_bundle_context(
        build_export_bundle(_evaluate_report_origin(
            raw_before, request=step_b, step_eval=before_eval, replay=replay, observations_path=args.observations,
            cache_dtype=before_kv, engram_host_offload=args.engram_offload, apply_target_envelope=before_track == "target",
            target_synthesis=mode == MODE_MODELING, **meta_b,
        )),
        serve_script_supplied=script_supplied,
        solver_feasible=(bool(cols["layout_before"].get("solver_feasible", True)) if cols["layout_before"] is not None else None),
    )
    tuned_bundle = None
    if script_info is not None:
        raw_tuned, step_t, meta_t = _report_column(
            cols["layout_tuned"], track="shipping", quant=after_quant, kv=after_kv,
            model=model_arg, idx_kv=after_idx_kv, par=cols["tuned_par"], conc=cols["tuned_conc"],
            spec_method=after_method, **column_kw,
        )
        tuned_bundle = _attach_bundle_context(
            build_export_bundle(_evaluate_report_origin(
                raw_tuned, request=step_t, replay=replay, cache_dtype=after_kv,
                engram_host_offload=args.engram_offload, apply_target_envelope=False, **meta_t,
            )),
            serve_script_supplied=True,
            solver_feasible=(bool(cols["layout_tuned"].get("solver_feasible", True)) if cols["layout_tuned"] is not None else None),
        )
    after_bundle = _attach_bundle_context(
        build_export_bundle(_evaluate_report_origin(
            raw_after, request=step_a, replay=replay, cache_dtype=after_kv, engram_host_offload=args.engram_offload,
            apply_target_envelope=cols["has_target_after"], target_synthesis=mode == MODE_MODELING,
            comparison_baseline=before_eval,
            allow_unbound_formula=(mode == MODE_MODELING), **meta_a,
        )),
        serve_script_supplied=script_supplied,
        solver_feasible=(bool(cols["layout_after"].get("solver_feasible", True)) if cols["layout_after"] is not None else None),
    )
    if after_method and cols["after_spec"]:
        after_bundle = dc_replace(after_bundle, spec_method=after_method)
        if script_info is not None:
            after_model = parse_case(raw_after).model
            if after_model.auxiliary.present:
                auxiliary = after_model.auxiliary.value
                draft = auxiliary.dspark if auxiliary.dspark.present else auxiliary.mtp
                if draft.present:
                    source_repo = next((val for key, val in draft.value.source if key == "checkpoint_repo"), "")
                    checkpoint_repo = draft.value.checkpoint_repo or source_repo
                    script_info["tuned_draft"] = _redact_text(checkpoint_repo)
    if launch_method and cols["before_spec"]:
        before_bundle = dc_replace(before_bundle, spec_method=launch_method)
    if tuned_bundle is not None and after_method and cols["after_spec"]:
        tuned_bundle = dc_replace(tuned_bundle, spec_method=after_method)
    prefill_after_bundles: tuple[ExportBundle, ...] = ()
    if dep_mode == "colocated" and after_bundle.phase == "decode" and after_bundle.ttft_slo_ms.present:
        raw_prefill_after, step_prefill_a, meta_prefill_a = _report_column(
            cols["layout_after"],
            model=model_arg, sku=policy["sku"], phase="prefill",
            track=after_track, quant=after_quant, kv=after_kv, idx_kv=after_idx_kv,
            par=cols["after_par"], conc=cols["conc"], common_kw=common_kw,
            spec_method=after_method, launch_ingress=launch_ingress,
        )
        prefill_build_kw = _PrefillEvaluationOptions(
            replay=replay, cache_dtype=after_kv,
            engram_host_offload=args.engram_offload,
            apply_target_envelope=cols["has_target_after"],
            target_synthesis=mode == MODE_MODELING,
            allow_unbound_formula=(mode == MODE_MODELING),
            **meta_prefill_a,
        )
        prefill_after_bundles = _evaluate_prefill_case_bundles(
            raw_prefill_after, step_prefill_a, prefill_build_kw,
        )
    elif after_bundle.phase == "prefill":
        prefill_build_kw = _PrefillEvaluationOptions(
            replay=replay, cache_dtype=after_kv,
            engram_host_offload=args.engram_offload,
            apply_target_envelope=cols["has_target_after"],
            target_synthesis=mode == MODE_MODELING,
            allow_unbound_formula=(mode == MODE_MODELING),
            **meta_a,
        )
        chunk_reqs = _colocated_prefill_requests(raw_after, step_a)
        if len(chunk_reqs) > 1:
            prefill_after_bundles = tuple(
                build_export_bundle(_evaluate_report_origin(raw_after, request=cr, **prefill_build_kw))
                for cr in chunk_reqs
            )
    check_active_deadline()
    summary, brief_dict, digest_md = _emit_report_artifacts(
        before_bundle=before_bundle, after_bundle=after_bundle, tuned_bundle=tuned_bundle,
        args=args, script_info=script_info, dep_mode=dep_mode,
    )
    return _assemble_report_receipt(
        args=args, before_bundle=before_bundle, after_bundle=after_bundle, summary=summary, brief_dict=brief_dict,
        digest_md=digest_md, mode=mode, resolved_stack_id=resolved_stack_id, dep_mode=dep_mode,
        prefill_bundles=prefill_after_bundles,
    )


def _quickstart_hardware_label(alias: str) -> str:
    resolved = resolve_ascend_sku(alias)
    if resolved is None:
        raise ModelingError(f"quickstart_unknown_hardware_alias:{alias}")
    return f"{resolved[0]} ({', '.join(ascend_sku_aliases(alias))})"


class _GoldenCommand(TypedDict):
    name: str
    cmd: str
    description: NotRequired[str]
    setup: NotRequired[list[str]]


def run_quickstart_command(args: argparse.Namespace) -> _WireRecord:
    """Return turnkey quickstart guide (Markdown by default, or ``--json``)."""
    options: _ReportArgs = args
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value
    prerequisites = (
        "Use an empty working directory with mindie on PATH. The examples use a POSIX shell "
        "and run in uncertified structural probe mode."
    )
    workflow = [
        "Inspect the execution receipt, resource bounds, and replayed opportunities.",
        "Compare the same workload under the proposed configuration before adopting a change.",
    ]
    report = (
        "mindie sim report --hardware a3 --deployment-mode colocated "
        f"--admission-mode {probe} "
        "--dp 1 --tp 1 --ep 1 --context 32 --output-tokens 4 --concurrency 1 --tpot-ms 100 "
        "--spec-tokens 0 --lang en --no-xlsx --no-trace"
    )
    model = "--model qwen3-0.6b"
    config = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
        "intermediate_size": 2048, "num_hidden_layers": 1, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 32768,
        "max_position_embeddings": 4096, "torch_dtype": "bfloat16", "tie_word_embeddings": True, "qkv_bias": False,
    }
    golden_commands: list[_GoldenCommand] = [
        {
            "name": "model_one_step",
            "description": "Compose one layer and replay up to two optimization candidates on that step.",
            "setup": [
                f"mindie sim compose {model} --hardware a3 --admission-mode {probe} --layers 1 "
                "--prompt-tokens 32 --output-tokens 4 --output case.json",
            ],
            "cmd": (
                f"mindie sim optimize case.json --admission-mode {probe} --phase decode "
                "--context 32 --max-trials 2 --force-local --output modeling.json"
            ),
        },
        {"name": "zero_config_modeling_report", "cmd": f"{report} {model} --out-dir ./out"},
        {
            "name": "strict_simulation_mode",
            "cmd": f"{report} {model} --mode simulation --compare-track shipping --target-track proposed --out-dir ./out/strict",
        },
        {
            "name": "audit_launch_script",
            "description": "Create a launch script for static inspection.",
            "setup": [
                "printf '%s\\n' 'vllm serve Qwen/Qwen3-0.6B --tensor-parallel-size 1 --max-model-len 4096' > ./serve.sh",
            ],
            "cmd": f"{report} --mode simulation --from-script ./serve.sh --out-dir ./out/launch",
        },
        {
            "name": "blind_box_hf_config",
            "description": "Write a small Hugging Face model configuration for a config-only evaluation.",
            "setup": [
                "mkdir -p ./my_hf_model",
                f"printf '%s\\n' {quote(json.dumps(config))} > ./my_hf_model/config.json",
            ],
            "cmd": f"{report} --mode simulation --model ./my_hf_model/config.json --out-dir ./out/config",
        },
    ]
    payload: _WireRecord = {
        "schema": "mindie-sim.quickstart/1",
        "golden_commands": plain_json_value(project_json(golden_commands)),
        "hardware_aliases": {
            alias: _quickstart_hardware_label(alias)
            for alias in ("a5", "a5-pod", "a3", "a2")
        },
        "quant_defaults_auto_va": {
            "quarot_priority": "Prefer *-QuaRot Eco-Tech checkpoints; use msmodelslim QuaRot for uncataloged models.",
            "a2_a3": "MoE -> w4a8 + c8(int8) KV; Dense -> w8a8 + c8 KV",
            "a5": "MoE -> mxfp8_mxfp4 + fp8 KV/Indexer; Dense -> mxfp8 + fp8 KV",
        },
        "prerequisites": prerequisites,
        "agent_2_pass_loop": workflow,
    }
    if not ("emit_json" in options and options.emit_json):
        lines = ["# MindIE-Sim quickstart", "", prerequisites, ""]
        for item in golden_commands:
            lines.extend((f"## {item['name'].replace('_', ' ').capitalize()}", ""))
            if "description" in item:
                lines.extend((item["description"], ""))
            lines.append("```bash")
            if "setup" in item:
                lines.extend(item["setup"])
            lines.extend((item["cmd"], "```", ""))
        lines.extend(("## Hardware aliases", ""))
        lines.extend(f"- {alias} — {_quickstart_hardware_label(alias)}" for alias in ("a5", "a5-pod", "a3", "a2"))
        lines.extend(("", "## Compare results", "", *workflow, ""))
        payload["_stdout_markdown"] = "\n".join(lines)
    return payload


__all__ = [
    "AGENT_BRIEF_SCHEMA", "REPORT_BOOLEAN_FLAGS", "REPORT_COMMANDS",
    "add_report_commands", "parse_script_for_report", "parse_token_shorthand",
    "resolve_auto_va_policy", "run_quickstart_command", "run_report_command",
]
