# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified CLI input resolution (``from_launch``, orthogonal flags, traces, arms).

[Role] Resolve CLI arguments into ``(SimulationSpec, CompositionReceipt)`` via
  the single zero-execution ``sim.spec.from_launch()`` or explicit orthogonal
  ``SimulationSpec`` construction, parse dynamic step requests, read observed
  ``kernel_details.csv`` / JSON traces into ``KernelTraceEntry`` sequences, and
  parse counterfactual ``--arm`` / ``--combine`` declarations.
[Invariants] Zero subprocess execution or shell eval; every bad argument or
  retired field name raises structured ``SimDiagnosticError`` with fix guidance;
  every ``except OSError`` is preceded by ``except TimeoutError: raise``.
[Timeouts & Locks] Bounded local file reads only; no locks or network access.
[Side-Effect Policy] Strictly read-only over input files.
"""
from __future__ import annotations

import csv
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TextIO

from mindie_agent.sim.agent import StepPrediction, intervene
from mindie_agent.sim.agent.intervene import InterventionSpec
from mindie_agent.sim.explain import KernelTraceEntry
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    decode_json_object,
    parse_json,
    plain_json_object,
    plain_json_value,
    wire_mapping,
)
from mindie_agent.sim.spec import (
    UNSET,
    CompositionReceipt,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
    from_launch,
)
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.override_codec import (
    apply_spec_overrides,
    parse_graph_mode,
    parse_hccl_mode,
    parse_moe_comm,
    parse_role,
    parse_spec_method,
    parse_task_queue_level,
)
from mindie_agent.sim.spec.overrides import Maybe, is_set, resolve_or
from mindie_agent.sim.spec.receipt import ResolvedFieldEntry
from mindie_agent.sim.spec.validation import AdmissionTier

from .parser import CliAdmissionTier, SimCliArgs, StepPhase

_DEFAULT_CLI_SKU: Final[str] = "Ascend910_9362"
_MAX_INPUT_BYTES: Final[int] = 16 * 1024 * 1024
_NS_PER_US: Final[int] = 1_000
_INT_RE: Final[re.Pattern[str]] = re.compile(r"^[+-]?\d+$")
_FLOAT_RE: Final[re.Pattern[str]] = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


class CliUsageError(ValueError):
    """Raised when a CLI JSON or file input cannot be parsed."""


def load_cli_json(path: str | Path) -> JsonValue:
    """Load one bounded JSON document and normalize it into ``JsonValue``."""
    target = Path(path).expanduser()
    try:
        raw = target.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        raise CliUsageError(f"Cannot read JSON file {target}: {exc}") from exc
    if len(raw) > _MAX_INPUT_BYTES:
        raise CliUsageError(f"JSON file exceeds {_MAX_INPUT_BYTES} byte limit: {target}")
    try:
        decoded = parse_json(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CliUsageError(f"Invalid JSON in {target}: {exc}") from exc
    return decoded


def _read_launch_source(from_script: str) -> str | dict[str, PlainJsonValue]:
    if from_script == "-":
        stdin_stream: TextIO = sys.stdin
        text = stdin_stream.read(_MAX_INPUT_BYTES + 1)
        if len(text.encode("utf-8")) > _MAX_INPUT_BYTES:
            raise invalid_value_error(
                "from_script",
                "-",
                reason=f"Stdin launch input exceeds {_MAX_INPUT_BYTES} bytes.",
                suggested_fix="Trim the launch script or pass a concise serve.sh file.",
                code="SIM_CLI_LAUNCH_TOO_LARGE",
            )
        return text

    path = Path(from_script).expanduser()
    try:
        raw_bytes = path.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        raise invalid_value_error(
            "from_script",
            from_script,
            reason=f"Cannot read launch script {path}: {exc}",
            suggested_fix="Provide an existing serve.sh or launch JSON file path.",
            code="SIM_CLI_LAUNCH_UNREADABLE",
        ) from exc
    if len(raw_bytes) > _MAX_INPUT_BYTES:
        raise invalid_value_error(
            "from_script",
            from_script,
            reason=f"Launch script exceeds {_MAX_INPUT_BYTES} byte limit.",
            suggested_fix="Supply a launch file smaller than 16 MiB.",
            code="SIM_CLI_LAUNCH_TOO_LARGE",
        )
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise invalid_value_error(
            "from_script",
            from_script,
            reason="Launch script is not valid UTF-8.",
            suggested_fix="Save the launch script as UTF-8 text.",
            code="SIM_CLI_LAUNCH_ENCODING",
        ) from exc
    if path.suffix.lower() == ".json":
        try:
            return plain_json_object(decode_json_object(content))
        except ValueError as exc:
            raise invalid_value_error(
                "from_script",
                from_script,
                reason=f"Invalid launch JSON: {exc}",
                suggested_fix="Fix JSON syntax in the launch declaration.",
                code="SIM_CLI_LAUNCH_JSON_INVALID",
            ) from exc
    return content


def _parse_scalar_token(raw: str) -> PlainJsonValue:
    text = raw.strip()
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if text and (text.startswith(("{", "[", '"')) or text == "null"):
        try:
            return plain_json_value(parse_json(text))
        except ValueError:
            return text
    if _INT_RE.fullmatch(text) is not None:
        return int(text)
    if _FLOAT_RE.fullmatch(text) is not None:
        return float(text)
    return text


def _collect_override_map(args: SimCliArgs) -> dict[str, PlainJsonValue]:
    out: dict[str, PlainJsonValue] = {}
    if args.model is not None and args.from_script is not None:
        out["model"] = args.model
    parallel_pairs: tuple[tuple[str, PlainJsonValue], ...] = (
        ("parallel.tp", args.tp),
        ("parallel.dp", args.dp),
        ("parallel.ep", args.ep),
        ("parallel.pp", args.pp),
        ("parallel.pcp", args.pcp),
        ("parallel.dcp", args.dcp),
        ("parallel.sp", args.sp),
        ("parallel.shared_expert_dp", args.shared_expert_dp),
    )
    env_pairs: tuple[tuple[str, PlainJsonValue], ...] = (
        ("env.stack", args.stack),
        ("env.stack_pin", args.stack_pin),
        ("env.cann_version", args.cann_version),
        ("env.hccl_op_expansion_mode", args.hccl_op_expansion_mode),
        ("env.task_queue_level", args.task_queue_level),
    )
    opt_pairs: tuple[tuple[str, PlainJsonValue], ...] = (
        ("opt.quant", args.quant),
        ("opt.kv_cache_dtype", args.kv_cache_dtype),
        ("opt.indexer_kv_dtype", args.indexer_kv_dtype),
        ("opt.graph_capture", args.graph_capture),
        ("opt.torch_compile", args.torch_compile),
        ("opt.npugraph_ex", args.npugraph_ex),
        ("opt.flashcomm1", args.flashcomm1),
        ("opt.fused_mc2", args.fused_mc2),
        ("opt.prefill_mc2", args.prefill_mc2),
        ("opt.force_eplb", args.force_eplb),
        ("opt.mlapo", args.mlapo),
        ("opt.multistream_shared_expert", args.multistream_shared_expert),
        ("opt.moe_comm_mode", args.moe_comm_mode),
    )
    spec_wl_pairs: tuple[tuple[str, PlainJsonValue], ...] = (
        ("speculation.method", args.spec_method),
        ("speculation.draft_model", args.draft_model),
        ("speculation.proposal_tokens", args.proposal_tokens),
        ("speculation.acceptance_length", args.acceptance_length),
        ("speculation.recover_ssm", args.recover_ssm),
        ("workload.prompt_tokens", args.prompt_tokens),
        ("workload.output_tokens", args.output_tokens),
        ("workload.concurrency", args.concurrency),
        ("workload.prefix_tokens", args.prefix_tokens),
        ("workload.block_size", args.block_size),
        ("workload.max_model_len", args.max_model_len),
        ("workload.max_num_seqs", args.max_num_seqs),
        ("workload.max_num_batched_tokens", args.max_num_batched_tokens),
        ("workload.role", args.role),
        ("workload.ttft_slo_ms", args.ttft_slo_ms),
        ("workload.tpot_slo_ms", args.tpot_slo_ms),
        ("expert.layers", args.layers),
        ("expert.n_routed_experts", args.n_routed_experts),
        ("expert.num_experts_per_tok", args.num_experts_per_tok),
    )
    for key, val in (*parallel_pairs, *env_pairs, *opt_pairs, *spec_wl_pairs):
        if val is not None:
            out[key] = val
    for raw in args.overrides:
        if "=" not in raw:
            raise invalid_value_error(
                "override",
                raw,
                reason="Override must use KEY=VALUE syntax.",
                suggested_fix="Pass --override opt.fused_mc2=2 or --override parallel.tp=4.",
                code="SIM_CLI_INVALID_OVERRIDE",
            )
        k, v = raw.split("=", 1)
        key = k.strip()
        if not key:
            raise invalid_value_error(
                "override",
                raw,
                reason="Override key cannot be empty.",
                suggested_fix="Pass a canonical dotted key such as opt.quant=w8a8.",
                code="SIM_CLI_INVALID_OVERRIDE",
            )
        out[key] = _parse_scalar_token(v)
    return out


def _resolve_tier(args: SimCliArgs, overrides: Mapping[str, PlainJsonValue]) -> AdmissionTier:
    if args.admission_tier is not None:
        return args.admission_tier.value
    has_expert_mutation = (
        args.layers is not None
        or args.n_routed_experts is not None
        or args.num_experts_per_tok is not None
        or any(k.startswith("expert.") for k in overrides)
    )
    return CliAdmissionTier.HYPOTHESIS.value if has_expert_mutation else CliAdmissionTier.STRUCTURAL.value


def _maybe_int(value: int | None) -> Maybe[int]:
    return UNSET if value is None else value


def _maybe_float(value: float | None) -> Maybe[float]:
    return UNSET if value is None else value


def _maybe_str(value: str | None) -> Maybe[str]:
    return UNSET if value is None else value


def _maybe_bool(value: bool | None) -> Maybe[bool]:
    return UNSET if value is None else value


def build_spec_and_receipt(args: SimCliArgs) -> tuple[SimulationSpec, CompositionReceipt]:
    """Build ``(SimulationSpec, CompositionReceipt)`` from ``--from-script`` or explicit flags."""
    overrides = _collect_override_map(args)
    tier = _resolve_tier(args, overrides)

    if args.from_script is not None:
        source = _read_launch_source(args.from_script)
        hw_arg: HardwareTarget | str | Maybe[str] = UNSET
        if args.hardware is not None:
            if args.num_devices is not None or args.ranks_per_node is not None or args.topology_preset is not None or args.superpod_size is not None:
                tp = args.tp or 1
                dp = args.dp or 1
                pp = args.pp or 1
                pcp = args.pcp or 1
                hw_arg = HardwareTarget(
                    sku=args.hardware,
                    num_devices=args.num_devices if args.num_devices is not None else max(1, tp * dp * pp * pcp),
                    ranks_per_node=_maybe_int(args.ranks_per_node),
                    topology_preset=_maybe_str(args.topology_preset),
                    superpod_size=_maybe_int(args.superpod_size),
                )
            else:
                hw_arg = args.hardware
        if is_set(hw_arg):
            return from_launch(
                source,
                hardware=hw_arg,
                overrides=overrides if overrides else UNSET,
                admission_tier=tier,
            )
        return from_launch(
            source,
            overrides=overrides if overrides else UNSET,
            admission_tier=tier,
        )

    if not args.model:
        raise invalid_value_error(
            "model",
            args.model,
            reason="No target model or launch script was provided.",
            suggested_fix="Supply --from-script <serve.sh> or --model <id|hf_dir> --hardware <sku>.",
            code="SIM_CLI_MISSING_SPEC",
        )

    sku = args.hardware or _DEFAULT_CLI_SKU
    tp = args.tp if args.tp is not None else 1
    dp = args.dp if args.dp is not None else 1
    pp = args.pp if args.pp is not None else 1
    pcp = args.pcp if args.pcp is not None else 1
    world = args.num_devices if args.num_devices is not None else max(1, tp * dp * pp * pcp)
    hardware = HardwareTarget(
        sku=sku,
        num_devices=world,
        ranks_per_node=_maybe_int(args.ranks_per_node),
        topology_preset=_maybe_str(args.topology_preset),
        superpod_size=_maybe_int(args.superpod_size),
    )
    parallel = ParallelSpec(
        tp=_maybe_int(args.tp),
        dp=_maybe_int(args.dp),
        ep=_maybe_int(args.ep),
        pp=_maybe_int(args.pp),
        pcp=_maybe_int(args.pcp),
        dcp=_maybe_int(args.dcp),
        sp=_maybe_bool(args.sp),
        shared_expert_dp=_maybe_bool(args.shared_expert_dp),
    )
    env = RuntimeEnv(
        stack=_maybe_str(args.stack),
        stack_pin=_maybe_str(args.stack_pin),
        cann_version=_maybe_str(args.cann_version),
        hccl_op_expansion_mode=(
            parse_hccl_mode(args.hccl_op_expansion_mode, "env.hccl_op_expansion_mode")
            if args.hccl_op_expansion_mode is not None
            else UNSET
        ),
        task_queue_level=(
            parse_task_queue_level(args.task_queue_level, "env.task_queue_level")
            if args.task_queue_level is not None
            else UNSET
        ),
    )
    opt = OptimizationSpec(
        quant=_maybe_str(args.quant),
        kv_cache_dtype=_maybe_str(args.kv_cache_dtype),
        indexer_kv_dtype=_maybe_str(args.indexer_kv_dtype),
        graph_capture=(
            parse_graph_mode(args.graph_capture, "opt.graph_capture")
            if args.graph_capture is not None
            else UNSET
        ),
        torch_compile=_maybe_bool(args.torch_compile),
        npugraph_ex=_maybe_bool(args.npugraph_ex),
        flashcomm1=_maybe_bool(args.flashcomm1),
        fused_mc2=_maybe_int(args.fused_mc2),
        prefill_mc2=_maybe_bool(args.prefill_mc2),
        force_eplb=_maybe_bool(args.force_eplb),
        mlapo=_maybe_bool(args.mlapo),
        multistream_shared_expert=_maybe_bool(args.multistream_shared_expert),
        moe_comm_mode=(
            parse_moe_comm(args.moe_comm_mode, "opt.moe_comm_mode")
            if args.moe_comm_mode is not None
            else UNSET
        ),
    )
    speculation = SpeculationSpec(
        method=(
            parse_spec_method(args.spec_method, "speculation.method")
            if args.spec_method is not None
            else UNSET
        ),
        draft_model=_maybe_str(args.draft_model),
        proposal_tokens=_maybe_int(args.proposal_tokens),
        acceptance_length=_maybe_float(args.acceptance_length),
        recover_ssm=_maybe_bool(args.recover_ssm),
    )
    workload = WorkloadSpec(
        prompt_tokens=_maybe_int(args.prompt_tokens),
        output_tokens=_maybe_int(args.output_tokens),
        concurrency=_maybe_int(args.concurrency),
        prefix_tokens=_maybe_int(args.prefix_tokens),
        # The homogeneous service workload supplies a single cached prefix.
        # An explicit workload.prefix_cache override still takes precedence.
        prefix_cache=True if args.service_workload and args.prefix_tokens else UNSET,
        block_size=_maybe_int(args.block_size),
        max_model_len=_maybe_int(args.max_model_len),
        max_num_seqs=_maybe_int(args.max_num_seqs),
        max_num_batched_tokens=_maybe_int(args.max_num_batched_tokens),
        role=parse_role(args.role, "workload.role") if args.role is not None else UNSET,
        ttft_slo_ms=_maybe_float(args.ttft_slo_ms),
        tpot_slo_ms=_maybe_float(args.tpot_slo_ms),
    )
    expert = ExpertOverrides(
        layers=_maybe_int(args.layers),
        n_routed_experts=_maybe_int(args.n_routed_experts),
        num_experts_per_tok=_maybe_int(args.num_experts_per_tok),
    )
    spec = SimulationSpec(
        model=args.model,
        hardware=hardware,
        parallel=parallel,
        env=env,
        opt=opt,
        speculation=speculation,
        workload=workload,
        expert=expert,
        admission_tier=tier,
    )
    resolved: list[ResolvedFieldEntry] = [
        ResolvedFieldEntry("model", args.model, "explicit_caller", source_ref="--model"),
        ResolvedFieldEntry(
            "hardware.sku",
            sku,
            "explicit_caller" if args.hardware is not None else "default",
            source_ref="--hardware" if args.hardware is not None else "cli_default",
        ),
    ]
    raw_overrides = {
        raw.split("=", 1)[0].strip(): _parse_scalar_token(raw.split("=", 1)[1])
        for raw in args.overrides
    }
    if raw_overrides:
        spec = apply_spec_overrides(spec, raw_overrides, resolved)
    receipt = CompositionReceipt(
        resolved_fields=tuple(resolved),
        normalizations=(),
        unconsumed_flags=(),
        spec_digest=spec.spec_digest,
        admission_tier=spec.admission_tier,
    )
    return spec, receipt


def build_step_request(args: SimCliArgs, spec: SimulationSpec) -> StepWorkloadRequest:
    """Build a typed dynamic step workload request from CLI flags and spec defaults."""
    bs = args.bs if args.bs is not None else resolve_or(spec.workload.concurrency, 1)
    ctx = args.ctx if args.ctx is not None else resolve_or(spec.workload.prompt_tokens, 1024)
    if args.phase is StepPhase.PREFILL:
        prompt_len = args.prompt_len if args.prompt_len is not None else ctx
        prefix_len = args.prefix_len if args.prefix_len is not None else resolve_or(spec.workload.prefix_tokens, 0)
        return PrefillRequest(bs=bs, prompt_len=prompt_len, prefix_len=prefix_len)
    if args.phase is StepPhase.VERIFY:
        draft = args.draft_tokens if args.draft_tokens is not None else resolve_or(spec.speculation.proposal_tokens, 1)
        return VerifyRequest(bs=bs, ctx=ctx, proposal_tokens=max(1, draft))
    if args.phase is StepPhase.DENOISE:
        steps = args.denoise_steps if args.denoise_steps is not None else 1
        return DenoiseRequest(bs=bs, latent_tokens=max(1, ctx), total_steps=max(1, steps))
    return DecodeRequest(bs=bs, ctx=ctx)


def _parse_shape_list(raw: str) -> tuple[tuple[int, ...], ...]:
    cleaned = raw.strip().strip('"')
    if not cleaned:
        return ()
    shapes: list[tuple[int, ...]] = []
    for part in cleaned.split(";"):
        dims: list[int] = []
        for tok in part.strip().split(","):
            item = tok.strip()
            if item.isdigit():
                dims.append(int(item))
        if dims:
            shapes.append(tuple(dims))
    return tuple(shapes)


def _parse_dtype_list(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().strip('"')
    if not cleaned:
        return ()
    return tuple(tok.strip() for tok in cleaned.split(";") if tok.strip())


def _trace_counter(record: JsonObject, name: str) -> int | None:
    if name in record and type(value := record[name]) is int and value >= 0:
        return value
    return None


def load_trace_kernels(path: str | Path) -> tuple[KernelTraceEntry, ...]:
    """Read observed kernels from ``kernel_details.csv`` or a JSON trace file."""
    target = Path(path).expanduser()
    try:
        raw = target.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        raise invalid_value_error(
            "trace",
            str(path),
            reason=f"Cannot read trace file {target}: {exc}",
            suggested_fix="Provide a readable kernel_details.csv or JSON kernel trace path.",
            code="SIM_CLI_TRACE_UNREADABLE",
        ) from exc
    if len(raw) > _MAX_INPUT_BYTES:
        raise invalid_value_error(
            "trace",
            str(path),
            reason=f"Trace file exceeds {_MAX_INPUT_BYTES} byte limit.",
            suggested_fix="Slice the trace to one steady step before reconciling.",
            code="SIM_CLI_TRACE_TOO_LARGE",
        )
    text = raw.decode("utf-8-sig", errors="replace")
    if target.suffix.lower() == ".json":
        try:
            doc = parse_json(text)
        except ValueError as exc:
            raise invalid_value_error(
                "trace",
                str(path),
                reason=f"Malformed JSON trace: {exc}",
                suggested_fix="Supply valid JSON array/object or a kernel_details.csv file.",
                code="SIM_CLI_TRACE_INVALID",
            ) from exc
        try:
            if isinstance(doc, list):
                rows = doc
            else:
                record = wire_mapping(doc, "trace_expected_object")
                if "kernels" not in record or not isinstance(items := record["kernels"], list):
                    raise ValueError("trace_missing_kernels")
                rows = items
        except ValueError as exc:
            raise invalid_value_error(
                "trace",
                str(path),
                reason="JSON trace must be a list of kernel records or {'kernels': [...]}.",
                suggested_fix="Provide [{'symbol': '...', 'stream_id': 0}, ...] or kernel_details.csv.",
                code="SIM_CLI_TRACE_INVALID",
            ) from exc
        entries: list[KernelTraceEntry] = []
        for idx, kernel in enumerate(rows):
            item = wire_mapping(kernel, f"invalid_kernel_record:{idx}")
            sym = next((
                val.strip() for key in ("symbol", "name", "Type", "Name")
                if key in item and isinstance(val := item[key], str) and val.strip()
            ), "")
            if not sym:
                continue
            kid = str(item["kernel_id"]) if "kernel_id" in item and item["kernel_id"] else f"obs:{idx}"
            stream_id = _trace_counter(item, "stream_id") or 0
            json_dur_ns = _trace_counter(item, "duration_ns")
            sig = str(item["signature"]) if "signature" in item and item["signature"] else ""
            entries.append(KernelTraceEntry(kernel_id=kid, symbol=sym, stream_id=stream_id, signature=sig, duration_ns=json_dur_ns))
        return tuple(entries)

    csv_rows = list(csv.reader(text.splitlines()))
    if not csv_rows:
        return ()
    header = [col.strip() for col in csv_rows[0]]
    col_idx: dict[str, int] = {name: i for i, name in enumerate(header)}

    def _cell(row_vals: list[str], *names: str) -> str:
        for name in names:
            pos = col_idx.get(name)
            if pos is not None and pos < len(row_vals):
                val = row_vals[pos].strip()
                if val:
                    return val
        return ""

    csv_entries: list[KernelTraceEntry] = []
    for idx, row_vals in enumerate(csv_rows[1:]):
        sym = _cell(row_vals, "Type", "Name", "symbol")
        if not sym:
            continue
        stream_str = _cell(row_vals, "Stream Id", "Stream ID", "stream_id") or "0"
        stream_id = int(stream_str) if stream_str.isdigit() else 0
        dur_str = _cell(row_vals, "Duration(us)", "duration_us")
        csv_dur_ns: int | None = None
        if dur_str and (_INT_RE.fullmatch(dur_str) is not None or _FLOAT_RE.fullmatch(dur_str) is not None):
            dur_val = float(dur_str)
            if dur_val >= 0.0:
                csv_dur_ns = round(dur_val * _NS_PER_US)
        in_shapes = _parse_shape_list(_cell(row_vals, "Input Shapes"))
        out_shapes = _parse_shape_list(_cell(row_vals, "Output Shapes"))
        dtypes = _parse_dtype_list(_cell(row_vals, "Input Data Types", "Input Dtypes"))
        csv_entries.append(
            KernelTraceEntry(
                kernel_id=f"obs:{idx}",
                symbol=sym,
                stream_id=stream_id,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                dtypes=dtypes,
                duration_ns=csv_dur_ns,
            )
        )
    return tuple(csv_entries)


def expected_kernels_from_prediction(prediction: StepPrediction) -> tuple[KernelTraceEntry, ...]:
    """Project a ``StepPrediction``'s rank-0 physical kernels into ``KernelTraceEntry`` records."""
    plan = prediction.physical_plan
    if plan is None:
        return ()
    eval_dur: dict[tuple[int, int, int, str], int] = {}
    if prediction.evaluated_origin is not None:
        for kr in prediction.evaluated_origin.kernels:
            dur = kr.duration_ns if kr.duration_ns > 0 else round(kr.duration_us * _NS_PER_US)
            eval_dur[kr.occurrence_key] = dur
    entries: list[KernelTraceEntry] = []
    for _, rank_ops in plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
            sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
            logical_id = op.source_logical_ids[0] if op.source_logical_ids else ""
            entries.append(
                KernelTraceEntry(
                    kernel_id=kid,
                    symbol=sym,
                    stream_id=op.stream_id,
                    duration_ns=eval_dur.get(occ),
                    logical_op_id=logical_id,
                )
            )
        break
    return tuple(entries)


def parse_arm_spec(raw: str) -> InterventionSpec:
    """Parse ``arm_id:field=value[,field2=value2]`` into a Level-1 config ``InterventionSpec``."""
    if ":" not in raw:
        raise invalid_value_error(
            "arm",
            raw,
            reason="Counterfactual arm must use 'arm_id:field=value[,field2=value2]' format.",
            suggested_fix="Pass e.g. --arm mc2_2:opt.fused_mc2=2.",
            code="SIM_CLI_INVALID_ARM",
        )
    arm_id, body = raw.split(":", 1)
    name = arm_id.strip()
    if not name or not body.strip():
        raise invalid_value_error(
            "arm",
            raw,
            reason="Counterfactual arm requires a non-empty name and at least one field=value pair.",
            suggested_fix="Pass e.g. --arm eager:opt.graph_capture=eager.",
            code="SIM_CLI_INVALID_ARM",
        )
    changes: dict[str, PlainJsonValue] = {}
    for pair in body.split(","):
        item = pair.strip()
        if not item:
            continue
        if "=" not in item:
            raise invalid_value_error(
                "arm",
                raw,
                reason=f"Arm clause {item!r} is missing '='.",
                suggested_fix="Use key=value pairs separated by commas.",
                code="SIM_CLI_INVALID_ARM",
            )
        key, val = item.split("=", 1)
        changes[key.strip()] = _parse_scalar_token(val)
    if not changes:
        raise invalid_value_error(
            "arm",
            raw,
            reason="Counterfactual arm defines no changes.",
            suggested_fix="Specify at least one field=value change.",
            code="SIM_CLI_INVALID_ARM",
        )
    return intervene.config(name, changes)


def parse_interventions(args: SimCliArgs) -> tuple[InterventionSpec, ...]:
    """Assemble counterfactual arms and combined hypotheses from CLI flags or JSON file."""
    arm_list: list[InterventionSpec] = []
    by_id: dict[str, InterventionSpec] = {}
    if args.interventions is not None:
        loaded = load_cli_json(args.interventions)
        if not isinstance(loaded, list):
            raise invalid_value_error(
                "interventions",
                args.interventions,
                reason="Interventions JSON must be a list of arm objects.",
                suggested_fix='Provide [{"arm_id": "a", "changes": {"opt.fused_mc2": 2}}].',
                code="SIM_CLI_INVALID_INTERVENTIONS",
            )
        for raw in loaded:
            try:
                item = wire_mapping(raw, "invalid_intervention")
                if "arm_id" not in item or not isinstance(label := item["arm_id"], str) or not label.strip():
                    raise ValueError("invalid_arm_id")
                aid = label.strip()
                if "changes" not in item:
                    raise ValueError("missing_intervention_changes")
                raw_changes = wire_mapping(item["changes"], "invalid_intervention_changes")
            except ValueError as exc:
                raise invalid_value_error(
                    "interventions",
                    raw,
                    reason="Each intervention entry requires 'arm_id' and 'changes' mapping.",
                    suggested_fix='Example: {"arm_id": "mc2_2", "changes": {"opt.fused_mc2": 2}}.',
                    code="SIM_CLI_INVALID_INTERVENTIONS",
                ) from exc
            spec_arm = intervene.config(aid, plain_json_object(raw_changes))
            arm_list.append(spec_arm)
            by_id[aid] = spec_arm
    for raw_arm in args.arms:
        arm = parse_arm_spec(raw_arm)
        arm_list.append(arm)
        by_id[arm.arm_id] = arm
    for raw_combo in args.combines:
        if ":" not in raw_combo:
            raise invalid_value_error(
                "combine",
                raw_combo,
                reason="Combined arm must use 'name:arm1+arm2' format.",
                suggested_fix="Pass e.g. --combine both:arm1+arm2.",
                code="SIM_CLI_INVALID_COMBINE",
            )
        cname, members_raw = raw_combo.split(":", 1)
        member_ids = [tok.strip() for tok in members_raw.split("+") if tok.strip()]
        missing = [mid for mid in member_ids if mid not in by_id]
        if missing:
            raise invalid_value_error(
                "combine",
                raw_combo,
                reason=f"Unknown arm(s) in combine: {', '.join(missing)}.",
                suggested_fix="Declare each constituent arm via --arm before referencing it in --combine.",
                code="SIM_CLI_INVALID_COMBINE",
            )
        combo = intervene.combine(cname.strip(), [by_id[mid] for mid in member_ids])
        arm_list.append(combo)
        by_id[combo.arm_id] = combo
    if not arm_list:
        raise invalid_value_error(
            "arm",
            None,
            reason="No counterfactual arms provided for compare.",
            suggested_fix="Pass one or more --arm name:field=value flags or --interventions <file.json>.",
            code="SIM_CLI_MISSING_ARMS",
        )
    return tuple(arm_list)


def parse_csv_tokens(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated grid argument into stripped non-empty tokens."""
    if raw is None:
        return ()
    return tuple(tok.strip() for tok in raw.split(",") if tok.strip())


def parse_int_grid(raw: str | None, field_name: str) -> tuple[int, ...]:
    """Parse a comma-separated positive integer grid."""
    tokens = parse_csv_tokens(raw)
    values: list[int] = []
    for tok in tokens:
        if not tok.isdigit() or int(tok) < 1:
            raise invalid_value_error(
                field_name,
                raw,
                reason=f"Grid entry {tok!r} must be a positive integer.",
                suggested_fix=f"Pass comma-separated positive integers for --{field_name.replace('_', '-')}.",
                code="SIM_CLI_INVALID_GRID",
            )
        values.append(int(tok))
    return tuple(values)


def parse_override_grids(
    raw_grids: Sequence[str],
) -> tuple[tuple[str, tuple[PlainJsonValue, ...]], ...]:
    """Parse repeatable ``KEY=V1,V2,...`` canonical override grids for ``sim sweep``."""
    parsed: list[tuple[str, tuple[PlainJsonValue, ...]]] = []
    for raw in raw_grids:
        if "=" not in raw:
            raise invalid_value_error(
                "override_grid",
                raw,
                reason="Override grid entry must use 'KEY=V1,V2,...' format.",
                suggested_fix="Pass e.g. --override-grid opt.engram_cpu_offload=false,true.",
                code="SIM_CLI_INVALID_GRID",
            )
        key_raw, values_raw = raw.split("=", 1)
        key = key_raw.strip()
        tokens = parse_csv_tokens(values_raw)
        if not key or not tokens:
            raise invalid_value_error(
                "override_grid",
                raw,
                reason="Override grid requires a non-empty dotted key and at least one comma-separated value.",
                suggested_fix="Pass e.g. --override-grid opt.engram_cpu_offload=false,true.",
                code="SIM_CLI_INVALID_GRID",
            )
        parsed.append((key, tuple(_parse_scalar_token(tok) for tok in tokens)))
    return tuple(parsed)


__all__ = [
    "CliUsageError",
    "build_spec_and_receipt",
    "build_step_request",
    "expected_kernels_from_prediction",
    "load_cli_json",
    "load_trace_kernels",
    "parse_arm_spec",
    "parse_csv_tokens",
    "parse_int_grid",
    "parse_interventions",
    "parse_override_grids",
]
