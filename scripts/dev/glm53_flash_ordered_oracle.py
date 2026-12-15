# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Evaluate each sealed GLM-5.3-Flash U133 occurrence trace once against the native simulator."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import statistics
import sys
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    StackReleasePin,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.agent import StepPrediction, predict
from mindie_agent.sim.hub.hardware_env import decode_hccl_expansion_mode
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.scenario import DEFAULT_GPU_MEMORY_UTILIZATION
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import decode_json_object, plain_json_object
from mindie_agent.sim.spec import (
    CompositionReceipt,
    DecodeRequest,
    GraphCaptureMode,
    SimDiagnosticError,
    SimulationSpec,
    from_launch,
    is_set,
    resolve_or,
)
from mindie_agent.sim.spec.launch_flags import parse_launch_hccl_mode
from mindie_agent.sim.spec.override_codec import parse_graph_mode
from scripts.dev.audit_stage_e_launch_parity import (
    Launch,
    LaunchComparison,
    StructuralMetricsV2,
    aggregate_metrics_v2,
    compare_launches,
    compare_launches_v2,
    observed_launch,
    plan_launches,
    reject_prediction_overrides,
)

_ORACLE = Path(os.environ.get("MINDIE_GLM53_ORACLE") or "glm53_oracle/glm53_flash_u133_ordered_silicon.json.gz")
_MODEL = "glm-5.3-flash"
_TIERS = {"TS": 90, "STR": 66, "NGP": 3}
_GROUPS = ("A3-W8A8-BF16KV", "A3-W8A8-C8KV", "A5-MXFP8-BF16KV", "A5-MXFP8-C8KV", "A5-MXFP8-MEGAMOE")
_TRACKS = ("RC1", "NIGHTLY")
_DRAFT_PREFIXES = ("draft", "mtp", "dflash", "eagle", "dspark")
_OPTIONS = dict[str, JsonValue]


class SiliconRow(TypedDict):
    ord: int
    stream: str
    type: str
    dur_us: float
    in_shapes: str
    in_dtypes: str
    out_shapes: str
    out_dtypes: str
    acc: NotRequired[str]
    in_formats: NotRequired[str]
    out_formats: NotRequired[str]
    model_id: NotRequired[str]
    op_state: NotRequired[str]
    block_num: NotRequired[int | None]
    mix_block_num: NotRequired[int | None]
    concurrent_other_stream: NotRequired[bool | None]
    overlap_ord_span: NotRequired[list[int] | None]


class Trace(TypedDict, total=False):
    status: str
    csv_file: str
    step_row_range: list[int]
    step_wall_us: float
    active_span_us: float
    target_span_us: float
    dev_sum_us: float
    target_dev_sum_us: float
    target_row_end: int
    draft_substeps_in_step: int
    occurrences: list[SiliconRow]
    rank: int


class Entry(TypedDict, total=False):
    tier: Literal["TS", "STR", "NGP"]
    pool_entry_id: str
    case_id: str
    hw_sku: str | None
    image_track: str
    vllm_ascend_git_sha: str | None
    model_key: str | None
    quant_requested: str | None
    effective_quant_verified: str | None
    kv_dtype_requested: str | None
    parallel_strategy: str | None
    verified_layer_count: int | None
    effective_bs_alert: _OPTIONS | None
    effective_bs_per_dp: int | None
    capture_meta: _OPTIONS | None
    receipt_timing: _OPTIONS | None
    coupling_id: str | None
    trace: Trace


class Timing(TypedDict):
    quant_group: str
    release_track: str
    is_mtp: bool
    is_pp: bool
    sim_fwd_ms: float | None
    sim_total_step_ms: float | None
    obs_fwd_ms: float | None
    obs_fwd_rank0_ms: float | None
    obs_fwd_max_rank_ms: float | None
    obs_target_span_ms: float | None
    obs_step_wall_ms: float
    dev_sum_ms: float
    target_dev_sum_ms: float
    fwd_signed_pct: float | None
    fwd_ape_pct: float | None
    step_signed_pct: float | None
    step_ape_pct: float | None
    target_signed_pct: float | None
    target_ape_pct: float | None


class Record(TypedDict, total=False):
    pool_entry_id: str
    case_id: str
    model_key: str
    tier: str
    hw_sku: str
    image_track: str
    release_track: str
    vllm_ascend_git_sha: str | None
    stack_pin: str
    cann_version: str
    status: str
    passed: bool
    is_mtp: bool
    coupling_id: str | None
    expected_error: str
    exception_type: str
    exception: str
    options: _OPTIONS
    effective_bs_per_dp: int
    effective_bs_source: str
    decode_context: int
    timing: Timing
    rank: int
    rank_source: str
    num_silicon_launches: int
    matched_symbols: int
    symbol_lcs: int
    missing_symbols: dict[str, int]
    unexpected_symbols: dict[str, int]
    comparison: LaunchComparison
    structural_v2: StructuralMetricsV2
    target_comparison: LaunchComparison
    target_structural_v2: StructuralMetricsV2
    target_symbol_lcs: int
    target_matched_symbols: int
    hccl_op_expansion_mode: str
    hccl_op_expansion_origin: str
    hccl_op_expansion_forced_only: bool
    hccl_op_expansion_source: str


def _record(value: object) -> _OPTIONS:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, received {type(value).__name__}")
    return value


def _integer(value: object, field: str) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError(f"{field}: expected an integer, received {value!r}")


def _int_option(key: str, *values: object) -> int:
    return _integer(next(value for value in values if value is not None), key)


def _stack(entry: Entry, meta: _OPTIONS) -> tuple[StackReleasePin, Literal["RC1", "NIGHTLY"]]:
    track, sku_group = entry["image_track"].rsplit("_", 1)
    if sku_group not in {"a3", "a5"}:
        raise ValueError(f"unknown image track: {entry['image_track']}")
    match track:
        case "track_a_v0340rc1":
            pin: StackReleasePin = StackReleasePin.ASCEND_V0340RC1
            label: Literal["RC1", "NIGHTLY"] = "RC1"
        case "track_b_nightly_main":
            pin = StackReleasePin.ASCEND_NIGHTLY
            label = "NIGHTLY"
        case _:
            raise ValueError(f"unknown image track: {entry['image_track']}")
    revision = pin.value.partition("@")[2]
    sha = entry["vllm_ascend_git_sha"]
    valid_sha = (
        entry["tier"] == "NGP"
        if sha is None
        else (re.fullmatch(r"[0-9a-f]{40}", sha) is not None and sha.startswith(revision))
    )
    if not valid_sha or meta.get("vllm_ascend_git_sha") not in {None, sha}:
        raise ValueError(f"vllm_ascend_git_sha {sha!r} conflicts with {pin.value}")
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    if meta.get("cann_version") not in {None, cann}:
        raise ValueError(f"capture CANN version conflicts with {pin.value}: {meta['cann_version']!r}")
    return pin, label


def _explicit_hccl_expansion(meta: Mapping[str, object], sku: str) -> tuple[str, bool, str] | None:
    """Extract explicit HCCL_OP_EXPANSION_MODE / HcclCommConfig.hcclOpExpansionMode provenance."""
    arch = "A5" if "950" in sku else ("A3" if "936" in sku or "938" in sku else "A2")
    runtime = _record(meta.get("effective_runtime_config"))
    sources: tuple[tuple[str, Mapping[str, object]], ...] = (
        ("capture_meta", meta),
        ("capture_meta.env", _record(meta.get("env"))),
        ("capture_meta.launch_env", _record(meta.get("launch_env"))),
        ("capture_meta.env_vars", _record(meta.get("env_vars"))),
        ("capture_meta.hccl_comm_config", _record(meta.get("hccl_comm_config"))),
        ("effective_runtime_config", runtime),
        ("effective_runtime_config.env", _record(runtime.get("env"))),
        ("effective_runtime_config.launch_env", _record(runtime.get("launch_env"))),
        ("effective_runtime_config.env_vars", _record(runtime.get("env_vars"))),
        ("effective_runtime_config.hccl_comm_config", _record(runtime.get("hccl_comm_config"))),
    )
    for prefix, mapping in sources:
        for key in ("HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode", "hcclOpExpansionMode"):
            raw = mapping.get(key)
            if isinstance(raw, (str, int)) and not isinstance(raw, bool):
                token = str(raw).strip().upper()
                if token not in {"", "UNSPECIFIED", "0"}:
                    mode, forced_only = decode_hccl_expansion_mode(raw, arch)
                    return mode, forced_only, f"{prefix}.{key}"
    return None


def _workload(
    entry: Entry, meta: _OPTIONS, runtime: _OPTIONS, base_spec: SimulationSpec, dp: int,
) -> tuple[int, int, int, int, str]:
    sweep = _record(meta.get("sweep_point"))
    workload = _record(runtime.get("workload"))
    alert = _record(entry.get("effective_bs_alert"))
    concurrency = _int_option(
        "concurrency", sweep.get("concurrency"), sweep.get("conc"), meta.get("global_concurrency"),
        meta.get("batch_size"), workload.get("concurrency"),
        base_spec.workload.concurrency if is_set(base_spec.workload.concurrency) else None, 4,
    )
    prompt = _int_option(
        "prompt_tokens", sweep.get("prompt_tokens"), sweep.get("prompt_tokens_req"),
        meta.get("context_len"), workload.get("prompt_tokens"),
        base_spec.workload.prompt_tokens if is_set(base_spec.workload.prompt_tokens) else None, 320,
    )
    max_tokens = _int_option(
        "max_tokens", sweep.get("max_tokens"), workload.get("max_tokens"),
        base_spec.workload.output_tokens if is_set(base_spec.workload.output_tokens) else None,
        24 if not workload else 32,
    )
    for source, batch in (
        ("effective_bs_alert", alert.get("effective_bs_per_dp_verified")),
        ("effective_bs_alert", alert.get("effective_bs_per_dp")),
        ("effective_bs_per_dp", entry.get("effective_bs_per_dp")),
        ("capture_meta.effective_bs_per_dp", meta.get("effective_bs_per_dp")),
        ("sweep_point.bs_per_dp", sweep.get("bs_per_dp")),
        ("capture_meta.bs_per_dp", meta.get("bs_per_dp")),
    ):
        if batch is not None:
            effective = _integer(batch, source)
            if effective < 1:
                raise ValueError(f"{source}: batch size must be positive")
            return prompt, max_tokens, concurrency, effective, source
    if not (sweep or workload or meta.get("batch_size") or meta.get("global_concurrency")):
        max_seqs = resolve_or(base_spec.workload.max_num_seqs, concurrency)
        return prompt, max_tokens, concurrency, min(max_seqs, max(1, concurrency // dp)), "legacy_workload"
    return prompt, max_tokens, concurrency, max(1, concurrency // dp), "concurrency/dp"


def _quant_and_group(entry: Entry, base_spec: SimulationSpec) -> tuple[str, str, str | None, str]:
    evidence = str(entry.get("effective_quant_verified") or "").upper()
    requested = str(entry.get("quant_requested") or "").upper()
    kv_requested = str(entry.get("kv_dtype_requested") or "").lower()
    kvflag = base_spec.opt.kv_cache_dtype if is_set(base_spec.opt.kv_cache_dtype) else None
    if kvflag in {"int8", "c8"} or (kvflag in {None, "auto"} and kv_requested == "int8"):
        kv = "int8"
    elif kvflag in {"fp8", "fp8_e4m3"} or (kvflag in {None, "auto"} and kv_requested.startswith("fp8")):
        kv = "fp8_e4m3"
    elif kvflag in {None, "auto", "bf16", "bfloat16"} and kv_requested in {"", "none", "bf16", "bfloat16"}:
        kv = "bf16"
    else:
        raise ValueError(f"unsupported captured KV dtype: {kvflag!r} / {kv_requested}")

    index: str | None = base_spec.opt.indexer_kv_dtype if is_set(base_spec.opt.indexer_kv_dtype) else None
    if index is None and any(tag in evidence for tag in ("INT8_INDEXER", "C8_INT8_KV_AND_INDEXER", "POOLKEYINDEXER INT8")):
        index = "int8"
    if index == "fp8":
        index = "fp8_e4m3"

    is_a5 = "950" in str(entry.get("hw_sku") or "")
    if "MXFP8" in evidence or "MXFP8" in requested or (is_a5 and "E4M3" in evidence):
        recipe_name = "w8a8_mxfp8"
        group = "A5-MXFP8-C8KV" if kv == "int8" else ("A5-MXFP8-MEGAMOE" if "MEGAMOE" in entry["pool_entry_id"].upper() else "A5-MXFP8-BF16KV")
    elif "W8A8" in evidence or "W8A8" in requested:
        recipe_name = "w8a8c8" if kv == "int8" else "w8a8_dynamic"
        group = "A3-W8A8-C8KV" if kv == "int8" else "A3-W8A8-BF16KV"
    else:
        raise ValueError(f"unsupported captured quantization: {requested} / {evidence}")
    return recipe_name, kv, index, group


def _gpu_memory_utilization(receipt: CompositionReceipt) -> float:
    for item in receipt.unconsumed_flags:
        if item.flag == "--gpu-memory-utilization" and item.raw_value:
            return float(item.raw_value)
    return DEFAULT_GPU_MEMORY_UTILIZATION


def bind_capture_runtime(spec: SimulationSpec, meta: _OPTIONS, pin: StackReleasePin) -> SimulationSpec:
    """Bind Stage-E stack pin, CANN version, and explicit HCCL expansion provenance onto ``SimulationSpec``."""
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    explicit_hccl = _explicit_hccl_expansion(meta, spec.hardware.sku)
    if explicit_hccl is not None:
        hccl_mode = parse_launch_hccl_mode(explicit_hccl[0], "env.hccl_op_expansion_mode")
        if hccl_mode is not None:
            return spec.with_env(stack_pin=pin.value, cann_version=cann, hccl_op_expansion_mode=hccl_mode)
    return spec.with_env(stack_pin=pin.value, cann_version=cann)


def _positive_input(
    entry: Entry, meta: _OPTIONS, pin: StackReleasePin, record: Record,
) -> tuple[SimulationSpec, CompositionReceipt, _OPTIONS, DecodeRequest, str]:
    sku = str(entry["hw_sku"])
    base_spec, launch_receipt = from_launch(meta, hardware=sku, overrides={"model": _MODEL}, admission_tier="structural_probe")
    runtime = _record(meta.get("effective_runtime_config"))
    scaling = _record(meta.get("scaling_receipt"))
    tp = resolve_or(base_spec.parallel.tp, 1)
    dp = resolve_or(base_spec.parallel.dp, 1)
    pp = resolve_or(base_spec.parallel.pp, 1)
    pcp = resolve_or(base_spec.parallel.pcp, 1)
    dcp = resolve_or(base_spec.parallel.dcp, 1)
    ep = resolve_or(base_spec.parallel.ep, 1)
    prompt, max_tokens, concurrency, effective, source = _workload(entry, meta, runtime, base_spec, dp)
    context = prompt + max(4, min(16, max_tokens // 2))
    recipe_name, kv, index, quant_group = _quant_and_group(entry, base_spec)

    layers = entry["verified_layer_count"]
    partition_raw = scaling.get("pp_layer_partition")
    pp_partition: tuple[int, ...] | None = None
    if pp > 1 and isinstance(partition_raw, list) and partition_raw:
        pp_partition = tuple(_integer(p, "pp_layer_partition") for p in partition_raw)
        if sum(pp_partition) == scaling.get("scaled_layers"):
            layers = _integer(scaling["scaled_layers"], "scaled_layers")

    flashcomm = resolve_or(base_spec.opt.flashcomm1, resolve_or(base_spec.parallel.sp, False))
    sp_enabled = bool(flashcomm) and tp > 1 and ep > 1 and pp == 1
    graph_capture: GraphCaptureMode = parse_graph_mode(
        resolve_or(base_spec.opt.graph_capture, "full_decode_only"), "opt.graph_capture",
    )
    mso = resolve_or(base_spec.opt.multistream_shared_expert, False)

    spec = bind_capture_runtime(base_spec, meta, pin).with_parallel(
        tp=tp, dp=dp, pp=pp, pcp=pcp, dcp=dcp, ep=ep, sp=sp_enabled,
    ).with_opt(
        quant=recipe_name, kv_cache_dtype=kv, graph_capture=graph_capture,
        flashcomm1=flashcomm, multistream_shared_expert=mso,
    ).with_workload(
        prompt_tokens=prompt, output_tokens=max_tokens, concurrency=concurrency,
    ).with_expert(
        layers=_integer(layers, "layers"),
        n_routed_experts=_integer(scaling["scaled_experts"], "scaled_experts"),
        num_experts_per_tok=_integer(scaling["top_k_preserved"], "top_k_preserved"),
    )
    if pp_partition is not None:
        spec = spec.with_parallel(pp_layer_partition=pp_partition)
    if index is not None:
        spec = spec.with_opt(indexer_kv_dtype=index)

    is_mtp = is_set(spec.speculation.method) and spec.speculation.method != "none"
    if is_mtp and is_set(spec.speculation.proposal_tokens):
        proposals = spec.speculation.proposal_tokens
        spec = spec.with_speculation(acceptance_length=min(proposals + 1.0, 1.0 + 0.5 * proposals))

    explicit_hccl = _explicit_hccl_expansion(meta, sku)
    if explicit_hccl is not None:
        record.update({
            "hccl_op_expansion_mode": explicit_hccl[0],
            "hccl_op_expansion_origin": "env_explicit",
            "hccl_op_expansion_forced_only": explicit_hccl[1],
            "hccl_op_expansion_source": explicit_hccl[2],
        })

    options: _OPTIONS = {
        "tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "dcp": dcp, "ep": ep, "sp": sp_enabled,
        "prompt_tokens": prompt, "output_tokens": max_tokens, "concurrency": concurrency,
        "stack_version": pin.value, "layers": spec.expert.layers if is_set(spec.expert.layers) else 0,
        "n_routed_experts": spec.expert.n_routed_experts if is_set(spec.expert.n_routed_experts) else 0,
        "num_experts_per_tok": spec.expert.num_experts_per_tok if is_set(spec.expert.num_experts_per_tok) else 0,
        "quant": recipe_name, "kv_cache_dtype": kv, "graph_capture_mode": graph_capture,
        "enable_flashcomm1": flashcomm, "multistream_overlap_shared_expert": mso,
    }
    if index is not None:
        options["indexer_kv_dtype"] = index
    if is_set(spec.opt.force_eplb):
        options["enable_force_eplb"] = spec.opt.force_eplb
    if is_set(spec.opt.fused_mc2):
        options["enable_fused_mc2"] = spec.opt.fused_mc2
    if is_set(spec.parallel.shared_expert_dp):
        options["enable_shared_expert_dp"] = spec.parallel.shared_expert_dp
    if is_set(spec.opt.npugraph_ex):
        options["enable_npugraph_ex"] = spec.opt.npugraph_ex
    if is_set(spec.parallel.scoped_tp):
        options["scoped_tp_config"] = {k: v for k, v in spec.parallel.scoped_tp}
    if is_set(spec.workload.role):
        options["role"] = spec.workload.role
    if is_mtp:
        options["spec_method"] = str(spec.speculation.method)
    record.update({
        "effective_bs_per_dp": effective, "effective_bs_source": source,
        "decode_context": context, "is_mtp": is_mtp,
    })
    return spec, launch_receipt, options, DecodeRequest(bs=effective, ctx=context), quant_group


_NEGATIVE_INPUTS: dict[str, tuple[_OPTIONS, str]] = {
    "CPL-PP-SP-GLM53FLASH-UNSUPPORTED": (
        {"tp": 2, "ep": 2, "pp": 2, "sp": True, "enable_flashcomm1": True, "quant": "w8a8c8", "kv_cache_dtype": "int8"},
        "sequence_parallel_moe_pipeline_unsupported",
    ),
    "CPL-GLM53FLASH-PP-SP-MUTUALLY-EXCLUSIVE": (
        {"tp": 2, "ep": 2, "pp": 2, "sp": True, "enable_flashcomm1": True, "quant": "w8a8c8", "kv_cache_dtype": "int8"},
        "sequence_parallel_moe_pipeline_unsupported",
    ),
    "CPL-FGTP-QKVIPROJ-PD-DECODE-ONLY": (
        {"dp": 4, "tp": 1, "ep": 4, "quant": "w8a8_dynamic",
         "scoped_tp_config": {"qkv_iproj_tensor_parallel_size": 4},
         "enable_shared_expert_dp": True},
        "QKV input projection TP is supported only on a PD decode node.",
    ),
}


def _negative_spec(model: str, sku: str, probe: _OPTIONS, pin: StackReleasePin, cann: str) -> tuple[SimulationSpec, CompositionReceipt]:
    add_cfg: dict[str, object] = {}
    for k, dst in (("enable_flashcomm1", "enable_flashcomm1"), ("enable_shared_expert_dp", "enable_shared_expert_dp"), ("scoped_tp_config", "finegrained_tp_config")):
        if k in probe:
            add_cfg[dst] = probe[k]
    payload: dict[str, object] = {
        "model": model, "stack_pin": pin.value, "cann_version": cann,
        "parallel": {k: probe[k] for k in ("tp", "dp", "ep", "pp", "sp") if k in probe},
    }
    if "quant" in probe:
        payload["quantization"] = probe["quant"]
    if "kv_cache_dtype" in probe:
        payload["kv_cache_dtype"] = probe["kv_cache_dtype"]
    if add_cfg:
        payload["additional_config"] = add_cfg
    return from_launch(payload, hardware=sku, overrides={"expert": {"layers": 16}}, admission_tier="structural_probe")


def _silicon_launches(trace: Trace, *, target_only: bool = False) -> tuple[Launch, ...]:
    rows = trace["occurrences"]
    if not rows or trace["status"] != "ok":
        raise ValueError("positive entry requires a nonempty ordered trace")
    if any(index != row["ord"] for index, row in enumerate(rows)):
        raise ValueError("silicon occurrences must have consecutive ordinals in capture order")
    if target_only:
        rows = rows[:trace["target_row_end"]] if "target_row_end" in trace else rows
    return tuple(observed_launch(
        row["type"], row["stream"], row["in_shapes"], row["in_dtypes"],
        row["out_shapes"], row["out_dtypes"], row["dur_us"],
        in_formats=row.get("in_formats"), out_formats=row.get("out_formats"),
        core_type=row.get("acc"), model_id=row.get("model_id"), op_state=row.get("op_state"),
        block_num=row.get("block_num"), mix_block_num=row.get("mix_block_num"),
        concurrent_other_stream=row.get("concurrent_other_stream"), overlap_ord_span=row.get("overlap_ord_span"),
    ) for row in rows)


def _is_draft_op(op_id: str) -> bool:
    oid = op_id.lower()
    return oid.startswith(_DRAFT_PREFIXES) or ".draft." in oid or "draft_step" in oid


def _target_plan_launches(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, rank: int) -> tuple[Launch, ...]:
    all_launches = plan_launches(plan, receipt, rank)
    physical = {kernel.occurrence_key: kernel for plan_rank, kernels in plan.kernels_by_rank if plan_rank == rank for kernel in kernels}
    target_ordinals = {
        ordinal for ordinal, row in enumerate(receipt.kernels)
        if row.occurrence_key in physical and not _is_draft_op(row.occurrence_key[3])
    }
    return tuple(launch for launch in all_launches if launch.parent in target_ordinals)


def _init_timing(entry: Entry, quant_group: str, track_label: str, is_mtp: bool, is_pp: bool) -> Timing:
    receipt = _record(entry.get("receipt_timing"))
    trace = entry["trace"]
    obs_fwd, obs_r0, obs_max = receipt.get("obs_fwd_ms"), receipt.get("obs_fwd_rank0_ms"), receipt.get("obs_fwd_max_rank_ms")
    return {
        "quant_group": quant_group, "release_track": track_label, "is_mtp": is_mtp, "is_pp": is_pp,
        "sim_fwd_ms": None, "sim_total_step_ms": None,
        "obs_fwd_ms": float(obs_fwd) if isinstance(obs_fwd, (int, float)) else None,
        "obs_fwd_rank0_ms": float(obs_r0) if isinstance(obs_r0, (int, float)) else None,
        "obs_fwd_max_rank_ms": float(obs_max) if isinstance(obs_max, (int, float)) else None,
        "obs_target_span_ms": round(trace["target_span_us"] / 1000.0, 4) if "target_span_us" in trace else None,
        "obs_step_wall_ms": trace["step_wall_us"] / 1000.0, "dev_sum_ms": trace["dev_sum_us"] / 1000.0,
        "target_dev_sum_ms": (trace["target_dev_sum_us"] if "target_dev_sum_us" in trace else trace["dev_sum_us"]) / 1000.0,
        "fwd_signed_pct": None, "fwd_ape_pct": None, "step_signed_pct": None, "step_ape_pct": None,
        "target_signed_pct": None, "target_ape_pct": None,
    }


def _fill_timing(timing: Timing, pred: StepPrediction, receipt: EvaluatedOriginReceipt, rank: int, speculative: bool) -> None:
    span = pred.span_ms
    forward: float | None = span
    if speculative:
        target_end: float | None = None
        saw_draft = False
        for kernel in receipt.kernels:
            _, _, die, op = kernel.occurrence_key
            if die != rank:
                continue
            if _is_draft_op(op):
                saw_draft = True
            else:
                end_ms = kernel.end_ns / 1_000_000 if kernel.end_ns else (kernel.start_us + kernel.duration_us) / 1000.0
                target_end = end_ms if target_end is None else max(target_end, end_ms)
        if saw_draft:
            forward = target_end
    timing.update({"sim_total_step_ms": span, "sim_fwd_ms": forward})
    obs_ref = (timing["obs_fwd_rank0_ms"] or timing["obs_fwd_max_rank_ms"] or timing["obs_fwd_ms"]) if timing["is_pp"] else timing["obs_fwd_ms"]
    if obs_ref is not None and obs_ref > 0:
        if forward is not None:
            signed_fwd = (forward - obs_ref) / obs_ref * 100.0
            timing.update({"fwd_signed_pct": signed_fwd, "fwd_ape_pct": abs(signed_fwd)})
        aligned_sim = span if speculative else forward
        if aligned_sim is not None:
            signed_step = (aligned_sim - obs_ref) / obs_ref * 100.0
            timing.update({"step_signed_pct": signed_step, "step_ape_pct": abs(signed_step)})
    obs_target = timing["obs_target_span_ms"]
    if obs_target is not None and obs_target > 0 and forward is not None:
        signed_t = (forward - obs_target) / obs_target * 100.0
        timing.update({"target_signed_pct": signed_t, "target_ape_pct": abs(signed_t)})


def _base_record(entry: Entry) -> Record:
    return {
        "pool_entry_id": entry["pool_entry_id"], "case_id": entry["case_id"], "tier": entry["tier"],
        "status": "ERROR", "passed": False, "image_track": entry["image_track"], "coupling_id": entry["coupling_id"],
    }


def evaluate_entry(entry: Entry) -> Record:
    tier = entry["tier"]
    record = _base_record(entry)
    expected: str | None = None
    try:
        meta = _record(entry["capture_meta"])
        pin, track_label = _stack(entry, meta)
        record["release_track"] = track_label
        cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
        model, sku = entry["model_key"], entry["hw_sku"]
        if tier == "NGP":
            coupling = entry["coupling_id"]
            if coupling is None:
                raise ValueError("negative probe requires coupling_id")
            probe, expected = _NEGATIVE_INPUTS[coupling]
            record["expected_error"] = expected
            model = _MODEL if model is None else model
            sku = "Ascend910_9362" if sku is None else sku
            spec, launch_receipt = _negative_spec(model, sku, probe, pin, cann)
            options: _OPTIONS = {"layers": 16, "stack_version": pin.value, **probe}
            request = DecodeRequest(bs=1, ctx=4096)
            silicon: tuple[Launch, ...] = ()
            rank = 0
        else:
            if model != _MODEL or sku is None:
                raise ValueError(f"expected exact model_key {_MODEL} and SKU: {model!r} / {sku!r}")
            spec, launch_receipt, options, request, quant_group = _positive_input(entry, meta, pin, record)
            is_pp = _integer(options["pp"], "pp") > 1
            record["timing"] = _init_timing(entry, quant_group, track_label, bool(record.get("is_mtp")), is_pp)
            trace = entry["trace"]
            silicon = _silicon_launches(trace, target_only=False)
            trace_rank = trace.get("rank")
            rank = 0 if trace_rank is None else trace_rank
            record.update({"rank": rank, "rank_source": "rank0_convention" if trace_rank is None else "trace", "num_silicon_launches": len(silicon)})

        record.update({
            "model_key": model, "hw_sku": sku, "stack_pin": pin.value,
            "vllm_ascend_git_sha": entry["vllm_ascend_git_sha"], "cann_version": cann, "options": options,
        })
        scenario = resolve_scenario(spec, launch_receipt=launch_receipt, gpu_memory_utilization=_gpu_memory_utilization(launch_receipt))
        resolved_step = resolve_step(scenario, request)
        pred = predict(resolved_step)
        if tier == "NGP":
            record.update({"status": "NGP_ACCEPTED", "exception": "expected native rejection, evaluation succeeded"})
            return record
        if pred.physical_plan is None or pred.evaluated_origin is None:
            raise ModelingError("ordered_oracle_requires_native_origin_evaluation")
        pred.physical_plan.validate_executable_abis()
        is_spec = "spec_method" in options
        if "timing" in record:
            _fill_timing(record["timing"], pred, pred.evaluated_origin, rank, is_spec)
        simulated = plan_launches(pred.physical_plan, pred.evaluated_origin, rank)
        comparison = compare_launches(simulated, silicon)
        structural_v2 = compare_launches_v2(simulated, silicon)
        sim_symbols = tuple(launch.symbol for launch in simulated)
        sil_symbols = tuple(launch.symbol for launch in silicon)
        predicted_counts, observed_counts = Counter(sim_symbols), Counter(sil_symbols)
        record.update({
            "status": "PASS", "comparison": comparison, "structural_v2": structural_v2,
            "passed": comparison["passed"], "matched_symbols": (predicted_counts & observed_counts).total(),
            "symbol_lcs": compare_launches(sim_symbols, sil_symbols)["lcs_length"],
            "missing_symbols": dict(observed_counts - predicted_counts),
            "unexpected_symbols": dict(predicted_counts - observed_counts),
        })
        if is_spec:
            sil_target = _silicon_launches(entry["trace"], target_only=True)
            sim_target = _target_plan_launches(pred.physical_plan, pred.evaluated_origin, rank)
            t_sim_s = tuple(launch.symbol for launch in sim_target)
            t_sil_s = tuple(launch.symbol for launch in sil_target)
            record.update({
                "target_comparison": compare_launches(sim_target, sil_target),
                "target_structural_v2": compare_launches_v2(sim_target, sil_target),
                "target_symbol_lcs": compare_launches(t_sim_s, t_sil_s)["lcs_length"],
                "target_matched_symbols": (Counter(t_sim_s) & Counter(t_sil_s)).total(),
            })
    except (ModelingError, SimDiagnosticError) as exc:
        record.update({"exception_type": type(exc).__name__, "exception": str(exc)})
        if tier == "NGP":
            passed = expected is not None and expected in str(exc)
            record.update({"status": "NGP_REJECTED" if passed else "NGP_WRONG_REJECTION", "passed": passed})
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        record.update({"exception_type": type(exc).__name__, "exception": str(exc)})
    return record


def _evaluate_isolated(entry: Entry) -> Record:
    """Keep a native worker failure scoped to its own entry."""
    worker = run_owned(ProcessSpec(
        argv=(sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()), "--worker-entry"),
        deadline=Deadline.from_timeout(900),
        stdin_bytes=json.dumps(entry).encode(),
    ))
    if worker.exit_code == 0:
        return cast(Record, json.loads(worker.stdout))
    record = _base_record(entry)
    record.update({
        "exception_type": "NativeWorkerFailure",
        "exception": f"{worker.outcome.value} (exit {worker.exit_code})\n{worker.stderr.decode(errors='replace')}",
    })
    return record


def load_oracle(path: Path) -> list[Entry]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = plain_json_object(decode_json_object(handle.read()))
    reject_prediction_overrides(payload)
    if payload.get("schema") != "glm53-flash-ordered-silicon-oracle/1.0" or payload.get("source_pool") != "U133":
        raise ValueError("expected the sealed U133 GLM-5.3-Flash ordered silicon oracle")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("expected entries list in oracle payload")
    entries = cast(list[Entry], raw_entries)
    if len(entries) != payload.get("count") or Counter(entry["tier"] for entry in entries) != _TIERS:
        raise ValueError("expected 90 TS, 66 STR and 3 NGP entries")
    ids = [entry["pool_entry_id"] for entry in entries]
    if any(not isinstance(identity, str) or not identity.strip() for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("pool_entry_id must be nonempty and unique")
    return entries


def _ape(values: list[float], signed: list[float] | None = None) -> dict[str, int | float | None]:
    return {
        "count": len(values),
        "median_ape_pct": round(statistics.median(values), 3) if values else None,
        "p90_ape_pct": round(statistics.quantiles(values, n=10, method="inclusive")[-1], 3) if len(values) > 1 else (round(values[0], 3) if values else None),
        "median_signed_pct": round(statistics.median(signed), 3) if signed else None,
    }


def _parity_slice(records: list[Record]) -> dict[str, object]:
    compared = [r for r in records if "comparison" in r]
    if not compared:
        return {"count": 0}
    sym_lcs = sum(r["symbol_lcs"] for r in compared)
    sig_lcs = sum(r["comparison"]["lcs_length"] for r in compared)
    obs = sum(r["comparison"]["observed_launches"] for r in compared)
    sim = sum(r["comparison"]["predicted_launches"] for r in compared)
    denom = max(obs, sim)
    v2_items = [r["structural_v2"] for r in compared if "structural_v2" in r]
    return {
        "count": len(compared), "exact_ordered_matches": sum(r["comparison"]["exact_ordered_match"] for r in compared),
        "symbol_ordered_lcs_ratio": round(sym_lcs / denom, 5) if denom else None,
        "signature_lcs_ratio": round(sig_lcs / denom, 5) if denom else None,
        "observed_launches": obs, "simulated_launches": sim,
        "structural_v2": aggregate_metrics_v2(v2_items) if v2_items else None,
    }


def _counterfactual_summary(records: list[Record]) -> dict[str, object]:
    by_id = {r["pool_entry_id"]: r for r in records if r.get("status") == "PASS" and "timing" in r}
    pairs = (
        ("a5_45l_bs4_mso_to_megamoe3", "V4B-A5-GLM53FLASH-45L-MXFP8-MSO-MTP3-DP2TP2-RC1__BSPD4_ctx4k", "V4B-A5-GLM53FLASH-45L-MXFP8-MAXSTACK-MEGAMOE3-FC1-MTP3-DP2TP2-RC1__BSPD4_ctx4k", True),
        ("a5_45l_bs16_mso_to_megamoe3", "V4B-A5-GLM53FLASH-45L-MXFP8-MSO-MTP3-DP2TP2-RC1__BSPD16_ctx4k", "V4B-A5-GLM53FLASH-45L-MXFP8-MAXSTACK-MEGAMOE3-FC1-MTP3-DP2TP2-RC1__BSPD16_ctx4k", True),
        ("a5_16l_bs4_fc1_to_fc1_shdp", "V4-A5-GLM53FLASH-16L-W8A8MXFP8-FLASHCOMM1-RC1__ts_clean", "V4B-A5-GLM53FLASH-16L-W8A8MXFP8-FLASHCOMM1-SHAREDDP-RC1__ts_clean", False),
    )
    out: dict[str, object] = {}
    for name, a_id, b_id, use_total in pairs:
        a, b = by_id.get(a_id), by_id.get(b_id)
        if not a or not b:
            continue
        ta, tb = a["timing"], b["timing"]
        obs_a, obs_b = ta["obs_fwd_ms"], tb["obs_fwd_ms"]
        sim_a = ta["sim_total_step_ms"] if use_total else ta["sim_fwd_ms"]
        sim_b = tb["sim_total_step_ms"] if use_total else tb["sim_fwd_ms"]
        if obs_a and obs_b and sim_a and sim_b:
            obs_pct = (obs_b - obs_a) / obs_a * 100.0
            sim_pct = (sim_b - sim_a) / sim_a * 100.0
            out[name] = {
                "obs_ms": [round(obs_a, 3), round(obs_b, 3)], "sim_ms": [round(sim_a, 3), round(sim_b, 3)],
                "obs_delta_pct": round(obs_pct, 2), "sim_delta_pct": round(sim_pct, 2),
                "gain_error_pp": round(abs(sim_pct - obs_pct), 2), "direction_match": (obs_pct < 0) == (sim_pct < 0),
            }
    return out


def summarize(records: list[Record]) -> dict[str, object]:
    positive = [r for r in records if r["tier"] != "NGP"]
    negatives = [r for r in records if r["tier"] == "NGP"]
    compared = [r for r in positive if "comparison" in r]
    missing_symbols: Counter[str] = Counter()
    unexpected_symbols: Counter[str] = Counter()
    first: Counter[tuple[int, str | None, str | None]] = Counter()
    for r in compared:
        missing_symbols.update(r["missing_symbols"])
        unexpected_symbols.update(r["unexpected_symbols"])
        if (div := r["comparison"]["first_divergence"]) is not None:
            first[(div["idx"], div["sil_op"], div["sim_op"])] += 1
    parity_by_slice: dict[str, object] = {
        "ALL": _parity_slice(compared),
        "Non-MTP": _parity_slice([r for r in compared if not r.get("is_mtp")]),
        "MTP_full": _parity_slice([r for r in compared if r.get("is_mtp")]),
    }
    for track in _TRACKS:
        parity_by_slice[track] = _parity_slice([r for r in compared if r.get("release_track") == track])
        parity_by_slice[f"{track}_Non-MTP"] = _parity_slice([r for r in compared if r.get("release_track") == track and not r.get("is_mtp")])
    mtp_target_rows = [r for r in compared if "target_comparison" in r]
    if mtp_target_rows:
        t_sym = sum(r["target_symbol_lcs"] for r in mtp_target_rows)
        t_sig = sum(r["target_comparison"]["lcs_length"] for r in mtp_target_rows)
        t_obs = sum(r["target_comparison"]["observed_launches"] for r in mtp_target_rows)
        t_sim = sum(r["target_comparison"]["predicted_launches"] for r in mtp_target_rows)
        t_den = max(t_obs, t_sim)
        t_v2_items = [r["target_structural_v2"] for r in mtp_target_rows if "target_structural_v2" in r]
        parity_by_slice["MTP_target_only"] = {
            "count": len(mtp_target_rows), "symbol_ordered_lcs_ratio": round(t_sym / t_den, 5) if t_den else None,
            "signature_lcs_ratio": round(t_sig / t_den, 5) if t_den else None,
            "observed_launches": t_obs, "simulated_launches": t_sim,
            "structural_v2": aggregate_metrics_v2(t_v2_items) if t_v2_items else None,
        }
    ts_timing = [r["timing"] for r in positive if r["tier"] == "TS" and "timing" in r and r["status"] == "PASS"]
    ts_buckets: list[tuple[str, list[Timing]]] = [
        ("ALL_TS", ts_timing), ("TS_RC1", [t for t in ts_timing if t["release_track"] == "RC1"]),
        ("TS_NIGHTLY", [t for t in ts_timing if t["release_track"] == "NIGHTLY"]),
        ("TS_Non-MTP", [t for t in ts_timing if not t["is_mtp"]]), ("TS_MTP", [t for t in ts_timing if t["is_mtp"]]),
        ("TS_PP2", [t for t in ts_timing if t["is_pp"]]),
        *((grp, [t for t in ts_timing if t["quant_group"] == grp]) for grp in _GROUPS),
    ]
    timing_summary = {
        label: {
            "total": len(rows),
            "aligned_step": _ape([t["step_ape_pct"] for t in rows if t["step_ape_pct"] is not None], [t["step_signed_pct"] for t in rows if t["step_signed_pct"] is not None]),
            "target_only": _ape([t["target_ape_pct"] for t in rows if t["target_ape_pct"] is not None], [t["target_signed_pct"] for t in rows if t["target_signed_pct"] is not None]),
        }
        for label, rows in ts_buckets if rows
    }
    return {
        "passed": all(r["passed"] for r in records), "positive_total": len(positive),
        "PASS": sum(r["status"] == "PASS" for r in positive), "ERROR": sum(r["status"] == "ERROR" for r in positive),
        "NGP_total": len(negatives), "NGP_rejected": sum(r["status"] in {"NGP_REJECTED", "NGP_WRONG_REJECTION"} for r in negatives),
        "NGP_expected_rejection": sum(r["passed"] for r in negatives),
        "ordered_parity": parity_by_slice,
        "structural_v2": aggregate_metrics_v2([r["structural_v2"] for r in compared if "structural_v2" in r]),
        "top_missing_symbols": missing_symbols.most_common(15), "top_unexpected_symbols": unexpected_symbols.most_common(15),
        "top_first_divergences": [{"idx": occ[0], "sil_op": occ[1], "sim_op": occ[2], "count": count} for occ, count in first.most_common(10)],
        "timing_ts": timing_summary, "counterfactuals": _counterfactual_summary(positive),
    }


class _CliArgs(argparse.Namespace):
    oracle: Path
    out: Path
    limit: int | None
    case_filter: str | None
    workers: int


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, default=_ORACLE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-filter", help="Select pool_entry_id or case_id by substring")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv, namespace=_CliArgs())
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    try:
        entries = load_oracle(args.oracle)
        if args.case_filter:
            entries = [e for e in entries if args.case_filter in e["pool_entry_id"] or args.case_filter in e["case_id"]]
        entries = entries[:args.limit]
        if not entries:
            raise ValueError("no oracle entries selected")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(_evaluate_isolated, entries))
        summary = summarize(records)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report_doc: dict[str, object] = {"summary": summary, "entries": records}
        args.out.write_text(json.dumps(report_doc, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker-entry"]:
        with os.fdopen(0, "r", encoding="utf-8", closefd=False) as _stdin_handle:
            raw_entry: object = plain_json_object(decode_json_object(_stdin_handle.read()))
        entry = cast(Entry, raw_entry)
        reject_prediction_overrides(entry)
        print(json.dumps(evaluate_entry(entry)))
        raise SystemExit(0)
    raise SystemExit(main())
