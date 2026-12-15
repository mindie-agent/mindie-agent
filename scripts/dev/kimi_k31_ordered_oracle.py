# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Evaluate each sealed Kimi-K3.1 U133 occurrence trace once against the native simulator."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import statistics
import sys
from collections import Counter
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
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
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

_ORACLE = Path(os.environ.get("MINDIE_K31_ORACLE") or "k31_oracle/k31_u133_ordered_silicon.json.gz")
_MODEL = "kimi-k3.1"
_TIERS = {"TS": 89, "STR": 61, "NGP": 9}
_GROUPS = ("BF16-KV", "C8KV", "MXFP")
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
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
    dev_sum_us: float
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
    verified_layer_count: int | None
    effective_bs_alert: _OPTIONS | None
    effective_bs_per_dp: int | None
    capture_meta: _OPTIONS | None
    receipt_timing: _OPTIONS | None
    coupling_id: str | None
    trace: Trace


class Timing(TypedDict):
    quant_group: str
    sim_fwd_ms: float | None
    sim_total_step_ms: float | None
    obs_fwd_ms: float | None
    obs_step_wall_ms: float
    dev_sum_ms: float
    fwd_signed_pct: float | None
    fwd_ape_pct: float | None
    step_wall_proxy_signed_pct: float | None
    step_wall_proxy_ape_pct: float | None


class Record(TypedDict, total=False):
    pool_entry_id: str
    case_id: str
    model_key: str
    tier: str
    hw_sku: str
    image_track: str
    vllm_ascend_git_sha: str | None
    stack_pin: str
    cann_version: str
    status: str
    passed: bool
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


def _stack(entry: Entry, meta: _OPTIONS) -> StackReleasePin:
    track, sku_group = entry["image_track"].rsplit("_", 1)
    if sku_group not in {"a3", "a5"}:
        raise ValueError(f"unknown image track: {entry['image_track']}")
    match track:
        case "track_a_v0340rc1":
            pin = StackReleasePin.ASCEND_V0340RC1
        case "track_b_nightly_main":
            pin = StackReleasePin.ASCEND_NIGHTLY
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
    return pin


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


def _quant_spec_fields(entry: Entry, base_spec: SimulationSpec) -> tuple[str, str, str | None]:
    evidence = str(entry["effective_quant_verified"]).upper()
    requested = str(entry["quant_requested"]).upper()
    kv_requested = str(entry["kv_dtype_requested"]).lower()
    index: str | None = base_spec.opt.indexer_kv_dtype if is_set(base_spec.opt.indexer_kv_dtype) else None
    if index is None and "INT8_INDEXER" in evidence:
        index = "int8"
    if index == "fp8":
        index = "fp8_e4m3"
    kvflag = base_spec.opt.kv_cache_dtype if is_set(base_spec.opt.kv_cache_dtype) else None
    indexer_only_int8 = (
        kvflag in {None, "auto"} and kv_requested == "int8" and index == "int8"
        and "C8KV" not in evidence and "KVC8" not in evidence and "KVSFA" not in evidence
    )
    if kvflag in {"int8", "c8"} or (kvflag in {None, "auto"} and kv_requested == "int8" and not indexer_only_int8):
        kv = "int8"
    elif kvflag in {"fp8", "fp8_e4m3"} or (kvflag in {None, "auto"} and kv_requested.startswith("fp8")):
        kv = "fp8_e4m3"
    elif kvflag in {None, "auto", "bf16", "bfloat16"} and (kv_requested == "bf16" or indexer_only_int8):
        kv = "bf16"
    else:
        raise ValueError(f"unsupported captured KV dtype: {kvflag!r} / {kv_requested}")
    if evidence.startswith(("PURE_BF16", "BF16")) and requested == "BF16":
        quant_name = "bf16"
    elif "W4A4_MXFP4" in evidence and "W8A8_MXFP8_ATTN" in evidence:
        quant_name = "w4a4_mxfp4_w8a8_mxfp8"
    elif "W4A8_MXFP" in evidence:
        quant_name = "w4a8_mxfp"
    else:
        raise ValueError(f"unsupported captured quantization: {requested} / {evidence}")
    return quant_name, kv, index


def _gpu_memory_utilization(receipt: CompositionReceipt) -> float:
    for item in receipt.unconsumed_flags:
        if item.flag == "--gpu-memory-utilization" and item.raw_value:
            return float(item.raw_value)
    return DEFAULT_GPU_MEMORY_UTILIZATION


def bind_capture_runtime(spec: SimulationSpec, _meta: _OPTIONS, pin: StackReleasePin) -> SimulationSpec:
    """Bind canonical Stage-E stack pin and CANN release onto ``SimulationSpec``."""
    return spec.with_env(stack_pin=pin.value, cann_version=STAGE_E_OFFICIAL_TRACK_PINS[pin])


def _positive_input(
    entry: Entry, meta: _OPTIONS, pin: StackReleasePin, record: Record,
) -> tuple[SimulationSpec, CompositionReceipt, _OPTIONS, DecodeRequest]:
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
    quant_name, kv, index = _quant_spec_fields(entry, base_spec)

    layers = entry["verified_layer_count"]
    partition_raw = scaling.get("pp_layer_partition")
    pp_partition: tuple[int, ...] | None = None
    if pp > 1 and isinstance(partition_raw, list) and partition_raw:
        pp_partition = tuple(_integer(p, "pp_layer_partition") for p in partition_raw)
        if sum(pp_partition) == scaling.get("scaled_layers"):
            layers = _integer(scaling["scaled_layers"], "scaled_layers")

    flashcomm = resolve_or(base_spec.opt.flashcomm1, resolve_or(base_spec.parallel.sp, False))
    sp_enabled = tp > 1 and ep > 1
    graph_capture: GraphCaptureMode = parse_graph_mode(
        resolve_or(base_spec.opt.graph_capture, "full_decode_only"), "opt.graph_capture",
    )
    mso = resolve_or(base_spec.opt.multistream_shared_expert, False)

    spec = bind_capture_runtime(base_spec, meta, pin).with_parallel(
        tp=tp, dp=dp, pp=pp, pcp=pcp, dcp=dcp, ep=ep, sp=sp_enabled,
    ).with_opt(
        quant=quant_name, kv_cache_dtype=kv, graph_capture=graph_capture,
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

    is_spec = is_set(spec.speculation.method) and spec.speculation.method != "none"
    if is_spec:
        if is_set(spec.speculation.proposal_tokens):
            proposals = spec.speculation.proposal_tokens
            spec = spec.with_speculation(acceptance_length=min(proposals + 1.0, 1.0 + 0.5 * proposals))
        if is_set(spec.speculation.draft_model) and "SWA2048" in spec.speculation.draft_model.upper():
            spec = spec.with_speculation(draft_model=_SWA_DRAFT)

    options: _OPTIONS = {
        "tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "dcp": dcp, "ep": ep, "sp": sp_enabled,
        "prompt_tokens": prompt, "output_tokens": max_tokens, "concurrency": concurrency,
        "layers": spec.expert.layers if is_set(spec.expert.layers) else 0,
        "n_routed_experts": spec.expert.n_routed_experts if is_set(spec.expert.n_routed_experts) else 0,
        "num_experts_per_tok": spec.expert.num_experts_per_tok if is_set(spec.expert.num_experts_per_tok) else 0,
        "quant": quant_name, "kv_cache_dtype": kv, "graph_capture_mode": graph_capture,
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
    if is_spec:
        options["spec_method"] = str(spec.speculation.method)
    record.update({"effective_bs_per_dp": effective, "effective_bs_source": source, "decode_context": context})
    return spec, launch_receipt, options, DecodeRequest(bs=effective, ctx=context)


_NEGATIVE_INPUTS: dict[str, tuple[_OPTIONS, str]] = {
    "CPL-QUANT-CTMXFP4-NPU": ({"quant": "ctmxfp4"}, "invalid_quant_override:ctmxfp4"),
    "CPL-DCP2-KIMI-INDEXER-NONC8": (
        {"tp": 2, "ep": 2, "dcp": 2, "quant": "w4a8_mxfp", "kv_cache_dtype": "bf16"},
        "paired_sfa_dcp_requires_native_c8_or_fp8_kv",
    ),
    "CPL-DSPARK-SWA2048-DCP1": (
        {"tp": 4, "ep": 4, "dcp": 1, "quant": "bf16", "spec_method": "dspark",
         "mtp_proposal_tokens": 7, "draft_model": _SWA_DRAFT},
        "paired_sfa_draft_swa_requires_separate_unsharded_cache",
    ),
    "CPL-FGTP-DP-DIVISIBILITY": (
        {"dp": 3, "scoped_tp_config": {"lmhead_tp": 2}}, "fine_grained_tp_not_divisor_of_stage",
    ),
    "CPL-SFA-REPLICATED-INDEXER-DCP-SIZE": (
        {"tp": 4, "ep": 4, "dcp": 2, "quant": "bf16", "enable_sfa_dcp_sharded_indexer": False},
        "sfa_dcp_must_equal_tp",
    ),
}


def _negative_spec(model: str, sku: str, probe: _OPTIONS, pin: StackReleasePin, cann: str) -> tuple[SimulationSpec, CompositionReceipt]:
    add_cfg: dict[str, object] = {}
    if "scoped_tp_config" in probe:
        add_cfg["finegrained_tp_config"] = probe["scoped_tp_config"]
    if "enable_sfa_dcp_sharded_indexer" in probe:
        add_cfg["sfa_dcp_sharded_indexer"] = probe["enable_sfa_dcp_sharded_indexer"]
    spec_cfg: dict[str, object] = {}
    if "spec_method" in probe:
        spec_cfg["method"] = probe["spec_method"]
    if "mtp_proposal_tokens" in probe:
        spec_cfg["num_speculative_tokens"] = probe["mtp_proposal_tokens"]
    if "draft_model" in probe:
        spec_cfg["draft_model"] = probe["draft_model"]
    payload: dict[str, object] = {
        "model": model, "stack_pin": pin.value, "cann_version": cann,
        "parallel": {k: probe[k] for k in ("tp", "dp", "ep", "pp", "dcp") if k in probe},
    }
    if "quant" in probe:
        payload["quantization"] = probe["quant"]
    if "kv_cache_dtype" in probe:
        payload["kv_cache_dtype"] = probe["kv_cache_dtype"]
    if add_cfg:
        payload["additional_config"] = add_cfg
    if spec_cfg:
        payload["speculative_config"] = spec_cfg
    return from_launch(payload, hardware=sku, overrides={"expert": {"layers": 13}}, admission_tier="structural_probe")


def _silicon_launches(trace: Trace) -> tuple[Launch, ...]:
    rows = trace["occurrences"]
    if not rows or trace["status"] != "ok":
        raise ValueError("positive entry requires a nonempty ordered trace")
    if any(index != row["ord"] for index, row in enumerate(rows)):
        raise ValueError("silicon occurrences must have consecutive ordinals in capture order")
    return tuple(observed_launch(
        row["type"], row["stream"], row["in_shapes"], row["in_dtypes"],
        row["out_shapes"], row["out_dtypes"], row["dur_us"],
        in_formats=row.get("in_formats"), out_formats=row.get("out_formats"),
        core_type=row.get("acc"), model_id=row.get("model_id"), op_state=row.get("op_state"),
        block_num=row.get("block_num"), mix_block_num=row.get("mix_block_num"),
        concurrent_other_stream=row.get("concurrent_other_stream"), overlap_ord_span=row.get("overlap_ord_span"),
    ) for row in rows)


def _timing(entry: Entry) -> Timing:
    receipt = _record(entry.get("receipt_timing"))
    obs = receipt.get("obs_fwd_ms")
    if obs is not None and (isinstance(obs, bool) or not isinstance(obs, (int, float)) or obs <= 0):
        raise ValueError(f"invalid observed forward time: {obs!r}")
    quant = str(entry["quant_requested"]).upper()
    kv = str(entry["kv_dtype_requested"]).upper()
    group = "MXFP" if "MXFP" in quant else ("C8KV" if kv != "BF16" else "BF16-KV")
    return {
        "quant_group": group, "sim_fwd_ms": None, "sim_total_step_ms": None,
        "obs_fwd_ms": float(obs) if isinstance(obs, (int, float)) else None,
        "obs_step_wall_ms": entry["trace"]["step_wall_us"] / 1000,
        "dev_sum_ms": entry["trace"]["dev_sum_us"] / 1000,
        "fwd_signed_pct": None, "fwd_ape_pct": None,
        "step_wall_proxy_signed_pct": None, "step_wall_proxy_ape_pct": None,
    }


def _fill_timing(timing: Timing, pred: StepPrediction, receipt: EvaluatedOriginReceipt, rank: int, speculative: bool) -> None:
    span = pred.span_ms
    forward: float | None = span
    if speculative:
        target_end = None
        saw_draft = False
        for kernel in receipt.kernels:
            _, _, die, op = kernel.occurrence_key
            if die != rank:
                continue
            oid = op.lower()
            if oid.startswith(_DRAFT_PREFIXES) or ".draft." in oid or "draft_step" in oid:
                saw_draft = True
            else:
                end_ms = kernel.end_ns / 1_000_000 if kernel.end_ns else (kernel.start_us + kernel.duration_us) / 1000
                target_end = end_ms if target_end is None else max(target_end, end_ms)
        if saw_draft:
            forward = target_end
    timing.update({"sim_total_step_ms": span, "sim_fwd_ms": forward})
    obs = timing["obs_fwd_ms"]
    if obs is not None and forward is not None:
        signed = (forward - obs) / obs * 100
        timing.update({"fwd_signed_pct": signed, "fwd_ape_pct": abs(signed)})
    wall = timing["obs_step_wall_ms"]
    if wall > 0:
        signed = (span - wall) / wall * 100
        timing.update({"step_wall_proxy_signed_pct": signed, "step_wall_proxy_ape_pct": abs(signed)})


def _base_record(entry: Entry) -> Record:
    return {
        "pool_entry_id": entry["pool_entry_id"], "case_id": entry["case_id"],
        "tier": entry["tier"], "status": "ERROR", "passed": False,
        "image_track": entry["image_track"], "coupling_id": entry["coupling_id"],
    }


def evaluate_entry(entry: Entry) -> Record:
    tier = entry["tier"]
    record = _base_record(entry)
    expected: str | None = None
    try:
        if tier == "TS":
            record["timing"] = _timing(entry)
        meta = _record(entry["capture_meta"])
        pin = _stack(entry, meta)
        cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
        model, sku = entry["model_key"], entry["hw_sku"]
        if tier == "NGP":
            coupling = entry["coupling_id"]
            if coupling is None:
                raise ValueError("negative probe requires coupling_id")
            probe, expected = _NEGATIVE_INPUTS[coupling]
            record["expected_error"] = expected
            model = _MODEL if model is None else model
            if sku is None and coupling == "CPL-QUANT-CTMXFP4-NPU":
                sku = "Ascend950DT_9582"
            if sku is None:
                raise ValueError("native evaluation requires an exact SKU")
            spec, launch_receipt = _negative_spec(model, sku, probe, pin, cann)
            options: _OPTIONS = {"layers": 13, **probe}
            request = DecodeRequest(bs=1, ctx=4096)
            silicon: tuple[Launch, ...] = ()
            rank = 0
        else:
            if model != _MODEL or sku is None:
                raise ValueError(f"expected exact model_key {_MODEL} and SKU: {model!r} / {sku!r}")
            spec, launch_receipt, options, request = _positive_input(entry, meta, pin, record)
            trace = entry["trace"]
            silicon = _silicon_launches(trace)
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
        if "timing" in record:
            _fill_timing(record["timing"], pred, pred.evaluated_origin, rank, "spec_method" in options)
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
    if entry["tier"] == "TS":
        record["timing"] = _timing(entry)
    record.update({
        "exception_type": "NativeWorkerFailure",
        "exception": f"{worker.outcome.value} (exit {worker.exit_code})\n{worker.stderr.decode(errors='replace')}",
    })
    return record


def load_oracle(path: Path) -> list[Entry]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = plain_json_object(decode_json_object(handle.read()))
    reject_prediction_overrides(payload)
    if payload.get("schema") != "k31-ordered-silicon-oracle/1.0" or payload.get("source_pool") != "U133":
        raise ValueError("expected the sealed U133 ordered silicon oracle")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("expected entries list in oracle payload")
    entries = cast(list[Entry], raw_entries)
    if len(entries) != payload.get("count") or Counter(entry["tier"] for entry in entries) != _TIERS:
        raise ValueError("expected 89 TS, 61 STR and 9 NGP entries")
    ids = [entry["pool_entry_id"] for entry in entries]
    if any(not isinstance(identity, str) or not identity.strip() for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("pool_entry_id must be nonempty and unique")
    return entries


def _ape(values: list[float]) -> dict[str, int | float | None]:
    return {
        "count": len(values),
        "median_ape_pct": statistics.median(values) if values else None,
        "p90_ape_pct": statistics.quantiles(values, n=10, method="inclusive")[-1] if len(values) > 1 else next(iter(values), None),
    }


def summarize(records: list[Record]) -> dict[str, object]:
    positive = [record for record in records if record["tier"] != "NGP"]
    negatives = [record for record in records if record["tier"] == "NGP"]
    comparisons = [record["comparison"] for record in positive if "comparison" in record]
    ratios = [diff["lcs_ratio"] for diff in comparisons]
    compared = [record for record in positive if "matched_symbols" in record]
    matched_symbols = sum(record["matched_symbols"] for record in compared)
    symbol_lcs = sum(record["symbol_lcs"] for record in compared)
    observed_symbols = sum(record["comparison"]["observed_launches"] for record in compared)
    simulated_symbols = sum(record["comparison"]["predicted_launches"] for record in compared)
    signature_lcs = sum(diff["lcs_length"] for diff in comparisons)
    launch_count = max(observed_symbols, simulated_symbols)
    missing_symbols: Counter[str] = Counter()
    unexpected_symbols: Counter[str] = Counter()
    for record in compared:
        missing_symbols.update(record["missing_symbols"])
        unexpected_symbols.update(record["unexpected_symbols"])
    first = Counter(
        (div["idx"], div["sil_op"], div["sim_op"])
        for diff in comparisons if (div := diff["first_divergence"]) is not None
    )
    timing = [record["timing"] for record in positive if "timing" in record]
    timing_summary: dict[str, dict[str, object]] = {}
    for group in ("ALL", *_GROUPS):
        rows = [item for item in timing if group == "ALL" or item["quant_group"] == group]
        timing_summary[group] = {
            "total": len(rows), "simulated": sum(item["sim_total_step_ms"] is not None for item in rows),
            "observed_forward": sum(item["obs_fwd_ms"] is not None for item in rows),
            "forward": _ape([value for item in rows if (value := item["fwd_ape_pct"]) is not None]),
            "step_wall_proxy": _ape([value for item in rows if (value := item["step_wall_proxy_ape_pct"]) is not None]),
        }
    return {
        "passed": all(record["passed"] for record in records), "positive_total": len(positive),
        "PASS": sum(record["status"] == "PASS" for record in positive), "ERROR": sum(record["status"] == "ERROR" for record in positive),
        "NGP_total": len(negatives), "NGP_rejected": sum(record["status"] in {"NGP_REJECTED", "NGP_WRONG_REJECTION"} for record in negatives),
        "NGP_expected_rejection": sum(record["passed"] for record in negatives),
        "ordered_exact_matches": sum(diff["exact_ordered_match"] for diff in comparisons),
        "ordered_comparisons": len(comparisons), "median_lcs_ratio": statistics.median(ratios) if ratios else None,
        "symbol_ordered_lcs_ratio": symbol_lcs / launch_count if launch_count else None,
        "signature_lcs_ratio": signature_lcs / launch_count if launch_count else None,
        "structural_v2": aggregate_metrics_v2([r["structural_v2"] for r in compared if "structural_v2" in r]),
        "symbol_counts": {"matched": matched_symbols, "ordered_lcs": symbol_lcs, "signature_lcs": signature_lcs, "observed": observed_symbols, "simulated": simulated_symbols},
        "top_missing_symbols": missing_symbols.most_common(10), "top_unexpected_symbols": unexpected_symbols.most_common(10),
        "top_first_divergences": [{"idx": occ[0], "sil_op": occ[1], "sim_op": occ[2], "count": count} for occ, count in first.most_common(10)],
        "timing": timing_summary,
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
