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
from dataclasses import replace
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.catalog.quant import parse_quant_recipe
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.public.values import DeclarationValue
from mindie_agent.sim.schema.case import Case, RuntimeStartupMemoryProfile
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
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
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_MODEL = "kimi-k3.1"
_TIERS = {"TS": 89, "STR": 61, "NGP": 9}
_GROUPS = ("BF16-KV", "C8KV", "MXFP")
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_DRAFT_PREFIXES = ("draft", "mtp", "dflash", "eagle", "dspark")
_W4A8_MXFP_FLOAT_PROJECTIONS = (
    "kda.b", "kda.f_a", "kda.f_b", "kda.f", "kda.g", "kda.o",
    "b_proj", "f_a_proj", "f_b_proj", "f_proj", "g_proj", "o_proj",
    "mla.o", "mla.g", "indexer.wk", "indexer.weights",
)
_OPTIONS = dict[str, DeclarationValue]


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


def _record(value: DeclarationValue) -> _OPTIONS:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, received {type(value).__name__}")
    return value


def _integer(value: DeclarationValue, field: str) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError(f"{field}: expected an integer, received {value!r}")


def _int_option(key: str, *values: DeclarationValue) -> int:
    return _integer(next(value for value in values if value is not None), key)


def _serve_options(tokens: DeclarationValue) -> _OPTIONS:
    if not isinstance(tokens, list) or any(not isinstance(token, str) for token in tokens):
        raise ValueError("capture_meta requires a serve_argv token list")
    argv: list[str] = tokens
    options: _OPTIONS = {}
    for idx, token in enumerate(argv):
        if not token.startswith("--"):
            continue
        key, sep, value = token[2:].partition("=")
        following = argv[idx + 1] if idx + 1 < len(argv) else "--"
        options[key] = value if sep else (True if following.startswith("--") else following)
    return options


def _json_option(argv: _OPTIONS, key: str) -> _OPTIONS:
    raw = argv.get(key)
    if isinstance(raw, str):
        return _record(json.loads(raw))
    return _record(raw)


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
    if sha is None:
        valid_sha = entry["tier"] == "NGP"
    else:
        valid_sha = re.fullmatch(r"[0-9a-f]{40}", sha) is not None and sha.startswith(revision)
    if not valid_sha or meta.get("vllm_ascend_git_sha") not in {None, sha}:
        raise ValueError(f"vllm_ascend_git_sha {sha!r} conflicts with {pin.value}")
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    if meta.get("cann_version") not in {None, cann}:
        raise ValueError(f"capture CANN version conflicts with {pin.value}: {meta['cann_version']!r}")
    return pin


def _workload(
    entry: Entry, meta: _OPTIONS, runtime: _OPTIONS, argv: _OPTIONS, dp: int,
) -> tuple[int, int, int, int, str]:
    sweep = _record(meta.get("sweep_point"))
    workload = _record(runtime.get("workload"))
    alert = _record(entry.get("effective_bs_alert"))
    concurrency = _int_option(
        "concurrency", sweep.get("concurrency"), sweep.get("conc"), meta.get("global_concurrency"),
        meta.get("batch_size"), workload.get("concurrency"), 4,
    )
    prompt = _int_option(
        "prompt_tokens", sweep.get("prompt_tokens"), sweep.get("prompt_tokens_req"),
        meta.get("context_len"), workload.get("prompt_tokens"), 320,
    )
    max_tokens = _int_option("max_tokens", sweep.get("max_tokens"), workload.get("max_tokens"), 24 if not workload else 32)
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
        max_seqs = _int_option("max-num-seqs", argv.get("max-num-seqs"), concurrency)
        return prompt, max_tokens, concurrency, min(max_seqs, max(1, concurrency // dp)), "legacy_workload"
    return prompt, max_tokens, concurrency, max(1, concurrency // dp), "concurrency/dp"


def _quant_options(entry: Entry, argv: _OPTIONS) -> _OPTIONS:
    evidence = str(entry["effective_quant_verified"]).upper()
    requested = str(entry["quant_requested"]).upper()
    kv_requested = str(entry["kv_dtype_requested"]).lower()
    index = _json_option(argv, "attention-config").get("indexer_kv_dtype")
    if index is None and "INT8_INDEXER" in evidence:
        index = "int8"
    if index == "fp8":
        index = "fp8_e4m3"
    kvflag = argv.get("kv-cache-dtype")
    indexer_only_int8 = (
        kvflag in {None, "auto"}
        and kv_requested == "int8"
        and index == "int8"
        and "C8KV" not in evidence
        and "KVC8" not in evidence
        and "KVSFA" not in evidence
    )
    if kvflag in {"int8", "c8"} or (kvflag in {None, "auto"} and kv_requested == "int8" and not indexer_only_int8):
        kv = "int8"
    elif kvflag in {"fp8", "fp8_e4m3"} or (kvflag in {None, "auto"} and kv_requested.startswith("fp8")):
        kv = "fp8_e4m3"
    elif kvflag in {None, "auto", "bf16", "bfloat16"} and (kv_requested == "bf16" or indexer_only_int8):
        kv = "bf16"
    else:
        raise ValueError(f"unsupported captured KV dtype: {kvflag!r} / {kv_requested}")
    quant: DeclarationValue
    if evidence.startswith(("PURE_BF16", "BF16")) and requested == "BF16":
        quant = "bf16"
    elif "W4A4_MXFP4" in evidence and "W8A8_MXFP8_ATTN" in evidence:
        quant = {
            "name": "W8A8_MXFP8", "weight_format": "fp8_e4m3", "activation_format": "fp8_e4m3",
            "expert_weight_format": "mxfp4", "weight_block": [1, 32], "expert_block": 32,
            "scale_format": "fp8_e8m0", "scale_bytes": 1.0, "activation_group_size": 32,
            "activation_scale_format": "fp8_e8m0", "activation_scale_pack": 2,
            "kv_dtype": kv, "index_dtype": index if index is not None else "bf16", "index_scale_dtype": "none",
            "exclusions": ["gdn", "mtp", "norm", "router", "lm_head", "embedding", "mhc", "attn_res_proj",
                           "compressor", "vision", "projector", "conv_weight_f32", "conv_weight_bf16"],
            "category_overrides": {
                category: {
                    "weight_format": "mxfp4", "activation_format": "fp4_e2m1", "expert_block": 32,
                    "scale_format": "fp8_e8m0", "scale_bytes": 1.0, "activation_group_size": 32,
                    "activation_scale_format": "fp8_e8m0", "activation_scale_pack": 2,
                }
                for category in ("routed_expert", "dspark_routed_expert")
            },
        }
    elif "W4A8_MXFP" in evidence:
        recipe = parse_quant_recipe("w4a8_mxfp").spec
        quant = plain_json_object(replace(
            recipe, exclusions=(*recipe.exclusions, *_W4A8_MXFP_FLOAT_PROJECTIONS),
        ).to_dict())
    else:
        raise ValueError(f"unsupported captured quantization: {requested} / {evidence}")
    options: _OPTIONS = {"quant": quant, "kv_cache_dtype": kv}
    if index is not None:
        options["indexer_kv_dtype"] = index
    return options


def _capture_arguments(meta: _OPTIONS) -> _OPTIONS:
    runtime = _record(meta.get("effective_runtime_config"))
    return _serve_options(meta.get("serve_argv") or runtime.get("d_argv") or meta.get("d_argv"))


def bind_capture_runtime(case: Case, meta: _OPTIONS, pin: StackReleasePin) -> Case:
    argv = _capture_arguments(meta)
    runtime = case.runtime
    environment = replace(runtime.environment_declaration, cann_version=STAGE_E_OFFICIAL_TRACK_PINS[pin])
    spine_contract = runtime.spine_contract
    captured_sizes = meta.get("cudagraph_capture_sizes") or _record(
        meta.get("effective_runtime_config"),
    ).get("cudagraph_capture_sizes")
    if captured_sizes is not None:
        if not spine_contract.present:
            raise ValueError("single_spine contract receipt is required")
        if not isinstance(captured_sizes, list):
            raise ValueError("cudagraph_capture_sizes must be a JSON array")
        sizes = tuple(_integer(size, "cudagraph_capture_sizes") for size in captured_sizes)
        receipt = spine_contract.value
        spine_contract = Slot.of(replace(
            receipt,
            requested_options=replace(receipt.requested_options, cudagraph_capture_sizes=Slot.of(sizes)),
        ))
    utilization = argv.get("gpu-memory-utilization")
    if isinstance(utilization, str):
        runtime = replace(runtime, gpu_memory_utilization=float(utilization))
    overrides = runtime.execution_overrides
    if "kv-cache-memory-bytes" in argv:
        overrides = replace(
            overrides,
            kv_cache_memory_bytes=Slot.of(_integer(argv["kv-cache-memory-bytes"], "kv-cache-memory-bytes")),
        )
    if "num-gpu-blocks-override" in argv:
        overrides = replace(
            overrides,
            num_gpu_blocks_override=Slot.of(_integer(argv["num-gpu-blocks-override"], "num-gpu-blocks-override")),
        )
    transfer = _json_option(argv, "kv-transfer-config")
    if _record(transfer.get("kv_connector_extra_config")).get("backend") == "memcache":
        overrides = replace(overrides, kv_pool_storage="flat_slab")
    profile = _record(meta.get("memory_profile"))
    if profile:
        overrides = replace(
            overrides,
            startup_memory_profile=Slot.of(RuntimeStartupMemoryProfile(
                total_hbm_bytes=_integer(profile["total_hbm_bytes"], "total_hbm_bytes"),
                peak_activation_bytes=_integer(profile["peak_activation_bytes"], "peak_activation_bytes"),
                non_torch_bytes=_integer(profile["non_torch_bytes"], "non_torch_bytes"),
            )),
        )
    return replace(case, runtime=replace(
        runtime,
        stack_version=pin.value,
        environment=Slot.of(environment),
        execution_overrides=overrides,
        spine_contract=spine_contract,
    ))


def _positive_input(entry: Entry, meta: _OPTIONS, record: Record) -> tuple[_OPTIONS, StepRequest]:
    runtime = _record(meta.get("effective_runtime_config"))
    argv = _capture_arguments(meta)
    parallel = _record(runtime.get("parallel") or runtime.get("d_parallel"))
    scaling = _record(meta.get("scaling_receipt"))
    add = _json_option(argv, "additional-config")
    compile_config = _json_option(argv, "compilation-config")
    tp = _int_option("tp", argv.get("tensor-parallel-size"), parallel.get("tp"), 1)
    dp = _int_option("dp", argv.get("data-parallel-size"), parallel.get("dp"), 1)
    pp = _int_option("pp", argv.get("pipeline-parallel-size"), parallel.get("pp"), 1)
    pcp = _int_option("pcp", argv.get("prefill-context-parallel-size"), parallel.get("pcp"), 1)
    dcp = _int_option("dcp", argv.get("decode-context-parallel-size"), parallel.get("dcp"), 1)
    ep = (_int_option("ep", scaling.get("ep_size"), parallel.get("ep_size"), tp * dp * pcp)
          if argv.get("enable-expert-parallel") or parallel.get("ep") else 1)
    prompt, max_tokens, concurrency, effective, source = _workload(entry, meta, runtime, argv, dp)
    context = prompt + max(4, min(16, max_tokens // 2))
    options: _OPTIONS = {
        "tp": tp, "dp": dp, "pp": pp, "pcp": pcp, "dcp": dcp, "ep": ep,
        "prompt_tokens": prompt, "output_tokens": max_tokens, "concurrency": concurrency,
        "admission_mode": _PROBE, "layers": entry["verified_layer_count"],
        "n_routed_experts": scaling["scaled_experts"], "num_experts_per_tok": scaling["top_k_preserved"],
        "multistream_overlap_shared_expert": False,
        **_quant_options(entry, argv),
    }
    if pp > 1 and scaling.get("pp_layer_partition"):
        partition = scaling["pp_layer_partition"]
        options["pp_layer_partition"] = partition
        if isinstance(partition, list) and sum(partition) == scaling.get("scaled_layers"):
            options["layers"] = scaling["scaled_layers"]
    graph_mode = compile_config.get("cudagraph_mode") or meta.get("cudagraph_mode")
    graph_modes = {"NONE": "none", "FULL_DECODE_ONLY": "decode_only_graph_capture",
                   "FULL": "full", "PIECEWISE": "piecewise", "FULL_AND_PIECEWISE": "full_and_piecewise"}
    options["graph_capture_mode"] = "none" if argv.get("enforce-eager") else graph_modes[str(graph_mode)]
    flashcomm = add.get("enable_flashcomm1")
    if flashcomm is None:
        flashcomm = parallel.get("sp") is True
    options.update(enable_flashcomm1=flashcomm, sp=tp > 1 and ep > 1)
    for key in ("enable_force_eplb", "enable_fused_mc2", "enable_shared_expert_dp", "multistream_overlap_shared_expert"):
        if key in add:
            options[key] = add[key]
    if "enable_force_eplb" not in options and meta.get("enable_force_eplb") is not None:
        options["enable_force_eplb"] = meta["enable_force_eplb"]
    compilation = _record(add.get("ascend_compilation_config"))
    if "enable_npugraph_ex" in compilation:
        options["enable_npugraph_ex"] = compilation["enable_npugraph_ex"]
    if "finegrained_tp_config" in add:
        options["scoped_tp_config"] = add["finegrained_tp_config"]
    role = _json_option(argv, "kv-transfer-config").get("kv_role")
    if role in {"kv_consumer", "kv_producer"}:
        options["role"] = "pd_decode" if role == "kv_consumer" else "pd_prefill"
    for arg in ("block-size", "max-model-len", "max-num-seqs", "max-num-batched-tokens"):
        if arg in argv:
            options[arg.replace("-", "_")] = _integer(argv[arg], arg)
    spec = _json_option(argv, "speculative-config")
    if spec:
        proposals = _integer(spec["num_speculative_tokens"], "num_speculative_tokens")
        options.update(spec_method=spec["method"], mtp_proposal_tokens=proposals,
                       mtp_acceptance_length=min(proposals + 1.0, 1.0 + 0.5 * proposals),
                       recover_ssm=argv.get("use-replayssm") is True)
        if "SWA2048" in str(spec.get("model")).upper():
            options["draft_model"] = _SWA_DRAFT
        if "enforce_eager" in spec:
            options["draft_enforce_eager"] = spec["enforce_eager"]
    record.update({"effective_bs_per_dp": effective, "effective_bs_source": source, "decode_context": context})
    return options, StepRequest(
        phase="decode", tokens=1, context=context, sequences=effective, scope="model", admission_mode=_PROBE,
    )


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


def _silicon_launches(trace: Trace) -> tuple[Launch, ...]:
    rows = trace["occurrences"]
    if not rows or trace["status"] != "ok":
        raise ValueError("positive entry requires a nonempty ordered trace")
    if any(index != row["ord"] for index, row in enumerate(rows)):
        raise ValueError("silicon occurrences must have consecutive ordinals in capture order")
    return tuple(observed_launch(
        row["type"], row["stream"], row["in_shapes"], row["in_dtypes"],
        row["out_shapes"], row["out_dtypes"], row["dur_us"],
        in_formats=row.get("in_formats"),
        out_formats=row.get("out_formats"),
        core_type=row.get("acc"),
        model_id=row.get("model_id"),
        op_state=row.get("op_state"),
        block_num=row.get("block_num"),
        mix_block_num=row.get("mix_block_num"),
        concurrent_other_stream=row.get("concurrent_other_stream"),
        overlap_ord_span=row.get("overlap_ord_span"),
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


def _fill_timing(timing: Timing, ev: OriginStepEvaluation, rank: int, speculative: bool) -> None:
    span = ev.span_ms
    forward: float | None = span
    if speculative:
        target_end = None
        saw_draft = False
        for kernel in ev.evaluated_origin.kernels:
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
    expected = None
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
            options: _OPTIONS = {"layers": 13, "admission_mode": _PROBE, **probe}
            request = StepRequest(phase="decode", tokens=1, sequences=1, context=4096,
                                  scope="model", admission_mode=_PROBE)
            model = _MODEL if model is None else model
            if sku is None and coupling == "CPL-QUANT-CTMXFP4-NPU":
                sku = "Ascend950DT_9582"
        else:
            if model != _MODEL:
                raise ValueError(f"expected exact model_key {_MODEL}: {model!r}")
            options, request = _positive_input(entry, meta, record)
            trace = entry["trace"]
            silicon = _silicon_launches(trace)
            trace_rank = trace.get("rank")
            rank = 0 if trace_rank is None else trace_rank
            record.update({"rank": rank, "rank_source": "rank0_convention" if trace_rank is None else "trace",
                           "num_silicon_launches": len(silicon)})
        if model is None or sku is None:
            raise ValueError("native evaluation requires an exact model and SKU")
        record.update({"model_key": model, "hw_sku": sku, "stack_pin": pin.value,
                       "vllm_ascend_git_sha": entry["vllm_ascend_git_sha"],
                       "cann_version": cann, "options": options})
        case = compose_case(model, sku, options=options)
        if tier == "NGP":
            runtime = case.runtime
            environment = replace(runtime.environment_declaration, cann_version=cann)
            case = replace(case, runtime=replace(
                runtime, stack_version=pin.value, environment=Slot.of(environment),
            ))
        else:
            case = bind_capture_runtime(case, meta, pin)
        ev = evaluate_step(case, request)
        if tier == "NGP":
            record.update({"status": "NGP_ACCEPTED", "exception": "expected native rejection, evaluation succeeded"})
            return record
        if not isinstance(ev, OriginStepEvaluation):
            raise ModelingError("ordered_oracle_requires_native_origin_evaluation")
        ev.physical_plan.validate_executable_abis()
        if "timing" in record:
            _fill_timing(record["timing"], ev, rank, "spec_method" in options)
        simulated = plan_launches(ev.physical_plan, ev.evaluated_origin, rank)
        comparison = compare_launches(simulated, silicon)
        structural_v2 = compare_launches_v2(simulated, silicon)
        sim_symbols = tuple(launch.symbol for launch in simulated)
        sil_symbols = tuple(launch.symbol for launch in silicon)
        predicted_counts, observed_counts = Counter(sim_symbols), Counter(sil_symbols)
        symbol_overlap = (predicted_counts & observed_counts).total()
        symbol_lcs = compare_launches(sim_symbols, sil_symbols)["lcs_length"]
        record.update({"status": "PASS", "comparison": comparison, "structural_v2": structural_v2,
                       "passed": comparison["passed"],
                       "matched_symbols": symbol_overlap, "symbol_lcs": symbol_lcs,
                       "missing_symbols": dict(observed_counts - predicted_counts),
                       "unexpected_symbols": dict(predicted_counts - observed_counts)})
    except ModelingError as exc:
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
        payload = json.load(handle)
    reject_prediction_overrides(payload)
    if payload["schema"] != "k31-ordered-silicon-oracle/1.0" or payload["source_pool"] != "U133":
        raise ValueError("expected the sealed U133 ordered silicon oracle")
    entries = cast(list[Entry], payload["entries"])
    if len(entries) != payload["count"] or Counter(entry["tier"] for entry in entries) != _TIERS:
        raise ValueError("expected 89 TS, 61 STR and 9 NGP entries")
    ids = [entry["pool_entry_id"] for entry in entries]
    if any(not isinstance(identity, str) or not identity.strip() for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("pool_entry_id must be nonempty and unique")
    return entries


def _ape(values: list[float]) -> dict[str, int | float | None]:
    return {
        "count": len(values),
        "median_ape_pct": statistics.median(values) if values else None,
        "p90_ape_pct": statistics.quantiles(values, n=10, method="inclusive")[-1] if len(values) > 1
        else next(iter(values), None),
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
        (divergence["idx"], divergence["sil_op"], divergence["sim_op"])
        for diff in comparisons if (divergence := diff["first_divergence"]) is not None
    )
    timing = [record["timing"] for record in positive if "timing" in record]
    timing_summary: dict[str, dict[str, object]] = {}
    for group in ("ALL", *_GROUPS):
        rows = [item for item in timing if group == "ALL" or item["quant_group"] == group]
        timing_summary[group] = {
            "total": len(rows),
            "simulated": sum(item["sim_total_step_ms"] is not None for item in rows),
            "observed_forward": sum(item["obs_fwd_ms"] is not None for item in rows),
            "forward": _ape([value for item in rows if (value := item["fwd_ape_pct"]) is not None]),
            "step_wall_proxy": _ape([value for item in rows if (value := item["step_wall_proxy_ape_pct"]) is not None]),
        }
    return {
        "passed": all(record["passed"] for record in records),
        "positive_total": len(positive),
        "PASS": sum(record["status"] == "PASS" for record in positive),
        "ERROR": sum(record["status"] == "ERROR" for record in positive),
        "NGP_total": len(negatives),
        "NGP_rejected": sum(record["status"] in {"NGP_REJECTED", "NGP_WRONG_REJECTION"} for record in negatives),
        "NGP_expected_rejection": sum(record["passed"] for record in negatives),
        "ordered_exact_matches": sum(diff["exact_ordered_match"] for diff in comparisons),
        "ordered_comparisons": len(comparisons),
        "median_lcs_ratio": statistics.median(ratios) if ratios else None,
        "symbol_ordered_lcs_ratio": symbol_lcs / launch_count if launch_count else None,
        "signature_lcs_ratio": signature_lcs / launch_count if launch_count else None,
        "structural_v2": aggregate_metrics_v2([r["structural_v2"] for r in compared if "structural_v2" in r]),
        "symbol_counts": {"matched": matched_symbols, "ordered_lcs": symbol_lcs,
                          "signature_lcs": signature_lcs,
                          "observed": observed_symbols, "simulated": simulated_symbols},
        "top_missing_symbols": missing_symbols.most_common(10),
        "top_unexpected_symbols": unexpected_symbols.most_common(10),
        "top_first_divergences": [
            {"idx": occurrence[0], "sil_op": occurrence[1], "sim_op": occurrence[2], "count": count}
            for occurrence, count in first.most_common(10)
        ],
        "timing": timing_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, default=_ORACLE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-filter", help="Select pool_entry_id or case_id by substring")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    try:
        entries = load_oracle(args.oracle)
        if args.case_filter:
            entries = [entry for entry in entries
                       if args.case_filter in entry["pool_entry_id"] or args.case_filter in entry["case_id"]]
        entries = entries[:args.limit]
        if not entries:
            raise ValueError("no oracle entries selected")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(_evaluate_isolated, entries))
        summary = summarize(records)
        args.out.write_text(json.dumps({"summary": summary, "entries": records}, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker-entry"]:
        entry = cast(Entry, json.load(sys.stdin))
        reject_prediction_overrides(entry)
        print(json.dumps(evaluate_entry(entry)))
        raise SystemExit(0)
    raise SystemExit(main())
